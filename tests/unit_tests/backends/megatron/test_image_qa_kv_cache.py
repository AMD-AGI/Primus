###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The key / value cache of the image-QA generation eval (sft/image_qa_kv_cache.py), on CPU: the
decoding step's attention against full causal attention, and the cache on a small model that calls
its attention the way Megatron's SelfAttention does (gated QKV aside): the prompt once, then one
token per row at its own position, as the whole sequence would give."""

import pytest
import torch

pytest.importorskip("megatron.core")

from primus.backends.megatron.sft import image_qa_kv_cache as kv  # noqa: E402

HEADS, GROUPS, D, HIDDEN = 4, 2, 8, 16


def _causal(q, k, v, scale, window=-1):
    """Reference attention ``[s, b, heads, d]`` (grouped keys / values ``[s, b, groups, d]``),
    causal, with a sliding window of ``window`` keys before the query (-1: none):
    ``[s, b, heads * d]``."""
    s, b, h, d = q.shape
    rep = h // k.shape[2]
    k, v = k.repeat_interleave(rep, dim=2), v.repeat_interleave(rep, dim=2)
    scores = torch.einsum("sbhd,tbhd->bhst", q, k) * scale
    i = torch.arange(s)
    hidden = i[None, :] > i[:, None]
    if window >= 0:
        hidden |= i[None, :] < i[:, None] - window
    scores = scores.masked_fill(hidden, float("-inf"))
    return torch.einsum("bhst,tbhd->sbhd", torch.softmax(scores, -1), v).reshape(s, b, h * d)


@pytest.mark.parametrize("window", [-1, 2])
def test_a_decoding_step_attends_to_its_rows_cache_and_itself(window):
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(7, 2, n, D, generator=g) for n in (HEADS, GROUPS, GROUPS))
    ref = _causal(q, k, v, 0.3, window)
    keys, values = torch.zeros(3, 9, GROUPS, D), torch.zeros(3, 9, GROUPS, D)
    keys[0, :6], values[0, :6] = k[:6, 0], v[:6, 0]  # row 0 cached up to position 5
    keys[1, :3], values[1, :3] = k[:3, 1], v[:3, 1]  # row 1 up to 2 (shorter, right-padded)
    rows, positions = torch.tensor([0, 1]), torch.tensor([6, 3])
    out = kv.decode_attention(
        torch.stack([q[6, 0], q[3, 1]])[:, None],
        torch.stack([k[6, 0], k[3, 1]])[:, None],
        torch.stack([v[6, 0], v[3, 1]])[:, None],
        keys,
        values,
        rows,
        positions,
        7,
        0.3,
        window,
    )
    torch.testing.assert_close(out[:, 0], torch.stack([ref[6, 0], ref[3, 1]]))
    assert torch.equal(keys[0, 6], k[6, 0]) and torch.equal(values[1, 3], v[3, 1])  # appended


def _rope(t, freqs):
    """Megatron's rotate-half RoPE on ``[s, b, heads, d]`` with ``freqs`` ``[s, 1, 1, d]``."""
    x1, x2 = t.chunk(2, dim=-1)
    return t * freqs.cos() + torch.cat((-x2, x1), dim=-1) * freqs.sin()


class _Core(torch.nn.Module):
    """Causal attention, with TE's ``window_size`` attribute: ``(left, 0)``, -1 for no window."""

    def __init__(self, window=-1):
        super().__init__()
        self.window_size = (window, 0)

    def forward(self, query, key, value, attention_mask, attn_mask_type=None, **kw):
        return _causal(query, key, value, 0.25, self.window_size[0])


class _Attention(torch.nn.Module):
    """Megatron's order: QKV, RoPE with the model's frequencies, the core attention."""

    def __init__(self, window=-1):
        super().__init__()
        self.linear_qkv = torch.nn.Linear(HIDDEN, (HEADS + 2 * GROUPS) * D, bias=False)
        self.core_attention = _Core(window)
        self.config = type("C", (), {"softmax_scale": 0.25})()
        self.hidden_size_per_attention_head = D

    def forward(self, x, freqs):
        s, b, _ = x.shape
        q, k, v = self.linear_qkv(x).view(s, b, -1, D).split([HEADS, GROUPS, GROUPS], dim=2)
        return self.core_attention(_rope(q, freqs), _rope(k, freqs), v, None)


def _rope_module():
    from megatron.core.models.common.embeddings.rotary_pos_embedding import (
        RotaryEmbedding,
    )

    class _Rope(RotaryEmbedding):
        def get_emb(self, max_seq_len, offset=0):  # Megatron's, on the CPU (it moves to the GPU)
            freqs = self.get_freqs_non_repeated(max_seq_len, offset)
            return torch.cat((freqs, freqs), dim=-1)[:, None, None, :]

    return _Rope(D, 1.0, use_cpu_initialization=True, cp_group=None)


class _Model(torch.nn.Module):
    """A sliding-window layer (2 keys before the query) and a full one, as Muse Spark's pattern."""

    def __init__(self):
        super().__init__()
        self.decoder = torch.nn.ModuleList([_Attention(window=2), _Attention()])
        self.rotary_pos_emb = _rope_module()

    def forward(self, x):  # [s, b, hidden]
        freqs = self.rotary_pos_emb(x.shape[0])
        return [layer(x, freqs) for layer in self.decoder]


def test_the_prompt_once_then_one_token_per_row_gives_the_whole_sequence():
    torch.manual_seed(1)
    model = _Model()
    x = torch.randn(6, 2, HIDDEN)  # row 0: 6 tokens; row 1: 4 tokens (then padding)
    with torch.no_grad():
        ref = model(x)
        with kv.DecodeCache(model, n_slots=2, max_len=8) as cache:
            assert len(cache.attentions) == 2 and cache.ropes == [model.rotary_pos_emb]
            cache.prefill([0, 1], [5, 3])  # the prompts: row 0's first 5 tokens, row 1's first 3
            model(x[:5])
            # the next token of each row, at its own position, the rows laid out as the sequence;
            # a third row fills the micro-batch up (not cached, not read)
            cache.decode([0, 1, -1], [5, 3, 0], x.device)
            out = model(torch.stack([x[5, 0], x[3, 1], x[0, 0]])[:, None])
    for layer in range(2):
        torch.testing.assert_close(out[layer][:2, 0], torch.stack([ref[layer][5, 0], ref[layer][3, 1]]))
    # the forwards are the modules' own again
    assert "forward" not in model.rotary_pos_emb.__dict__
    assert "forward" not in model.decoder[0].core_attention.__dict__
    torch.testing.assert_close(model(x)[0], ref[0])


def test_a_position_beyond_the_cache_is_refused():
    with kv.DecodeCache(_Model(), n_slots=1, max_len=4) as cache:
        with pytest.raises(ValueError, match="beyond"):
            cache.decode([0], [4], "cpu")
