###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""A key / value cache for the image-QA generation eval (:func:`image_qa_eval.generate_and_score`
with ``kv_cache``): the prompt runs once, then each decoding step runs only the last token of
every unfinished row.

Megatron's inference engines do not fit the training layout the eval runs in (sequence
parallelism outside the MoE layers, right-padded prompts of different lengths, pipeline
micro-batches), so the cache lives beside the model, for the duration of one generation
(:class:`DecodeCache`, a context manager) and in three modes:

* ``None``: the model runs as usual.
* ``"prefill"``: the model runs as usual on micro-batches of whole rows; every attention layer
  of this pipeline stage also keeps each row's keys and values (after the Q / K norms and RoPE,
  as its core attention receives them) at the row's valid positions.
* ``"decode"``: a micro-batch is one token per row, the rows laid out as the sequence
  (``[1, rows]``: sequence parallelism splits the rows, the MoE, the norms, the pipeline's
  stage-to-stage shapes and the head work unchanged). RoPE turns each row's token at that
  row's own position, and the core attention is a masked softmax of each row's query over its
  cached keys and its own (grouped-query, ``softmax_scale`` of the config), within the layer's
  sliding window (its core attention's ``window_size``, as TE stores it: ``(left, 0)``, -1 for
  none), the new key and value appended to the row's cache.

Rows that fill a micro-batch up without being decoded (``slot -1``) write to a scratch row and
attend only to themselves. The attention modules are the decoder's (``core_attention`` and
``linear_qkv``: Megatron's ``SelfAttention``; not the vision tower's), RoPE the model's own
``rotary_pos_emb``. Their ``forward`` is replaced on the instance while the cache is entered and
restored on exit (the modules, their names and state dicts stay as they are).
"""

from typing import List, Optional

import torch


class DecodeCache:
    """The keys and values of ``n_slots`` rows (one rank's slots) for every attention layer of
    ``model`` (one pipeline stage's GPT model, unwrapped), positions ``0 .. max_len - 1``."""

    def __init__(self, model: torch.nn.Module, n_slots: int, max_len: int):
        from megatron.core.models.common.embeddings.rotary_pos_embedding import (
            RotaryEmbedding,
        )

        self.n_slots, self.max_len = int(n_slots), int(max_len)
        self.mode: Optional[str] = None
        self.slots: List[int] = []  # the current micro-batch's slot of each row (-1: a filler)
        self.lengths: List[int] = []  # prefill: each row's valid positions
        self.positions: Optional[torch.Tensor] = None  # decode: each row's position, [rows]
        self.span = 0  # decode: the longest cached row plus its new token
        decoder = getattr(model, "decoder", None) or model
        self.attentions = [
            m for m in decoder.modules() if hasattr(m, "core_attention") and hasattr(m, "linear_qkv")
        ]
        rope = getattr(model, "rotary_pos_emb", None)
        self.ropes = [rope] if isinstance(rope, RotaryEmbedding) else []
        self._kv = {}  # attention module -> (keys, values): [n_slots + 1, max_len, groups, head dim]

    def __enter__(self):
        for attn in self.attentions:
            core = attn.core_attention
            core.forward = self._core_attention(attn, core.forward)
        for rope in self.ropes:
            rope.forward = self._rope(rope.forward)
        return self

    def __exit__(self, *exc):
        for attn in self.attentions:
            attn.core_attention.__dict__.pop("forward", None)
        for rope in self.ropes:
            rope.__dict__.pop("forward", None)
        self._kv.clear()
        self.mode = None
        return False

    def prefill(self, slots: List[int], lengths: List[int]):
        """The next forward runs whole rows: row ``j`` is slot ``slots[j]``, ``lengths[j]`` tokens."""
        self.mode, self.slots, self.lengths = "prefill", list(slots), list(lengths)

    def decode(self, slots: List[int], positions: List[int], device):
        """The next forward runs one token per row: row ``j`` (slot ``slots[j]``, -1: a filler) at
        position ``positions[j]`` (its slot's cached length)."""
        positions = [p if s >= 0 else 0 for s, p in zip(slots, positions)]
        if max(positions) >= self.max_len:
            raise ValueError(f"image_qa KV cache: position {max(positions)} beyond its {self.max_len}")
        self.mode, self.slots, self.span = "decode", list(slots), max(positions) + 1
        self.positions = torch.tensor(positions, dtype=torch.long, device=device)

    def _store(self, attn, key):
        kv = self._kv.get(attn)
        if kv is None:
            shape = (self.n_slots + 1, self.max_len, key.shape[-2], key.shape[-1])
            kv = self._kv[attn] = (
                torch.zeros(shape, dtype=key.dtype, device=key.device),
                torch.zeros(shape, dtype=key.dtype, device=key.device),
            )
        return kv

    def _core_attention(self, attn, forward):
        def cached(query, key, value, attention_mask, *args, **kwargs):
            if self.mode is None:
                return forward(query, key, value, attention_mask, *args, **kwargs)
            keys, values = self._store(attn, key)
            if self.mode == "prefill":
                # key / value: [s, b, groups, head dim], row j of the micro-batch at [:, j]
                for j, (slot, n) in enumerate(zip(self.slots, self.lengths)):
                    if slot >= 0:
                        keys[slot, :n] = key[:n, j]
                        values[slot, :n] = value[:n, j]
                return forward(query, key, value, attention_mask, *args, **kwargs)
            rows = torch.tensor(
                [s if s >= 0 else self.n_slots for s in self.slots], dtype=torch.long, device=key.device
            )
            return decode_attention(
                query, key, value, keys, values, rows, self.positions, self.span, _scale(attn), window
            )

        window = _left_window(attn.core_attention)
        return cached

    def _rope(self, forward):
        def at_positions(max_seq_len, *args, **kwargs):
            if self.mode != "decode":
                return forward(max_seq_len, *args, **kwargs)
            # [max_len, 1, 1, dim] -> each row's position, the rows laid out as the sequence
            return forward(self.max_len, *args, **kwargs)[self.positions]

        return at_positions


def _left_window(core) -> int:
    """The keys before the query a sliding-window layer sees (TE's ``window_size[0]``), -1 for none."""
    ws = getattr(core, "window_size", None)
    return -1 if ws is None or ws[0] is None else int(ws[0])


def _scale(attn) -> float:
    scale = getattr(attn.config, "softmax_scale", None)
    return float(scale) if scale is not None else attn.hidden_size_per_attention_head ** -0.5


def decode_attention(
    query, key, value, keys, values, rows, positions, span: int, scale: float, window: int = -1
):
    """One decoding step's core attention, the rows laid out as the sequence: ``query``
    ``[rows, 1, heads, d]``, ``key`` / ``value`` ``[rows, 1, groups, d]`` (after RoPE) are written to
    ``keys`` / ``values`` ``[slots, max_len, groups, d]`` at ``(rows[j], positions[j])``; each row's
    query attends to its slot's positions ``0 .. positions[j]`` (``span``: the largest plus one), the
    last ``window + 1`` of them with a sliding window (``window`` keys before the query; -1: none).
    Returns ``[rows, 1, heads * d]`` (the core attention's output layout); the softmax in fp32."""
    n, _, heads, d = query.shape
    groups = key.shape[-2]
    keys[rows, positions] = key[:, 0]
    values[rows, positions] = value[:, 0]
    k = keys[rows, :span].float()  # [rows, span, groups, d]
    v = values[rows, :span].float()
    q = query[:, 0].float().view(n, groups, heads // groups, d)  # consecutive heads share a group
    scores = torch.einsum("ngqd,nsgd->ngqs", q, k) * scale
    at = torch.arange(span, device=query.device)[None, :]
    valid = at <= positions[:, None]  # [rows, span]
    if window >= 0:
        valid &= at >= positions[:, None] - window
    scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))
    out = torch.einsum("ngqs,nsgd->ngqd", torch.softmax(scores, dim=-1), v)
    return out.reshape(n, 1, heads * d).to(query.dtype)
