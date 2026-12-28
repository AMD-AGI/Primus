###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``sft_supervised_rows_head`` (sft/supervised_head.py), on CPU: the LM head and the loss on the
supervised positions give the losses and gradients of the head on every position."""

import pytest
import torch

from primus.backends.megatron.sft import supervised_head
from primus.backends.megatron.sft.forward_step import masked_loss
from primus.backends.megatron.sft.supervised_head import (
    ROW_MULTIPLE,
    supervised_row_index,
    supervised_rows_kwargs,
    supervised_rows_loss,
)

SEQ, BATCH, HIDDEN, VOCAB = 12, 3, 8, 32


class _Head(torch.nn.Module):
    """Megatron's output layer in miniature: ``[s, b, h] -> ([s, b, vocab], None)``."""

    sequence_parallel = False

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(VOCAB, HIDDEN))
        self.calls = []

    def forward(self, x, weight=None, runtime_gather_output=None):
        self.calls.append(tuple(x.shape))
        return x @ self.weight.t(), None


def _loss(labels, logits):  # GPTModel.compute_language_model_loss: [b, s] labels, [s, b, v] logits
    flat = torch.nn.functional.cross_entropy(
        logits.reshape(-1, VOCAB), labels.t().reshape(-1), reduction="none"
    )
    return flat.view(logits.shape[0], logits.shape[1]).t().contiguous()


def _run(head, hidden, labels, mask, rows_only):
    hidden = hidden.clone().requires_grad_(True)
    head.zero_grad()
    kw = dict(
        hidden_states=hidden,
        output_layer=head,
        output_weight=None,
        labels=labels,
        loss_mask=mask,
        runtime_gather_output=None,
        compute_language_model_loss=_loss,
        scale_logits=lambda x: x * 0.5,
    )
    if rows_only:
        losses = supervised_rows_loss(context=supervised_row_index(mask), **kw)
    else:
        logits, _ = head(hidden)
        losses = _loss(labels, kw["scale_logits"](logits))
    loss, count, _ = masked_loss(losses, mask, "sample")
    loss.backward()
    return losses.detach(), loss.detach(), count, hidden.grad, head.weight.grad.clone()


@pytest.mark.parametrize("supervised", [[(0, 3), (0, 4), (1, 11), (2, 0), (2, 1)], []])
def test_the_supervised_rows_give_the_full_heads_loss_and_gradients(supervised):
    torch.manual_seed(0)
    head = _Head()
    hidden = torch.randn(SEQ, BATCH, HIDDEN)
    labels = torch.randint(0, VOCAB, (BATCH, SEQ))
    mask = torch.zeros(BATCH, SEQ)
    for b, s in supervised:
        mask[b, s] = 1.0
    full = _run(head, hidden, labels, mask, rows_only=False)
    head.calls.clear()
    rows = _run(head, hidden, labels, mask, rows_only=True)
    assert head.calls == [(ROW_MULTIPLE, 1, HIDDEN)]  # the head ran on the padded rows only
    assert torch.allclose(rows[0], full[0] * mask, atol=1e-6) and not rows[0][mask == 0].any()
    assert torch.allclose(rows[1], full[1], atol=1e-6) and rows[2] == full[2]
    for got, want in zip(rows[3:], full[3:]):
        assert torch.allclose(got, want, atol=1e-6)


def test_the_row_index_names_the_same_positions_in_both_layouts():
    mask = torch.zeros(BATCH, SEQ)
    mask[1, 5] = mask[2, 7] = 1.0
    rows, positions, weights = supervised_row_index(mask)
    assert rows.tolist()[:2] == [5 * BATCH + 1, 7 * BATCH + 2]  # [s, b] layout
    assert positions.tolist()[:2] == [1 * SEQ + 5, 2 * SEQ + 7]  # [b, s] layout
    assert len(rows) == ROW_MULTIPLE and weights.tolist() == [1.0, 1.0] + [0.0] * (ROW_MULTIPLE - 2)
    full = supervised_row_index(torch.ones(BATCH, SEQ))
    assert len(full[0]) == 48 and full[2].sum() == SEQ * BATCH


def test_a_sequence_shard_takes_the_models_own_path():
    torch.manual_seed(1)
    head = _Head()
    hidden = torch.randn(SEQ // 2, BATCH, HIDDEN)  # a sequence-parallel shard: not the labels' sequence
    labels = torch.randint(0, VOCAB, (BATCH, SEQ // 2))
    out = supervised_rows_loss(
        hidden_states=hidden,
        output_layer=head,
        output_weight=None,
        labels=torch.cat([labels, labels], dim=1),
        runtime_gather_output=None,
        compute_language_model_loss=lambda lab, logits: _loss(lab[:, : logits.shape[0]], logits),
        scale_logits=lambda x: x,
        context=None,
    )
    assert head.calls == [(SEQ // 2, BATCH, HIDDEN)] and out.shape == (BATCH, SEQ // 2)


def test_the_head_hook_is_set_only_when_asked_and_for_a_model_that_runs_it(monkeypatch):
    from types import SimpleNamespace

    from megatron.core.models.gpt.gpt_model import GPTModel

    gpt = object.__new__(GPTModel)  # only its class is read
    mask = torch.zeros(BATCH, SEQ)
    mask[0, 2] = 1.0
    on = SimpleNamespace(sft_supervised_rows_head=True, mtp_num_layers=None)
    assert supervised_rows_kwargs(SimpleNamespace(), gpt, mask) == {}
    assert (
        supervised_rows_kwargs(SimpleNamespace(sft_supervised_rows_head=True, mtp_num_layers=1), gpt, mask)
        == {}
    )
    moved = []
    kw = supervised_rows_kwargs(on, gpt, mask, lambda t: moved.append(t) or t)
    assert kw["output_processor"] is supervised_rows_loss and len(moved) == 3
    assert kw["output_processor_context"][0].tolist()[0] == 2 * BATCH  # row of (b 0, s 2) in [s, b]
    # a model with a forward of its own (DeepSeek-V4, Kimi K3) would not run the hook: no keywords
    assert supervised_rows_kwargs(on, torch.nn.Identity(), mask) == {}

    # neither does GPTModel while the chunked linear + cross entropy stands in for its postprocess
    def chunked(self, *args, **kwargs):
        return None

    chunked._fused_ce_hooked = True
    monkeypatch.setattr(GPTModel, "_postprocess", chunked)
    supervised_head._runs_output_processor.cache_clear()
    try:
        assert supervised_rows_kwargs(on, gpt, mask) == {}
    finally:
        supervised_head._runs_output_processor.cache_clear()
