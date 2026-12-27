###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``turbo_fp8_output_layer_ce_fused_topout``: the cross entropy's backward writes the output layer's FP8
logits gradient directly.

With ``turbo_fp8_output_layer_bwd_impl: hipblaslt_topout`` the output layer's backward casts the BF16
logits gradient dY per token with each row's largest entry taken out (``cast_rows_top_out``), transposes
the FP8 rows for the weight gradient (``transpose_2d``) and runs its two hipBLASLt GEMMs. With this switch
the cross entropy that follows the layer (Megatron's ``te_parallel_cross_entropy``, wrapped by
:func:`make_ce_fused_topout_cross_entropy`) computes the loss and the per-token softmax statistics (row
max and denominator, TE's forward recurrence: ``_loss_stats_kernel``), and its backward runs
``ce_backward_top_out`` on the logits and those statistics: q, q^T, scale_inv, index and value, bitwise
what TE's ``cross_entropy_backward_kernel`` followed by ``cast_rows_top_out`` and ``transpose_2d`` gives.
No BF16 dY is written. The FP8 tensors go to the layer through a :class:`CeTopOutSlot` that the layer
attaches to its logits; the gradient autograd passes between the two is an expanded zero, never read.

The first call per vocabulary size compares loss and the five outputs with the configured cross entropy
(the path the switch replaces) followed by the ``hipblaslt_topout`` backward's cast and transpose, on the leading positions of the real
logits and as many wide random rows with one ignored label (``bitwise_check``); on a mismatch the run
keeps that path (the layer then gets dY in BF16, as with the switch off). Only TP=1, contiguous BF16
logits from the layer, outside CUDA-graph capture, take this path.
"""

import torch
import triton
from torch.autograd.function import once_differentiable

from primus.backends.megatron.core.fusions import bitwise_check

from ._triton.output_rowwise_dgrad import (
    cast_rows_top_out,
    ce_backward_top_out,
    transpose_2d,
)

IGNORE_INDEX = -100
CHECK_ROWS = 16


class CeTopOutSlot:
    """Where the cross entropy's backward leaves ((q, scale_inv, index, value), q^T) for the layer."""

    __slots__ = ("cast", "q_t")

    def __init__(self):
        self.cast = None
        self.q_t = None


def _fp8_dtype():
    from primus_turbo.pytorch.core.low_precision import float8_e4m3

    return float8_e4m3


def _loss_and_stats(logits_2d, labels_1d):
    from primus.backends.megatron.patches.te_patches import (
        cross_entropy_deferred_patches as cedp,
    )

    rows, vocab = logits_2d.shape
    stats = torch.empty((rows, 2), dtype=torch.float32, device=logits_2d.device)
    loss = torch.empty(rows, dtype=torch.float32, device=logits_2d.device)
    with torch.cuda.device(logits_2d.device):
        cedp._loss_stats_kernel[(rows,)](
            logits_2d,
            labels_1d,
            stats,
            loss,
            vocab,
            IGNORE_INDEX,
            min(cedp.MAX_BLOCK, triton.next_power_of_2(vocab)),
            num_warps=cedp.NUM_WARPS,
        )
    return loss, stats


def _fused_cast(logits_2d, labels_1d, stats, grad_output):
    """(q, scale_inv, index, value), q^T: the fused cross-entropy kernel with its default launch settings."""
    with torch.cuda.device(logits_2d.device):
        q, q_t, scale_inv, idx, val = ce_backward_top_out(
            logits_2d,
            labels_1d,
            stats[:, 0],
            stats[:, 1],
            grad_output,
            _fp8_dtype(),
            transpose=True,
            ignore_index=IGNORE_INDEX,
        )
    return (q, scale_inv, idx, val), q_t


class CeFusedTopOut(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, labels, slot):
        vocab = logits.shape[-1]
        logits_2d = logits.view(-1, vocab)
        labels_1d = labels.reshape(-1)
        loss, stats = _loss_and_stats(logits_2d, labels_1d)
        ctx.save_for_backward(logits.detach(), labels_1d, stats)
        ctx.slot = slot
        return loss.view(labels.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        logits, labels_1d, stats = ctx.saved_tensors
        vocab = logits.shape[-1]
        ctx.slot.cast, ctx.slot.q_t = _fused_cast(
            logits.view(-1, vocab), labels_1d, stats, grad_output.reshape(-1).float()
        )
        return logits.new_zeros(()).expand(logits.shape), None, None


def eligible(logits, labels, tp_group, is_cg_capturable) -> bool:
    return (
        isinstance(getattr(logits, "_primus_ce_topout_slot", None), CeTopOutSlot)
        and not is_cg_capturable
        and logits.is_cuda
        and logits.numel() > 0
        and logits.dtype == torch.bfloat16
        and logits.is_contiguous()
        and labels.dtype == torch.int64
        and labels.is_contiguous()
        and tuple(labels.shape) == tuple(logits.shape[:-1])
        and (tp_group is None or torch.distributed.get_world_size(tp_group) == 1)
        and not torch.cuda.is_current_stream_capturing()
    )


def matches_original(original, logits, labels, tp_group) -> bool:
    """Loss, q, q^T, scale_inv, index and value bitwise to ``original`` (its BF16 gradient, then
    ``cast_rows_top_out`` and ``transpose_2d``), decided once per vocabulary size."""
    vocab = logits.shape[-1]

    def inputs():
        x = logits.detach().reshape(-1, vocab)[:CHECK_ROWS]
        y = labels.reshape(-1)[:CHECK_ROWS]
        wide = (4 * bitwise_check.randn(x.shape, x.device)).to(x.dtype)
        y_ignored = y.clone()
        y_ignored[0] = IGNORE_INDEX
        up = bitwise_check.randn((2 * x.shape[0],), x.device, seed=1).abs() / 1024
        return torch.cat([x, wide]).contiguous(), torch.cat([y, y_ignored]).contiguous(), up

    def fused():
        x, y, up = inputs()
        loss, stats = _loss_and_stats(x, y)
        (q, s, i, v), q_t = _fused_cast(x, y, stats, up)
        return [loss, q.view(torch.uint8), q_t.view(torch.uint8), s, i, v]

    def reference():
        x, y, up = inputs()
        leaf = x.unsqueeze(1).clone().requires_grad_()
        with torch.enable_grad():
            # a non-leaf input, as the layer's logits are (TE with overwrite_input writes into it)
            loss = original(leaf.mul(1), y.unsqueeze(1), tp_group, False)
        (dy,) = torch.autograd.grad(loss, leaf, up.view(loss.shape))
        q, s, i, v = cast_rows_top_out(dy.view(-1, vocab).contiguous(), _fp8_dtype(), take_top=True)
        return [loss.detach().reshape(-1), q.view(torch.uint8), transpose_2d(q).view(torch.uint8), s, i, v]

    return bitwise_check.passed("turbo_fp8_output_layer_ce_fused_topout", fused, reference, key=vocab)


def make_ce_fused_topout_cross_entropy(original):
    """Megatron's ``te_parallel_cross_entropy`` with the fused backward for the output layer's logits."""

    def te_parallel_cross_entropy(logits, labels, tp_group, is_cg_capturable=False):
        if not (
            eligible(logits, labels, tp_group, is_cg_capturable)
            and matches_original(original, logits, labels, tp_group)
        ):
            return original(logits, labels, tp_group, is_cg_capturable)
        return CeFusedTopOut.apply(logits, labels, logits._primus_ce_topout_slot)

    te_parallel_cross_entropy._primus_ce_fused_topout = True
    return te_parallel_cross_entropy
