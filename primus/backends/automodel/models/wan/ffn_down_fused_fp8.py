###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""FP8 version of the fused FFN-down + gated residual op: ``primus_automodel::ffn_down_gated_residual_fp8``.

WHY:
  ``primus_perf.wan_ac_keep_ffn_down_fused`` (``ffn_down_fused``, Primus-Turbo's bf16 ``ffn_down_gated_residual``) lets full
  activation checkpointing keep the block output and skip the FFN-down GEMM in the recompute; with the FFN-down linear
  in FP8 the bf16 op would replace the FP8 GEMMs by bf16 ones. This op keeps them FP8: ``ffn_down_fused`` takes a
  traceable FP8 down-projection (``eligible_linear``) and runs it through ``call``.

  There is no kernel here: the op composes Primus-Turbo's public tensorwise ``quantize_fp8`` (through the traceable
  linear's ``quantize``) and its ``gemm_fp8_impl`` GEMM op, and is a ``torch.library`` op only so that the checkpoint
  policy can keep its output. Primus-Turbo has the bf16 op but no FP8 one, and this op follows the Primus-side traceable
  FP8 linear (its formats, GEMM backend and input-gradient layout), so it stays next to that linear and moves to
  Primus-Turbo with it.

WHAT:
  out = (resid.float() + y.float() * gate).to(bf16) with y = bf16(a @ W^T) + b, as the unfused block computes it. The
  forward GEMM and the backward GEMMs are those of the traceable tensorwise FP8 linear (``_fp8_linear_traceable``):
  dynamic tensorwise scales, forward operands in the linear's forward format, gradients in its backward format, its
  input-gradient layout (NN or NT), TN weight gradient. The backward never forms y (the identities of the bf16 op):
      dy       = bf16(g * gate)
      grad a   = dy @ W                                   (FP8 GEMM)
      P_b      = g_b^T a_b                                (one FP8 GEMM per sample, [D, F])
      grad W   = sum_b gate_b[:, None] * P_b
      grad gate_b = rowsum(W * P_b) + bias * sum_t g_b
      grad b   = sum dy,   grad resid = g
  The input is quantized again in the backward (as the recompute would); the per-sample P_b come out in bf16 and are
  combined in fp32. Delayed scaling (``fp8_linear_delayed_scaling``) does not apply to this op: its operands always use
  dynamic scales.
"""
from __future__ import annotations

from typing import Optional

import torch

KEPT_OPS = ("primus_automodel.ffn_down_gated_residual_fp8.default",)


def _q(x, dtype):
    from primus.backends.automodel.quantization._fp8_linear_traceable import quantize

    return quantize(x, dtype)


def _gemm(a, sa, ta, b, sb, tb, backend):
    from primus_turbo.pytorch.core.low_precision import ScalingGranularity
    from primus_turbo.pytorch.kernels.gemm.gemm_fp8_impl import gemm_fp8_impl

    return gemm_fp8_impl(
        a,
        sa,
        ta,
        b,
        sb,
        tb,
        torch.bfloat16,
        False,
        granularity=ScalingGranularity.TENSORWISE.value,
        default_backend=backend,
    )


@torch.library.custom_op(
    "primus_automodel::ffn_down_gated_residual_fp8", mutates_args=(), device_types="cuda"
)
def ffn_down_gated_residual_fp8(
    a: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    resid: torch.Tensor,
    gate: torch.Tensor,
    fwd_dtype: torch.dtype,
    bwd_dtype: torch.dtype,
    backend: int,
    dgrad_nt: bool,
) -> torch.Tensor:
    """resid + gate * (a @ weight^T + bias) with an FP8 GEMM; a [B, S, F], weight [D, F], resid [B, S, D] bf16,
    gate [B, 1, D] fp32."""
    b, s, f = a.shape
    a8, sa = _q(a.reshape(-1, f), fwd_dtype)
    w8, sw = _q(weight, fwd_dtype)
    y = _gemm(a8, sa, False, w8, sw, True, backend).view(b, s, -1)
    if bias is not None:
        y = y + bias
    return (resid.float() + y.float() * gate).to(resid.dtype)


@ffn_down_gated_residual_fp8.register_fake
def _fake(a, weight, bias, resid, gate, fwd_dtype, bwd_dtype, backend, dgrad_nt):
    return torch.empty_like(resid)


def _setup_context(ctx, inputs, output):
    a, weight, bias, resid, gate, fwd_dtype, bwd_dtype, backend, dgrad_nt = inputs
    ctx.save_for_backward(a, weight, bias, gate)
    ctx.dgrad_nt = dgrad_nt
    ctx.has_bias = bias is not None
    ctx.fwd_dtype, ctx.bwd_dtype, ctx.backend = fwd_dtype, bwd_dtype, backend


def _backward(ctx, g):
    a, weight, bias, gate = ctx.saved_tensors
    bsz, s, f = a.shape
    d = weight.shape[0]
    g = g.contiguous()
    g2 = g.reshape(-1, d)
    gate3 = gate.reshape(bsz, 1, d)
    dy = (g.float() * gate3).to(g.dtype).reshape(-1, d)
    dy8, sdy = _q(dy, ctx.bwd_dtype)
    w8, sw = _q(weight, ctx.fwd_dtype)
    if ctx.dgrad_nt:  # NT against a transpose of the FP8 weight, as the linear's dgrad_nt
        grad_a = _gemm(dy8, sdy, False, w8.t().contiguous(), sw, True, ctx.backend).view(bsz, s, f)
    else:  # NN: [BS, D] @ [D, F]
        grad_a = _gemm(dy8, sdy, False, w8, sw, False, ctx.backend).view(bsz, s, f)
    a8, sa = _q(a.reshape(-1, f), ctx.fwd_dtype)
    g8, sg = _q(g2, ctx.bwd_dtype)
    grad_w = torch.zeros((d, f), dtype=torch.float32, device=a.device)
    grad_gate = torch.empty((bsz, 1, d), dtype=torch.float32, device=a.device)
    wf = weight.float()
    for i in range(bsz):
        rows = slice(i * s, (i + 1) * s)
        p = _gemm(g8[rows], sg, True, a8[rows], sa, False, ctx.backend).float()  # TN: [S, D]^T @ [S, F]
        grad_w.add_(p * gate3[i, 0, :, None])
        gg = (wf * p).sum(1)
        if ctx.has_bias:
            gg = gg + bias.float() * g[i].float().sum(0)
        grad_gate[i, 0] = gg
    grad_b = dy.float().sum(0).to(bias.dtype) if ctx.has_bias else None
    return grad_a, grad_w.to(weight.dtype), grad_b, g, grad_gate.reshape(gate.shape), None, None, None, None


ffn_down_gated_residual_fp8.register_autograd(_backward, setup_context=_setup_context)


def call(linear, activated: torch.Tensor, resid: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """The op for a TraceableFloat8Linear FFN-down (its formats and GEMM backend)."""
    return ffn_down_gated_residual_fp8(
        activated,
        linear.weight,
        linear.bias,
        resid,
        gate,
        linear._fwd_dtype,
        linear._bwd_dtype,
        linear._backend,
        linear.dgrad_nt,
    )


def eligible_linear(linear) -> bool:
    """A traceable FP8 linear (``primus_turbo.fp8_linear_impl: traceable``) with bf16 weights: ``call`` takes it."""
    from primus.backends.automodel.quantization._fp8_linear_traceable import (
        TraceableFloat8Linear,
    )

    return type(linear) is TraceableFloat8Linear and linear.weight.dtype == torch.bfloat16
