###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Fused ``silu(gate) * up * prob`` for routed expert rows (Triton, any row count).

``gate_up`` is ``[M, 2I]`` (``[gate | up]``, the packed output of the gate+up
grouped GEMM) and ``probs`` is ``[M]`` float32 (one routing weight per row).
One program per row; the row count is a runtime argument, so routing that
changes the number of rows every call never triggers a recompile (unlike
``primus_turbo.pytorch.ops.swiglu_with_probs``, whose kernels take it as a
``constexpr``). The backward recomputes the activation and returns the
gradient of ``probs`` as well.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _swiglu_probs_fwd(x_ptr, p_ptr, out_ptr, n_cols, stride_x, stride_out, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    g = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(x_ptr + row * stride_x + n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    p = tl.load(p_ptr + row).to(tl.float32)
    h = g * tl.sigmoid(g) * u * p
    tl.store(out_ptr + row * stride_out + cols, h.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _swiglu_probs_bwd(
    dout_ptr, x_ptr, p_ptr, dx_ptr, dp_ptr, n_cols, stride_dout, stride_x, stride_dx, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    dout = tl.load(dout_ptr + row * stride_dout + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(x_ptr + row * stride_x + n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    p = tl.load(p_ptr + row).to(tl.float32)
    s = tl.sigmoid(g)
    a = g * s  # silu(g)
    tl.store(dp_ptr + row, tl.sum(dout * a * u, axis=0))
    dh = dout * p
    du = dh * a
    dg = dh * u * (s + a * (1.0 - s))
    tl.store(dx_ptr + row * stride_dx + cols, dg.to(dx_ptr.dtype.element_ty), mask=mask)
    tl.store(dx_ptr + row * stride_dx + n_cols + cols, du.to(dx_ptr.dtype.element_ty), mask=mask)


def _block(n_cols: int) -> int:
    return max(triton.next_power_of_2(n_cols), 64)


class SwiGLUWithProbs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
        gate_up = gate_up.contiguous()
        probs = probs.contiguous()
        m, two_i = gate_up.shape
        n = two_i // 2
        out = gate_up.new_empty((m, n))
        if m:
            _swiglu_probs_fwd[(m,)](gate_up, probs, out, n, gate_up.stride(0), out.stride(0), BLOCK=_block(n))
        ctx.save_for_backward(gate_up, probs)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        gate_up, probs = ctx.saved_tensors
        dout = dout.contiguous()
        m, two_i = gate_up.shape
        n = two_i // 2
        dx = torch.empty_like(gate_up)
        dp = torch.empty(m, device=probs.device, dtype=torch.float32)
        if m:
            _swiglu_probs_bwd[(m,)](
                dout, gate_up, probs, dx, dp, n, dout.stride(0), gate_up.stride(0), dx.stride(0), BLOCK=_block(n)
            )
        return dx, dp.to(probs.dtype)


def swiglu_with_probs(gate_up: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
    """``silu(gate_up[:, :I]) * gate_up[:, I:] * probs[:, None]`` in ``gate_up``'s dtype."""
    if gate_up.dim() != 2 or gate_up.shape[1] % 2 or probs.shape != gate_up.shape[:1]:
        raise ValueError(
            f"swiglu_with_probs expects gate_up [M, 2I] and probs [M], got {tuple(gate_up.shape)} / {tuple(probs.shape)}"
        )
    return SwiGLUWithProbs.apply(gate_up, probs)
