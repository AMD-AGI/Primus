###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Residual-add + weighted RMSNorm on the g90 kernels (``PRIMUS_FUSED_RESIDUAL_NORM_G90=1``).

Forward: h = bf16(x + r), y = h * rstd(h) * g  -> (y, h); one pass, no separate add kernel.
Backward: dx = dr = bf16(bf16(rmsnorm_bwd(dy)) + dh) -- the same two roundings as the unfused
``add -> RMSNormG90Fn`` graph plus autograd's grad accumulation into h, so it is bit-identical to it.
Replaces the Turbo ``rmsnorm_residual`` op of the V1/V2 fused-residual path (slower than g90 on MI455X).

Backward reuses ``rmsnorm_g90._rms_bwd_kernel`` with ``HAS_DH`` so RMSNorm math lives in one place.
"""

from __future__ import annotations

import os as _os

import torch
import triton
import triton.language as tl

from .rmsnorm_g90 import (
    _finish_dgamma,
    _glue_main_grad,
    _launch_looped_bwd,
    _prepare_dy_for_bwd,
)

_STRIDED = _os.environ.get("PRIMUS_RRES_STRIDED", "0") == "1"
# Whole-row-per-program kernels; keep H within a practical Triton tile budget.
_MAX_H = int(_os.environ.get("PRIMUS_RMSNORM_G90_MAX_H", "16384"))


@triton.jit
def _rres_fwd_kernel(
    X,
    R,
    G,
    Y,
    HO,
    RSTD,
    M,
    H: tl.constexpr,
    eps,
    BH: tl.constexpr,
    RB: tl.constexpr,
    SX: tl.constexpr = 0,
    SR: tl.constexpr = 0,
):
    """SX / SR: row strides of x / r when they are not H (row-strided views read in place; 0 = H)."""
    rows = tl.program_id(0) * RB + tl.arange(0, RB)
    cols = tl.arange(0, BH)
    rm = rows < M
    cm = cols < H
    m2 = rm[:, None] & cm[None, :]
    off = rows[:, None].to(tl.int64) * H + cols[None, :]
    offx = off if SX == 0 else rows[:, None].to(tl.int64) * SX + cols[None, :]
    offr = off if SR == 0 else rows[:, None].to(tl.int64) * SR + cols[None, :]
    x = tl.load(X + offx, mask=m2, other=0.0).to(tl.float32)
    r = tl.load(R + offr, mask=m2, other=0.0).to(tl.float32)
    hb = (x + r).to(HO.dtype.element_ty)
    tl.store(HO + off, hb, mask=m2)
    h = hb.to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(h * h, axis=1) / H + eps)
    g = tl.load(G + cols, mask=cm, other=0.0).to(tl.float32)
    tl.store(Y + off, (h * rstd[:, None] * g[None, :]).to(Y.dtype.element_ty), mask=m2)
    tl.store(RSTD + rows, rstd, mask=rm)


class RMSNormResidualG90Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, r, gamma, eps):  # type: ignore[override]
        if x.shape != r.shape:
            raise ValueError(
                f"rmsnorm_residual_g90 expects x and residual same shape, got {tuple(x.shape)} vs {tuple(r.shape)}"
            )
        if x.dtype != r.dtype:
            raise ValueError(
                f"rmsnorm_residual_g90 expects x and residual same dtype, got {x.dtype} vs {r.dtype}"
            )
        H = x.shape[-1]
        if H > _MAX_H:
            raise ValueError(f"rmsnorm_residual_g90 H={H} exceeds PRIMUS_RMSNORM_G90_MAX_H={_MAX_H}")
        x2 = x.reshape(-1, H)
        r2 = r.reshape(-1, H)
        strides = {}
        for nm, t in (("SX", x2), ("SR", r2)):
            # PRIMUS_RRES_STRIDED=1: a row-strided view is read in place instead of .contiguous().
            if not t.is_contiguous() and _STRIDED and t.dim() == 2 and t.stride(1) == 1 and t.stride(0) >= H:
                strides[nm] = t.stride(0)
        if not x2.is_contiguous() and "SX" not in strides:
            x2 = x2.contiguous()
        if not r2.is_contiguous() and "SR" not in strides:
            r2 = r2.contiguous()
        M = x2.shape[0]
        g = gamma.contiguous()
        ctx.x_shape = x.shape
        ctx.wparam = None
        ctx.empty = M == 0
        if M == 0:
            # Avoid cdiv-by-zero in the backward partition math.
            rstd = torch.empty((0,), dtype=torch.float32, device=x.device)
            ctx.save_for_backward(x2, g, rstd)
            if _glue_main_grad(gamma) is not None:
                gamma.grad_added_to_main_grad = True
                gamma._primus_fwd_claim = True
                ctx.wparam = gamma
            return x.new_empty(x.shape), x.new_empty(x.shape)
        BH = triton.next_power_of_2(H)
        rb = 2 if BH <= 8192 else 1
        rstd = torch.empty((M,), dtype=torch.float32, device=x.device)
        y = torch.empty_like(x2)
        h = torch.empty_like(x2)
        _rres_fwd_kernel[(triton.cdiv(M, rb),)](
            x2, r2, g, y, h, rstd, M, H, float(eps), BH=BH, RB=rb, num_warps=4, **strides
        )
        ctx.save_for_backward(h, g, rstd)
        if _glue_main_grad(gamma) is not None:
            gamma.grad_added_to_main_grad = True
            gamma._primus_fwd_claim = True
            ctx.wparam = gamma
        return y.view(x.shape), h.view(x.shape)

    @staticmethod
    def backward(ctx, dy, dh):  # type: ignore[override]
        h2, g, rstd = ctx.saved_tensors
        M, H = h2.shape
        if ctx.empty or M == 0:
            zeros = torch.zeros(ctx.x_shape, dtype=h2.dtype, device=h2.device)
            wparam, ctx.wparam = ctx.wparam, None
            if wparam is not None and hasattr(wparam, "grad_added_to_main_grad"):
                wparam.grad_added_to_main_grad = False
            dg = torch.zeros_like(g)
            return zeros, zeros, dg, None
        if dy is None:
            dy = torch.zeros(ctx.x_shape, dtype=h2.dtype, device=h2.device)
        dy2, sbk = _prepare_dy_for_bwd(dy, H, allow_strided_dy=True)
        if dh is not None:
            dh2 = dh.reshape(-1, H)
            if not dh2.is_contiguous():
                dh2 = dh2.contiguous()
        else:
            dh2 = None
        dx = torch.empty_like(h2)
        dgp, P = _launch_looped_bwd(dy2, h2, g, rstd, dx, M, H, sbk, dh2=dh2)
        dxv = dx.view(ctx.x_shape)
        wparam, ctx.wparam = ctx.wparam, None
        dg = _finish_dgamma(dgp, g, wparam, P, H)
        return dxv, dxv, dg, None


def rmsnorm_residual_g90(x: torch.Tensor, r: torch.Tensor, gamma: torch.Tensor, eps: float):
    """Returns (y, h) with h = x + r, y = rmsnorm(h) * gamma."""
    return RMSNormResidualG90Fn.apply(x, r, gamma, eps)
