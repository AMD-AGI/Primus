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
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

import os as _os

from .rmsnorm_g90 import (
    _BWD_PROGS,
    _BWD_WARPS,
    _DYSB_ENABLED,
    _glue_main_grad,
    _reduce_dgamma_to_main_grad,
    _rms_dg_reduce_kernel,
    _sb_row,
)


_STRIDED = _os.environ.get("PRIMUS_RRES_STRIDED", "0") == "1"
# Whole-row-per-program kernels; keep H within a practical Triton tile budget.
_MAX_H = int(_os.environ.get("PRIMUS_RMSNORM_G90_MAX_H", "16384"))


@triton.jit
def _rres_fwd_kernel(X, R, G, Y, HO, RSTD, M, H: tl.constexpr, eps, BH: tl.constexpr, RB: tl.constexpr,
                     SX: tl.constexpr = 0, SR: tl.constexpr = 0):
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


@triton.jit
def _rres_bwd_kernel(
    DY,
    DH,
    X,
    G,
    RSTD,
    DX,
    DGP,
    M,
    H: tl.constexpr,
    BH: tl.constexpr,
    RB: tl.constexpr,
    ROWS_PER_PROG,
    SEQ=1,
    BAT=1,
    DYSB: tl.constexpr = False,
    SDY=0,
    HAS_DH: tl.constexpr = True,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BH)
    cm = cols < H
    g = tl.load(G + cols, mask=cm, other=0.0).to(tl.float32)
    dg = tl.zeros((RB, BH), dtype=tl.float32)
    r_lo = pid * ROWS_PER_PROG
    for r0 in range(r_lo, r_lo + ROWS_PER_PROG, RB):
        rows = r0 + tl.arange(0, RB)
        rm = rows < M
        m2 = rm[:, None] & cm[None, :]
        off = rows[:, None].to(tl.int64) * H + cols[None, :]
        x = tl.load(X + off, mask=m2, other=0.0).to(tl.float32)
        if DYSB:
            dy = tl.load(
                DY + _sb_row(rows, SEQ, BAT)[:, None].to(tl.int64) * H + cols[None, :], mask=m2, other=0.0
            ).to(tl.float32)
        elif SDY > 0:
            dy = tl.load(DY + rows[:, None].to(tl.int64) * SDY + cols[None, :], mask=m2, other=0.0).to(tl.float32)
        else:
            dy = tl.load(DY + off, mask=m2, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD + rows, mask=rm, other=0.0)
        xh = x * rstd[:, None]
        dxh = dy * g[None, :]
        mm = tl.sum(dxh * xh, axis=1) / H
        dxn = ((dxh - xh * mm[:, None]) * rstd[:, None]).to(DX.dtype.element_ty)
        if HAS_DH:
            dh = tl.load(DH + off, mask=m2, other=0.0).to(tl.float32)
            dxn = (dxn.to(tl.float32) + dh).to(DX.dtype.element_ty)
        tl.store(DX + off, dxn, mask=m2)
        dg += dy * xh
    tl.store(DGP + pid * H + cols, tl.sum(dg, axis=0), mask=cm)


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
            raise ValueError(
                f"rmsnorm_residual_g90 H={H} exceeds PRIMUS_RMSNORM_G90_MAX_H={_MAX_H}"
            )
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
        sbk = {}
        # Match rmsnorm_g90: DYSB shortcut is gated by PRIMUS_RMSNORM_G90_DYSB.
        if (
            dy.dim() == 3
            and not dy.is_contiguous()
            and dy.stride() == (H, dy.shape[0] * H, 1)
            and _DYSB_ENABLED
        ):
            dy2 = dy.transpose(0, 1)
            sbk = dict(SEQ=dy.shape[1], BAT=dy.shape[0], DYSB=True)
        else:
            dy2 = dy.reshape(-1, H) if dy.dim() != 2 else dy
            if dy2.dim() == 2 and dy2.stride(1) == 1 and dy2.stride(0) > H:
                sbk = dict(SDY=dy2.stride(0))
            elif not dy2.is_contiguous():
                dy2 = dy2.contiguous()
        if dh is not None:
            dh2 = dh.reshape(-1, H)
            if not dh2.is_contiguous():
                dh2 = dh2.contiguous()
        else:
            dh2 = h2  # unused (HAS_DH=False)
        BH = triton.next_power_of_2(H)
        rb = 2 if BH <= 8192 else 1
        dx = torch.empty_like(h2)
        P = min(_BWD_PROGS, triton.cdiv(M, rb))
        rpp = triton.cdiv(triton.cdiv(M, P), rb) * rb
        P = triton.cdiv(M, rpp)
        dgp = torch.empty((P, H), dtype=torch.float32, device=h2.device)
        _rres_bwd_kernel[(P,)](
            dy2,
            dh2,
            h2,
            g,
            rstd,
            dx,
            dgp,
            M,
            H,
            BH=BH,
            RB=rb,
            ROWS_PER_PROG=rpp,
            HAS_DH=dh is not None,
            num_warps=_BWD_WARPS,
            **sbk,
        )
        dxv = dx.view(ctx.x_shape)
        wparam, ctx.wparam = ctx.wparam, None
        mg = _glue_main_grad(wparam) if wparam is not None else None
        if mg is not None:
            dummy = _reduce_dgamma_to_main_grad(dgp, mg, wparam, g, P, H)
            return dxv, dxv, dummy, None
        if wparam is not None and hasattr(wparam, "grad_added_to_main_grad"):
            wparam.grad_added_to_main_grad = False
        dg = torch.empty_like(g)
        _rms_dg_reduce_kernel[(triton.cdiv(H, 64),)](dgp, dg, P, H, BH=64, BP=64, num_warps=4)
        return dxv, dxv, dg, None


def rmsnorm_residual_g90(x: torch.Tensor, r: torch.Tensor, gamma: torch.Tensor, eps: float):
    """Returns (y, h) with h = x + r, y = rmsnorm(h) * gamma."""
    return RMSNormResidualG90Fn.apply(x, r, gamma, eps)
