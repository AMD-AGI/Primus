###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Weighted RMSNorm forward/backward in Triton, used by PrimusTurboRMSNorm.

Forward: 2 rows per program. Backward: 256 programs x row blocks (dx + a per-program dgamma partial in
registers), then a column-parallel deterministic reduction of the partials. MI455X, [4096, H] bf16, fwd+bwd:
H=4096 53.3 -> 32.5 us, H=1024 44.1 -> 29.3 us, H=512 38.8 -> 25.3 us vs primus_turbo.ops.rmsnorm.
``PRIMUS_RMSNORM_G90=1`` opts into this kernel; unset / ``0`` keeps the Turbo op.

Also owns the shared looped backward kernel used by ``rmsnorm_residual_g90`` (optional ``DH`` /
``HAS_DH`` so residual-add grads fold in without a second Triton module).
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl


_BWD_PROGS = int(os.environ.get("PRIMUS_RMSNORM_G90_BWD_PROGS", "256"))
_BWD_WARPS = int(os.environ.get("PRIMUS_RMSNORM_G90_BWD_WARPS", "8"))
# Read once: hot-path backward should not re-parse env every call.
_DYSB_ENABLED = os.environ.get("PRIMUS_RMSNORM_G90_DYSB", "1") != "0"
_BWD_MODE = os.environ.get("PRIMUS_RMSNORM_G90_BWD", "loop")


def rmsnorm_g90_enabled() -> bool:
    # Opt-in: do not silently replace Turbo RMSNorm on MI300/MI355/etc.
    # Re-read so tests / late env injection still work; callers may cache the result.
    return os.environ.get("PRIMUS_RMSNORM_G90", "0") == "1"


def dysb_enabled() -> bool:
    """Whether the [B,S,H]-view-of-[S,B,H] dy shortcut is allowed (shared with residual g90)."""
    return _DYSB_ENABLED


def _glue_main_grad(gamma):
    """PRIMUS_GLUE_RMSNORM=1: ``gamma.main_grad`` when dgamma can be written into it directly, else None."""
    if os.environ.get("PRIMUS_GLUE_RMSNORM", "0") != "1":
        return None
    if not torch.is_grad_enabled():
        return None
    mg = getattr(gamma, "main_grad", None)
    if (
        isinstance(gamma, torch.nn.Parameter)
        and hasattr(gamma, "grad_added_to_main_grad")
        and isinstance(mg, torch.Tensor)
        and mg.is_cuda
        and mg.shape == gamma.shape
        and mg.is_contiguous()
        and gamma.dim() == 1
        and not getattr(gamma, "shared", False)
    ):
        return mg
    return None


def _reduce_dgamma_to_main_grad(dgp, mg, wparam, g, P, H):
    """Reduce fp32 partials into ``main_grad`` without a bf16 intermediate."""
    from primus_turbo.pytorch.ops.utils import (
        _get_dummy_wgrad,
        main_grad_first_write,
    )

    first = main_grad_first_write(wparam)
    if first and mg.dtype == torch.float32:
        _rms_dg_reduce_kernel[(triton.cdiv(H, 64),)](
            dgp, mg.view(-1), P, H, BH=64, BP=64, num_warps=4
        )
    else:
        dg_fp32 = torch.empty((H,), dtype=torch.float32, device=dgp.device)
        _rms_dg_reduce_kernel[(triton.cdiv(H, 64),)](
            dgp, dg_fp32, P, H, BH=64, BP=64, num_warps=4
        )
        if first:
            mg.view(-1).copy_(dg_fp32.to(dtype=mg.dtype))
        else:
            mg.view(-1).add_(dg_fp32.to(dtype=mg.dtype))
    return _get_dummy_wgrad(list(g.shape), g.dtype)


def _prepare_dy_for_bwd(dy: torch.Tensor, H: int, *, allow_strided_dy: bool = True):
    """Normalize ``dy`` layout for the looped bwd kernel; return ``(dy2, sbk_kwargs)``."""
    sbk: dict = {}
    if (
        dy.dim() == 3
        and not dy.is_contiguous()
        and dy.stride() == (H, dy.shape[0] * H, 1)
        and _DYSB_ENABLED
    ):
        # dy is the [B, S, H] view of a contiguous [S, B, H] gradient
        dy2 = dy.transpose(0, 1)
        sbk = dict(SEQ=dy.shape[1], BAT=dy.shape[0], DYSB=True)
    else:
        dy2 = dy.reshape(-1, H) if dy.dim() != 2 else dy
        if (
            allow_strided_dy
            and dy2.dim() == 2
            and dy2.stride(1) == 1
            and dy2.stride(0) > H
        ):
            sbk = dict(SDY=dy2.stride(0))
        elif not dy2.is_contiguous():
            dy2 = dy2.contiguous()
    return dy2, sbk


def _launch_looped_bwd(
    dy2: torch.Tensor,
    x2: torch.Tensor,
    g: torch.Tensor,
    rstd: torch.Tensor,
    dx: torch.Tensor,
    M: int,
    H: int,
    sbk: dict,
    dh2: torch.Tensor | None = None,
):
    """Run shared ``_rms_bwd_kernel``; return ``(dgp, P)``."""
    BH = triton.next_power_of_2(H)
    rb = 2 if BH <= 8192 else 1
    P = min(_BWD_PROGS, triton.cdiv(M, rb))
    rpp = triton.cdiv(triton.cdiv(M, P), rb) * rb
    P = triton.cdiv(M, rpp)
    dgp = torch.empty((P, H), dtype=torch.float32, device=x2.device)
    has_dh = dh2 is not None
    _rms_bwd_kernel[(P,)](
        dy2,
        x2,
        g,
        rstd,
        dx,
        dgp,
        dh2 if has_dh else x2,  # unused when HAS_DH=False
        M,
        H,
        BH=BH,
        RB=rb,
        ROWS_PER_PROG=rpp,
        HAS_DH=has_dh,
        num_warps=_BWD_WARPS,
        **sbk,
    )
    return dgp, P


def _finish_dgamma(dgp, g, wparam, P, H):
    """Reduce partials to ``main_grad`` or a returned ``dg``; clear a stale forward claim if needed."""
    mg = _glue_main_grad(wparam) if wparam is not None else None
    if mg is not None:
        return _reduce_dgamma_to_main_grad(dgp, mg, wparam, g, P, H)
    if wparam is not None and hasattr(wparam, "grad_added_to_main_grad"):
        wparam.grad_added_to_main_grad = False
    dg = torch.empty_like(g)
    _rms_dg_reduce_kernel[(triton.cdiv(H, 64),)](dgp, dg, P, H, BH=64, BP=64, num_warps=4)
    return dg


@triton.jit
def _sb_row(rows, SEQ, BAT):
    """row t = b * SEQ + s of a [B, S, H] tensor stored as [S, B, H]: its storage row s * BAT + b."""
    return (rows % SEQ) * BAT + rows // SEQ


@triton.jit
def _rms_fwd_kernel(
    X, G, Y, RSTD, M, H: tl.constexpr, eps, BH: tl.constexpr, RB: tl.constexpr, SEQ=1, BAT=1, YSB: tl.constexpr = False
):
    rows = tl.program_id(0) * RB + tl.arange(0, RB)
    cols = tl.arange(0, BH)
    rm = rows < M
    cm = cols < H
    m2 = rm[:, None] & cm[None, :]
    off = rows[:, None].to(tl.int64) * H + cols[None, :]
    x = tl.load(X + off, mask=m2, other=0.0).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / H + eps)
    g = tl.load(G + cols, mask=cm, other=0.0).to(tl.float32)
    if YSB:  # y written in [S, B, H] storage order (same values)
        off = _sb_row(rows, SEQ, BAT)[:, None].to(tl.int64) * H + cols[None, :]
    tl.store(Y + off, (x * rstd[:, None] * g[None, :]).to(Y.dtype.element_ty), mask=m2)
    tl.store(RSTD + rows, rstd, mask=rm)


@triton.jit
def _rms_bwd_kernel(
    DY,
    X,
    G,
    RSTD,
    DX,
    DGP,
    DH,
    M,
    H: tl.constexpr,
    BH: tl.constexpr,
    RB: tl.constexpr,
    ROWS_PER_PROG,
    SEQ=1,
    BAT=1,
    DYSB: tl.constexpr = False,
    SDY=0,
    HAS_DH: tl.constexpr = False,
):
    """Looped RMSNorm backward; optional ``DH`` folds residual-add grads (``HAS_DH``)."""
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
        if DYSB:  # dy is the [B, S, H] view of an [S, B, H] tensor
            dy = tl.load(
                DY + _sb_row(rows, SEQ, BAT)[:, None].to(tl.int64) * H + cols[None, :], mask=m2, other=0.0
            ).to(tl.float32)
        elif SDY > 0:  # dy rows at a row stride != H (e.g. the [:, :H] view of a K-padded FP8 dgrad)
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


@triton.jit
def _rms_dg_reduce_kernel(DGP, DG, P, H: tl.constexpr, BH: tl.constexpr, BP: tl.constexpr):
    cols = tl.program_id(0) * BH + tl.arange(0, BH)
    cm = cols < H
    acc = tl.zeros((BP, BH), dtype=tl.float32)
    for p0 in range(0, P, BP):
        pr = p0 + tl.arange(0, BP)
        acc += tl.load(DGP + pr[:, None] * H + cols[None, :], mask=(pr[:, None] < P) & cm[None, :], other=0.0)
    tl.store(DG + cols, tl.sum(acc, axis=0).to(DG.dtype.element_ty), mask=cm)


@triton.jit
def _rms_dx_kernel(DY, X, G, RSTD, DX, M, H: tl.constexpr, BH: tl.constexpr, RB: tl.constexpr):
    """dx only, row-parallel (no loop)."""
    rows = tl.program_id(0) * RB + tl.arange(0, RB)
    cols = tl.arange(0, BH)
    rm = rows < M
    cm = cols < H
    m2 = rm[:, None] & cm[None, :]
    off = rows[:, None].to(tl.int64) * H + cols[None, :]
    g = tl.load(G + cols, mask=cm, other=0.0).to(tl.float32)
    x = tl.load(X + off, mask=m2, other=0.0).to(tl.float32)
    dy = tl.load(DY + off, mask=m2, other=0.0).to(tl.float32)
    rstd = tl.load(RSTD + rows, mask=rm, other=0.0)
    xh = x * rstd[:, None]
    dxh = dy * g[None, :]
    mm = tl.sum(dxh * xh, axis=1) / H
    tl.store(DX + off, ((dxh - xh * mm[:, None]) * rstd[:, None]).to(DX.dtype.element_ty), mask=m2)


@triton.jit
def _rms_dg_partial_kernel(DY, X, RSTD, DGP, M, H: tl.constexpr, BC: tl.constexpr, RS: tl.constexpr):
    """dgamma partial over RS rows x BC columns: sum_t dy * x * rstd (column-parallel, no loop)."""
    pc = tl.program_id(0)
    pr = tl.program_id(1)
    cols = pc * BC + tl.arange(0, BC)
    rows = pr * RS + tl.arange(0, RS)
    rm = rows < M
    cm = cols < H
    m2 = rm[:, None] & cm[None, :]
    off = rows[:, None].to(tl.int64) * H + cols[None, :]
    x = tl.load(X + off, mask=m2, other=0.0).to(tl.float32)
    dy = tl.load(DY + off, mask=m2, other=0.0).to(tl.float32)
    rstd = tl.load(RSTD + rows, mask=rm, other=0.0)
    tl.store(DGP + pr * H + cols, tl.sum(dy * x * rstd[:, None], axis=0), mask=cm)


class RMSNormG90Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gamma, eps, sbd=False):  # type: ignore[override]
        H = x.shape[-1]
        x2 = x.reshape(-1, H)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        M = x2.shape[0]
        BH = triton.next_power_of_2(H)
        rb = 2 if BH <= 8192 else 1
        rstd = torch.empty((M,), dtype=torch.float32, device=x.device)
        g = gamma.contiguous()
        # sbd: x [B, S, H] -> y returned as the [B, S, H] view of an [S, B, H] tensor (the sequence-first layout the
        # block hands to the output layer; its transpose(0, 1).contiguous() is then free)
        sbd = bool(sbd) and x.dim() == 3
        if sbd:
            Bb, Ss = x.shape[0], x.shape[1]
            y = torch.empty((Ss, Bb, H), dtype=x.dtype, device=x.device)
            _rms_fwd_kernel[(triton.cdiv(M, rb),)](
                x2, g, y, rstd, M, H, float(eps), BH=BH, RB=rb, SEQ=Ss, BAT=Bb, YSB=True, num_warps=4
            )
        else:
            y = torch.empty_like(x2)
            _rms_fwd_kernel[(triton.cdiv(M, rb),)](x2, g, y, rstd, M, H, float(eps), BH=BH, RB=rb, num_warps=4)
        ctx.save_for_backward(x2, g, rstd)
        ctx.x_shape = x.shape
        # PRIMUS_GLUE_RMSNORM=1: dgamma goes straight into gamma.main_grad (no DDP hook copy / add); flagged in
        # forward like the o_a / Turbo fused-wgrad writers.
        ctx.wparam = None
        if _glue_main_grad(gamma) is not None:
            gamma.grad_added_to_main_grad = True
            gamma._primus_fwd_claim = True
            ctx.wparam = gamma
        if sbd:
            return y.transpose(0, 1)
        return y.view(x.shape)

    @staticmethod
    def backward(ctx, dy):  # type: ignore[override]
        x2, g, rstd = ctx.saved_tensors
        M, H = x2.shape
        dy2, sbk = _prepare_dy_for_bwd(dy, H, allow_strided_dy=_BWD_MODE != "split")
        BH = triton.next_power_of_2(H)
        rb = 2 if BH <= 8192 else 1
        dx = torch.empty_like(x2)
        if _BWD_MODE == "split" and not sbk:
            # dx row-parallel + dgamma column-parallel partials (two passes over x, dy; no serial row loops)
            _rms_dx_kernel[(triton.cdiv(M, rb),)](dy2, x2, g, rstd, dx, M, H, BH=BH, RB=rb, num_warps=4)
            RS = 64
            P = triton.cdiv(M, RS)
            dgp = torch.empty((P, H), dtype=torch.float32, device=x2.device)
            _rms_dg_partial_kernel[(triton.cdiv(H, 128), P)](
                dy2, x2, rstd, dgp, M, H, BC=128, RS=RS, num_warps=4
            )
        else:
            dgp, P = _launch_looped_bwd(dy2, x2, g, rstd, dx, M, H, sbk)
        wparam, ctx.wparam = ctx.wparam, None
        dg = _finish_dgamma(dgp, g, wparam, P, H)
        return dx.view(ctx.x_shape), dg, None, None


def rmsnorm_g90(x: torch.Tensor, gamma: torch.Tensor, eps: float, sbd: bool = False) -> torch.Tensor:
    return RMSNormG90Fn.apply(x, gamma, eps, sbd)
