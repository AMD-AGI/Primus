###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Residual add + weighted RMSNorm in one autograd node (bfsmall, ``PRIMUS_BFS_RESNORM=1``), optionally with the
static forced-even MoE permutation folded in (``PRIMUS_BFS_PERM_NORM=1``).

Forward:  y = bf16(sum_k yp[row_k(t)])     (only with SUM_IN: the MoE combine / TE unpermute, experts descending)
          h = bf16(y + r);  n = bf16(h * rstd(h) * g)
          -> n, [n_router (view of n)], [n_perm: n copied to the K permuted rows of t (TE permute)], h
Backward: dn  = bf16(dn_a + dn_b)                                 (router + experts gradients of n, joined here)
          dn  = bf16(bf16(sum_k dn_perm[row_k(t)]) + dn_router)  (with PERM_OUT: + the TE unpermute of dn_perm)
          dx  = bf16(bf16(rmsnorm_bwd(dn)) + dh)  -> dr = dx;  dy = dx  or  dyp[row_k(t)] = dx (SUM_IN: TE permute)

Every rounding is the one of the unfused graph (TE permute / unpermute kernels with an fp32 accumulator,
Inductor bias-dropout-add with one bf16 rounding, ``RMSNormG90Fn``, autograd's bf16 gradient accumulation), and
the norm reductions run with the g90 kernels' launch shapes (RB, programs, warps), so the results are bitwise
equal. Static routing: token t = G' + G * j (G = E / K, G' = t % G) goes to experts e = G' * K + k, row
e * (T / G) + j of the permuted tensor; TE's unpermute sums a token's rows from the highest expert down.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from primus.backends.megatron.core.transformer.v4_attention_kernels._triton_common.rmsnorm_g90 import (
    _BWD_PROGS,
    _BWD_WARPS,
    _glue_main_grad,
    _rms_dg_reduce_kernel,
)


@triton.jit
def _perm_row(rows, k, G: tl.constexpr, K: tl.constexpr, TQ):
    # permuted row of token `rows`' k-th expert: ((t % G) * K + k) * TQ + t // G
    return ((rows % G) * K + k).to(tl.int64) * TQ + (rows // G)


@triton.jit
def _bfs_fwd_kernel(Y, R, G_, N, NP, HO, RSTD, M, H: tl.constexpr, eps, BH: tl.constexpr, RB: tl.constexpr,
                    SUM_IN: tl.constexpr, PERM_OUT: tl.constexpr, GG: tl.constexpr, K: tl.constexpr, TQ):
    rows = tl.program_id(0) * RB + tl.arange(0, RB)
    cols = tl.arange(0, BH)
    rm = rows < M
    cm = cols < H
    m2 = rm[:, None] & cm[None, :]
    off = rows[:, None].to(tl.int64) * H + cols[None, :]
    if SUM_IN:
        # TE _unpermute_kernel: fp32 accumulator from 0, rows of the highest expert first, one bf16 rounding
        acc = tl.zeros((RB, BH), dtype=tl.float32)
        for kk in tl.static_range(K):
            pr = _perm_row(rows, K - 1 - kk, GG, K, TQ)
            acc += tl.load(Y + pr[:, None] * H + cols[None, :], mask=m2, other=0.0).to(tl.float32)
        y = acc.to(HO.dtype.element_ty).to(tl.float32)
    else:
        y = tl.load(Y + off, mask=m2, other=0.0).to(tl.float32)
    r = tl.load(R + off, mask=m2, other=0.0).to(tl.float32)
    hb = (y + r).to(HO.dtype.element_ty)
    tl.store(HO + off, hb, mask=m2)
    h = hb.to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(h * h, axis=1) / H + eps)
    g = tl.load(G_ + cols, mask=cm, other=0.0).to(tl.float32)
    nb = (h * rstd[:, None] * g[None, :]).to(N.dtype.element_ty)
    tl.store(N + off, nb, mask=m2)
    if PERM_OUT:
        for kk in tl.static_range(K):
            pr = _perm_row(rows, kk, GG, K, TQ)
            tl.store(NP + pr[:, None] * H + cols[None, :], nb, mask=m2)
    tl.store(RSTD + rows, rstd, mask=rm)


@triton.jit
def _bfs_bwd_kernel(
    DY, DY2, DYP, DH, X, G_, RSTD, DX, DXP, DGP, M,
    H: tl.constexpr, BH: tl.constexpr, RB: tl.constexpr, ROWS_PER_PROG,
    HAS_DY: tl.constexpr, HAS_DY2: tl.constexpr, HAS_DYP: tl.constexpr, HAS_DH: tl.constexpr,
    PERM_DX: tl.constexpr, GG: tl.constexpr, K: tl.constexpr, TQ,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BH)
    cm = cols < H
    g = tl.load(G_ + cols, mask=cm, other=0.0).to(tl.float32)
    dg = tl.zeros((RB, BH), dtype=tl.float32)
    r_lo = pid * ROWS_PER_PROG
    for r0 in range(r_lo, r_lo + ROWS_PER_PROG, RB):
        rows = r0 + tl.arange(0, RB)
        rm = rows < M
        m2 = rm[:, None] & cm[None, :]
        off = rows[:, None].to(tl.int64) * H + cols[None, :]
        x = tl.load(X + off, mask=m2, other=0.0).to(tl.float32)
        if HAS_DYP:
            # TE unpermute of the experts' input gradient (permute backward): rows of the highest expert first
            acc = tl.zeros((RB, BH), dtype=tl.float32)
            for kk in tl.static_range(K):
                pr = _perm_row(rows, K - 1 - kk, GG, K, TQ)
                acc += tl.load(DYP + pr[:, None] * H + cols[None, :], mask=m2, other=0.0).to(tl.float32)
            dy = acc.to(DX.dtype.element_ty).to(tl.float32)
            if HAS_DY2:
                dy2 = tl.load(DY2 + off, mask=m2, other=0.0).to(tl.float32)
                dy = (dy + dy2).to(DX.dtype.element_ty).to(tl.float32)
            if HAS_DY:
                dy1 = tl.load(DY + off, mask=m2, other=0.0).to(tl.float32)
                dy = (dy + dy1).to(DX.dtype.element_ty).to(tl.float32)
        else:
            dy = tl.load(DY + off, mask=m2, other=0.0).to(tl.float32)
            if HAS_DY2:
                # autograd's accumulation of the two bf16 gradients of n: one fp32 add, one bf16 rounding
                dy2 = tl.load(DY2 + off, mask=m2, other=0.0).to(tl.float32)
                dy = (dy + dy2).to(DX.dtype.element_ty).to(tl.float32)
        rstd = tl.load(RSTD + rows, mask=rm, other=0.0)
        xh = x * rstd[:, None]
        dxh = dy * g[None, :]
        mm = tl.sum(dxh * xh, axis=1) / H
        dxn = ((dxh - xh * mm[:, None]) * rstd[:, None]).to(DX.dtype.element_ty)
        if HAS_DH:
            dh = tl.load(DH + off, mask=m2, other=0.0).to(tl.float32)
            dxn = (dxn.to(tl.float32) + dh).to(DX.dtype.element_ty)
        tl.store(DX + off, dxn, mask=m2)
        if PERM_DX:
            # TE permute of the residual gradient into the experts' output gradient (unpermute backward)
            for kk in tl.static_range(K):
                pr = _perm_row(rows, kk, GG, K, TQ)
                tl.store(DXP + pr[:, None] * H + cols[None, :], dxn, mask=m2)
        dg += dy * xh
    tl.store(DGP + pid * H + cols, tl.sum(dg, axis=0), mask=cm)


def _c2(t, H):
    t2 = t.reshape(-1, H)
    return t2 if t2.is_contiguous() else t2.contiguous()


class BfsNormFn(torch.autograd.Function):
    """inputs: y ([T, H], or with sum_in the permuted [K * T, H] expert output), r [T, H], gamma, eps, cfg.
    cfg = (alias, perm_out, sum_in, G, K). Outputs: n, [n_router], [n_perm], h."""

    @staticmethod
    def forward(ctx, y, r, gamma, eps, cfg):  # type: ignore[override]
        alias, perm_out, sum_in, GG, K = cfg
        H = r.shape[-1]
        y2, r2 = _c2(y, H), _c2(r, H)
        M = r2.shape[0]
        TQ = M // GG if (perm_out or sum_in) else 1
        if sum_in:
            assert y2.shape[0] == M * K and M % GG == 0
        BH = triton.next_power_of_2(H)
        rb = 2 if BH <= 8192 else 1
        rstd = torch.empty((M,), dtype=torch.float32, device=r.device)
        g = gamma.contiguous()
        n = torch.empty_like(r2)
        h = torch.empty_like(r2)
        n_perm = torch.empty((M * K, H), dtype=r2.dtype, device=r2.device) if perm_out else n
        # same grid / RB / warps as RMSNormG90Fn's _rms_fwd_kernel
        _bfs_fwd_kernel[(triton.cdiv(M, rb),)](
            y2, r2, g, n, n_perm, h, rstd, M, H, float(eps), BH=BH, RB=rb,
            SUM_IN=bool(sum_in), PERM_OUT=bool(perm_out), GG=GG, K=K, TQ=TQ, num_warps=4,
        )
        ctx.save_for_backward(h, g, rstd)
        ctx.cfg = (bool(alias), bool(perm_out), bool(sum_in), GG, K, TQ)
        ctx.y_shape = y.shape
        ctx.r_shape = r.shape
        ctx.set_materialize_grads(False)
        # PRIMUS_GLUE_RMSNORM=1: dgamma straight into gamma.main_grad, exactly as RMSNormG90Fn does
        ctx.wparam = None
        if _glue_main_grad(gamma) is not None:
            gamma.grad_added_to_main_grad = True
            gamma._primus_fwd_claim = True
            ctx.wparam = gamma
        n = n.view(r.shape)
        h = h.view(r.shape)
        outs = [n]
        if alias:
            outs.append(n.view_as(n))
        if perm_out:
            outs.append(n_perm)
        outs.append(h)
        return tuple(outs)

    @staticmethod
    def backward(ctx, *grads):  # type: ignore[override]
        alias, perm_out, sum_in, GG, K, TQ = ctx.cfg
        grads = list(grads)
        dn = grads.pop(0)
        dn2 = grads.pop(0) if alias else None
        dnp = grads.pop(0) if perm_out else None
        dh = grads.pop(0)
        h2, g, rstd = ctx.saved_tensors
        M, H = h2.shape
        srcs = [_c2(t, H) for t in (dn, dn2) if t is not None]
        has_dyp = dnp is not None
        if has_dyp:
            # bf16(unpermute(dn_perm)) first, then the other gradient(s) of n, each one bf16 add
            dy2_ = srcs[0] if len(srcs) > 0 else None
            dy_ = srcs[1] if len(srcs) > 1 else None
        else:
            if not srcs:
                srcs = [torch.zeros_like(h2)]
            dy_ = srcs[0]
            dy2_ = srcs[1] if len(srcs) > 1 else None
        dnp_ = _c2(dnp, H) if has_dyp else h2
        dh_ = _c2(dh, H) if dh is not None else h2
        BH = triton.next_power_of_2(H)
        rb = 2 if BH <= 8192 else 1
        dx = torch.empty_like(h2)
        dxp = torch.empty((M * K, H), dtype=h2.dtype, device=h2.device) if sum_in else dx
        # same program count / rows per program / warps as RMSNormG90Fn's looped backward
        P = min(_BWD_PROGS, triton.cdiv(M, rb))
        rpp = triton.cdiv(triton.cdiv(M, P), rb) * rb
        P = triton.cdiv(M, rpp)
        dgp = torch.empty((P, H), dtype=torch.float32, device=h2.device)
        _bfs_bwd_kernel[(P,)](
            dy_ if dy_ is not None else h2, dy2_ if dy2_ is not None else h2, dnp_, dh_, h2, g, rstd, dx, dxp, dgp,
            M, H, BH=BH, RB=rb, ROWS_PER_PROG=rpp,
            HAS_DY=dy_ is not None, HAS_DY2=dy2_ is not None, HAS_DYP=has_dyp, HAS_DH=dh is not None,
            PERM_DX=bool(sum_in), GG=GG, K=K, TQ=TQ, num_warps=_BWD_WARPS,
        )
        dxv = dx.view(ctx.r_shape)
        dyv = dxp if sum_in else dxv.view(ctx.y_shape)
        wparam, ctx.wparam = ctx.wparam, None
        mg = _glue_main_grad(wparam) if wparam is not None else None
        if mg is not None:
            from primus_turbo.pytorch.ops.utils import (
                _get_dummy_wgrad,
                main_grad_first_write,
            )

            first = main_grad_first_write(wparam)
            if first and mg.dtype == g.dtype:
                _rms_dg_reduce_kernel[(triton.cdiv(H, 64),)](dgp, mg.view(-1), P, H, BH=64, BP=64, num_warps=4)
            else:
                dg = torch.empty_like(g)
                _rms_dg_reduce_kernel[(triton.cdiv(H, 64),)](dgp, dg, P, H, BH=64, BP=64, num_warps=4)
                mg.view(-1).copy_(dg) if first else mg.view(-1).add_(dg)
            return dyv, dxv, _get_dummy_wgrad(list(g.shape), g.dtype), None, None
        dg = torch.empty_like(g)
        _rms_dg_reduce_kernel[(triton.cdiv(H, 64),)](dgp, dg, P, H, BH=64, BP=64, num_warps=4)
        return dyv, dxv, dg, None, None


def bfs_resnorm(y, r, gamma, eps, alias=False, perm_out=False, sum_in=False, G=1, K=1):
    """h = y + r (y = TE unpermute of the permuted y with sum_in), n = rmsnorm(h) * gamma.
    Returns (n, [n_router], [n_perm], h)."""
    return BfsNormFn.apply(y, r, gamma, eps, (bool(alias), bool(perm_out), bool(sum_in), int(G), int(K)))


# ----------------------------------------------------------------------------- static-permutation hand-offs
# PRIMUS_BFS_PERM_NORM=1: the MoE input norm writes the permuted expert input itself; the permute of the same
# layer picks it up by the data pointer of the norm output (a [T, H] view of it reaches the permute op).
PENDING_PERM = {}
# PRIMUS_BFS_UNPERM_NORM=1: the MoE combine (TE unpermute) of a layer is left to the next layer's input norm; the
# dispatcher returns an unwritten placeholder registered here, which only the fused norm (or `materialize`) reads.
PENDING_SUM = {}


def take_perm(inp, routing_map, num_out_tokens):
    if not PENDING_PERM:
        return None
    ent = PENDING_PERM.pop(inp.data_ptr(), None)
    if ent is None:
        return None
    n_perm, numel, H, G, K = ent
    if inp.numel() != numel or inp.shape[-1] != H or routing_map.size(1) != G * K or num_out_tokens != n_perm.shape[0]:
        raise RuntimeError("bfsmall: permuted norm output does not match this permute call")
    return n_perm


def take_sum(x):
    if not PENDING_SUM:
        return None
    ent = PENDING_SUM.pop(x.data_ptr(), None)
    if ent is None:
        return None
    if tuple(x.shape) != tuple(ent[4]):
        raise RuntimeError("bfsmall: deferred MoE combine placeholder used with a different shape")
    return ent


def materialize(x):
    """The real MoE combine for a placeholder whose consumer cannot fuse it (fallback); x itself if not one."""
    ent = take_sum(x)
    if ent is None:
        return x
    return ent[3]()
