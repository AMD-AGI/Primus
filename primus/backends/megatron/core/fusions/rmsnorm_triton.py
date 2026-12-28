###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Bandwidth-bound RMSNorm forward / backward, drop-ins for TE's rmsnorm_fwd / rmsnorm_bwd (BF16, no
quantizer, gamma not zero-centred) as LayerNormLinear calls them.

fwd: one program per BLOCK_M rows (whole hidden dim in registers): y = x * rstd * gamma, rstd saved.
bwd: persistent programs walk rows; dgamma partials stay in registers and land in one fp32 row per
program, summed by a second tiny kernel.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _rms_fwd_kernel(x_ptr, w_ptr, y_ptr, rstd_ptr, M, eps, N: tl.constexpr, BLOCK_M: tl.constexpr):
    rows = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    cols = tl.arange(0, N)
    mask = (rows < M)[:, None]
    x = tl.load(x_ptr + rows[:, None] * N + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / N + eps)
    w = tl.load(w_ptr + cols).to(tl.float32)
    y = (x * rstd[:, None]) * w[None, :]
    tl.store(y_ptr + rows[:, None] * N + cols[None, :], y.to(y_ptr.dtype.element_ty), mask=mask)
    tl.store(rstd_ptr + rows, rstd, mask=rows < M)


@triton.jit
def _rms_bwd_kernel(dz_ptr, x_ptr, rstd_ptr, w_ptr, dx_ptr, dg_ptr, M, N: tl.constexpr, BLOCK_M: tl.constexpr,
                    CHUNK: tl.constexpr):
    """CHUNK == 0: persistent grid-stride over row blocks; else each program owns CHUNK consecutive rows."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    cols = tl.arange(0, N)
    w = tl.load(w_ptr + cols).to(tl.float32)
    dg = tl.zeros((BLOCK_M, N), tl.float32)
    if CHUNK == 0:
        lo = pid
        hi = tl.cdiv(M, BLOCK_M)
        step = nprog
    else:
        lo = pid * (CHUNK // BLOCK_M)
        hi = tl.minimum(lo + CHUNK // BLOCK_M, tl.cdiv(M, BLOCK_M))
        step = 1
    for blk in range(lo, hi, step):
        rows = (blk * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        mask = (rows < M)[:, None]
        off = rows[:, None] * N + cols[None, :]
        x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
        dz = tl.load(dz_ptr + off, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + rows, mask=rows < M, other=0.0)
        xh = x * rstd[:, None]
        dzw = dz * w[None, :]
        c = tl.sum(dzw * xh, axis=1) / N
        dx = (dzw - xh * c[:, None]) * rstd[:, None]
        tl.store(dx_ptr + off, dx.to(dx_ptr.dtype.element_ty), mask=mask)
        dg += dz * xh
    tl.store(dg_ptr + pid * N + cols, tl.sum(dg, axis=0))


@triton.jit
def _rms_bwd_pf_kernel(dz_ptr, x_ptr, rstd_ptr, w_ptr, dx_ptr, dg_ptr, M, N: tl.constexpr, BLOCK_M: tl.constexpr):
    """Persistent grid-stride, with the next row block's x / dz loads issued before this block's math."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    cols = tl.arange(0, N)
    w = tl.load(w_ptr + cols).to(tl.float32)
    dg = tl.zeros((BLOCK_M, N), tl.float32)
    nblk = tl.cdiv(M, BLOCK_M)
    rows = (pid * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    off = rows[:, None] * N + cols[None, :]
    m = (rows < M)[:, None]
    x_n = tl.load(x_ptr + off, mask=m, other=0.0)
    dz_n = tl.load(dz_ptr + off, mask=m, other=0.0)
    r_n = tl.load(rstd_ptr + rows, mask=rows < M, other=0.0)
    for blk in range(pid, nblk, nprog):
        x = x_n.to(tl.float32)
        dz = dz_n.to(tl.float32)
        rstd = r_n
        cur_off = off
        cur_m = m
        rows = ((blk + nprog) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        off = rows[:, None] * N + cols[None, :]
        m = (rows < M)[:, None]
        x_n = tl.load(x_ptr + off, mask=m, other=0.0)
        dz_n = tl.load(dz_ptr + off, mask=m, other=0.0)
        r_n = tl.load(rstd_ptr + rows, mask=rows < M, other=0.0)
        xh = x * rstd[:, None]
        dzw = dz * w[None, :]
        c = tl.sum(dzw * xh, axis=1) / N
        dx = (dzw - xh * c[:, None]) * rstd[:, None]
        tl.store(dx_ptr + cur_off, dx.to(dx_ptr.dtype.element_ty), mask=cur_m)
        dg += dz * xh
    tl.store(dg_ptr + pid * N + cols, tl.sum(dg, axis=0))


@triton.jit
def _colsum_kernel(p_ptr, out_ptr, P, N: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_P: tl.constexpr):
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_N,), tl.float32)
    for p0 in range(0, P, BLOCK_P):
        r = p0 + tl.arange(0, BLOCK_P)
        acc += tl.sum(tl.load(p_ptr + r[:, None] * N + cols[None, :], mask=(r < P)[:, None], other=0.0), axis=0)
    tl.store(out_ptr + cols, acc.to(out_ptr.dtype.element_ty))


# fwd: BLOCK_M, warps; bwd: BLOCK_M, warps, programs per CU (persistent) or 0, CHUNK rows per program, stages
_CFG = {"fwd": (2, 8), "bwd": (2, 8, 2, -1, 1)}
_NUM_CU = None


def rmsnorm_fwd(x, w, eps, out=None):
    N = x.shape[-1]
    x2 = x.reshape(-1, N)
    M = x2.shape[0]
    y = out if out is not None else torch.empty_like(x2)
    rstd = torch.empty(M, dtype=torch.float32, device=x.device)
    bm, nw = _CFG["fwd"]
    _rms_fwd_kernel[(triton.cdiv(M, bm),)](x2, w, y, rstd, M, eps, N=N, BLOCK_M=bm, num_warps=nw)
    return y, rstd


def rmsnorm_bwd(dz, x, rstd, w):
    global _NUM_CU
    if _NUM_CU is None:
        _NUM_CU = torch.cuda.get_device_properties(x.device).multi_processor_count
    N = x.shape[-1]
    x2 = x.reshape(-1, N)
    dz2 = dz.reshape(-1, N)
    M = x2.shape[0]
    dx = torch.empty_like(x2)
    bm, nw, per_cu, chunk, ns = _CFG["bwd"]
    P = min(_NUM_CU * per_cu, triton.cdiv(M, bm)) if chunk <= 0 else triton.cdiv(M, chunk)
    part = torch.empty((P, N), dtype=torch.float32, device=x.device)
    if chunk < 0:  # prefetching persistent variant
        _rms_bwd_pf_kernel[(P,)](dz2, x2, rstd, w, dx, part, M, N=N, BLOCK_M=bm, num_warps=nw)
    else:
        _rms_bwd_kernel[(P,)](dz2, x2, rstd, w, dx, part, M, N=N, BLOCK_M=bm, CHUNK=chunk, num_warps=nw,
                              num_stages=ns)
    dg = torch.empty_like(w)
    _colsum_kernel[(N // 32,)](part, dg, P, N=N, BLOCK_N=32, BLOCK_P=64, num_warps=4)
    return dx, dg


def _supported(x, w, quantizer=None, zero_centered_gamma=False):
    N = x.shape[-1]
    return (
        quantizer is None
        and not zero_centered_gamma
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and N & (N - 1) == 0
        and 256 <= N <= 8192
    )


def te_rmsnorm_fwd(input, weight, eps, ln_out, quantizer, otype, sm_margin, zero_centered_gamma, *a, **k):
    """Signature of te_rmsnorm_fwd_triton / tex.rmsnorm_fwd; returns (ln_out, None, rsigma)."""
    if not _supported(input, weight, quantizer, zero_centered_gamma) or (
        ln_out is not None and (ln_out.dtype != input.dtype or not ln_out.is_contiguous())
    ):
        return _fallback_fwd(input, weight, eps, ln_out, quantizer, otype, sm_margin, zero_centered_gamma)
    y, rstd = rmsnorm_fwd(input, weight, eps, None if ln_out is None else ln_out.view(-1, input.shape[-1]))
    return (ln_out if ln_out is not None else y.view(input.shape)), None, rstd


def te_rmsnorm_bwd(dz, x, rsigma, gamma, sm_margin, zero_centered_gamma, *a, **k):
    if not _supported(x, gamma, None, zero_centered_gamma) or not dz.is_contiguous() or dz.dtype != x.dtype:
        return _fallback_bwd(dz, x, rsigma, gamma, sm_margin, zero_centered_gamma)
    return rmsnorm_bwd(dz, x, rsigma, gamma)


_fallback_fwd = None
_fallback_bwd = None
