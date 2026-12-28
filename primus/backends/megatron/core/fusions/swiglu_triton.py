###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Bandwidth-bound SwiGLU forward / backward (Megatron ``swiglu`` / ``swiglu_back``, no bias).

Megatron's fp32 expressions (sigmoid through the hardware reciprocal, so not bit-identical), with a 2-D tiled launch: every
program owns BLOCK_M rows x BLOCK_N columns of one half, so the loads and stores are plain contiguous
vectors (the Inductor kernels index the concatenated [N, 2F] row with a split / cat select per element).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _sigmoid(x):
    # 1 / (1 + 2^(-x log2 e)) with the hardware reciprocal (v_rcp_f32, ~1 ulp): the IEEE fp32 divide in
    # tl.sigmoid makes the forward VALU-bound (151 us vs 209 us for M=32768, F=14336 on MI455X)
    e = tl.exp2(x * -1.4426950408889634)
    return tl.inline_asm_elementwise("v_rcp_f32 $0, $1", "=v,v", [1.0 + e], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _swiglu_fwd_kernel(y_ptr, o_ptr, M, F, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    rm = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rm < M)[:, None] & (rn < F)[None, :]
    y1p = y_ptr + rm[:, None] * (2 * F) + rn[None, :]
    a = tl.load(y1p, mask=mask).to(tl.float32)
    b = tl.load(y1p + F, mask=mask).to(tl.float32)
    s = _sigmoid(a)
    o = (a * s) * b
    tl.store(o_ptr + rm[:, None] * F + rn[None, :], o.to(o_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _swiglu_bwd_kernel(g_ptr, y_ptr, dy_ptr, M, F, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    rm = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rm < M)[:, None] & (rn < F)[None, :]
    off2 = rm[:, None] * (2 * F) + rn[None, :]
    a = tl.load(y_ptr + off2, mask=mask).to(tl.float32)
    b = tl.load(y_ptr + off2 + F, mask=mask).to(tl.float32)
    g = tl.load(g_ptr + rm[:, None] * F + rn[None, :], mask=mask).to(tl.float32)
    s = _sigmoid(a)
    d1 = g * s * (1.0 + a * (1.0 - s)) * b
    d2 = g * (a * s)
    tl.store(dy_ptr + off2, d1.to(dy_ptr.dtype.element_ty), mask=mask)
    tl.store(dy_ptr + off2 + F, d2.to(dy_ptr.dtype.element_ty), mask=mask)


_CFG = {"fwd": (4, 1024, 4), "bwd": (4, 1024, 4)}  # BLOCK_M, BLOCK_N, num_warps


def swiglu_fwd(y):
    F = y.shape[-1] // 2
    y2 = y.reshape(-1, 2 * F)
    assert y2.is_contiguous()
    M = y2.shape[0]
    out = torch.empty(y.shape[:-1] + (F,), dtype=y.dtype, device=y.device)
    bm, bn, nw = _CFG["fwd"]
    _swiglu_fwd_kernel[(triton.cdiv(F, bn), triton.cdiv(M, bm))](y2, out, M, F, BLOCK_M=bm, BLOCK_N=bn, num_warps=nw)
    return out


def swiglu_bwd(g, y):
    F = y.shape[-1] // 2
    y2 = y.reshape(-1, 2 * F)
    g2 = g.reshape(-1, F).contiguous()
    assert y2.is_contiguous()
    M = y2.shape[0]
    dy = torch.empty_like(y)
    bm, bn, nw = _CFG["bwd"]
    _swiglu_bwd_kernel[(triton.cdiv(F, bn), triton.cdiv(M, bm))](g2, y2, dy, M, F, BLOCK_M=bm, BLOCK_N=bn, num_warps=nw)
    return dy


@triton.jit
def _wswiglu_fwd_kernel(y_ptr, w_ptr, o_ptr, M, F, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    rm = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rm < M)[:, None] & (rn < F)[None, :]
    y1p = y_ptr + rm[:, None] * (2 * F) + rn[None, :]
    a = tl.load(y1p, mask=mask).to(tl.float32)
    b = tl.load(y1p + F, mask=mask).to(tl.float32)
    w = tl.load(w_ptr + rm, mask=rm < M).to(tl.float32)[:, None]
    o = (a * _sigmoid(a)) * b
    o = o.to(o_ptr.dtype.element_ty).to(tl.float32) * w  # Megatron: swiglu(y) in y's dtype, then * w
    tl.store(o_ptr + rm[:, None] * F + rn[None, :], o.to(o_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _wswiglu_bwd_kernel(g_ptr, y_ptr, w_ptr, dy_ptr, dw_ptr, M, F, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # one program owns BLOCK_M full rows (loops over F) so the per-row weight grad is a plain register sum
    pid_m = tl.program_id(0)
    rm = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    mrow = rm < M
    w = tl.load(w_ptr + rm, mask=mrow).to(tl.float32)[:, None]
    acc = tl.zeros([BLOCK_M], dtype=tl.float32)
    for n0 in range(0, F, BLOCK_N):
        rn = n0 + tl.arange(0, BLOCK_N)
        mask = mrow[:, None] & (rn < F)[None, :]
        off2 = rm[:, None] * (2 * F) + rn[None, :]
        a = tl.load(y_ptr + off2, mask=mask).to(tl.float32)
        b = tl.load(y_ptr + off2 + F, mask=mask).to(tl.float32)
        g = tl.load(g_ptr + rm[:, None] * F + rn[None, :], mask=mask).to(tl.float32)
        s = _sigmoid(a)
        silu = a * s
        acc += tl.sum(silu * b * g, axis=1)
        gw = g * w
        d1 = gw * s * (1.0 + a * (1.0 - s)) * b
        d2 = gw * silu
        tl.store(dy_ptr + off2, d1.to(dy_ptr.dtype.element_ty), mask=mask)
        tl.store(dy_ptr + off2 + F, d2.to(dy_ptr.dtype.element_ty), mask=mask)
    tl.store(dw_ptr + rm, acc, mask=mrow)


_WCFG = {"fwd": (4, 1024, 4), "bwd": (4, 512, 4)}


def weighted_swiglu_fwd(y, w):
    F = y.shape[-1] // 2
    y2 = y.reshape(-1, 2 * F)
    assert y2.is_contiguous()
    M = y2.shape[0]
    w1 = w.reshape(-1).contiguous()
    assert w1.numel() == M
    out = torch.empty(y.shape[:-1] + (F,), dtype=y.dtype, device=y.device)
    bm, bn, nw = _WCFG["fwd"]
    _wswiglu_fwd_kernel[(triton.cdiv(F, bn), triton.cdiv(M, bm))](y2, w1, out, M, F, BLOCK_M=bm, BLOCK_N=bn,
                                                                  num_warps=nw)
    return out


def weighted_swiglu_bwd(g, y, w):
    F = y.shape[-1] // 2
    y2 = y.reshape(-1, 2 * F)
    g2 = g.reshape(-1, F).contiguous()
    assert y2.is_contiguous()
    M = y2.shape[0]
    w1 = w.reshape(-1).contiguous()
    dy = torch.empty_like(y)
    dw = torch.empty(M, dtype=torch.float32, device=y.device)
    bm, bn, nw = _WCFG["bwd"]
    _wswiglu_bwd_kernel[(triton.cdiv(M, bm),)](g2, y2, w1, dy, dw, M, F, BLOCK_M=bm, BLOCK_N=bn, num_warps=nw)
    return dy, dw.to(w.dtype).view_as(w)
