###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""gfx1250 Gluon kernels of :func:`softcap_kernels.softcap_cross_entropy`: its statistics and its gradient, with
the soft-cap tables in LDS. Same bits as the Triton kernels of ``softcap_kernels``.

The Triton kernels read t3 / z by the logit's bit pattern from global memory, one lookup per element. These
programs are persistent: each copies its table into LDS once and looks the values up there.

* statistics: the 65536-entry z table; the reductions keep the Triton kernel's register layout (8 contiguous
  elements per thread, ``NUM_WARPS`` warps, ``MAX_BLOCK`` columns per step), so every sum runs in its order.
* gradient: t3 of the logits >= +0 (32768 entries), the sign folded in (t3 is odd, checked over every pattern);
  z = round(t3 * cap) as ``_softcap_z`` forms it.

Both evaluate ``exp(z - mx)`` as ``v_exp_f32((z - mx) * log2 e)``: the instructions ``exp`` lowers to without its
underflow rescale, which only acts below 2^-126, out of reach for ``|z - mx| <= 2 cap``. The gradient divides by
the row's sum d with the reciprocal / FMA steps of the IEEE division, the per-row part hoisted, minus its scale
and fixup steps, which leave a quotient in [2^-92, 1] of a sum in [1, 2^24] unchanged; and divides by cap as a
product with 1/cap, which gives the same bf16 for every bf16 numerator (checked). Hence ``MAX_CAP``.
"""

import numpy as np
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from primus.backends.megatron.patches.te_patches.cross_entropy_deferred_patches import (
    MAX_BLOCK,
)
from primus.core.utils.gpu_arch import is_gfx1250

MAX_CAP = 32.0
# programs per CU: the z table takes 128 KiB of LDS, the half t3 table 64 KiB
STATS_PER_CU = 2
GRAD_PER_CU = 4
GRAD_BLOCK = 4096
GRAD_NUM_WARPS = 16
LOG2E = gl.constexpr(1.4426950408889634)
_TABLE = gl.constexpr(65536)
_HALF = gl.constexpr(32768)

_T3_HALF = {}
_RCAP_OK = {}


@gluon.jit
def _vexp(t):
    return gl.inline_asm_elementwise("v_exp_f32 $0, $1", "=v,v", [t], dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _vrcp(t):
    return gl.inline_asm_elementwise("v_rcp_f32 $0, $1", "=v,v", [t], dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _fill(table, T, N: gl.constexpr, CHUNK: gl.constexpr, layout: gl.constexpr):
    for c in gl.static_range(N // CHUNK):
        table.slice(c * CHUNK, CHUNK).store(gl.load(T + c * CHUNK + gl.arange(0, CHUNK, layout)))
    gl.barrier()


@gluon.jit
def _stats_kernel(
    XI, ZT, Y, STATS, LOSS, n_rows, n_cols, IGNORE: gl.constexpr, BLOCK: gl.constexpr, WARPS: gl.constexpr
):
    layout: gl.constexpr = gl.BlockedLayout([8], [32], [WARPS], [0])
    table = gl.allocate_shared_memory(gl.bfloat16, [_TABLE], gl.SwizzledSharedLayout(1, 1, 1, [0]))
    _fill(table, ZT, _TABLE, BLOCK, layout)
    for row in range(gl.program_id(0), n_rows, gl.num_programs(0)):
        base = XI + row.to(gl.int64) * n_cols
        y = gl.load(Y + row)
        mx = float("-inf")
        d = 0.0
        for i in range(0, n_cols, BLOCK):
            offsets = i + gl.arange(0, BLOCK, layout)
            mask = offsets < n_cols
            xb = gl.load(base + offsets, mask, other=0)
            z = table.gather(xb.to(gl.int32) & 0xFFFF, 0).to(gl.float32)
            z = gl.where(mask, z, float("-inf"))
            m_new = gl.maximum(mx, gl.max(z, 0))
            d = d * gl.exp(mx - m_new) + gl.sum(_vexp((z - m_new) * LOG2E), 0)
            mx = m_new
        gl.store(STATS + row * 2, mx)
        gl.store(STATS + row * 2 + 1, d)
        valid = (y >= 0) & (y < n_cols)
        xyb = gl.load(base + y, valid, other=0)
        zy = gl.where(valid, gl.load(ZT + (xyb.to(gl.int32) & 0xFFFF)).to(gl.float32), float("-inf"))
        loss = -(zy - mx - gl.log(d))
        gl.store(LOSS + row, gl.where(y == IGNORE, 0.0, loss))


@gluon.jit
def _grad_kernel(
    XI,
    T3,
    Y,
    STATS,
    UPSTREAM,
    n_rows,
    n_cols,
    m,
    cap,
    rcap,
    IGNORE: gl.constexpr,
    ROUND_ONCE: gl.constexpr,
    ZERO_IGNORED: gl.constexpr,
    ROUND_DT: gl.constexpr,
    BLOCK: gl.constexpr,
    WARPS: gl.constexpr,
):
    layout: gl.constexpr = gl.BlockedLayout([8], [32], [WARPS], [0])
    table = gl.allocate_shared_memory(gl.bfloat16, [_HALF], gl.SwizzledSharedLayout(1, 1, 1, [0]))
    _fill(table, T3, _HALF, 8 * 32 * WARPS, layout)
    cols = gl.arange(0, BLOCK, layout)
    for row in range(gl.program_id(0), n_rows, gl.num_programs(0)):
        base = XI + row.to(gl.int64) * n_cols
        y = gl.load(Y + row)
        mx = gl.load(STATS + row * 2)
        d = gl.load(STATS + row * 2 + 1)
        dv = gl.full([BLOCK], 0.0, gl.float32, layout) + d
        r0 = _vrcp(dv)
        rd = gl.fma(gl.fma(-dv, r0, 1.0), r0, r0)
        upstream = gl.load(UPSTREAM + row).to(gl.float32)
        if ZERO_IGNORED:
            # an ignored row's cross-entropy gradient is +0, not 0 * upstream
            upstream = gl.where(y == IGNORE, 0.0, upstream)
        xb = gl.load(base + cols, cols < n_cols, other=0)
        for i in range(0, n_cols, BLOCK):
            offsets = i + cols
            mask = offsets < n_cols
            xn = gl.load(base + BLOCK + offsets, BLOCK + offsets < n_cols, other=0)
            xi = xb.to(gl.int32)
            tb = table.gather(xi & 0x7FFF, 0).to(gl.int16, bitcast=True).to(gl.int32)
            t3 = (
                (((tb ^ xi) & 0x8000) ^ (tb & 0x7FFF))
                .to(gl.int16)
                .to(gl.bfloat16, bitcast=True)
                .to(gl.float32)
            )
            z = (t3 * cap).to(gl.bfloat16).to(gl.float32)
            e = _vexp((z - mx) * LOG2E)
            q = e * rd
            q = gl.fma(gl.fma(-dv, q, e), rd, q)
            p = gl.fma(gl.fma(-dv, q, e), rd, q)
            # the deferred cross entropy's gradient roundings
            if ROUND_ONCE:
                target_grad = p - 1.0
            else:
                p = p.to(gl.bfloat16).to(gl.float32)
                target_grad = (p - 1.0).to(gl.bfloat16).to(gl.float32)
            unscaled = gl.where(offsets == y, target_grad, p)
            unscaled = gl.where(y == IGNORE, 0.0, unscaled)
            g = (unscaled * upstream).to(gl.bfloat16).to(gl.float32)
            # the soft-cap backward (softcap_kernels._softcap_dx)
            g1 = (g * cap).to(gl.bfloat16).to(gl.float32)
            dt = 1.0 - t3 * t3
            if ROUND_DT:
                dt = dt.to(gl.bfloat16).to(gl.float32)
            g2 = (g1 * dt).to(gl.bfloat16).to(gl.float32)
            g3 = (g2 * rcap).to(gl.bfloat16).to(gl.float32)
            gl.store(base + offsets, (g3 * m).to(gl.bfloat16).to(gl.int16, bitcast=True), mask)
            xb = xn


@triton.jit
def _rcap_check_kernel(OUT, cap, rcap, BLOCK: tl.constexpr):
    v = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    g2 = v.to(tl.int16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    a = tl.math.div_rn(g2, cap).to(tl.bfloat16).to(tl.int16, bitcast=True)
    b = (g2 * rcap).to(tl.bfloat16).to(tl.int16, bitcast=True)
    tl.store(OUT + v, (a != b).to(tl.int32))


def _rcap(cap: float) -> float:
    return float(np.float32(1.0) / np.float32(cap))


def _rcap_ok(cap: float, device) -> bool:
    key = (cap, device)
    ok = _RCAP_OK.get(key)
    if ok is None:
        out = torch.empty(65536, dtype=torch.int32, device=device)
        with torch.cuda.device(device):
            _rcap_check_kernel[(65536 // 4096,)](out, cap, _rcap(cap), BLOCK=4096)
        ok = _RCAP_OK[key] = not bool(out.any())
    return ok


def _t3_half(tz: torch.Tensor):
    """t3 (bf16) of the logits >= +0 from ``softcap_tz_table``, or None unless t3(-x) = -t3(x) bit for bit."""
    key = (tz.data_ptr(), tz.device)
    if key not in _T3_HALF:
        t3 = (tz >> 16) & 0xFFFF
        odd = torch.equal(t3[32768:], t3[:32768] ^ 0x8000)
        _T3_HALF[key] = t3[:32768].to(torch.int16).view(torch.bfloat16).contiguous() if odd else None
    return _T3_HALF[key]


def usable(x: torch.Tensor, cap: float, tz: torch.Tensor) -> bool:
    """Whether these kernels take the soft-capped cross entropy of ``x`` with the cap ``cap``: 16-byte aligned rows
    of at least ``MAX_BLOCK`` columns, where the Triton statistics kernel loads 8 contiguous logits per thread
    (its reduction layout, kept here) and steps over whole ``MAX_BLOCK`` blocks."""
    return (
        is_gfx1250()
        and x.shape[-1] >= MAX_BLOCK
        and x.shape[-1] % 16 == 0
        and x.data_ptr() % 16 == 0
        and 0 < cap <= MAX_CAP
        and _rcap_ok(cap, x.device)
        and _t3_half(tz) is not None
    )


def _programs(device, per_cu: int, work: int) -> int:
    return min(work, per_cu * torch.cuda.get_device_properties(device).multi_processor_count)


def stats(x, z_table, target, stats_out, loss, ignore_index, block, num_warps):
    rows = target.numel()
    _stats_kernel[(_programs(x.device, STATS_PER_CU, rows),)](
        x.view(torch.int16),
        z_table,
        target,
        stats_out,
        loss,
        rows,
        x.shape[-1],
        ignore_index,
        block,
        num_warps,
        num_warps=num_warps,
    )


def grad(x, tz, target, stats_in, upstream, m, cap, ignore_index, round_once, zero_ignored, round_dt):
    rows = target.numel()
    _grad_kernel[(_programs(x.device, GRAD_PER_CU, rows),)](
        x.view(torch.int16),
        _t3_half(tz),
        target,
        stats_in,
        upstream,
        rows,
        x.shape[-1],
        m,
        cap,
        _rcap(cap),
        ignore_index,
        round_once,
        zero_ignored,
        round_dt,
        GRAD_BLOCK,
        GRAD_NUM_WARPS,
        num_warps=GRAD_NUM_WARPS,
    )
