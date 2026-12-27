###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Row-bounded MoE permute / unpermute for the sync-free DeepEP path (turbo_sync_free_moe_stage 2 with
turbo_sync_free_moe_row_bounded).

With DeepEP's worst-case allocation the dispatched buffer holds the received rows first and empty
rows after them. Primus-Turbo's permute preprocessing counts the received rows on the device
(``num_dispatched_tokens``) and its permute and routed amax stop there, but two passes still run over
the whole buffer: the FP8 tensorwise cast of the dispatched tokens (forward, and of the combine
gradient in backward) and the unpermute, whose output tail rows it writes as zeros. These functions
bound both by that device count (no extra host read for the bound): a Triton FP8 cast and a Triton unpermute
whose grids stop at the count, around Turbo's own preprocessing, routed amax and permute kernels. Values are
bit-identical to Turbo's ``moe_permute`` / ``moe_unpermute`` (TURBO backend) on the received rows.

Rows at or past the bound are left unwritten in the FP8 cast (permute never reads them) and in the
unpermuted output (DeepEP's combine sends back only received rows).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl
from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.core.low_precision import ScalingGranularity
from primus_turbo.pytorch.core.quantized_tensor import QuantizedTensor
from primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_utils import (
    group_offs_from_lens,
)
from primus_turbo.pytorch.kernels.moe.moe_permute_impl import (
    moe_permute_impl,
    moe_permute_process_impl,
    moe_permute_routed_amax_impl,
)

# Turbo's grouped-GEMM operands are K-padded to this multiple (``_QUANT_PAD_ALIGN`` in Turbo's moe_permute).
_K_ALIGN = 128
# launch configs, from a sweep on MI355X at H 2880
_CAST_BLOCK, _CAST_WARPS = 8192, 8  # the flat cast (flat=True)
_UNPERM_BLOCK_T, _UNPERM_BLOCK_H, _UNPERM_WARPS = 8, 512, 2
_PCAST_BLOCK_T, _PCAST_BLOCK_W, _PCAST_WARPS = 1, 256, 1  # the fused permute cast

# OCP FP8 (gfx950) and the fnuz FP8 Turbo picks on gfx942
_TL_FP8 = {
    torch.float8_e4m3fn: tl.float8e4nv,
    torch.float8_e5m2: tl.float8e5,
    torch.float8_e4m3fnuz: tl.float8e4b8,
    torch.float8_e5m2fnuz: tl.float8e5b16,
}


@triton.jit
def _scale_from_partials_kernel(
    partials_ptr, n_partials, scale_ptr, scale_inv_ptr, FP8_MAX: tl.constexpr, BLOCK: tl.constexpr
):
    # Turbo's tensorwise cast: scale = FP8_MAX / max(amax, 1e-12), scale_inv = 1 / scale, both IEEE-rounded.
    offs = tl.arange(0, BLOCK)
    p = tl.load(partials_ptr + offs, mask=offs < n_partials, other=0.0)
    amax = tl.max(p, axis=0)
    amax = tl.maximum(amax, 1e-12)
    scale = tl.div_rn(tl.full((), FP8_MAX, tl.float32), amax)
    tl.store(scale_ptr, scale)
    tl.store(scale_inv_ptr, tl.div_rn(tl.full((), 1.0, tl.float32), scale))


@triton.jit
def _cast_rows_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    bound_ptr,
    H,
    KP,
    FP8_MAX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    n = tl.load(bound_ptr)
    row0 = tl.program_id(0) * BLOCK_M
    if row0 >= n:
        return
    scale = tl.load(scale_ptr)
    rows = (row0 + tl.arange(0, BLOCK_M)).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    rmask = rows < n
    x = tl.load(
        x_ptr + rows[:, None] * H + cols[None, :], mask=rmask[:, None] & (cols[None, :] < H), other=0.0
    )
    y = tl.clamp(x.to(tl.float32) * scale, -FP8_MAX, FP8_MAX, propagate_nan=tl.PropagateNan.ALL)
    tl.store(
        out_ptr + rows[:, None] * KP + cols[None, :],
        y.to(out_ptr.dtype.element_ty),
        mask=rmask[:, None] & (cols[None, :] < KP),
    )


@triton.jit
def _cast_flat_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    bound_ptr,
    H: tl.constexpr,
    KP: tl.constexpr,
    FP8_MAX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # one flat range of the [rows, KP] output; the K-pad columns get zeros
    n = tl.load(bound_ptr).to(tl.int64) * KP
    i0 = tl.program_id(0).to(tl.int64) * BLOCK
    if i0 >= n:
        return
    scale = tl.load(scale_ptr)
    i = i0 + tl.arange(0, BLOCK)
    row = i // KP
    col = i - row * KP
    m = i < n
    x = tl.load(x_ptr + row * H + col, mask=m & (col < H), other=0.0)
    y = tl.clamp(x.to(tl.float32) * scale, -FP8_MAX, FP8_MAX, propagate_nan=tl.PropagateNan.ALL)
    tl.store(out_ptr + i, y.to(out_ptr.dtype.element_ty), mask=m)


@triton.jit
def _unpermute_rows_kernel(
    src_ptr,
    map_ptr,
    bound_ptr,
    out_ptr,
    psrc_ptr,
    pout_ptr,
    H,
    MAPW,
    E: tl.constexpr,
    MAX_K: tl.constexpr,
    TOPK: tl.constexpr,
    TOPK_P: tl.constexpr,
    HAS_PROBS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    # Turbo's row_id_map row: E one-based destinations, E top-k positions, then the count; a token's
    # destinations are summed in map order in fp32, as Turbo's unpermute does.
    n = tl.load(bound_ptr)
    t0 = tl.program_id(0) * BLOCK_T
    if t0 >= n:
        return
    toks = (t0 + tl.arange(0, BLOCK_T)).to(tl.int64)
    tmask = toks < n
    cnt = tl.load(map_ptr + toks * MAPW + 2 * E, mask=tmask, other=0)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    cmask = cols < H
    acc = tl.zeros((BLOCK_T, BLOCK_H), tl.float32)
    for k in tl.static_range(MAX_K):
        valid = tmask & (k < cnt)
        dst = (tl.load(map_ptr + toks * MAPW + k, mask=valid, other=1) - 1).to(tl.int64)
        v = tl.load(
            src_ptr + dst[:, None] * H + cols[None, :], mask=valid[:, None] & cmask[None, :], other=0.0
        )
        acc = tl.where(valid[:, None], acc + v.to(tl.float32), acc)
    tl.store(
        out_ptr + toks[:, None] * H + cols[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=tmask[:, None] & cmask[None, :],
    )
    if HAS_PROBS:
        if tl.program_id(1) == 0:
            j = tl.arange(0, TOPK_P)  # tl.arange needs a power of two; columns past TOPK are masked
            p = tl.zeros((BLOCK_T, TOPK_P), tl.float32)
            for k in tl.static_range(MAX_K):
                valid = tmask & (k < cnt)
                dst = (tl.load(map_ptr + toks * MAPW + k, mask=valid, other=1) - 1).to(tl.int64)
                pos = tl.load(map_ptr + toks * MAPW + E + k, mask=valid, other=-1)
                pv = tl.load(psrc_ptr + dst, mask=valid, other=0.0)
                p = tl.where((j[None, :] == pos[:, None]) & valid[:, None], pv[:, None], p)
            tl.store(
                pout_ptr + toks[:, None] * TOPK + j[None, :], p, mask=tmask[:, None] & (j[None, :] < TOPK)
            )


@triton.jit
def _permute_cast_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    map_ptr,
    bound_ptr,
    probs_ptr,
    pout_ptr,
    amax_ptr,
    scale_inv_ptr,
    H,
    KP4,
    MAPW,
    MAX_N,
    PAD,
    PSTRIDE,
    E: tl.constexpr,
    HAS_PROBS: tl.constexpr,
    FP8_MAX: tl.constexpr,
    FP8: tl.constexpr,
    STREAM: tl.constexpr,
    AMAX: tl.constexpr,
    N_SLOTS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # Turbo's permute_kernel over the tensorwise FP8 cast of each token (the cast of _cast_rows_kernel, in
    # the load). out_ptr is the FP8 output viewed as int32 words of 4 bytes [num_permuted, KP / 4]. Tokens
    # [0, n) scatter to their one-based destinations; the pad_multiple padding tokens after them (row_id_map
    # rows MAX_N + i) write zeros to their negative destinations.
    # AMAX (a given, delayed scale): also raise amax_ptr to the abs-max of the routed tokens (those with a
    # real destination, as Turbo's permute_routed_amax), and write scale_inv = 1 / scale.
    if AMAX:
        if (tl.program_id(0) == 0) & (tl.program_id(1) == 0):
            tl.store(scale_inv_ptr, tl.div_rn(tl.full((), 1.0, tl.float32), tl.load(scale_ptr)))
    n = tl.load(bound_ptr)
    t0 = tl.program_id(0) * BLOCK_T
    if t0 >= n + PAD:
        return
    toks = t0 + tl.arange(0, BLOCK_T)
    tmask = toks < n + PAD
    is_pad = toks >= n
    real = tmask & ~is_pad
    rows = tl.where(is_pad, MAX_N + toks - n, toks).to(tl.int64)
    cnt = tl.load(map_ptr + rows * MAPW + 2 * E, mask=tmask, other=0)
    w = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)
    sub = tl.arange(0, 4)
    cols = w[:, None] * 4 + sub[None, :]
    scale = tl.load(scale_ptr)
    x = tl.load(
        x_ptr + toks.to(tl.int64)[:, None, None] * H + cols[None, :, :],
        mask=real[:, None, None] & (cols[None, :, :] < H),
        other=0.0,
    )
    y = tl.clamp(x.to(tl.float32) * scale, -FP8_MAX, FP8_MAX, propagate_nan=tl.PropagateNan.ALL)
    b = y.to(FP8).to(tl.uint8, bitcast=True).to(tl.uint32)
    packed = tl.sum(b << (sub * 8).to(tl.uint32)[None, None, :], axis=2)  # little-endian bytes, disjoint bits
    packed = tl.where(real[:, None], packed, 0)
    wmask = w < KP4
    routed = tl.zeros([BLOCK_T], dtype=tl.int32)
    # a token has at most top-k destinations, a padding token at most E
    for k in range(0, tl.max(cnt, axis=0)):
        valid = tmask & (k < cnt)
        d = tl.load(map_ptr + rows * MAPW + k, mask=valid, other=1)
        pos = d > 0
        routed = tl.where(valid & pos & real, 1, routed)
        dst = tl.where(pos, d - 1, -d - 1).to(tl.int64)
        v = tl.where(pos[:, None], packed, 0)
        if STREAM:
            tl.store(
                out_ptr + dst[:, None] * KP4 + w[None, :],
                v,
                mask=valid[:, None] & wmask[None, :],
                cache_modifier=".cs",
            )
        else:
            tl.store(out_ptr + dst[:, None] * KP4 + w[None, :], v, mask=valid[:, None] & wmask[None, :])
        if HAS_PROBS:
            if tl.program_id(1) == 0:
                pm = valid & pos & real
                pcol = tl.load(map_ptr + rows * MAPW + E + k, mask=pm, other=0)
                p = tl.load(probs_ptr + toks.to(tl.int64) * PSTRIDE + pcol, mask=pm, other=0.0)
                tl.store(pout_ptr + dst, p, mask=valid)
    if AMAX:
        # the abs-max as int32 bits (amax_ptr is the float32 slots viewed as int32): for non-negative
        # floats the bit order is the value order, and a NaN (0x7fc00000) ranks above +inf, so it is kept.
        # Most programs find their max already reached and skip the atomic.
        a = tl.where(routed[:, None, None] > 0, tl.abs(x.to(tl.float32)), 0.0).to(tl.int32, bitcast=True)
        m = tl.max(tl.max(tl.max(a, axis=2), axis=1), axis=0)
        slot = (tl.program_id(0) * tl.num_programs(1) + tl.program_id(1)) % N_SLOTS
        if m > tl.load(amax_ptr + slot):
            tl.atomic_max(amax_ptr + slot, m, sem="relaxed")


def permute_cast_fp8_tensorwise(
    tokens: torch.Tensor,
    row_id_map: torch.Tensor,
    bound: torch.Tensor,
    amax_partials: torch.Tensor,
    num_permuted: int,
    num_local_experts: int,
    pad_multiple: int,
    probs: Optional[torch.Tensor],
    probs_topk_stride: int,
    dtype: torch.dtype,
    block_t: int = _PCAST_BLOCK_T,
    block_w: int = _PCAST_BLOCK_W,
    num_warps: int = _PCAST_WARPS,
    stream_store: bool = True,
    delayed: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
):
    """``quantize_rows_fp8_tensorwise`` followed by Turbo's FP8 ``moe_permute_impl`` (TURBO backend) in one
    kernel, without the FP8 staging copy of the tokens: (permuted_fp8 [num_permuted, KP], scale_inv,
    permuted_probs). Bit-identical to that chain: the same scale and the same elementwise cast, scattered
    to the same rows.

    ``delayed`` (``turbo_fp8_delayed_scaling``): ``(scale, amax_slots)``, a one-element float32 scale to
    cast with instead of one from ``amax_partials`` (then unused), and float32 slots the kernel raises to
    the abs-max of the routed tokens (the tokens ``permute_routed_amax`` reads), spread over the slots
    to keep the atomics apart; their max is the amax. The owner resets them to +0."""
    tokens = tokens.contiguous()
    m, h = tokens.shape
    kp = triton.cdiv(h, _K_ALIGN) * _K_ALIGN
    fp8_max = float(torch.finfo(dtype).max)
    scale = torch.empty((), dtype=torch.float32, device=tokens.device)
    scale_inv = torch.empty((), dtype=torch.float32, device=tokens.device)
    if delayed is None:
        n_partials = amax_partials.numel()
        _scale_from_partials_kernel[(1,)](
            amax_partials,
            n_partials,
            scale,
            scale_inv,
            FP8_MAX=fp8_max,
            BLOCK=triton.next_power_of_2(n_partials),
        )
        amax_slots = scale
    else:
        scale, amax_slots = delayed
    run = num_permuted > 0 and m > 0
    alloc = torch.empty if run else torch.zeros
    out = alloc((num_permuted, kp), dtype=dtype, device=tokens.device)
    has_probs = probs is not None
    pout = alloc((num_permuted,), dtype=probs.dtype, device=tokens.device) if has_probs else None
    if run:
        if has_probs:
            probs = probs.contiguous()
        mapw = int(row_id_map.shape[1])
        max_n = int(row_id_map.shape[0]) - pad_multiple
        grid = (triton.cdiv(max_n + pad_multiple, block_t), triton.cdiv(kp // 4, block_w))
        _permute_cast_kernel[grid](
            tokens,
            out.view(torch.int32),
            scale,
            row_id_map,
            bound,
            probs if has_probs else scale,
            pout if has_probs else scale,
            amax_slots.view(torch.int32),
            scale_inv,
            h,
            kp // 4,
            mapw,
            max_n,
            pad_multiple,
            probs_topk_stride if probs_topk_stride > 0 else num_local_experts,
            E=num_local_experts,
            HAS_PROBS=has_probs,
            FP8_MAX=fp8_max,
            FP8=_TL_FP8[dtype],
            STREAM=stream_store,
            AMAX=delayed is not None,
            N_SLOTS=amax_slots.numel(),
            BLOCK_T=block_t,
            BLOCK_W=block_w,
            num_warps=num_warps,
        )
    elif delayed is not None:
        torch.div(1.0, scale.reshape(()), out=scale_inv)
    return out, scale_inv, pout


def quantize_rows_fp8_tensorwise(
    x: torch.Tensor,
    bound: torch.Tensor,
    amax_partials: torch.Tensor,
    dtype: torch.dtype,
    block: int = _CAST_BLOCK,
    num_warps: int = _CAST_WARPS,
    flat: bool = False,
    block_m: int = 8,
    block_k: int = 2048,
):
    """Turbo's ``quantize_fp8_tensorwise_pad_impl(x, dtype, k_align=128, amax_partials=...)`` over the
    rows below the device count ``bound`` only; the rows from ``bound`` on are left unwritten."""
    x = x.contiguous()
    m, h = x.shape
    kp = triton.cdiv(h, _K_ALIGN) * _K_ALIGN
    fp8_max = float(torch.finfo(dtype).max)
    out = torch.empty((m, kp), dtype=dtype, device=x.device)
    scale = torch.empty((), dtype=torch.float32, device=x.device)
    scale_inv = torch.empty((), dtype=torch.float32, device=x.device)
    n_partials = amax_partials.numel()
    _scale_from_partials_kernel[(1,)](
        amax_partials, n_partials, scale, scale_inv, FP8_MAX=fp8_max, BLOCK=triton.next_power_of_2(n_partials)
    )
    if m > 0:
        if flat:
            _cast_flat_kernel[(triton.cdiv(m * kp, block),)](
                x, out, scale, bound, H=h, KP=kp, FP8_MAX=fp8_max, BLOCK=block, num_warps=num_warps
            )
        else:
            grid = (triton.cdiv(m, block_m), triton.cdiv(kp, block_k))
            _cast_rows_kernel[grid](
                x, out, scale, bound, h, kp, FP8_MAX=fp8_max, BLOCK_M=block_m, BLOCK_K=block_k, num_warps=2
            )
    return out, scale_inv


def unpermute_rows(
    permuted: torch.Tensor,
    row_id_map: torch.Tensor,
    bound: torch.Tensor,
    num_dispatched: int,
    num_local_experts: int,
    max_k: int,
    permuted_probs: Optional[torch.Tensor] = None,
    probs_topk_stride: int = 0,
    block_t: int = _UNPERM_BLOCK_T,
    block_h: int = _UNPERM_BLOCK_H,
    num_warps: int = _UNPERM_WARPS,
):
    """Turbo's TURBO-backend unpermute (``moe_unpermute_impl``, no merging probs) over the rows below the
    device count ``bound``; the rows from ``bound`` on are left unwritten. ``max_k`` bounds a token's
    destinations (the top-k it was dispatched with)."""
    permuted = permuted.contiguous()
    h = int(permuted.shape[-1])
    out = torch.empty((num_dispatched, h), dtype=permuted.dtype, device=permuted.device)
    has_probs = permuted_probs is not None
    pout = None
    if has_probs:
        assert probs_topk_stride > 0, "row-bounded unpermute returns top-k probs only"
        permuted_probs = permuted_probs.contiguous()
        pout = torch.empty(
            (num_dispatched, probs_topk_stride), dtype=permuted_probs.dtype, device=permuted.device
        )
    if num_dispatched > 0 and permuted.shape[0] > 0:
        grid = (triton.cdiv(num_dispatched, block_t), triton.cdiv(h, block_h))
        _unpermute_rows_kernel[grid](
            permuted,
            row_id_map,
            bound,
            out,
            permuted_probs if has_probs else permuted,
            pout if has_probs else out,
            h,
            row_id_map.shape[1],
            E=num_local_experts,
            MAX_K=min(max_k, num_local_experts),
            TOPK=max(probs_topk_stride, 1),
            TOPK_P=triton.next_power_of_2(max(probs_topk_stride, 1)),
            HAS_PROBS=has_probs,
            BLOCK_T=block_t,
            BLOCK_H=block_h,
            num_warps=num_warps,
        )
    elif num_dispatched > 0:  # every received token dropped: zeros, as Turbo's unpermute
        out.zero_()
        if has_probs:
            pout.zero_()
    elif has_probs:
        pout.zero_()
    return out, pout


def _permute_quantized(
    tokens,
    row_id_map,
    bound,
    num_permuted,
    num_local_experts,
    pad_multiple,
    probs,
    probs_topk_stride,
    quantize_dtype,
    group_lens,
    fused_cast=False,
    delayed=None,
):
    """Turbo's ``_permute_quantized_tensorwise`` with the cast bounded by ``bound``; ``fused_cast`` casts
    in the permute's load (``permute_cast_fp8_tensorwise``) instead of through an FP8 copy of the tokens.
    ``delayed``: ``(scale, amax_slots, current)``: ``permute_cast_fp8_tensorwise``'s pair and no routed-amax
    pass, or with ``current`` (no scale held yet) the current-scaling scale, its amax recorded (needs ``fused_cast``).
    """
    hidden_size = int(tokens.shape[-1])
    if delayed is not None:
        assert fused_cast, "a delayed-scale permute cast needs turbo_fused_permute_cast"
        scale, slots, current = delayed
        partials = None
        if current:
            # no scale held yet (the first step): the current-scaling scale from the routed amax, which is recorded
            partials = moe_permute_routed_amax_impl(tokens, row_id_map, bound, num_local_experts)
            torch.maximum(slots[:1], partials.amax().reshape(1), out=slots[:1])
            scale = torch.empty(1, dtype=torch.float32, device=tokens.device)
            _scale_from_partials_kernel[(1,)](
                partials,
                partials.numel(),
                scale,
                torch.empty_like(scale),
                FP8_MAX=float(torch.finfo(quantize_dtype).max),
                BLOCK=triton.next_power_of_2(partials.numel()),
            )
        delayed = (scale, slots)
    else:
        partials = moe_permute_routed_amax_impl(tokens, row_id_map, bound, num_local_experts)
    if fused_cast:
        permuted_fp8, scale_inv, permuted_probs = permute_cast_fp8_tensorwise(
            tokens,
            row_id_map,
            bound,
            partials,
            num_permuted,
            num_local_experts,
            pad_multiple,
            probs,
            probs_topk_stride,
            quantize_dtype,
            delayed=delayed,
        )
    else:
        tokens_fp8, scale_inv = quantize_rows_fp8_tensorwise(tokens, bound, partials, quantize_dtype)
        permuted_fp8, _, permuted_probs = moe_permute_impl(
            BackendType.TURBO,
            tokens_fp8,
            row_id_map,
            bound,
            num_permuted,
            num_local_experts,
            int(tokens_fp8.shape[-1]),
            pad_multiple,
            None,
            probs,
            0,
            True,
            probs_topk_stride,
        )
    group_offs = group_offs_from_lens(group_lens) if group_lens is not None else None
    permuted = QuantizedTensor(
        permuted_fp8,
        scale_inv,
        shape=torch.Size((num_permuted, hidden_size)),
        orig_dtype=tokens.dtype,
        dest_dtype=quantize_dtype,
        granularity=ScalingGranularity.TENSORWISE,
        orig_group_lens=group_lens,
        orig_group_offs=group_offs,
        group_lens=group_lens,
        group_offs=group_offs,
        is_grouped_tensor=group_lens is not None,
        quantized_axis=-1,
    )
    return permuted, permuted_probs


class PermutePreprocess:
    """Turbo's TURBO permute preprocessing issued ahead of the permute, with its row count on the host.

    ``permute_preprocess_ahead`` runs Turbo's ``permute_preprocessing`` kernel on the current stream (the stream
    the dispatch was issued on), copies its padded per-expert counts to pinned host memory and records an event;
    the host sums them. ``take`` waits on that event only, so the host never waits for the work queued
    on the compute stream; Turbo's preprocess reads the same sum with ``.item()``."""

    def __init__(self, topk_indices, num_local_experts, num_topk, pad_multiple, probs_topk_stride):
        self.stream = torch.cuda.current_stream()
        self.topk_indices = topk_indices
        self.args = (num_local_experts, num_topk, pad_multiple, probs_topk_stride)
        self.row_id_map, self.tokens_per_expert, _, self.num_dispatched_tokens = (
            torch.ops.primus_turbo_cpp_extension.permute_preprocessing(
                topk_indices, num_local_experts, num_topk, pad_multiple, -1, probs_topk_stride
            )
        )
        self.host_counts = torch.empty(
            self.tokens_per_expert.shape, dtype=self.tokens_per_expert.dtype, pin_memory=True
        )
        self.host_counts.copy_(self.tokens_per_expert, non_blocking=True)
        self.ready = torch.cuda.Event()
        self.ready.record(self.stream)

    def take(self, topk_indices, num_local_experts, num_topk, pad_multiple, probs_topk_stride):
        """(row_id_map, tokens_per_expert, num_dispatched_tokens, num_permuted) for the current stream."""
        assert topk_indices is self.topk_indices, "preprocessed for another permute"
        assert (num_local_experts, num_topk, pad_multiple, probs_topk_stride) == self.args
        self.ready.synchronize()
        stream = torch.cuda.current_stream()
        if stream != self.stream:
            stream.wait_event(self.ready)
            for t in (self.row_id_map, self.tokens_per_expert, self.num_dispatched_tokens):
                t.record_stream(stream)
        return (
            self.row_id_map,
            self.tokens_per_expert,
            self.num_dispatched_tokens,
            int(self.host_counts.sum()),
        )


def permute_preprocess_ahead(
    topk_indices: torch.Tensor, *, num_local_experts: int, num_topk: int, pad_multiple: int
) -> Optional[PermutePreprocess]:
    """Issue ``row_bounded_permute``'s preprocessing now, on the current stream (``preprocessed=`` takes it);
    None when there is nothing to preprocess (Turbo's own zero-row path then runs)."""
    if topk_indices.shape[0] == 0:
        return None
    return PermutePreprocess(topk_indices, num_local_experts, num_topk, pad_multiple, num_topk)


class _RowBoundedPermute(torch.autograd.Function):
    """Turbo's ``_MoEPermute`` (TURBO backend, top-k indices and probs) that also returns the received-row
    count; backward is Turbo's, an unpermute bounded by that count."""

    @staticmethod
    def forward(
        ctx,
        tokens,
        topk_indices,
        probs,
        num_local_experts,
        num_topk,
        pad_multiple,
        num_permuted_tokens,
        quantize_dtype,
        preprocessed,
        fused_cast,
        delayed,
    ):
        ctx.set_materialize_grads(False)
        num_dispatched, hidden_size = int(tokens.shape[0]), int(tokens.shape[-1])
        probs_topk_stride = num_topk
        if preprocessed is not None:
            assert num_permuted_tokens < 0, "a preprocessed permute counts its own rows"
            row_id_map, tokens_per_expert, bound, num_permuted = preprocessed.take(
                topk_indices, num_local_experts, num_topk, pad_multiple, probs_topk_stride
            )
            backend_probs, backend_stride = probs, probs_topk_stride
        else:
            (row_id_map, tokens_per_expert, _, bound, num_permuted, backend_probs, backend_stride, _) = (
                moe_permute_process_impl(
                    BackendType.TURBO,
                    None,
                    topk_indices,
                    num_dispatched,
                    num_local_experts,
                    num_topk,
                    pad_multiple,
                    num_permuted_tokens,
                    probs,
                    probs_topk_stride,
                )
            )
        if quantize_dtype is not None:
            permuted, permuted_probs = _permute_quantized(
                tokens,
                row_id_map,
                bound,
                num_permuted,
                num_local_experts,
                pad_multiple,
                backend_probs,
                backend_stride,
                quantize_dtype,
                tokens_per_expert,
                fused_cast,
                delayed,
            )
        else:
            permuted, _, permuted_probs = moe_permute_impl(
                BackendType.TURBO,
                tokens,
                row_id_map,
                bound,
                num_permuted,
                num_local_experts,
                hidden_size,
                pad_multiple,
                None,
                backend_probs,
                0,
                False,
                backend_stride,
            )
        ctx.num_dispatched, ctx.hidden_size = num_dispatched, hidden_size
        ctx.num_local_experts, ctx.num_permuted = num_local_experts, num_permuted
        ctx.probs_topk_stride, ctx.tokens_dtype = probs_topk_stride, tokens.dtype
        ctx.save_for_backward(row_id_map, bound)
        ctx.mark_non_differentiable(row_id_map, tokens_per_expert, bound)
        return permuted, row_id_map, tokens_per_expert, bound, permuted_probs

    @staticmethod
    def backward(ctx, grad_permuted, _g_map, _g_tpe, _g_bound, grad_permuted_probs):
        row_id_map, bound = ctx.saved_tensors
        if grad_permuted is None:
            grad_permuted = torch.zeros(
                (ctx.num_permuted, ctx.hidden_size), dtype=ctx.tokens_dtype, device=row_id_map.device
            )
        grad_permuted = grad_permuted.contiguous()
        if grad_permuted_probs is not None:
            grad_permuted_probs = grad_permuted_probs.contiguous()
        grad_tokens, grad_probs = unpermute_rows(
            grad_permuted,
            row_id_map,
            bound,
            ctx.num_dispatched,
            ctx.num_local_experts,
            ctx.probs_topk_stride,
            grad_permuted_probs,
            ctx.probs_topk_stride if grad_permuted_probs is not None else 0,
        )
        return grad_tokens, None, grad_probs, None, None, None, None, None, None, None, None


class _RowBoundedUnpermute(torch.autograd.Function):
    """Turbo's ``_MoEUnpermute`` (TURBO backend, no probs) bounded by the received-row count, its
    backward's FP8 cast included."""

    @staticmethod
    def forward(
        ctx,
        permuted,
        row_id_map,
        bound,
        num_dispatched,
        num_local_experts,
        max_k,
        pad_multiple,
        grad_quantize_dtype,
        fused_cast,
        delayed,
    ):
        ctx.set_materialize_grads(False)
        hidden_size = int(permuted.shape[-1])
        out, _ = unpermute_rows(permuted, row_id_map, bound, num_dispatched, num_local_experts, max_k)
        ctx.num_dispatched, ctx.hidden_size = num_dispatched, hidden_size
        ctx.num_local_experts, ctx.num_permuted = num_local_experts, int(permuted.shape[0])
        ctx.pad_multiple, ctx.tokens_dtype = pad_multiple, permuted.dtype
        ctx.grad_quantize_dtype, ctx.fused_cast, ctx.delayed = grad_quantize_dtype, fused_cast, delayed
        ctx.save_for_backward(row_id_map, bound)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        row_id_map, bound = ctx.saved_tensors
        if grad_out is None:
            grad_out = torch.zeros(
                (ctx.num_dispatched, ctx.hidden_size), dtype=ctx.tokens_dtype, device=row_id_map.device
            )
        grad_out = grad_out.contiguous()
        if ctx.grad_quantize_dtype is not None:
            grad_permuted, _ = _permute_quantized(
                grad_out,
                row_id_map,
                bound,
                ctx.num_permuted,
                ctx.num_local_experts,
                ctx.pad_multiple,
                None,
                0,
                ctx.grad_quantize_dtype,
                None,
                ctx.fused_cast,
                ctx.delayed,
            )
        else:
            grad_permuted, _, _ = moe_permute_impl(
                BackendType.TURBO,
                grad_out,
                row_id_map,
                bound,
                ctx.num_permuted,
                ctx.num_local_experts,
                ctx.hidden_size,
                ctx.pad_multiple,
                None,
                None,
                0,
                False,
                0,
            )
        return grad_permuted, None, None, None, None, None, None, None, None, None


def row_bounded_permute(
    tokens: torch.Tensor,
    topk_indices: torch.Tensor,
    probs: torch.Tensor,
    *,
    num_local_experts: int,
    num_topk: int,
    pad_multiple: int,
    num_permuted_tokens: int,
    quantize_dtype: Optional[torch.dtype] = None,
    preprocessed: Optional[PermutePreprocess] = None,
    fused_cast: bool = False,
    delayed: Optional[Tuple[torch.Tensor, torch.Tensor, bool]] = None,
):
    """``turbo.ops.moe_permute(tokens, topk_indices=..., probs=..., probs_layout="topk",
    backend=BackendType.TURBO, quantize_dtype=...)`` with the FP8 cast bounded by the received rows.

    ``fused_cast``: cast to FP8 in the permute's load (``turbo_fused_permute_cast``), no FP8 staging copy.

    ``delayed``: ``(scale, amax_slots, current)`` for the FP8 cast (``turbo_fp8_delayed_scaling``): a held
    scale and the slots that record the routed tokens' abs-max, instead of Turbo's routed-amax pass; with
    ``current`` (no scale held yet) the current-scaling cast, its amax recorded. Needs ``fused_cast``.

    ``preprocessed``: ``permute_preprocess_ahead(topk_indices, ...)`` issued earlier; the permute then waits on
    its event for the row count instead of reading it with a sync of the current stream.

    Returns (permuted, row_id_map, tokens_per_expert, bound, permuted_probs); ``bound`` is the device
    count of received rows that ``row_bounded_unpermute`` takes."""
    return _RowBoundedPermute.apply(
        tokens,
        topk_indices,
        probs,
        num_local_experts,
        num_topk,
        pad_multiple,
        num_permuted_tokens,
        quantize_dtype,
        preprocessed,
        fused_cast,
        delayed,
    )


def row_bounded_unpermute(
    permuted: torch.Tensor,
    row_id_map: torch.Tensor,
    bound: torch.Tensor,
    *,
    restore_shape: torch.Size,
    num_local_experts: int,
    num_topk: int,
    pad_multiple: int,
    grad_quantize_dtype: Optional[torch.dtype] = None,
    fused_cast: bool = False,
    delayed: Optional[Tuple[torch.Tensor, torch.Tensor, bool]] = None,
) -> torch.Tensor:
    """``turbo.ops.moe_unpermute(permuted, row_id_map, restore_shape=..., backend=BackendType.TURBO,
    grad_quantize_dtype=...)[0]`` over the rows below ``bound``, its backward's FP8 cast included
    (``delayed``: as ``row_bounded_permute``'s, for that cast)."""
    assert len(restore_shape) == 2 and int(restore_shape[1]) == int(permuted.shape[-1])
    return _RowBoundedUnpermute.apply(
        permuted,
        row_id_map,
        bound,
        int(restore_shape[0]),
        num_local_experts,
        num_topk,
        pad_multiple,
        grad_quantize_dtype,
        fused_cast,
        delayed,
    )


__all__ = [
    "PermutePreprocess",
    "permute_cast_fp8_tensorwise",
    "permute_preprocess_ahead",
    "quantize_rows_fp8_tensorwise",
    "row_bounded_permute",
    "row_bounded_unpermute",
    "unpermute_rows",
]
