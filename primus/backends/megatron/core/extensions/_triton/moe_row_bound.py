###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Row-bounded MoE permute / unpermute for the sync-free DeepEP path (turbo_sync_free_moe_stage 2).

With DeepEP's worst-case allocation the dispatched buffer holds the received rows first and empty
rows after them. Primus-Turbo's permute preprocessing counts the received rows on the device
(the received-row count, ``bound`` below) and its permute and routed amax stop there, but two passes still run over
the whole buffer: the FP8 tensorwise cast of the dispatched tokens (forward, and of the combine
gradient in backward) and the unpermute, whose output tail rows it writes as zeros. These functions
bound both by that device count, so nothing is read on the host: a Triton FP8 cast and a Triton unpermute
whose grids stop at the count, around Turbo's own preprocessing, routed amax and permute kernels. Values are
bit-identical to Turbo's ``moe_permute`` / ``moe_unpermute`` (TURBO backend) on the received rows.

Rows at or past the bound are left unwritten in the FP8 cast (permute never reads them) and in the
unpermuted output (DeepEP's combine sends back only received rows).
"""

from __future__ import annotations

from typing import Optional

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
# Launch configs tuned on MI355X at GPT-OSS-120B shapes (H 2880, top-k 4); re-tune for other shapes.
_CAST_BLOCK_M, _CAST_BLOCK_K, _CAST_WARPS = 8, 2048, 2
_UNPERM_BLOCK_T, _UNPERM_BLOCK_H, _UNPERM_WARPS = 8, 512, 2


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
            # TOPK_P: TOPK rounded up to a power of two (tl.arange needs one); the padding is not stored
            j = tl.arange(0, TOPK_P)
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


def quantize_rows_fp8_tensorwise(
    x: torch.Tensor,
    bound: torch.Tensor,
    amax_partials: torch.Tensor,
    dtype: torch.dtype,
    block_m: int = _CAST_BLOCK_M,
    block_k: int = _CAST_BLOCK_K,
    num_warps: int = _CAST_WARPS,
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
        amax_partials,
        n_partials,
        scale,
        scale_inv,
        FP8_MAX=fp8_max,
        BLOCK=max(1, triton.next_power_of_2(n_partials)),
    )
    if m > 0:
        grid = (triton.cdiv(m, block_m), triton.cdiv(kp, block_k))
        _cast_rows_kernel[grid](
            x,
            out,
            scale,
            bound,
            h,
            kp,
            FP8_MAX=fp8_max,
            BLOCK_M=block_m,
            BLOCK_K=block_k,
            num_warps=num_warps,
        )
    return out, scale_inv


def unpermute_rows(
    permuted: torch.Tensor,
    row_id_map: torch.Tensor,
    bound: torch.Tensor,
    num_rows: int,
    num_local_experts: int,
    max_k: int,
    permuted_probs: Optional[torch.Tensor] = None,
    probs_topk_stride: int = 0,
    block_t: int = _UNPERM_BLOCK_T,
    block_h: int = _UNPERM_BLOCK_H,
    num_warps: int = _UNPERM_WARPS,
):
    """Turbo's TURBO-backend unpermute (``moe_unpermute_impl``, no merging probs) over the rows below the
    device count ``bound``; the output's rows from ``bound`` on are left unwritten, and the probs output,
    when returned, is zero past ``bound``. ``max_k`` bounds a token's destinations (the top-k it was
    dispatched with).

    The unwritten rows are never read: in forward the output goes to DeepEP's combine, and in backward
    (as the token gradient) to DeepEP's dispatch backward, which is a combine; DeepEP's combine sends
    only the received rows of each source rank (its sender loops over ``rank_prefix_matrix`` /
    ``channel_prefix_matrix``, whose total is the received count). Writing them would cost a pass over
    the worst-case buffer, the time this bounding saves."""
    permuted = permuted.contiguous()
    h = int(permuted.shape[-1])
    out = torch.empty((num_rows, h), dtype=permuted.dtype, device=permuted.device)
    has_probs = permuted_probs is not None
    pout = None
    if has_probs:
        assert probs_topk_stride > 0, "row-bounded unpermute returns top-k probs only"
        permuted_probs = permuted_probs.contiguous()
        # zeros, as Turbo's: the probs gradient is small, and rows past ``bound`` then read as no routing
        pout = torch.zeros((num_rows, probs_topk_stride), dtype=permuted_probs.dtype, device=permuted.device)
    if num_rows > 0 and permuted.shape[0] > 0:
        grid = (triton.cdiv(num_rows, block_t), triton.cdiv(h, block_h))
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
    elif num_rows > 0:
        # No permuted rows means no token was routed here, so nothing is received either; zeros, as
        # Turbo's, rather than an unwritten buffer (this case does not occur on the measured path).
        out.zero_()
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
):
    """Turbo's ``_permute_quantized_tensorwise`` with the cast bounded by ``bound``."""
    hidden_size = int(tokens.shape[-1])
    partials = moe_permute_routed_amax_impl(tokens, row_id_map, bound, num_local_experts)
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
    the dispatch was issued on: in combined 1F1B, the communication stream), copies its padded per-expert counts
    to pinned host memory and records an event. ``take`` waits on the host for that event only and sums the
    counts, so the host waits for the dispatch, not for the work queued on the compute stream after it; Turbo's
    preprocess reads the same sum with ``.item()``, a sync of the compute stream."""

    def __init__(self, topk_indices, num_local_experts, num_topk, pad_multiple, probs_topk_stride):
        self.stream = torch.cuda.current_stream()
        self.topk_indices = topk_indices
        self.args = (num_local_experts, num_topk, pad_multiple, probs_topk_stride)
        self.row_id_map, self.tokens_per_expert, _, self.num_received = (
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
        """(row_id_map, tokens_per_expert, num_received, num_permuted) for the current stream."""
        assert topk_indices is self.topk_indices, "preprocessed for another permute"
        assert (num_local_experts, num_topk, pad_multiple, probs_topk_stride) == self.args
        self.ready.synchronize()
        stream = torch.cuda.current_stream()
        if stream != self.stream:
            stream.wait_event(self.ready)
            for t in (self.row_id_map, self.tokens_per_expert, self.num_received):
                t.record_stream(stream)
        return self.row_id_map, self.tokens_per_expert, self.num_received, int(self.host_counts.sum())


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
    ):
        ctx.set_materialize_grads(False)
        num_rows, hidden_size = int(tokens.shape[0]), int(tokens.shape[-1])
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
                    num_rows,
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
        ctx.num_rows, ctx.hidden_size = num_rows, hidden_size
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
            ctx.num_rows,
            ctx.num_local_experts,
            ctx.probs_topk_stride,
            grad_permuted_probs,
            ctx.probs_topk_stride if grad_permuted_probs is not None else 0,
        )
        return grad_tokens, None, grad_probs, None, None, None, None, None, None


class _RowBoundedUnpermute(torch.autograd.Function):
    """Turbo's ``_MoEUnpermute`` (TURBO backend, no probs) bounded by the received-row count, its
    backward's FP8 cast included."""

    @staticmethod
    def forward(
        ctx,
        permuted,
        row_id_map,
        bound,
        num_rows,
        num_local_experts,
        max_k,
        pad_multiple,
        grad_quantize_dtype,
    ):
        ctx.set_materialize_grads(False)
        hidden_size = int(permuted.shape[-1])
        out, _ = unpermute_rows(permuted, row_id_map, bound, num_rows, num_local_experts, max_k)
        ctx.num_rows, ctx.hidden_size = num_rows, hidden_size
        ctx.num_local_experts, ctx.num_permuted = num_local_experts, int(permuted.shape[0])
        ctx.pad_multiple, ctx.tokens_dtype = pad_multiple, permuted.dtype
        ctx.grad_quantize_dtype = grad_quantize_dtype
        ctx.save_for_backward(row_id_map, bound)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        row_id_map, bound = ctx.saved_tensors
        if grad_out is None:
            grad_out = torch.zeros(
                (ctx.num_rows, ctx.hidden_size), dtype=ctx.tokens_dtype, device=row_id_map.device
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
        return grad_permuted, None, None, None, None, None, None, None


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
):
    """``turbo.ops.moe_permute(tokens, topk_indices=..., probs=..., probs_layout="topk",
    backend=BackendType.TURBO, quantize_dtype=...)`` with the FP8 cast bounded by the received rows.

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
) -> torch.Tensor:
    """``turbo.ops.moe_unpermute(permuted, row_id_map, restore_shape=..., backend=BackendType.TURBO,
    grad_quantize_dtype=...)[0]`` over the rows below ``bound``, its backward's FP8 cast included."""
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
    )


__all__ = [
    "PermutePreprocess",
    "permute_preprocess_ahead",
    "quantize_rows_fp8_tensorwise",
    "row_bounded_permute",
    "row_bounded_unpermute",
    "unpermute_rows",
]
