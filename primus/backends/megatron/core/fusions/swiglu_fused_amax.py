###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""SwiGLU with probs and row mask whose kernels also publish the abs-max of what they store, for
``turbo_swiglu_fused_amax`` (docs/features/turbo_swiglu_fused_amax.md).

The two Triton kernels are Primus-Turbo's ``swiglu_with_mask_fwd_kernel`` / ``_bwd_kernel``
(primus_turbo/triton/activation/swiglu_kernel.py) with the same arithmetic, so the stored values are
bitwise Turbo's. In addition, each program keeps the running max of ``|v|`` over every BF16 value
``v`` it stores (after the rounding) and stores it as its own float32 partial ``amax[pid]``; the grid
stays within the quantize's 2048 partials, so there are no atomics and no buffer to zero. Turbo's
``quantize_fp8_tensorwise_pad_impl(..., amax_partials=amax)`` reduces the partials to the scale
instead of re-reading the tensor, so the FP8 bytes and the scale are those the experts' own quantize
produces (a max is exact and order-independent).

Launch: a persistent grid of 6 programs per CU for both kernels. The forward uses 4 warps and
``BLOCK_N = 1024``; the backward keeps Turbo's 16 warps and ``BLOCK_N`` (they set the summation
order of the ``probs`` gradient). These were the fastest measured on MI325X at [131k x 5760].

``swiglu_with_probs_fp8`` returns the SwiGLU output as a grouped tensorwise ``QuantizedTensor``
(e4m3 under the hybrid recipe), which fc2's FP8 grouped GEMM takes without quantizing it; its
backward returns the input gradient as a tensorwise ``QuantizedTensor`` in the recipe's gradient
dtype, which fc1's backward (``_FP8GroupedGemmTensorGradFunc``) takes as is.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

# The quantize's bound on amax partials (AMAX_MAX_BLOCKS in Turbo's quantization op).
AMAX_SLOTS = 2048
_K_ALIGN = 128  # the K pitch of Turbo's FP8 grouped-GEMM operands
_PROGRAMS_PER_CU = 6
_FWD_NUM_WARPS, _FWD_BLOCK_N = 4, 1024
_BWD_NUM_WARPS = 16  # Turbo's; with its BLOCK_N it fixes the probs gradient's summation order


@triton.jit(do_not_specialize=["num_tokens"])
def _swiglu_with_mask_fwd_amax_kernel(
    x_ptr,
    probs_ptr,
    row_mask_ptr,
    out_ptr,
    amax_ptr,
    num_tokens,
    stride_x_token,
    stride_probs_token,
    stride_out_token,
    clamp_limit,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_CLAMP: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)

    compute_type = tl.float32
    data_type = x_ptr.dtype.element_ty
    amax = tl.zeros([BLOCK_N], dtype=compute_type)

    for row in range(pid, num_tokens, num_programs):
        row_idx = row.to(tl.int64)
        if tl.load(row_mask_ptr + row_idx) != 0:
            probs = tl.load(probs_ptr + row_idx * stride_probs_token).to(compute_type)
            up_ptr = x_ptr + row_idx * stride_x_token
            down_ptr = up_ptr + HIDDEN_SIZE
            for col_start in tl.static_range(0, HIDDEN_SIZE, BLOCK_N):
                col_off = col_start + tl.arange(0, BLOCK_N)
                mask = col_off < HIDDEN_SIZE

                # masked lanes load 0, so their output is 0 and the abs-max needs no mask
                up = tl.load(up_ptr + col_off, mask=mask, other=0.0).to(compute_type)
                down = tl.load(down_ptr + col_off, mask=mask, other=0.0).to(compute_type)

                if HAS_CLAMP:
                    limit = clamp_limit.to(compute_type)
                    up = tl.minimum(up, limit)
                    down = tl.minimum(tl.maximum(down, -limit), limit)

                up = tl.fdiv(up, (1.0 + tl.exp(-up)))
                out = (up * down * probs).to(data_type)

                tl.store(out_ptr + row_idx * stride_out_token + col_off, out, mask=mask)
                amax = tl.maximum(amax, tl.abs(out.to(compute_type)))

    tl.store(amax_ptr + pid, tl.max(amax, axis=0))


@triton.jit(do_not_specialize=["num_tokens"])
def _swiglu_with_mask_bwd_amax_kernel(
    grad_out_ptr,
    x_ptr,
    probs_ptr,
    row_mask_ptr,
    grad_x_ptr,
    grad_probs_ptr,
    amax_ptr,
    num_tokens,
    stride_grad_out_token,
    stride_x_token,
    stride_probs_token,
    stride_grad_x_token,
    stride_grad_probs_token,
    clamp_limit,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_CLAMP: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)

    compute_type = tl.float32
    grad_x_data_type = grad_x_ptr.dtype.element_ty
    grad_probs_data_type = grad_probs_ptr.dtype.element_ty
    amax = tl.zeros([BLOCK_N], dtype=compute_type)

    for row in range(pid, num_tokens, num_programs):
        row_idx = row.to(tl.int64)
        grad_probs_acc = tl.zeros([BLOCK_N], dtype=compute_type)
        if tl.load(row_mask_ptr + row_idx) != 0:
            probs = tl.load(probs_ptr + row_idx * stride_probs_token).to(compute_type)
            up_ptr = x_ptr + row_idx * stride_x_token
            down_ptr = up_ptr + HIDDEN_SIZE
            grad_up_ptr = grad_x_ptr + row_idx * stride_grad_x_token
            grad_down_ptr = grad_up_ptr + HIDDEN_SIZE
            for col_start in tl.static_range(0, HIDDEN_SIZE, BLOCK_N):
                col_off = col_start + tl.arange(0, BLOCK_N)
                mask = col_off < HIDDEN_SIZE

                # masked lanes load 0, so both gradients are 0 there and the abs-max needs no mask
                up = tl.load(up_ptr + col_off, mask=mask, other=0.0).to(compute_type)
                down = tl.load(down_ptr + col_off, mask=mask, other=0.0).to(compute_type)

                if HAS_CLAMP:
                    limit = clamp_limit.to(compute_type)
                    up_kept = up <= limit
                    down_kept = (down >= -limit) & (down <= limit)
                    up = tl.minimum(up, limit)
                    down = tl.minimum(tl.maximum(down, -limit), limit)

                sigmoid = tl.sigmoid(up)
                silu = sigmoid * up

                grad_out = tl.load(
                    grad_out_ptr + row_idx * stride_grad_out_token + col_off, mask=mask, other=0.0
                ).to(compute_type)

                grad_probs_acc += grad_out * silu * down

                grad_out_with_probs = grad_out * probs
                grad_down = grad_out_with_probs * silu
                grad_silu = sigmoid * (1.0 + up * (1.0 - sigmoid))
                grad_up = grad_out_with_probs * (down * grad_silu)

                if HAS_CLAMP:
                    grad_up = tl.where(up_kept, grad_up, 0.0)
                    grad_down = tl.where(down_kept, grad_down, 0.0)

                grad_up = grad_up.to(grad_x_data_type)
                grad_down = grad_down.to(grad_x_data_type)
                tl.store(grad_up_ptr + col_off, grad_up, mask=mask)
                tl.store(grad_down_ptr + col_off, grad_down, mask=mask)
                amax = tl.maximum(amax, tl.abs(grad_up.to(compute_type)))
                amax = tl.maximum(amax, tl.abs(grad_down.to(compute_type)))

        tl.store(
            grad_probs_ptr + row_idx * stride_grad_probs_token,
            tl.sum(grad_probs_acc, dtype=compute_type).to(grad_probs_data_type),
        )

    tl.store(amax_ptr + pid, tl.max(amax, axis=0))


def _num_programs(device: torch.device) -> int:
    return min(AMAX_SLOTS, torch.cuda.get_device_properties(device).multi_processor_count * _PROGRAMS_PER_CU)


def _bwd_block_n(hidden_size: int) -> int:
    return min(2048, triton.next_power_of_2(hidden_size))  # Turbo's _with_mask_block_n


def swiglu_fwd_amax(x, probs, row_mask, clamp_limit: Optional[float] = None):
    """``(out [M, F] BF16, amax_partials fp32 [programs])``; ``out`` as Turbo's ``swiglu_fwd_with_probs``."""
    num_tokens, two_f = x.shape
    probs = probs.unsqueeze(-1)
    out = torch.empty(num_tokens, two_f // 2, dtype=x.dtype, device=x.device)
    grid = _num_programs(x.device)
    amax = torch.empty(grid, dtype=torch.float32, device=x.device)
    _swiglu_with_mask_fwd_amax_kernel[(grid,)](
        x,
        probs,
        row_mask,
        out,
        amax,
        num_tokens=num_tokens,
        stride_x_token=x.stride(0),
        stride_probs_token=probs.stride(0),
        stride_out_token=out.stride(0),
        clamp_limit=float(clamp_limit) if clamp_limit is not None else 0.0,
        HIDDEN_SIZE=two_f // 2,
        BLOCK_N=min(_FWD_BLOCK_N, triton.next_power_of_2(two_f // 2)),
        HAS_CLAMP=clamp_limit is not None,
        num_warps=_FWD_NUM_WARPS,
    )
    return out, amax


def swiglu_bwd_amax(grad_out, x, probs, row_mask, clamp_limit: Optional[float] = None):
    """``(grad_x [M, 2F] BF16, grad_probs, amax_partials)``; as Turbo's ``swiglu_bwd_with_probs``."""
    num_tokens, hidden_size = grad_out.shape
    grad_x = torch.empty_like(x)
    grad_probs = torch.empty_like(probs)
    grid = _num_programs(x.device)
    amax = torch.empty(grid, dtype=torch.float32, device=x.device)
    _swiglu_with_mask_bwd_amax_kernel[(grid,)](
        grad_out,
        x,
        probs,
        row_mask,
        grad_x,
        grad_probs,
        amax,
        num_tokens=num_tokens,
        stride_grad_out_token=grad_out.stride(0),
        stride_x_token=x.stride(0),
        stride_probs_token=probs.stride(0),
        stride_grad_x_token=grad_x.stride(0),
        stride_grad_probs_token=grad_probs.stride(0),
        clamp_limit=float(clamp_limit) if clamp_limit is not None else 0.0,
        HIDDEN_SIZE=hidden_size,
        BLOCK_N=_bwd_block_n(hidden_size),
        HAS_CLAMP=clamp_limit is not None,
        num_warps=_BWD_NUM_WARPS,
    )
    return grad_x, grad_probs, amax


def _cast(x, amax, dtype):
    from primus_turbo.pytorch.kernels.quantization.quantization_impl import (
        quantize_fp8_tensorwise_pad_impl,
    )

    return quantize_fp8_tensorwise_pad_impl(x, dtype, k_align=_K_ALIGN, amax_partials=amax)


class _SwiGLUWithProbsFP8(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, probs, row_mask, group_lens, clamp_limit, fwd_dtype, bwd_dtype):
        from primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_utils import (
            group_offs_from_lens,
        )

        from primus.backends.megatron.core.extensions.primus_turbo import (
            PrimusTurboQuantizedTensor,
            ScalingGranularity,
        )

        out, amax = swiglu_fwd_amax(x, probs, row_mask, clamp_limit)
        data, scale_inv = _cast(out, amax, fwd_dtype)
        group_offs = group_offs_from_lens(group_lens)
        ctx.save_for_backward(x, probs, row_mask)
        ctx.clamp_limit = clamp_limit
        ctx.bwd_dtype = bwd_dtype
        return PrimusTurboQuantizedTensor(
            data,
            scale_inv,
            shape=out.shape,
            orig_dtype=out.dtype,
            dest_dtype=fwd_dtype,
            granularity=ScalingGranularity.TENSORWISE,
            orig_group_lens=group_lens,
            orig_group_offs=group_offs,
            group_lens=group_lens,
            group_offs=group_offs,
            is_grouped_tensor=True,
            quantized_axis=-1,
        )

    @staticmethod
    def backward(ctx, grad_out):
        from primus.backends.megatron.core.extensions.primus_turbo import (
            _tensorwise_fp8,
        )

        x, probs, row_mask = ctx.saved_tensors
        grad_x, grad_probs, amax = swiglu_bwd_amax(grad_out.contiguous(), x, probs, row_mask, ctx.clamp_limit)
        data, scale_inv = _cast(grad_x, amax, ctx.bwd_dtype)
        grad_x = _tensorwise_fp8(data, scale_inv, x.shape[0], x.shape[1], x.dtype, ctx.bwd_dtype)
        return grad_x, grad_probs, None, None, None, None, None


def swiglu_fp8_dtypes():
    """(forward, gradient) FP8 dtypes of the Turbo tensorwise recipe in effect, or None."""
    from primus.backends.megatron.core.extensions.primus_turbo import (
        PrimusTurboLowPrecisionGlobalStateManager,
    )

    if not PrimusTurboLowPrecisionGlobalStateManager.is_turbo_fp8_enabled():
        return None
    quant_config = PrimusTurboLowPrecisionGlobalStateManager.get_turbo_quant_config()
    if not quant_config.current_scaling():
        return None
    from primus_turbo.pytorch.ops.utils import _get_fp8_dtype

    fmt = quant_config.data().format
    return _get_fp8_dtype(fmt, True), _get_fp8_dtype(fmt, False)


def swiglu_with_probs_fp8(x, probs, tokens_per_expert, clamp_limit, fwd_dtype, bwd_dtype):
    """``silu(min(gate, L)) * clamp(up, -L, L) * probs`` over the rows ``tokens_per_expert`` covers,
    as a grouped tensorwise FP8 ``QuantizedTensor``; the backward hands ``x`` a tensorwise FP8
    gradient. Same values, bytes and scales as Turbo's ``swiglu_with_probs`` followed by the
    experts' quantize."""
    import primus_turbo.pytorch as pt

    assert x.ndim == 2 and probs.ndim == 1 and probs.dtype == torch.float32
    row_mask = pt.ops.tokens_per_expert_to_mask(tokens_per_expert, x.shape[0])
    return _SwiGLUWithProbsFP8.apply(x, probs, row_mask, tokens_per_expert, clamp_limit, fwd_dtype, bwd_dtype)
