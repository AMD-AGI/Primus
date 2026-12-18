###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Run the fused expert wgrad accumulation of an older Primus-Turbo on its spill-free gfx950 launch.

Applies when ``turbo_grouped_gemm_wgrad_accum_fusion`` is on (null follows ``gradient_accumulation_fusion``) with
``use_turbo_grouped_gemm``, on gfx950, and only to a Primus-Turbo that does not have the launch itself (no
``_get_gg_bf16_vk_accum_launch`` in its Triton grouped-GEMM kernel module; Primus-Turbo #865 adds it). With a
Turbo that has it, nothing is patched.

Why: with the fusion on, Turbo's Triton variable-K wgrad adds each expert's weight gradient into the fp32
``main_grad`` (beta=1) on its overwrite tile, 256x256 on 8 warps. That tile has no registers left for the
read-modify-write of an fp32 output tile: on Triton 3.9 the kernel spills, and its epilogue runs after the K loop.
Alone it is still a little faster than the bf16 wgrad plus the separate ``main_grad.add_``; in training, where
RCCL kernels (pipeline sends and receives, gradient collectives) hold some CUs during the backward, its persistent
one-CTA-per-CU grid waits for them and the longer fused tile makes it slower than the separate path.

What the patch does: for a beta=1 call into an fp32 ``out`` on the whole GPU (no ``num_cu`` cap, no work
stealing), it launches the same kernel with a 128x128x64 tile on 4 warps, ``waves_per_eu=2``, and a persistent
grid of two CTAs per CU: no spills, and one CTA's epilogue overlaps the other's K loop. Each output element sums
its K terms in the same order, so ``main_grad`` is bit-identical. Every other call goes to Turbo unchanged, and
so does a call whose last output tile would be partial (``OUT_N % 128 != 0``): Turbo builds before Primus-Turbo
#644 store a partial last N tile onto the first columns.
"""

from __future__ import annotations

import functools

from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0

_PATCH_KEY = "primus_turbo.vk_wgrad_accum_launch"
# BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages, waves_per_eu; the grid is two CTAs per CU
_TWO_CTAS = (128, 128, 64, 4, 2, 2)


def _fusion_on(args) -> bool:
    if not getattr(args, "use_turbo_grouped_gemm", False):
        return False
    flag = getattr(args, "turbo_grouped_gemm_wgrad_accum_fusion", None)
    return bool(getattr(args, "gradient_accumulation_fusion", False) if flag is None else flag)


def _accum_launch(gk, orig, num_cus, is_gfx950):
    """``grouped_gemm_variable_k_triton_kernel`` of ``gk`` with beta=1 into fp32 on the two-CTA launch."""
    import torch
    from primus_turbo.triton.grouped_gemm.grouped_gemm_helper import NUM_XCDS
    from primus_turbo.triton.utils.triton_knobs_helper import scoped_amd_knobs

    @scoped_amd_knobs
    def _launch(lhs, rhs, group_offs, out):
        G = group_offs.shape[0] - 1
        OUT_M, OUT_N = lhs.shape[1], rhs.shape[1]
        num_sms = num_cus()
        avg_m_g = max(lhs.shape[0] // max(G, 1), 256)
        _, _, _, group_m, cache_a, cache_b, _, chunk_size = gk._get_gg_bf16_vk_config(
            OUT_M, OUT_N, avg_m_g, lhs.dtype, rhs.dtype, G, num_sms
        )
        bm, bn, bk, warps, stages, wpe = _TWO_CTAS
        grid = 2 * num_sms
        dummy_scale = torch.empty(1, device=lhs.device, dtype=torch.float32)
        gk._grouped_variable_k_gemm_kernel[(grid,)](
            lhs,
            rhs,
            out,
            dummy_scale,
            dummy_scale,
            group_offs,
            G,
            OUT_M,
            OUT_N,
            lhs.stride(0),
            rhs.stride(0),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            stride_lhs_n=lhs.stride(1),
            stride_rhs_n=rhs.stride(1),
            BLOCK_SIZE_M=bm,
            BLOCK_SIZE_N=bn,
            BLOCK_SIZE_K=bk,
            GROUP_SIZE_M=group_m,
            NUM_SMS=grid,
            NUM_XCDS=NUM_XCDS,
            CHUNK_SIZE=chunk_size,
            IS_FP8=False,
            CACHE_MODIFIER_A=cache_a,
            CACHE_MODIFIER_B=cache_b,
            BETA_IS_ONE=True,
            num_warps=warps,
            num_stages=stages,
            waves_per_eu=wpe,
            matrix_instr_nonkdim=16,
            kpack=1,
        )
        return out

    @functools.wraps(orig)
    def grouped_gemm_variable_k_triton_kernel(
        lhs, rhs, group_offs, *, num_cu=None, work_steal=False, **kwargs
    ):
        beta, out = kwargs.get("beta", 0.0), kwargs.get("out")
        whole_gpu = num_cu is None or num_cu <= 0 or num_cu >= num_cus()
        if (
            beta == 1.0
            and out is not None
            and out.dtype == torch.float32
            and tuple(out.shape) == (group_offs.shape[0] - 1, lhs.shape[1], rhs.shape[1])
            and lhs.shape[0] == rhs.shape[0]
            and rhs.shape[1] % _TWO_CTAS[1] == 0
            and not work_steal
            and whole_gpu
            and is_gfx950()
        ):
            return _launch(lhs, rhs, group_offs, out)
        return orig(lhs, rhs, group_offs, num_cu=num_cu, work_steal=work_steal, **kwargs)

    grouped_gemm_variable_k_triton_kernel._primus_accum_launch = True
    return grouped_gemm_variable_k_triton_kernel


@register_patch(
    _PATCH_KEY,
    backend="megatron",
    phase="before_train",
    description="Turbo's fused expert wgrad accumulation on the spill-free gfx950 launch (older Turbo builds)",
    condition=lambda ctx: _fusion_on(get_args(ctx)),
)
def patch_turbo_vk_wgrad_accum_launch(ctx: PatchContext) -> None:
    try:
        from primus_turbo.pytorch.core.utils import get_num_cus, is_gfx950
        from primus_turbo.pytorch.kernels.grouped_gemm import grouped_gemm_impl as impl
        from primus_turbo.triton.grouped_gemm import grouped_gemm_kernel as gk
    except ImportError as e:
        log_rank_0(f"[Patch:{_PATCH_KEY}] skipped: the Turbo Triton grouped GEMM does not import ({e!r})")
        return
    if hasattr(gk, "_get_gg_bf16_vk_accum_launch"):
        log_rank_0(f"[Patch:{_PATCH_KEY}] skipped: this Primus-Turbo launches the fused wgrad itself")
        return
    if not is_gfx950():
        log_rank_0(f"[Patch:{_PATCH_KEY}] skipped: not gfx950")
        return
    orig = gk.grouped_gemm_variable_k_triton_kernel
    if getattr(orig, "_primus_accum_launch", False):
        return
    patched = _accum_launch(gk, orig, get_num_cus, is_gfx950)
    gk.grouped_gemm_variable_k_triton_kernel = patched
    if getattr(impl, "grouped_gemm_variable_k_triton_kernel", None) is orig:
        impl.grouped_gemm_variable_k_triton_kernel = patched
    log_rank_0(
        f"[Patch:{_PATCH_KEY}] beta=1 variable-K wgrad into fp32 main_grad: "
        "128x128x64, 4 warps, waves_per_eu=2, two CTAs per CU"
    )
