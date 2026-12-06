###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Memory-bound kernel fusions for dense GQA models (Llama 3.x), each behind its own env gate.

``PRIMUS_QKV_ROPE_BSHD=1`` (needs ``fused_single_qkv_rope: true``): Megatron's unsplit-QKV RoPE path
calls ``qkv_rope_bshd`` instead of TE's ``apply_fused_qkv_rotary_pos_emb``: one kernel reads
``mixed_qkv`` and writes rotated q / k and v in bshd-contiguous storage (sbhd views), so the attention
wrapper's sbhd -> bshd ``.contiguous()`` copies vanish; one kernel writes d(mixed_qkv) in the backward
(no RoPE backward kernels, no ``torch.cat``).

``PRIMUS_TRITON_SWIGLU=1``: ``SwiGLUFunction`` (bias-free SwiGLU) runs 2-D tiled Triton kernels with the
same fp32 expressions as Megatron's Inductor ``swiglu`` / ``swiglu_back``.
"""

import os

from primus.core.patches import PatchContext, register_patch
from primus.core.utils.module_utils import log_rank_0


@register_patch(
    "megatron.llama_mem.qkv_rope_bshd",
    backend="megatron",
    phase="before_train",
    description="Fused QKV split + RoPE + bshd relayout (fwd and bwd) for the unsplit-QKV RoPE path",
    condition=lambda ctx: os.getenv("PRIMUS_QKV_ROPE_BSHD", "0") == "1",
)
def patch_qkv_rope_bshd(ctx: PatchContext):
    import megatron.core.transformer.attention as attention_module

    from primus.backends.megatron.core.fusions.qkv_rope_bshd import qkv_rope_bshd

    attention_module.apply_fused_qkv_rotary_pos_emb = qkv_rope_bshd
    attention_module.HAVE_FUSED_QKV_ROPE = True
    log_rank_0("[Patch:megatron.llama_mem.qkv_rope_bshd] apply_fused_qkv_rotary_pos_emb -> qkv_rope_bshd")


@register_patch(
    "megatron.llama_mem.triton_swiglu",
    backend="megatron",
    phase="before_train",
    description="Tiled Triton SwiGLU forward / backward in SwiGLUFunction",
    condition=lambda ctx: os.getenv("PRIMUS_TRITON_SWIGLU", "0") == "1",
)
def patch_triton_swiglu(ctx: PatchContext):
    from megatron.core.fusions.fused_bias_swiglu import SwiGLUFunction

    from primus.backends.megatron.core.fusions.swiglu_triton import swiglu_bwd, swiglu_fwd

    orig_forward, orig_backward = SwiGLUFunction.forward, SwiGLUFunction.backward

    @staticmethod
    def forward(ctx, input, fp8_input_store, cpu_offload_input):
        if fp8_input_store or not input.is_contiguous():
            ctx.fallback = True
            return orig_forward(ctx, input, fp8_input_store, cpu_offload_input)
        ctx.fallback = False
        if cpu_offload_input:
            input.activation_offloading = True
        ctx.save_for_backward(input)
        ctx.ori_input_dtype = input.dtype
        ctx.fp8_input_store = False
        return swiglu_fwd(input)

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.fallback:
            return orig_backward(ctx, grad_output)
        (input,) = ctx.saved_tensors
        return swiglu_bwd(grad_output, input), None, None

    SwiGLUFunction.forward = forward
    SwiGLUFunction.backward = backward
    log_rank_0("[Patch:megatron.llama_mem.triton_swiglu] SwiGLUFunction -> tiled Triton kernels")


@register_patch(
    "megatron.llama_mem.triton_rmsnorm",
    backend="megatron",
    phase="before_train",
    description="Bandwidth-bound Triton RMSNorm fwd / bwd inside TE LayerNormLinear / LayerNormMLP",
    condition=lambda ctx: os.getenv("PRIMUS_TRITON_RMSNORM", "0") == "1",
)
def patch_triton_rmsnorm(ctx: PatchContext):
    import transformer_engine.pytorch.module._common as te_common
    import transformer_engine.pytorch.module.layernorm_linear as te_lnl
    import transformer_engine_torch as tex

    from primus.backends.megatron.core.fusions import rmsnorm_triton as R

    R._fallback_fwd = tex.rmsnorm_fwd
    R._fallback_bwd = tex.rmsnorm_bwd
    # TE routes RMSNorm through its *_triton names when NVTE_USE_RMSNORM_TRITON=1 (read at call time)
    os.environ["NVTE_USE_RMSNORM_TRITON"] = "1"
    te_common.te_rmsnorm_fwd_triton = R.te_rmsnorm_fwd
    te_lnl.te_rmsnorm_bwd_triton = R.te_rmsnorm_bwd
    try:
        import transformer_engine.pytorch.module.layernorm_mlp as te_lnm

        if hasattr(te_lnm, "te_rmsnorm_bwd_triton"):
            te_lnm.te_rmsnorm_bwd_triton = R.te_rmsnorm_bwd
        if hasattr(te_lnm, "te_rmsnorm_fwd_triton"):
            te_lnm.te_rmsnorm_fwd_triton = R.te_rmsnorm_fwd
    except ImportError:
        pass
    log_rank_0("[Patch:megatron.llama_mem.triton_rmsnorm] TE RMSNorm fwd / bwd -> Triton (BF16, no quantizer)")


@register_patch(
    "megatron.llama_mem.triton_weighted_swiglu",
    backend="megatron",
    phase="before_train",
    description="Tiled Triton weighted SwiGLU (MoE experts, probs on the activation) forward / backward",
    condition=lambda ctx: os.getenv("PRIMUS_TRITON_WSWIGLU", "0") == "1",
)
def patch_triton_weighted_swiglu(ctx: PatchContext):
    from megatron.core.fusions.fused_bias_swiglu import WeightedSwiGLUFunction

    from primus.backends.megatron.core.fusions.swiglu_triton import (
        weighted_swiglu_bwd,
        weighted_swiglu_fwd,
    )

    orig_forward, orig_backward = WeightedSwiGLUFunction.forward, WeightedSwiGLUFunction.backward

    @staticmethod
    def forward(ctx, input, weights, fp8_input_store, *extra):
        if fp8_input_store or not input.is_contiguous() or input.dim() != 2 or weights.numel() != input.shape[0]:
            ctx.fallback = True
            return orig_forward(ctx, input, weights, fp8_input_store, *extra)
        ctx.fallback = False
        ctx.n_extra = len(extra)
        ctx.save_for_backward(input, weights)
        ctx.ori_input_dtype = input.dtype
        ctx.fp8_input_store = False
        return weighted_swiglu_fwd(input, weights)

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.fallback:
            return orig_backward(ctx, grad_output)
        input, weights = ctx.saved_tensors
        dy, dw = weighted_swiglu_bwd(grad_output, input, weights)
        return (dy, dw, None) + (None,) * ctx.n_extra

    WeightedSwiGLUFunction.forward = forward
    WeightedSwiGLUFunction.backward = backward
    log_rank_0("[Patch:megatron.llama_mem.triton_weighted_swiglu] WeightedSwiGLUFunction -> tiled Triton kernels")
