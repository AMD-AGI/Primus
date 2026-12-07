###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Host-overhead cuts at the step boundary (``PRIMUS_FUSED_ADAM_FASTSTEP=1``, ossother).

``finalize_model_grads.reset_model_temporary_tensors`` walks every module of the model once per step (~3 ms of host
time for GPT-OSS 20B, during which the GPU idles). The modules it acts on are fixed after the first step, so the list
of (module, actions) is computed once and replayed.
"""

import os

from primus.core.patches import PatchContext, register_patch
from primus.core.utils.module_utils import log_rank_0


@register_patch(
    "megatron.ossother.reset_tmp_cache",
    backend="megatron",
    phase="before_train",
    description="Cache the module walk of reset_model_temporary_tensors",
    condition=lambda ctx: os.getenv("PRIMUS_FUSED_ADAM_FASTSTEP", "0") == "1",
)
def patch_reset_tmp_cache(ctx: PatchContext):
    if os.getenv("PRIMUS_FASTSTEP_RESET_FIX", "0") == "1":
        # `from megatron.core.distributed import finalize_model_grads` yields the function of that name (re-exported
        # by the package), not the module, so without this the patch fails at install and the module walk keeps
        # running uncached every step (~1.5-3 ms of GPU idle at the step boundary).
        import importlib

        fmg = importlib.import_module("megatron.core.distributed.finalize_model_grads")
    else:
        from megatron.core.distributed import finalize_model_grads as fmg

    get_attr_wrapped_model = fmg.get_attr_wrapped_model
    orig = fmg.reset_model_temporary_tensors
    cache = {}

    def reset_model_temporary_tensors(config, model):
        key = tuple(id(m) for m in model)
        acts = cache.get(key)
        if acts is None:
            glob = (
                config.moe_router_load_balancing_type == "global_aux_loss"
                or "global_aux_loss" in config.moe_router_load_balancing_type
            )
            acts = []
            for model_chunk in model:
                for module in get_attr_wrapped_model(model_chunk, "modules")():
                    a = (
                        bool(config.moe_router_enable_expert_bias and hasattr(module, "expert_bias")),
                        bool(glob and hasattr(module, "reset_global_aux_loss_tracker")),
                        getattr(module, "qb_beta_accum", None) is not None,
                    )
                    if any(a):
                        acts.append((module, a))
            cache[key] = acts
            log_rank_0(f"[Patch:megatron.ossother.reset_tmp_cache] {len(acts)} modules need a per-step reset")
        for module, (bias, aux, qb) in acts:
            if bias:
                module.local_tokens_per_expert.zero_()
            if aux:
                module.reset_global_aux_loss_tracker()
            if qb:
                module.qb_beta_accum.zero_()
                module.qb_beta_count.zero_()

    reset_model_temporary_tensors.__wrapped__ = orig
    fmg.reset_model_temporary_tensors = reset_model_temporary_tensors
    log_rank_0("[Patch:megatron.ossother.reset_tmp_cache] reset_model_temporary_tensors -> cached module list")
