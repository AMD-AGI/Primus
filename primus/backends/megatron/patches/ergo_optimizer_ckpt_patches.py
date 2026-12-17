###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Ergo: optimizer checkpoints with fp32 parameters in a bf16 model (``model_type: ergo``).

Ergo keeps its embedding, norm weights, residual gates, router weight and per-expert norms
fp32 in a bf16 model, as Muse Spark keeps some of its own. Megatron's
``Float16OptimizerWithFloat16Params.sharded_state_dict`` numbers the optimizer state from
``float16_groups`` only, so with fp32 params in a group the ids shift and the save fails
("Optimizer shape ... does not match model shape ..."; seen on l4-checkpoint-roundtrip with the
non-distributed optimizer). ``ChainedOptimizer.load_state_dict`` also fails to load a
non-distributed optimizer checkpoint saved with another number of chained optimizers.

A third problem is Ergo's own: a param group can hold only fp32 params (the 1-D norm and gate
weights without weight decay), so its ``fp32_from_fp16_params`` list is empty. Dist checkpointing
stores that empty list in the common state, and a load in another layout (whose group has bf16
params) fails to merge it ("Cannot merge two lists with different lengths (0 and 17 ...)", seen on
l4-checkpoint-roundtrip, data parallel 2 -> EP 2). The Ergo state dict keys those lists by group
index (dicts merge across layouts) and ``load_state_dict`` turns them back into the list.

The first two fixes are Muse Spark's (``muse_spark_optimizer_ckpt_patches``): this module reuses its
functions and only selects Ergo models (the run's ``model_type`` and, each time the method runs,
an optimizer holding a parameter marked by ``ergo.norms.mark_fp32_params``). Any other model
calls upstream's method unchanged.
"""

from primus.backends.megatron.core.models.muse_spark.model_types import fail_fast
from primus.backends.megatron.patches.muse_spark_optimizer_ckpt_patches import (
    _MODEL_PARAM_GROUPS,
    fp16_optimizer_sharded_state_dict,
    relayout_chained_optimizer_state,
)
from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0

FP16_OPTIMIZER_PATCH = "megatron.ergo.fp16_optimizer_fp32_param_ckpt"
CHAINED_LOAD_PATCH = "megatron.ergo.chained_optimizer_relayout_load"
PATCHED_ATTR = "_primus_ergo"
# ergo.norms.ERGO_FP32_PARAM_ATTR (kept here: patch modules are imported before Megatron is on
# the path, so this module imports no model code)
ERGO_FP32_PARAM_ATTR = "is_ergo_fp32_param"


def has_ergo_fp32_param(params) -> bool:
    return any(getattr(p, ERGO_FP32_PARAM_ATTR, False) for p in params)


MAIN_PARAMS_KEY = "fp32_from_fp16_params"


def groups_by_index(groups):
    """``[[t, ...], [], [u]]`` -> ``{"0": [t, ...], "2": [u]}``: empty groups are left out, so no
    empty list reaches the common state (keys are strings, matched by the merge on load)."""
    return {str(i): list(g) for i, g in enumerate(groups) if len(g)}


def groups_as_list(groups, n):
    """The inverse of :func:`groups_by_index` for an optimizer with ``n`` groups (a group the
    checkpoint has no entry for is empty)."""
    return [list(groups.get(str(i), [])) for i in range(n)]


def is_ergo_model_type(ctx) -> bool:
    try:
        model_type = getattr(get_args(ctx), "model_type", None)
    except AssertionError:
        model_type = None
    if model_type is None:
        model_type = getattr(ctx.extra.get("backend_args"), "model_type", None)
    return model_type == "ergo"


def holds_ergo_params(optimizer) -> bool:
    members = getattr(optimizer, "chained_optimizers", None) or [optimizer]
    for opt in members:
        groups = [g for name in _MODEL_PARAM_GROUPS for g in (getattr(opt, name, None) or [])]
        inner = getattr(opt, "optimizer", None)
        groups += [g["params"] for g in (getattr(inner, "param_groups", None) or [])]
        if any(has_ergo_fp32_param(g) for g in groups):
            return True
    return False


@register_patch(
    FP16_OPTIMIZER_PATCH,
    backend="megatron",
    phase="before_train",
    description="Ergo: optimizer checkpoint ids in the optimizer's order (fp32 params in a bf16 model)",
    condition=is_ergo_model_type,
)
@fail_fast(FP16_OPTIMIZER_PATCH)
def patch_ergo_fp16_optimizer_ckpt(ctx: PatchContext):
    from megatron.core.optimizer import optimizer as opt_module

    cls = opt_module.Float16OptimizerWithFloat16Params
    orig = cls.sharded_state_dict
    if getattr(orig, PATCHED_ATTR, False):
        return

    def sharded_state_dict(self, model_sharded_state_dict, is_loading=False, metadata=None):
        if (
            getattr(self, "is_stub_optimizer", False)
            or not any(getattr(self, "fp32_from_fp32_groups", None) or [])
            or not holds_ergo_params(self)
        ):
            return orig(self, model_sharded_state_dict, is_loading, metadata)
        state_dict = fp16_optimizer_sharded_state_dict(self, model_sharded_state_dict, is_loading, metadata)
        state_dict[MAIN_PARAMS_KEY] = groups_by_index(state_dict[MAIN_PARAMS_KEY])
        return state_dict

    orig_load = cls.load_state_dict

    def load_state_dict(self, state_dict):
        if isinstance(state_dict, dict) and isinstance(state_dict.get(MAIN_PARAMS_KEY), dict):
            state_dict[MAIN_PARAMS_KEY] = groups_as_list(
                state_dict[MAIN_PARAMS_KEY], len(self.fp32_from_float16_groups)
            )
        return orig_load(self, state_dict)

    setattr(sharded_state_dict, PATCHED_ATTR, True)
    setattr(load_state_dict, PATCHED_ATTR, True)
    cls.sharded_state_dict = sharded_state_dict
    cls.load_state_dict = load_state_dict
    log_rank_0(f"[Patch:{FP16_OPTIMIZER_PATCH}] optimizer checkpoint ids follow the optimizer's param order")


@register_patch(
    CHAINED_LOAD_PATCH,
    backend="megatron",
    phase="before_train",
    description="Ergo: load a non-distributed optimizer checkpoint saved with another number of chained optimizers",
    condition=is_ergo_model_type,
)
@fail_fast(CHAINED_LOAD_PATCH)
def patch_ergo_chained_optimizer_load(ctx: PatchContext):
    from megatron.core.optimizer.optimizer import ChainedOptimizer

    orig = ChainedOptimizer.load_state_dict
    if getattr(orig, PATCHED_ATTR, False):
        return

    def load_state_dict(self, state_dict):
        parts = relayout_chained_optimizer_state(self, state_dict) if holds_ergo_params(self) else None
        if parts is None:
            return orig(self, state_dict)
        for optimizer, part in zip(self.chained_optimizers, parts, strict=True):
            optimizer.load_state_dict(part)
        if len(self.chained_optimizers) > 1:
            self._synchronize_steps()
        return None

    setattr(load_state_dict, PATCHED_ATTR, True)
    ChainedOptimizer.load_state_dict = load_state_dict
