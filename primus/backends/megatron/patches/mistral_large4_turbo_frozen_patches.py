###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Mistral Large 4 (``model_type: mistral_large4``): frozen weights on Primus-Turbo's FP8 weight cache.

Fine-tuning this model freezes the routed experts (``freeze_routed_experts``: ``requires_grad=False``,
so Megatron's DDP gives them no ``main_grad``). With Primus-Turbo FP8 (or FP4) and more than one
microbatch, the Turbo linears cache the quantized weight and wrap it in ``_bridge_weight_grad``, whose
backward asserts ``weight.main_grad``, so without this patch the first backward fails with
"weight.main_grad should be set before backward pass". A frozen weight has no gradient to bridge,
so this patch returns the quantized buffer unwrapped for it, and keeps the fused wgrad accumulation
off for it. Trainable weights take Turbo's path unchanged. Only for this model.

BF16 runs with frozen routed experts need the same: with grouped wgrad fusion on
(``turbo_grouped_gemm_wgrad_accum_fusion: true``, or ``gradient_accumulation_fusion: true`` with
it null), Turbo's grouped GEMM reads ``weights.main_grad`` of the frozen experts and fails with an
AttributeError. The patch is therefore installed for any Turbo run of this model that sets
``freeze_routed_experts`` (BF16, FP8 or FP4): the fused accumulation is off for the frozen weights,
so ``main_grad`` is never read. A run that trains every expert has no frozen weight on these paths
and is not patched.
"""

import functools

from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
    is_mistral_large4_args,
    turbo_enabled,
)
from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.flag_utils import config_flag
from primus.core.utils.module_utils import log_rank_0, warning_rank_0

_MARK = "_primus_mistral_large4_frozen_weight_skip"
_TURBO_FROZEN_PATCH_ID = "megatron.mistral_large4.turbo_frozen_weights"
_TAG = f"[Patch:{_TURBO_FROZEN_PATCH_ID}]"


def skip_frozen_bridge(bridge):
    """``bridge`` (``_bridge_weight_grad``) that returns ``(x, weight_buffer)`` for a frozen weight."""
    if getattr(bridge, _MARK, False):
        return bridge

    @functools.wraps(bridge)
    def wrapper(x, weight, weight_buffer, *args, **kwargs):
        if not weight.requires_grad:
            return x, weight_buffer
        return bridge(x, weight, weight_buffer, *args, **kwargs)

    setattr(wrapper, _MARK, True)
    return wrapper


def skip_frozen_fuse_pattern(resolve):
    """``resolve`` (``_fuse_wgrad_accum_pattern``) that gives None (no fused accumulation) for a frozen weight."""
    if getattr(resolve, _MARK, False):
        return resolve

    @functools.wraps(resolve)
    def wrapper(config, weight, *args, **kwargs):
        if not weight.requires_grad:
            return None
        return resolve(config, weight, *args, **kwargs)

    setattr(wrapper, _MARK, True)
    return wrapper


_TARGETS = (
    ("_bridge_weight_grad", skip_frozen_bridge),
    ("_fuse_wgrad_accum_pattern", skip_frozen_fuse_pattern),
)


def _wants_turbo_frozen_weights_patch(ctx: PatchContext) -> bool:
    """This model's run (its Primus ``model_type``) with Primus-Turbo enabled and installed
    (``turbo_enabled``) that freezes the routed experts (``freeze_routed_experts``): the only
    frozen weights that reach Turbo's linears. In FP8 / FP4 the Turbo weight cache would bridge
    their wgrad, and in BF16 too the fused wgrad accumulation would read their ``main_grad``. A run
    that trains every expert (any precision), or a non-Turbo run, is untouched: no frozen weight
    reaches the wrapped functions, so they would add only a per-GEMM check."""
    args = get_args(ctx)
    if not (is_mistral_large4_args(args) and turbo_enabled(args)):
        return False
    return config_flag(args, "freeze_routed_experts", False)


@register_patch(
    _TURBO_FROZEN_PATCH_ID,
    backend="megatron",
    phase="before_train",
    description="Mistral Large 4: frozen weights skip Primus-Turbo's wgrad bridge (FP8/FP4 weight cache) "
    "and fused wgrad accumulation (BF16 too): frozen routed experts have no main_grad",
    condition=_wants_turbo_frozen_weights_patch,
)
def patch_mistral_large4_turbo_frozen_weights(ctx: PatchContext):
    # the condition has found primus_turbo (turbo_enabled): an import failure of the extension here is
    # a broken extension or dependency. With freeze_routed_experts (the condition's case) it is raised
    # with its cause (else the frozen experts would fail later in the first backward with Turbo's less
    # clear 'main_grad' assertion); a direct call without it gets a warning, as wrap_turbo_targets does
    required = config_flag(get_args(ctx), "freeze_routed_experts", False)
    try:
        import primus.backends.megatron.core.extensions.primus_turbo as turbo
    except ImportError as exc:
        if required:
            raise ImportError(
                f"{_TAG} Primus-Turbo is enabled and installed but its Primus extension fails to import "
                f"({exc}); frozen routed experts (freeze_routed_experts) cannot run on its grouped GEMM"
            ) from exc
        warning_rank_0(
            f"{_TAG} Primus-Turbo is enabled and installed but its Primus extension fails to import ({exc}); "
            "its wgrad bridge is not patched (no weight is frozen in this run)"
        )
        return []
    return wrap_turbo_targets(turbo, required=required)


def wrap_turbo_targets(turbo, required: bool = False):
    """Wrap each of ``_TARGETS`` in ``turbo``; return the names wrapped. A missing name (Primus-Turbo renamed
    or removed it) is never reported as patched. With ``required`` (a run that freezes the routed experts,
    ``freeze_routed_experts``) any missing name raises RuntimeError before anything is wrapped: the frozen
    experts would otherwise fail later in the first backward with Turbo's 'main_grad' assertion. Without it
    the names are warned about (no frozen weight reaches them)."""
    missing = [name for name, _ in _TARGETS if getattr(turbo, name, None) is None]
    if required and missing:
        raise RuntimeError(
            f"{_TAG} freeze_routed_experts with Primus-Turbo needs "
            f"{', '.join(missing)} in {getattr(turbo, '__name__', turbo)}, which this Primus-Turbo extension lacks"
        )
    wrapped = []
    for name, wrap in _TARGETS:
        if name in missing:
            continue
        setattr(turbo, name, wrap(getattr(turbo, name)))
        wrapped.append(name)
    if missing:
        # not a frozen-experts run (that raised above): no frozen weight reaches these names
        warning_rank_0(
            f"{_TAG} not found in "
            f"{getattr(turbo, '__name__', turbo)}: {', '.join(missing)}; not wrapped. Only a run with "
            "freeze_routed_experts needs them, and that run refuses to start without them"
        )
    if wrapped:
        log_rank_0(f"{_TAG} frozen weights skip {', '.join(wrapped)}")
    return wrapped
