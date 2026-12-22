###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Mistral Large 4 (``model_type: mistral_large4``): frozen weights on Primus-Turbo's FP8 weight cache.

Fine-tuning this model freezes the routed experts (``freeze_routed_experts``: ``requires_grad=False``,
so Megatron's DDP gives them no ``main_grad``). With Primus-Turbo FP8 (or FP4) and more than one
microbatch, the Turbo linears cache the quantized weight and wrap it in ``_bridge_weight_grad``, whose
backward asserts ``weight.main_grad``: training stopped in the first backward
("weight.main_grad should be set before backward pass"). A frozen weight has no gradient to bridge,
so this patch returns the quantized buffer unwrapped for it, and keeps the fused wgrad accumulation
off for it. Trainable weights take Turbo's path unchanged. Only for this model.
"""

import functools

from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
    MODEL_TYPE,
    precision_format_set,
    turbo_enabled,
)
from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.flag_utils import config_flag
from primus.core.utils.module_utils import log_rank_0, warning_rank_0

_MARK = "_primus_mistral_large4_frozen_weight_skip"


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
    (``turbo_enabled``) and a low-precision run (``fp8`` or ``fp4`` set): the Turbo weight cache
    whose wgrad bridge this patch changes is used only then. A BF16 or non-Turbo run is untouched."""
    args = get_args(ctx)
    return (
        getattr(args, "model_type", None) == MODEL_TYPE
        and turbo_enabled(args)
        and (
            precision_format_set(getattr(args, "fp8", None))
            or precision_format_set(getattr(args, "fp4", None))
        )
    )


@register_patch(
    "megatron.mistral_large4.turbo_frozen_weights",
    backend="megatron",
    phase="before_train",
    description="Mistral Large 4: Primus-Turbo FP8/FP4 weight cache skips the wgrad bridge of frozen "
    "weights (frozen routed experts have no main_grad)",
    condition=_wants_turbo_frozen_weights_patch,
)
def patch_mistral_large4_turbo_frozen_weights(ctx: PatchContext):
    # the condition has found primus_turbo (turbo_enabled): an import failure of the extension here is
    # a broken extension or dependency, raised with its cause (else the frozen experts would fail
    # later in the first backward with Turbo's less clear 'main_grad' assertion)
    try:
        import primus.backends.megatron.core.extensions.primus_turbo as turbo
    except ImportError as exc:
        raise ImportError(
            "[Patch:megatron.mistral_large4.turbo_frozen_weights] Primus-Turbo is enabled and installed but "
            f"its Primus extension fails to import ({exc}); frozen routed experts cannot run on its FP8 path"
        ) from exc
    return wrap_turbo_targets(turbo, required=config_flag(get_args(ctx), "freeze_routed_experts", False))


def wrap_turbo_targets(turbo, required: bool = False):
    """Wrap each of ``_TARGETS`` in ``turbo``; return the names wrapped. A missing name (Primus-Turbo renamed
    or removed it) is never reported as patched. With ``required`` (a run that freezes the routed experts,
    ``freeze_routed_experts``) any missing name raises RuntimeError before anything is wrapped: the frozen
    experts would otherwise fail later in the first backward with Turbo's 'main_grad' assertion. Without it
    the names are warned about (no frozen weight reaches them)."""
    missing = [name for name, _ in _TARGETS if getattr(turbo, name, None) is None]
    if required and missing:
        raise RuntimeError(
            "[Patch:megatron.mistral_large4.turbo_frozen_weights] freeze_routed_experts with Turbo FP8/FP4 needs "
            f"{', '.join(missing)} in {getattr(turbo, '__name__', turbo)}, which this Primus-Turbo extension lacks"
        )
    wrapped, missing = [], []
    for name, wrap in _TARGETS:
        fn = getattr(turbo, name, None)
        if fn is None:
            missing.append(name)
            continue
        setattr(turbo, name, wrap(fn))
        wrapped.append(name)
    if missing:
        warning_rank_0(
            "[Patch:megatron.mistral_large4.turbo_frozen_weights] not found in "
            f"{getattr(turbo, '__name__', turbo)}: {', '.join(missing)}; frozen weights (freeze_routed_experts) "
            "with Turbo FP8/FP4 may fail in backward ('weight.main_grad should be set')"
        )
    if wrapped:
        log_rank_0(
            f"[Patch:megatron.mistral_large4.turbo_frozen_weights] frozen weights skip {', '.join(wrapped)}"
        )
    return wrapped
