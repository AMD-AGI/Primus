###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Primus Turbo MoE Dispatcher Patches

Patches for replacing MoE token dispatcher with PrimusTurbo DeepEP implementation.
"""

import functools

from primus.backends.megatron.patches.turbo.utils import is_primus_turbo_can_patch
from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0


def _is_turbo_deepep_can_patch(ctx: PatchContext) -> bool:
    """
    Check if PrimusTurbo DeepEP MoE dispatcher is enabled.

    Requires:
      - primus_turbo package is installed
      - enable_primus_turbo == True
      - use_turbo_deepep == True
    """
    args = get_args(ctx)
    use_turbo_deepep = bool(getattr(args, "use_turbo_deepep", False))

    return use_turbo_deepep and is_primus_turbo_can_patch(ctx)


@register_patch(
    "megatron.turbo.moe_dispatcher",
    backend="megatron",
    phase="before_train",
    description="Replace MoE token dispatcher with PrimusTurbo DeepEP implementation",
    condition=_is_turbo_deepep_can_patch,
)
def patch_moe_dispatcher(ctx: PatchContext):
    """
    Patch MoE token dispatcher to use PrimusTurbo DeepEP implementation.

    This replaces MoEFlexTokenDispatcher with PrimusTurboDeepEPTokenDispatcher
    and automatically enables moe_enable_deepep and sets moe_token_dispatcher_type to 'flex'.
    """
    from megatron.core.transformer.moe import moe_layer, token_dispatcher

    from primus.backends.megatron.core.extensions.primus_turbo import (
        PrimusTurboDeepEPTokenDispatcher,
    )

    log_rank_0("[Patch:megatron.turbo.moe_dispatcher] Patching MoE token dispatcher...")

    args = get_args(ctx)

    # Auto-enable DeepEP and set dispatcher type
    args.moe_enable_deepep = True
    args.moe_token_dispatcher_type = "flex"
    log_rank_0(
        "[Patch:megatron.turbo.moe_dispatcher]   Set moe_enable_deepep=True, moe_token_dispatcher_type='flex'"
    )

    token_dispatcher.MoEFlexTokenDispatcher = PrimusTurboDeepEPTokenDispatcher
    log_rank_0(
        "[Patch:megatron.turbo.moe_dispatcher]   Patched "
        f"megatron.core.transformer.moe.token_dispatcher.MoEFlexTokenDispatcher "
        f"-> {PrimusTurboDeepEPTokenDispatcher.__name__}"
    )

    moe_layer.MoEFlexTokenDispatcher = PrimusTurboDeepEPTokenDispatcher
    log_rank_0(
        "[Patch:megatron.turbo.moe_dispatcher]   Patched "
        f"megatron.core.transformer.moe.moe_layer.MoEFlexTokenDispatcher "
        f"-> {PrimusTurboDeepEPTokenDispatcher.__name__}"
    )


def _is_turbo_deepep_fp8_early_amax(ctx: PatchContext) -> bool:
    args = get_args(ctx)
    return _is_turbo_deepep_can_patch(ctx) and bool(getattr(args, "turbo_deepep_fp8_early_amax", False))


@register_patch(
    "megatron.turbo.moe_fp8_early_amax",
    backend="megatron",
    phase="before_train",
    description="Start the FP8 dispatch's EP amax all-reduce before the MoE router",
    condition=_is_turbo_deepep_fp8_early_amax,
)
def patch_moe_fp8_early_amax(ctx: PatchContext):
    """``turbo_deepep_fp8_early_amax``: ``MoELayer.route`` first hands its input (the pre-MLP norm's
    output) to ``PrimusTurboDeepEPTokenDispatcher.start_fp8_dispatch_amax``, which issues the EP amax
    all-reduce asynchronously; the dispatch waits on it just before the FP8 cast."""
    from megatron.core.transformer.moe import moe_layer

    route = moe_layer.MoELayer.route
    if getattr(route, "_primus_fp8_early_amax", False):
        return  # applied already: a second wrapper would start a second all-reduce per call

    @functools.wraps(route)
    def route_with_early_amax(self, hidden_states, *args, **kwargs):
        # With moe_latent_size the dispatched tokens are the latent projection of this input, not it.
        start = getattr(self.token_dispatcher, "start_fp8_dispatch_amax", None)
        if start is not None and self.training and not getattr(self.config, "moe_latent_size", None):
            start(hidden_states)
        return route(self, hidden_states, *args, **kwargs)

    route_with_early_amax._primus_fp8_early_amax = True
    moe_layer.MoELayer.route = route_with_early_amax
    log_rank_0("[Patch:megatron.turbo.moe_fp8_early_amax]   Patched MoELayer.route")
