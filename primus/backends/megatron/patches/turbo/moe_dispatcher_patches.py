###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Primus Turbo MoE Dispatcher Patches

Patches for replacing MoE token dispatcher with PrimusTurbo DeepEP implementation.
"""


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


def _is_turbo_sdma_ep_can_patch(ctx: PatchContext) -> bool:
    """Whether the PrimusTurbo SDMA EP dispatcher is enabled (use_turbo_sdma_ep)."""
    args = get_args(ctx)
    return bool(getattr(args, "use_turbo_sdma_ep", False)) and is_primus_turbo_can_patch(ctx)


@register_patch(
    "megatron.turbo.moe_sdma_ep_dispatcher",
    backend="megatron",
    phase="before_train",
    description="Replace MoE token dispatcher with the PrimusTurbo SDMA EP implementation",
    condition=_is_turbo_sdma_ep_can_patch,
)
def patch_moe_sdma_ep_dispatcher(ctx: PatchContext):
    """
    Route MoE tokens over the SDMA copy engines: MoEFlexTokenDispatcher becomes
    PrimusTurboSdmaEpTokenDispatcher, with the flex dispatcher type as for DeepEP.
    """
    from megatron.core.transformer.moe import moe_layer, token_dispatcher

    from primus.backends.megatron.core.extensions.primus_turbo import (
        PrimusTurboSdmaEpTokenDispatcher,
    )

    args = get_args(ctx)
    assert not getattr(
        args, "use_turbo_deepep", False
    ), "use_turbo_sdma_ep and use_turbo_deepep are exclusive"
    assert not getattr(
        args, "use_turbo_mega_moe", False
    ), "use_turbo_sdma_ep replaces the token dispatcher; turn use_turbo_mega_moe off"

    log_rank_0("[Patch:megatron.turbo.moe_sdma_ep_dispatcher] Patching MoE token dispatcher...")
    args.moe_enable_deepep = True
    args.moe_token_dispatcher_type = "flex"
    token_dispatcher.MoEFlexTokenDispatcher = PrimusTurboSdmaEpTokenDispatcher
    moe_layer.MoEFlexTokenDispatcher = PrimusTurboSdmaEpTokenDispatcher
    log_rank_0(
        "[Patch:megatron.turbo.moe_sdma_ep_dispatcher]   Set moe_token_dispatcher_type='flex'; "
        f"MoEFlexTokenDispatcher -> {PrimusTurboSdmaEpTokenDispatcher.__name__}"
    )
