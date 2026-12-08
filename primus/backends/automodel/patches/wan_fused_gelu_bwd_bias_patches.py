###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Register the fused GELU-backward + bias-gradient wrapper for the Wan FFN-up
(``primus_perf.wan_fused_gelu_bwd_bias``)."""

from primus.backends.automodel import options
from primus.backends.automodel.patches._conditions import transformer_is
from primus.core.patches import PatchContext, register_patch

options.declare("primus_perf", "wan_fused_gelu_bwd_bias")

_is_wan = transformer_is("WanTransformer3DModel")


def _enabled(ctx: PatchContext) -> bool:
    from primus.backends.automodel.models.wan import fused_gelu_bwd_bias

    return _is_wan(ctx) and fused_gelu_bwd_bias.is_enabled()


@register_patch(
    "automodel.models.wan.fused_gelu_bwd_bias",
    backend="automodel",
    phase="before_train",
    description="Wan FFN-up tanh-GELU backward + bias gradient in one Turbo pass (primus_perf.wan_fused_gelu_bwd_bias)",
    condition=_enabled,
    priority=50,
)
def apply(ctx: PatchContext) -> None:
    from primus.backends.automodel.models.wan import fused_gelu_bwd_bias

    fused_gelu_bwd_bias.install()
