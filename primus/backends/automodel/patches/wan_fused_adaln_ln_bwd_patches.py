###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Register the single-pass AdaLN LayerNorm backward for Wan blocks.

Gated on ``primus_perf.wan_fused_adaln_ln_bwd`` and on the run training WanTransformer3DModel. Runs after the other
Wan patches
(priority 70) because it re-implements the block forward and must see the final configuration of its siblings.
"""

from primus.backends.automodel import options
from primus.backends.automodel.patches._conditions import transformer_is
from primus.core.patches import PatchContext, register_patch

options.declare("primus_perf", "wan_fused_adaln_ln_bwd")

_is_wan = transformer_is("WanTransformer3DModel")


def _enabled(ctx: PatchContext) -> bool:
    from primus.backends.automodel.models.wan import fused_adaln_ln_bwd

    return _is_wan(ctx) and fused_adaln_ln_bwd.is_enabled()


@register_patch(
    "automodel.models.wan.fused_adaln_ln_bwd",
    backend="automodel",
    phase="before_train",
    description="Wan block LayerNorm backward as single-pass Turbo operators (primus_perf.wan_fused_adaln_ln_bwd)",
    condition=_enabled,
    priority=70,
)
def apply(ctx: PatchContext) -> None:
    from primus.backends.automodel.models.wan import fused_adaln_ln_bwd

    fused_adaln_ln_bwd.install()
