###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Register the fused QK RMSNorm + RoPE wrapper for Wan self-attention.

Gated on ``primus_perf.wan_fused_qk_norm_rope`` and on the run training WanTransformer3DModel.
"""

from primus.backends.automodel import options
from primus.backends.automodel.patches._conditions import transformer_is
from primus.core.patches import PatchContext, register_patch

options.declare("primus_perf", "wan_fused_qk_norm_rope")

_is_wan = transformer_is("WanTransformer3DModel")


def _enabled(ctx: PatchContext) -> bool:
    from primus.backends.automodel.models.wan import fused_qk_norm_rope

    return _is_wan(ctx) and fused_qk_norm_rope.is_enabled()


@register_patch(
    "automodel.models.wan.fused_qk_norm_rope",
    backend="automodel",
    phase="before_train",
    description="Wan self-attention QK RMSNorm + RoPE as one Turbo op (primus_perf.wan_fused_qk_norm_rope)",
    condition=_enabled,
    priority=50,
)
def apply(ctx: PatchContext) -> None:
    from primus.backends.automodel.models.wan import fused_qk_norm_rope

    fused_qk_norm_rope.install()
