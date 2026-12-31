###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Register the cross-attention K/V compaction after QKV fusion.

Gated on ``primus_wan.compact_cross_kv`` and on the run training WanTransformer3DModel.
Runs before the transformer is built, which is when AutoModel fuses and compacts.
"""

from primus.backends.automodel import options
from primus.backends.automodel.patches._conditions import transformer_is
from primus.core.patches import PatchContext, register_patch

options.declare("primus_wan", "compact_cross_kv")

_is_wan = transformer_is("WanTransformer3DModel")


def _enabled(ctx: PatchContext) -> bool:
    from primus.backends.automodel.models.wan import compact_cross_kv

    return _is_wan(ctx) and compact_cross_kv.is_enabled()


@register_patch(
    "automodel.models.wan.compact_cross_kv",
    backend="automodel",
    phase="before_train",
    description=(
        "Remove the cross-attention to_k/to_v left unused by QKV fusion (primus_wan.compact_cross_kv)"
    ),
    condition=_enabled,
    priority=50,
)
def apply(ctx: PatchContext) -> None:
    from primus.backends.automodel.models.wan import compact_cross_kv

    compact_cross_kv.install()
