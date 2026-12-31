###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Register the zero-probability dropout skip.

Gated on ``primus_wan.skip_zero_dropout`` and on the run training WanTransformer3DModel.
"""

from primus.backends.automodel import options
from primus.backends.automodel.patches._conditions import transformer_is
from primus.core.patches import PatchContext, register_patch

options.declare("primus_wan", "skip_zero_dropout")

_is_wan = transformer_is("WanTransformer3DModel")


def _enabled(ctx: PatchContext) -> bool:
    from primus.backends.automodel.models.wan import zero_dropout

    return _is_wan(ctx) and zero_dropout.is_enabled()


@register_patch(
    "automodel.models.wan.skip_zero_dropout",
    backend="automodel",
    phase="before_train",
    description="Return the input from nn.Dropout(p=0) instead of copying it (primus_wan.skip_zero_dropout)",
    condition=_enabled,
    priority=50,
)
def apply(ctx: PatchContext) -> None:
    from primus.backends.automodel.models.wan import zero_dropout

    zero_dropout.install()
