###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Register the FLUX.3 block-checkpointing sidecar.

Not gated by a setting, since it changes nothing unless
``fsdp.activation_checkpointing`` is set, and then makes it cover every FLUX.3
block as configured; skipped when the config names a transformer other than FLUX.3.
"""

from primus.backends.automodel.patches._conditions import transformer_is
from primus.core.patches import PatchContext, register_patch


@register_patch(
    "automodel.models.flux3.parallelize",
    backend="automodel",
    phase="before_train",
    description="Checkpoint every FLUX.3 block list when activation_checkpointing is set",
    condition=transformer_is("Flux3Transformer2DModel"),
    priority=50,
)
def apply(ctx: PatchContext) -> None:
    from primus.backends.automodel.models.flux3 import parallelize

    parallelize.install()
