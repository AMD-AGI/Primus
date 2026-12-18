###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Register the Qwen-Image-2.1 block-checkpointing sidecar.

Not gated by a setting, since it changes nothing unless
``fsdp.activation_checkpointing`` is set, and then makes it cover every
Qwen-Image-2.1 block whole as configured; skipped when the config names a
transformer other than Qwen-Image-2.1.
"""

from primus.backends.automodel.patches._conditions import transformer_is
from primus.core.patches import PatchContext, register_patch


@register_patch(
    "automodel.models.qwen_image_21.parallelize",
    backend="automodel",
    phase="before_train",
    description="Checkpoint whole Qwen-Image-2.1 blocks when activation_checkpointing is set",
    condition=transformer_is("QwenImage21Transformer2DModel"),
    priority=50,
)
def apply(ctx: PatchContext) -> None:
    from primus.backends.automodel.models.qwen_image_21 import parallelize

    parallelize.install()
