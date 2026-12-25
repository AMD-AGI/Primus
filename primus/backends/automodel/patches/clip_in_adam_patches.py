###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Register the clip-into-fused-AdamW fold (``training/clip_in_adam.py``).

Gated on ``primus_train.clip_in_adam``; model-agnostic. Expressed as the patch's ``condition`` so that a disabled
patch is reported as "skipped (condition not met)".
"""

from primus.backends.automodel import options
from primus.core.patches import PatchContext, register_patch

options.declare("primus_train", "clip_in_adam")


def _enabled(ctx: PatchContext) -> bool:
    from primus.backends.automodel.training import clip_in_adam

    return clip_in_adam.is_enabled()


@register_patch(
    "automodel.training.clip_in_adam",
    backend="automodel",
    phase="before_train",
    description="Gradient-clip scale applied inside the fused AdamW step (torch's grad_scale, "
    "TritonFusedAdamW's clip_coef) instead of per-tensor multiplies (primus_train.clip_in_adam)",
    condition=_enabled,
    # wraps TrainDiffusionRecipe.run_train_validation_loop: after primus_train.defer_host_sync (60), which rewrites
    # the loop's source, and before the profiler (90), which wraps the loop
    priority=70,
)
def apply(ctx: PatchContext) -> None:
    from primus.backends.automodel.training import clip_in_adam

    clip_in_adam.install()
