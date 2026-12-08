###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Register the rank-independent model initialization.

Not gated: every job this backend runs goes through the diffusion recipe's
pipeline build, and identical weights on every rank are what FSDP2's sharding
assumes. A model loaded from a checkpoint is unaffected; only what the build
draws at random (a model from ``from_config``, LoRA adapters) changes.
"""

from primus.core.patches import PatchContext, get_param, register_patch


@register_patch(
    "automodel.distributed.rank_independent_init",
    backend="automodel",
    phase="before_train",
    description="Build the model under the config's seed on every rank, so its initial weights do not depend on the world size",
    priority=10,
)
def apply(ctx: PatchContext) -> None:
    from primus.backends.automodel.distributed import rank_independent_init

    rank_independent_init.install(int(get_param(ctx, "seed", 42)))
