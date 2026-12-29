###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Register the FLUX block-checkpointing sidecar.

Not gated by a setting, since it changes nothing unless
``fsdp.activation_checkpointing`` is set, and then makes it cover every FLUX
block as configured; skipped when the config names a transformer other than FLUX.
With ``primus_perf.flux_fsdp_copy_engine_gather`` set to ``copy`` or
``symm`` (default off) it gives every FSDP module the copy-engine weight
all-gather after upstream's ``fully_shard``; ``..._modules`` limits that to some
module path prefixes.
"""

from primus.backends.automodel import options
from primus.backends.automodel.patches._conditions import transformer_is
from primus.core.patches import PatchContext, register_patch

options.declare("primus_perf", "flux_fsdp_copy_engine_gather", "flux_fsdp_copy_engine_gather_modules")


@register_patch(
    "automodel.models.flux.parallelize",
    backend="automodel",
    phase="before_train",
    description="Checkpoint both FLUX block lists when activation_checkpointing is set",
    condition=transformer_is("FluxTransformer2DModel"),
    priority=50,
)
def apply(ctx: PatchContext) -> None:
    from primus.backends.automodel.models.flux import parallelize

    parallelize.install()
