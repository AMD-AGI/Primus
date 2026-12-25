###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Registers the wrapping hooks with the trainer (imported by ``components.load_all``)."""

from primus.backends.diffusion.diffusers.distributed import (
    ddp,
    flat_buckets,
    fsdp,
    mx6_prequant_gather,
    pp,
    projection_fusion,
    tp,
)
from primus.backends.diffusion.diffusers.protocols import (
    extension_points,
    register_model_build_hook,
)

for _hook in (
    projection_fusion.ProjectionFusionBuildHook(),
    tp.TpBuildHook(),
    fsdp.ActivationCheckpointBuildHook(),
    pp.PpBuildHook(),
    mx6_prequant_gather.MXFP6PrequantGatherBuildHook(),
    fsdp.FsdpBuildHook(),
    ddp.DdpBuildHook(),
    flat_buckets.FlatBuildHook(),
    mx6_prequant_gather.MXFP6A6W4CopyOutBuildHook(),
):
    if not any(h.name == _hook.name for h in extension_points.model_build_hooks):
        register_model_build_hook(_hook)
