###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Registers the wrapping hooks with the trainer (imported by ``components.load_all``)."""

from primus.backends.diffusion.diffusers.distributed import (
    ddp,
    ep,
    flat_buckets,
    fsdp,
    mx6_prequant_gather,
    pp,
    projection_fusion,
    slice_engine,
    tp,
)
from primus.backends.diffusion.diffusers.distributed.ep_token_choice import (
    TokenChoiceCallback,
)
from primus.backends.diffusion.diffusers.models.meta_build import (
    MetaMaterializeBuildHook,
)
from primus.backends.diffusion.diffusers.protocols import (
    extension_points,
    register_model_build_hook,
    register_step_callback,
)

for _hook in (
    projection_fusion.ProjectionFusionBuildHook(),
    ep.TokenChoiceSwapBuildHook(),
    ep.Fp32RouterBuildHook(),
    ep.BmmExpertsBuildHook(),
    ep.TokenChoiceBackendHook(),
    ep.EpBuildHook(),
    tp.TpBuildHook(),
    fsdp.ActivationCheckpointBuildHook(),
    pp.PpBuildHook(),
    slice_engine.SliceBuildHook(),
    ep.EpFsdpBuildHook(),
    mx6_prequant_gather.MXFP6PrequantGatherBuildHook(),
    fsdp.FsdpBuildHook(),
    slice_engine.SliceShardBuildHook(),
    ddp.DdpBuildHook(),
    flat_buckets.FlatBuildHook(),
    mx6_prequant_gather.MXFP6A6W4CopyOutBuildHook(),
    MetaMaterializeBuildHook(),
):
    if not any(h.name == _hook.name for h in extension_points.model_build_hooks):
        register_model_build_hook(_hook)

if not any(isinstance(c, TokenChoiceCallback) for c in extension_points.step_callbacks):
    register_step_callback(TokenChoiceCallback())
