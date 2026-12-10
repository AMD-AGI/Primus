###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Registers the wrapping hooks with the trainer (imported by ``components.load_all``)."""

from primus.backends.diffusion.diffusers.distributed import ddp, ep, fsdp, pp, tp
from primus.backends.diffusion.diffusers.protocols import (
    extension_points,
    register_model_build_hook,
)

for _hook in (
    ep.Fp32RouterBuildHook(),
    ep.EpBuildHook(),
    tp.TpBuildHook(),
    fsdp.ActivationCheckpointBuildHook(),
    pp.PpBuildHook(),
    ep.EpFsdpBuildHook(),
    fsdp.FsdpBuildHook(),
    ddp.DdpBuildHook(),
):
    if not any(h.name == _hook.name for h in extension_points.model_build_hooks):
        register_model_build_hook(_hook)
