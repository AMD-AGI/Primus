###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Registers the attention components with the trainer (imported by ``components.load_all``)."""

from primus.backends.diffusion.diffusers.attention import cp, turbo, varlen
from primus.backends.diffusion.diffusers.protocols import (
    extension_points,
    register_model_build_hook,
    register_step_callback,
)

turbo.register_processors()
for _hook in (turbo.AttentionBuildHook(), varlen.VarlenBuildHook(), cp.ContextParallelBuildHook()):
    if not any(h.name == _hook.name for h in extension_points.model_build_hooks):
        register_model_build_hook(_hook)

if not any(isinstance(c, turbo.CompiledAttentionNoticeCallback) for c in extension_points.step_callbacks):
    register_step_callback(turbo.CompiledAttentionNoticeCallback())
