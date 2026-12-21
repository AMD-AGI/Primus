###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Registers the compile hook with the trainer (imported by ``components.load_all``)."""

from primus.backends.diffusion.diffusers.compile import (  # noqa: F401  (declares the options)
    config,
)
from primus.backends.diffusion.diffusers.compile.hook import (
    CompileBuildHook,
    CompilePrepareBuildHook,
)
from primus.backends.diffusion.diffusers.protocols import (
    extension_points,
    register_model_build_hook,
)

_hook = CompileBuildHook()
if not any(h.name == _hook.name for h in extension_points.model_build_hooks):
    register_model_build_hook(_hook)

_prepare_hook = CompilePrepareBuildHook()
if not any(h.name == _prepare_hook.name for h in extension_points.model_build_hooks):
    register_model_build_hook(_prepare_hook)
