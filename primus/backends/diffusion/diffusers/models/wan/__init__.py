###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Wan 2.1 (``wan``) and Wan 2.2 T2V A14B (``wan2_2_a14b``) on the diffusers path. Importing registers the models."""

from primus.backends.diffusion.diffusers.models.wan import (  # noqa: F401
    a14b,
    ffn_down_fused,
    fused_qkv,
    head_tail,
    model,
)
from primus.backends.diffusion.diffusers.protocols import (  # noqa: E402
    extension_points,
    register_model_build_hook,
)

_hook = head_tail.HeadTailBuildHook()
if not any(h.name == _hook.name for h in extension_points.model_build_hooks):
    register_model_build_hook(_hook)
