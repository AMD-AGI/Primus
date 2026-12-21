###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Flux on the diffusers path (importing this package registers ``flux``, the ``flux_precomputed`` data sources, the
``flux_mlperf`` objective; the MLPerf callback and stop guard are registered by the ``mlperf`` component package)."""

from primus.backends.diffusion.diffusers.models.flux import (  # noqa: F401
    data,
    fused_ops,
    fused_qkv,
    model,
    objective,
)
from primus.backends.diffusion.diffusers.protocols import (  # noqa: E402
    extension_points,
    register_model_build_hook,
)

_hook = fused_ops.FusedOpsBuildHook()
if not any(h.name == _hook.name for h in extension_points.model_build_hooks):
    register_model_build_hook(_hook)
