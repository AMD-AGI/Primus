###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Flux on the diffusers path (importing this package registers ``flux``, the ``flux_precomputed`` and ``flux_online`` data sources, the
``flux_mlperf`` objective; the MLPerf callback and stop guard are registered by the ``mlperf`` component package)."""

from primus.backends.diffusion.diffusers.models.flux import (  # noqa: F401
    data,
    fused_linear1,
    fused_mlp,
    fused_ops,
    fused_qkv,
    fused_single_mlp,
    joint_single,
    main_grad_linear,
    model,
    objective,
    online,
)
from primus.backends.diffusion.diffusers.protocols import (  # noqa: E402
    extension_points,
    register_model_build_hook,
)

for _hook in (
    fused_ops.FusedOpsBuildHook(),
    fused_mlp.FusedMlpBuildHook(),
    fused_single_mlp.FusedSingleMlpBuildHook(),
    joint_single.JointSingleStreamBuildHook(),
    main_grad_linear.MainGradLinearBuildHook(),
):
    if not any(h.name == _hook.name for h in extension_points.model_build_hooks):
        register_model_build_hook(_hook)
