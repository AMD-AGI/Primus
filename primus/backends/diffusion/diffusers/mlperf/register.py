###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Registers the MLPerf callback and its stop guard. ``mlperf`` is a core component package (``components.load_all``
imports this module and checks that both were registered); the Flux-only parts (the ``flux_mlperf`` objective and the
``flux_precomputed`` sources) are registered by ``models/flux``. Options are read when the run begins, so with
``primus_diffusion_mlperf.enable`` unset this costs one no-op callback."""

from __future__ import annotations

from primus.backends.diffusion.diffusers.mlperf import (  # noqa: F401  (declares the options)
    config,
)
from primus.backends.diffusion.diffusers.mlperf.callback import (
    MLPerfCallback,
    MLPerfStopGuard,
)
from primus.backends.diffusion.diffusers.protocols import (
    extension_points,
    register_step_callback,
    register_step_guard,
)

if not any(isinstance(c, MLPerfCallback) for c in extension_points.step_callbacks):
    _callback = register_step_callback(MLPerfCallback())
    register_step_guard(MLPerfStopGuard(_callback))
