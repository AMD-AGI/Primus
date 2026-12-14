###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Flux on the diffusers path (importing this package registers ``flux``, the ``flux_precomputed`` and ``flux_online`` data sources, the
``flux_mlperf`` objective; the MLPerf callback and stop guard are registered by the ``mlperf`` component package)."""

from primus.backends.diffusion.diffusers.models.flux import (  # noqa: F401
    data,
    model,
    objective,
    online,
)
