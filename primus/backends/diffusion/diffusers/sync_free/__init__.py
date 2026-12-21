###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The sync-free training loop: device-resident step metrics, a one-step-lag host read, a sync census.

* :mod:`.device_metrics`: objectives hand their metrics back as device scalars while the loop is sync-free.
* :mod:`.pipeline`: :class:`LaggedMetrics`, the ring of per-step device values, one packed collective per interval,
  an event-gated host read one step late.
* :mod:`.census`: counts (and in a GPU run, errors on) host synchronisations per step.
"""

from primus.backends.diffusion.diffusers.sync_free.census import (  # noqa: F401
    SyncCensus,
    boundary,
)
from primus.backends.diffusion.diffusers.sync_free.device_metrics import (  # noqa: F401
    device_metrics,
    metric,
)
from primus.backends.diffusion.diffusers.sync_free.pipeline import (  # noqa: F401
    LaggedMetrics,
    Record,
    Resolved,
)
