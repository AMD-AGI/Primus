###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The real loss-spike guard forces ``log_interval`` to 1 in the sync-free loop, although the guard only learns that it
needs the loss in ``on_train_begin`` (the resilience callback reads ``spike_factor`` there)."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers import components, options  # noqa: E402
from primus.backends.diffusion.diffusers.protocols import extension_points  # noqa: E402
from primus.backends.diffusion.diffusers.resilience.register import (  # noqa: E402
    ResilienceCallback,
)
from tests.unit_tests.backends.diffusion.diffusers.resilience.helpers import (  # noqa: E402
    build_loop,
)
from tests.unit_tests.backends.diffusion.diffusers.sync_free.test_loop_sync_free import (  # noqa: E402
    engine,
)
from tests.unit_tests.backends.diffusion.diffusers.sync_free.test_pipeline import (  # noqa: E402
    LagEvents,
)


def test_log_interval_is_forced_to_one_by_the_real_spike_guard(fresh_options, tmp_path):
    components.load_all()
    for (
        cb
    ) in (
        extension_points.step_callbacks
    ):  # the guard is a process-wide singleton: start from "not configured"
        if isinstance(cb, ResilienceCallback):
            cb.guard.factor = 0.0
    options.load({"primus_diffusion_resilience": {"spike_factor": 4, "spike_min_steps": 3}})
    loop = build_loop(
        3,
        ext=extension_points,
        engine=engine(True, extension_points),
        sync_free=True,
        metrics_interval=10,
        lagged_event=LagEvents(),
    )
    assert not loop.ext.guards_need_loss()  # the spike factor is only read in on_train_begin
    loop.run(resume=False)
    assert loop.ext.guards_need_loss()
    assert loop.metrics_interval == 1
    assert loop.lagged.interval == 1
