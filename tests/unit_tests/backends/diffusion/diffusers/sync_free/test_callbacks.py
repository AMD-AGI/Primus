###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The metrics callbacks in a sync-free loop: memory rides the lagged collective, throughput uses device-event time, MLflow
logs at ``on_metrics`` and raises on a tensor."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.metrics.memory import (  # noqa: E402
    GIB,
    MemoryCallback,
)
from primus.backends.diffusion.diffusers.metrics.mlflow_logger import (  # noqa: E402
    MLflowCallback,
)
from primus.backends.diffusion.diffusers.metrics.summary import (  # noqa: E402
    RunSummaryCallback,
)
from primus.backends.diffusion.diffusers.metrics.throughput import (  # noqa: E402
    ThroughputCallback,
)
from primus.backends.diffusion.diffusers.metrics.timing import (  # noqa: E402
    StepTimingCallback,
)
from primus.backends.diffusion.diffusers.protocols import ExtensionPoints  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.sync_free.test_loop_sync_free import (  # noqa: E402
    loop,
    same_history,
)


class Reduces:
    """The memory reduce: the sync-free loop calls it once, at the train end (a blocking boundary), never per step."""

    def __init__(self):
        self.calls = []

    def __call__(self, values):
        self.calls.append(list(values))
        return values


def test_memory_peaks_ride_the_lagged_collective_and_cost_no_collective_of_their_own():
    ext = ExtensionPoints()
    boom = Reduces()
    peaks = iter(
        [(1 * GIB, 2 * GIB), (3 * GIB, 4 * GIB), (2 * GIB, 2 * GIB), (1 * GIB, 1 * GIB), (1 * GIB, 1 * GIB)]
    )
    ext.add_step_callback(
        MemoryCallback(enabled=True, interval=2, read=lambda: next(peaks), reset=lambda: None, reduce=boom)
    )
    sf = loop(4, True, ext=ext, lag=True)
    hist = sf.run(resume=False)
    assert "mem_peak_allocated_gb" not in hist[0] and "mem_peak_allocated_gb" not in hist[2]  # interval 2
    assert (
        hist[1]["mem_peak_allocated_gb"] == 3.0 and hist[1]["mem_peak_reserved_gb"] == 4.0
    )  # max of steps 1-2
    assert hist[3]["mem_peak_allocated_gb"] == 2.0 and hist[3]["mem_peak_reserved_gb"] == 2.0
    assert len(boom.calls) == 1  # the train-end reduce only


def test_memory_default_interval_one_reports_every_step_with_no_extra_collective():
    ext = ExtensionPoints()
    boom = Reduces()
    ext.add_step_callback(
        MemoryCallback(enabled=True, interval=1, read=lambda: (GIB, 2 * GIB), reset=lambda: None, reduce=boom)
    )
    sf = loop(3, True, ext=ext)
    hist = sf.run(resume=False)
    assert [m["mem_peak_allocated_gb"] for m in hist] == [1.0] * 3
    assert len(boom.calls) == 1


def test_the_sync_loops_memory_path_is_unchanged():
    ext = ExtensionPoints()
    seen = []
    ext.add_step_callback(
        MemoryCallback(
            enabled=True,
            interval=1,
            read=lambda: (GIB, GIB),
            reset=lambda: None,
            reduce=lambda v: (seen.append(list(v)), v)[1],
        )
    )
    hist = loop(2, False, ext=ext).run(resume=False)
    assert len(seen) == 3 and hist[0]  # a reduce per step plus the train end
    assert hist[0]["mem_peak_allocated_gb"] == 1.0


def test_throughput_uses_the_device_event_step_time_not_host_time():
    ext = ExtensionPoints()
    timing = StepTimingCallback(enabled=True)
    ext.add_step_callback(timing)
    ext.add_step_callback(ThroughputCallback(enabled=True, peak_tflops=100.0))
    sf = loop(4, True, ext=ext)
    hist = sf.run(resume=False)
    for m in hist:
        if "step_time_s" in m:
            assert m["step_time_s"] == pytest.approx(m["step_time_ms"] / 1000.0)
            assert m["samples_per_s"] > 0
    assert sum("step_time_s" in m for m in hist) >= 2  # the first step has no resolved event yet


def test_mlflow_logs_through_on_metrics_with_the_same_values_as_the_sync_loop():
    class Mlflow:
        def __init__(self):
            self.logged = []

        def log_metrics(self, metrics, step=None, synchronous=None):
            self.logged.append((step, dict(metrics)))

    def run(sync_free):
        ext = ExtensionPoints()
        ml = Mlflow()
        cb = MLflowCallback(mlflow_module=ml, enabled=True)
        cb._mlflow, cb._interval = ml, 1
        ext.add_step_callback(cb)
        lp = loop(4, sync_free, ext=ext, lag=sync_free)
        cb.on_train_begin = lambda trainer: None  # keep the injected module
        lp.run(resume=False)
        return ml.logged

    a, b = run(False), run(True)
    assert [s for s, _ in a] == [s for s, _ in b] == [1, 2, 3, 4]
    for (_, x), (_, y) in zip(a, b):
        assert x["loss"] == y["loss"] and x["grad_norm"] == y["grad_norm"] and x["lr"] == y["lr"]


def test_mlflow_raises_on_a_device_tensor():
    cb = MLflowCallback(mlflow_module=object(), enabled=True)
    cb._mlflow, cb._interval = object(), 1
    with pytest.raises(TypeError, match="device tensors"):
        cb.on_step_end(types_trainer(), 1, {"loss": torch.tensor(1.0)})


def types_trainer():
    import types

    return types.SimpleNamespace(lagged=None)


def test_run_summary_rows_come_from_on_metrics_in_a_sync_free_run():
    ext = ExtensionPoints()
    timing = StepTimingCallback(enabled=True)
    summary = RunSummaryCallback(timing, rank=lambda: 1)  # rank 1: nothing is written
    ext.add_step_callback(timing)
    ext.add_step_callback(summary)
    sf = loop(3, True, ext=ext, lag=True)
    hist = sf.run(resume=False)
    assert sorted(summary._rows) == [1, 2, 3]
    assert [summary._rows[i + 1]["loss"] for i in range(3)] == [m["loss"] for m in hist]
