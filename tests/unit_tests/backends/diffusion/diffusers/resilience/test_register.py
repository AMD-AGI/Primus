###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The registered (global) callbacks: options turn the features on, off by default."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers import components, options  # noqa: E402
from primus.backends.diffusion.diffusers.metrics import flops  # noqa: E402
from primus.backends.diffusion.diffusers.protocols import extension_points  # noqa: E402
from primus.backends.diffusion.diffusers.resilience.register import (  # noqa: E402
    ResilienceCallback,
)
from tests.unit_tests.backends.diffusion.diffusers.resilience.helpers import (  # noqa: E402
    build_engine,
    build_loop,
    make_batch,
)


def test_load_all_registers_resilience_and_metrics_once():
    loaded = components.load_all()
    components.load_all()
    assert "resilience" in loaded and "metrics" in loaded
    kinds = [type(c).__name__ for c in extension_points.step_callbacks]
    assert kinds.count("ResilienceCallback") == 1 and kinds.count("MetricsCallback") == 1
    guards = [type(g).__name__ for g in extension_points.step_guards]
    # other components (the MLPerf stop guard) register their own guards
    assert guards.count("_SpikeGuardAdapter") == 1 and guards.count("MLPerfStopGuard") <= 1
    # the guard's window and counters travel in every checkpoint through the state-provider hook
    assert "spike_guard" in extension_points.state_providers


def test_everything_is_off_by_default_and_metrics_are_added(tmp_path, fresh_options):
    components.load_all()
    loop = build_loop(
        3, out=tmp_path, save_steps=2, ext=extension_points, engine=build_engine(extension_points)
    )
    hist = loop.run(resume=False)
    assert loop.engine.async_checkpoint is False
    assert not [m for m in hist if m.get("skipped")]
    assert all("samples_per_s" in m and "tflops_per_gpu" in m and m["step_time_s"] > 0 for m in hist)
    has_peak = flops.device_peak_tflops(flops.current_device_arch()) is not None  # no peak on a CPU
    assert all(("mfu" in m) == has_peak for m in hist)


def test_options_enable_async_checkpoint_spike_guard_and_mfu(tmp_path, fresh_options):
    components.load_all()
    options.load(
        {
            "primus_diffusion_resilience": {
                "async_checkpoint": True,
                "spike_factor": 4,
                "spike_min_steps": 3,
                "hang_timeout_s": 30,
                "straggler_interval": 2,
            },
            "primus_diffusion_metrics": {"peak_tflops": 1.0},
        }
    )
    assert options.undeclared() == []

    def make(i):
        b = make_batch(i)
        if i == 5:
            b["latents"] = b["latents"] * 1e3
        return b

    loop = build_loop(
        8, out=tmp_path, save_steps=4, ext=extension_points, engine=build_engine(extension_points), make=make
    )
    hist = loop.run(resume=False)
    assert loop.engine.async_checkpoint is True
    assert loop.engine.checkpoint_stats["async"] is True
    assert (tmp_path / "step_8" / "COMPLETE").exists() and (tmp_path / "step_4" / "COMPLETE").exists()
    assert [i for i, m in enumerate(hist) if m.get("skipped")] == [5]
    assert all("mfu" in m for m in hist)
    assert (tmp_path / "heartbeat").is_dir()  # the watchdog's default directory under output_dir
    cb = next(c for c in extension_points.step_callbacks if isinstance(c, ResilienceCallback))
    assert cb.parts == []  # stopped at train end (no leaked watchdog thread)


def test_callbacks_run_in_priority_order_resilience_before_metrics():
    from primus.backends.diffusion.diffusers.protocols import (
        BaseStepCallback,
        ExtensionPoints,
    )

    ext = ExtensionPoints()

    class A(BaseStepCallback):
        priority = 100

    class B(BaseStepCallback):
        priority = 50

    class C(BaseStepCallback):
        pass

    a, b, c = A(), B(), C()
    for cb in (a, b, c):
        ext.add_step_callback(cb)
    assert ext.step_callbacks == [b, a, c]  # by priority, registration order within a priority
    components.load_all()
    kinds = [type(x).__name__ for x in extension_points.step_callbacks]
    assert kinds.index("ResilienceCallback") < kinds.index("MetricsCallback")


def test_straggler_keys_reach_later_callbacks(tmp_path, fresh_options):
    components.load_all()
    seen = {}

    from primus.backends.diffusion.diffusers.protocols import BaseStepCallback

    class Probe(BaseStepCallback):
        priority = 200

        def on_step_end(self, trainer, step, metrics):
            seen[step] = set(metrics)

    probe = Probe()
    extension_points.add_step_callback(probe)
    try:
        # a single rank gathers nothing, so emulate what the report adds and check the order it is visible in
        class Adds(BaseStepCallback):
            priority = 60

            def on_step_end(self, trainer, step, metrics):
                metrics["straggler_max_s"] = 1.0

        adds = Adds()
        extension_points.add_step_callback(adds)
        try:
            build_loop(2, ext=extension_points, engine=build_engine(extension_points)).run(resume=False)
        finally:
            extension_points.step_callbacks.remove(adds)
    finally:
        extension_points.step_callbacks.remove(probe)
    assert "straggler_max_s" in seen[1] and "samples_per_s" in seen[1]


def test_async_flag_is_not_sticky_when_the_option_is_off(tmp_path, fresh_options):
    components.load_all()
    engine = build_engine(extension_points)
    engine.async_checkpoint = True  # left over from an earlier run
    build_loop(1, ext=extension_points, engine=engine).run(resume=False)
    assert engine.async_checkpoint is False


def test_spike_min_steps_zero_is_honoured(fresh_options):
    from primus.backends.diffusion.diffusers.resilience.config import (
        SECTION,
        ResilienceConfig,
    )

    options.load({SECTION: {"spike_min_steps": 0, "spike_window": 5}})
    c = ResilienceConfig.from_options()
    assert c.spike_min_steps == 0 and c.spike_window == 5


def test_a_slow_train_begin_does_not_trip_the_watchdog_before_the_first_step(fresh_options, monkeypatch):
    """The MLPerf warm-up (priority 60) and the MLflow setup (priority 100) run in ``on_train_begin`` after the
    resilience callback (priority 50), outside ``busy()``; the watchdog counts from the first step."""
    import time
    import types

    from primus.backends.diffusion.diffusers.resilience.config import SECTION
    from primus.backends.diffusion.diffusers.resilience.hang import StepWatchdog

    tripped = []
    monkeypatch.setattr(StepWatchdog, "_abort", staticmethod(tripped.append))  # not os._exit
    options.load({SECTION: {"hang_timeout_s": 0.4}})

    class Trainer:
        output_dir = None
        step = 0
        busy_depth = 0
        engine = types.SimpleNamespace(async_checkpoint=False, checkpoint_stats={})

        def wait_for_saves(self):
            pass

    trainer = Trainer()
    callback = ResilienceCallback()
    callback.on_train_begin(trainer)
    time.sleep(1.2)  # the warm-up of another callback: three times the timeout
    assert tripped == []
    callback.on_step_begin(trainer, 1)
    callback.on_train_end(trainer)
    assert tripped == []
