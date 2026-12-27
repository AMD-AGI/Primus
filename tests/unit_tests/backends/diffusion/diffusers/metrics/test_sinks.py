###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""TensorBoard and W&B metric sinks: option parsing, event files written and parsed back, rank 0 only, no sync on the
step path (sync-free loop), same metric set as MLflow, failures do not stop training."""


import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.metrics.config import (  # noqa: E402
    SECTION,
    mlflow_enabled,
    parse_sinks,
)
from primus.backends.diffusion.diffusers.metrics.mlflow_logger import (  # noqa: E402
    MLflowCallback,
)
from primus.backends.diffusion.diffusers.metrics.sinks import base  # noqa: E402
from primus.backends.diffusion.diffusers.metrics.sinks import (  # noqa: E402
    callback as cbmod,
)
from primus.backends.diffusion.diffusers.metrics.sinks.callback import (  # noqa: E402
    SinksCallback,
)
from primus.backends.diffusion.diffusers.metrics.sinks.tensorboard import (  # noqa: E402
    TensorBoardSink,
)
from primus.backends.diffusion.diffusers.metrics.sinks.wandb import (  # noqa: E402
    WandbSink,
)
from primus.backends.diffusion.diffusers.protocols import ExtensionPoints  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.sync_free.test_loop_sync_free import (  # noqa: E402
    loop,
)


class Trainer:
    steps, grad_accum, save_steps, output_dir, last_checkpoint = 5, 1, 0, None, None
    lagged = None


def _tb_scalars(logdir):
    ea = pytest.importorskip("tensorboard.backend.event_processing.event_accumulator")
    acc = ea.EventAccumulator(str(logdir), size_guidance={ea.SCALARS: 0, ea.TENSORS: 0})
    acc.Reload()
    return {tag: [(e.step, e.value) for e in acc.Scalars(tag)] for tag in acc.Tags()["scalars"]}


class _NoopWriter:
    def __init__(self, log_dir):
        pass

    def add_text(self, *a):
        pass

    def add_scalar(self, *a):
        pass

    def flush(self):
        pass

    def close(self):
        pass


class FakeWandb:
    def __init__(self):
        self.calls = []

    def init(self, **kw):
        self.calls.append(("init", kw))
        return object()

    def log(self, data, step=None):
        self.calls.append(("log", dict(data), step))

    def finish(self, exit_code=0):
        self.calls.append(("finish", exit_code))


# ---- options ---------------------------------------------------------------------------------------------------------


def test_sinks_default_empty_and_legacy_mlflow_flag(fresh_options):
    assert parse_sinks() == () and not mlflow_enabled()
    options.load({SECTION: {"mlflow": True}})
    assert parse_sinks() == () and mlflow_enabled()


def test_sinks_list_enables_mlflow_and_keeps_order(fresh_options):
    options.load({SECTION: {"sinks": ["wandb", "mlflow", "tensorboard"]}})
    assert parse_sinks() == ("wandb", "mlflow", "tensorboard") and mlflow_enabled()


def test_mlflow_callback_starts_from_the_sinks_list_without_the_legacy_flag(fresh_options):
    class Ml:
        def active_run(self):
            return object()  # an already started run: nothing to start

        def log_params(self, p):
            pass

    options.load({SECTION: {"sinks": ["mlflow"]}})
    cb = MLflowCallback(mlflow_module=Ml())
    cb.on_train_begin(Trainer())
    assert cb.active
    options.load({SECTION: {"sinks": ["tensorboard"]}})
    cb = MLflowCallback(mlflow_module=Ml())
    cb.on_train_begin(Trainer())
    assert not cb.active


@pytest.mark.parametrize(
    "section, match",
    [
        ({"sinks": "tensorboard"}, "must be a list"),
        ({"sinks": ["tensorboard", "csv"]}, "unknown .*entry: csv"),
        ({"sinks": ["wandb", "wandb"]}, "twice"),
        ({"sinks": ["mlflow"], "mlflow": False}, "drop one"),
        ({"sinks": [], "wandb_mode": "cloud"}, "wandb_mode"),
        ({"sinks": ["wandb"], "sinks_log_interval": 0}, "sinks_log_interval must be at least 1, got 0"),
        ({"sinks": ["wandb"], "sinks_log_interval": -3}, "sinks_log_interval must be at least 1, got -3"),
        ({"sinks": ["wandb"], "sinks_log_interval": "often"}, "sinks_log_interval must be an integer"),
        ({"sinks": ["wandb"], "sinks_log_interval": 2.5}, "sinks_log_interval must be an integer"),
    ],
)
def test_bad_sinks_options_are_refused(fresh_options, section, match):
    options.load({SECTION: section})
    with pytest.raises(ValueError, match=match):
        parse_sinks()


def test_new_keys_are_declared(fresh_options):
    options.load(
        {
            SECTION: {
                "sinks": [],
                "sinks_log_interval": 2,
                "canonical_names": True,
                "tensorboard_dir": "x",
                "wandb_project": "p",
                "wandb_entity": "e",
                "wandb_run_name": "r",
                "wandb_dir": "d",
                "wandb_mode": "offline",
            }
        }
    )
    options.validate()


# ---- TensorBoard -----------------------------------------------------------------------------------------------------


def test_tensorboard_event_files_are_written_and_parsed_back(fresh_options, tmp_path):
    options.load({SECTION: {"sinks": ["tensorboard"], "tensorboard_dir": str(tmp_path / "tb")}})
    sink = TensorBoardSink()
    sink.on_train_begin(Trainer())
    assert sink.active
    sink.on_step_end(Trainer(), 1, {"loss": 0.5, "grad_norm": float("nan"), "mfu": 0.25, "note": "x"})
    sink.on_step_end(Trainer(), 2, {"loss": 0.4})
    sink.on_train_end(Trainer())
    assert not sink.active
    scalars = _tb_scalars(tmp_path / "tb")
    assert scalars["loss"] == [(1, pytest.approx(0.5)), (2, pytest.approx(0.4))]
    assert scalars["mfu"] == [(1, pytest.approx(0.25))]
    assert (
        "grad_norm" not in scalars and "note" not in scalars
    )  # non-finite / non-numeric entries are dropped


def test_tensorboard_dir_defaults_under_output_dir(fresh_options, tmp_path):
    options.load({SECTION: {"sinks": ["tensorboard"]}})
    trainer = Trainer()
    trainer.output_dir = str(tmp_path)
    sink = TensorBoardSink()
    sink.on_train_begin(trainer)
    sink.on_step_end(trainer, 1, {"loss": 1.0})
    sink.on_train_end(trainer)
    assert (tmp_path / "tensorboard").is_dir() and _tb_scalars(tmp_path / "tensorboard")["loss"]


def test_tensorboard_writes_run_params_text(fresh_options):
    calls = []

    class W:
        def __init__(self, log_dir):
            calls.append(("dir", log_dir))

        def add_text(self, tag, text, step):
            calls.append(("text", tag, text, step))

        def add_scalar(self, *a):
            calls.append(("scalar",) + a)

        def flush(self):
            calls.append(("flush",))

        def close(self):
            calls.append(("close",))

    options.load({SECTION: {"sinks": ["tensorboard"], "tensorboard_dir": "/d"}})
    sink = TensorBoardSink(writer_cls=W)
    sink.on_train_begin(Trainer())
    sink.on_step_end(Trainer(), 3, {"loss": 2.0})
    sink.on_train_end(Trainer())
    assert [c[0] for c in calls] == ["dir", "text", "scalar", "flush", "close"]
    assert calls[1][1] == "run/params" and f'"{SECTION}.tensorboard_dir": "/d"' in calls[1][2]
    assert calls[2] == ("scalar", "loss", 2.0, 3)


# ---- W&B -------------------------------------------------------------------------------------------------------------


def test_wandb_init_log_and_finish(fresh_options):
    options.load(
        {
            SECTION: {
                "sinks": ["wandb"],
                "wandb_project": "p",
                "wandb_entity": "e",
                "wandb_run_name": "r",
                "wandb_mode": "offline",
                "wandb_dir": "/w",
            }
        }
    )
    fake = FakeWandb()
    sink = WandbSink(module=fake)
    sink.on_train_begin(Trainer())
    sink.on_step_end(Trainer(), 1, {"loss": 0.5, "x": float("inf")})
    sink.on_train_end(Trainer())
    init = fake.calls[0][1]
    assert (init["project"], init["entity"], init["name"], init["mode"], init["dir"]) == (
        "p",
        "e",
        "r",
        "offline",
        "/w",
    )
    assert init["config"]["steps"] == 5 and init["config"][SECTION + ".wandb_project"] == "p"
    assert fake.calls[1:] == [("log", {"loss": 0.5}, 1), ("finish", 0)]


def test_wandb_unset_options_are_not_passed_and_dir_defaults_to_output_dir(fresh_options):
    options.load({SECTION: {"sinks": ["wandb"]}})
    fake = FakeWandb()
    trainer = Trainer()
    trainer.output_dir = "/out"
    sink = WandbSink(module=fake)
    sink.on_train_begin(trainer)
    assert set(fake.calls[0][1]) == {"config", "dir"} and fake.calls[0][1]["dir"] == "/out"


def test_wandb_abort_finishes_with_failure_exit_code_once(fresh_options):
    options.load({SECTION: {"sinks": ["wandb"]}})
    fake = FakeWandb()
    sink = WandbSink(module=fake)
    sink.on_train_begin(Trainer())
    sink.on_train_abort(Trainer())
    sink.on_train_end(Trainer())  # already closed: no second finish
    assert fake.calls[-1] == ("finish", 1) and sum(c[0] == "finish" for c in fake.calls) == 1


def test_wandb_real_package_offline_smoke(fresh_options, tmp_path):
    pytest.importorskip("wandb")
    options.load({SECTION: {"sinks": ["wandb"], "wandb_mode": "offline", "wandb_dir": str(tmp_path)}})
    sink = WandbSink()
    sink.on_train_begin(Trainer())
    if not sink.active:
        pytest.skip("wandb could not start offline in this environment")
    sink.on_step_end(Trainer(), 1, {"loss": 1.0})
    sink.on_train_end(Trainer())
    assert any(tmp_path.rglob("*.wandb")) or any(tmp_path.rglob("wandb"))


# ---- shared behaviour ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "make", [lambda: TensorBoardSink(writer_cls=_NoopWriter), lambda: WandbSink(module=FakeWandb())]
)
def test_only_rank_zero_opens_a_sink(fresh_options, monkeypatch, make):
    options.load({SECTION: {"sinks": ["tensorboard", "wandb"]}})
    monkeypatch.setattr(base, "rank", lambda: 1)
    sink = make()
    sink.on_train_begin(Trainer())
    sink.on_step_end(Trainer(), 1, {"loss": 1.0})
    assert not sink.active


def test_sinks_log_interval(fresh_options):
    options.load({SECTION: {"sinks": ["wandb"], "sinks_log_interval": 2}})
    fake = FakeWandb()
    sink = WandbSink(module=fake)
    sink.on_train_begin(Trainer())
    for step in (1, 2, 3, 4):
        sink.on_step_end(Trainer(), step, {"loss": float(step)})
    assert [c[2] for c in fake.calls if c[0] == "log"] == [2, 4]


def test_lagged_on_step_end_is_ignored_and_on_metrics_logs(fresh_options):
    options.load({SECTION: {"sinks": ["wandb"]}})
    fake = FakeWandb()
    sink = WandbSink(module=fake)
    sink.on_train_begin(Trainer())
    lagged = Trainer()
    lagged.lagged = object()
    sink.on_step_end(lagged, 1, {"loss": torch.tensor(1.0)})  # device tensor in flight: must not be touched
    assert not [c for c in fake.calls if c[0] == "log"]
    sink.on_metrics(lagged, 1, {"loss": 1.0})
    assert fake.calls[-1] == ("log", {"loss": 1.0}, 1)


def test_a_device_tensor_raises_like_mlflow(fresh_options):
    options.load({SECTION: {"sinks": ["wandb"]}})
    sink = WandbSink(module=FakeWandb())
    sink.on_train_begin(Trainer())
    with pytest.raises(TypeError, match="wandb got device tensors"):
        sink.on_step_end(Trainer(), 1, {"loss": torch.tensor(1.0)})


def test_backend_errors_do_not_stop_training(fresh_options):
    class BrokenInit(FakeWandb):
        def init(self, **kw):
            raise ConnectionError("no network")

    class BrokenLog(FakeWandb):
        def log(self, data, step=None):
            raise ConnectionError("server down")

        def finish(self, exit_code=0):
            raise ConnectionError("server down")

    options.load({SECTION: {"sinks": ["wandb"]}})
    sink = WandbSink(module=BrokenInit())
    sink.on_train_begin(Trainer())
    assert not sink.active
    sink.on_step_end(Trainer(), 1, {"loss": 1.0})
    sink = WandbSink(module=BrokenLog())
    sink.on_train_begin(Trainer())
    sink.on_step_end(Trainer(), 1, {"loss": 1.0})  # logged, not raised
    assert not sink.active  # a failed write turns the sink off
    sink.on_step_end(Trainer(), 2, {"loss": 1.0})  # no second write, no second traceback
    sink.on_train_end(Trainer())  # finish fails: logged, not raised
    assert not sink.active


def test_a_failed_write_stops_further_writes_but_the_run_is_still_finished(fresh_options):
    class FlakyLog(FakeWandb):
        def log(self, data, step=None):
            self.calls.append(("log", dict(data), step))
            raise ConnectionError("server down")

    options.load({SECTION: {"sinks": ["wandb"]}})
    fake = FlakyLog()
    sink = WandbSink(module=fake)
    sink.on_train_begin(Trainer())
    for step in (1, 2, 3):
        sink.on_step_end(Trainer(), step, {"loss": 1.0})
    assert [c[0] for c in fake.calls] == ["init", "log"]
    assert not sink.active
    sink.on_train_end(Trainer())
    assert fake.calls[-1] == ("finish", 0)


def test_wandb_steps_replayed_after_a_rollback_are_kept_with_the_training_step(fresh_options):
    options.load({SECTION: {"sinks": ["wandb"]}})
    fake = FakeWandb()
    sink = WandbSink(module=fake)
    sink.on_train_begin(Trainer())
    for step in (1, 2, 3, 2, 3, 4):  # a rollback to step 1 replays 2 and 3
        sink.on_step_end(Trainer(), step, {"loss": float(step)})
    logs = [c for c in fake.calls if c[0] == "log"]
    assert [c[2] for c in logs] == [1, 2, 3, 4, 5, 6]  # wandb sees a monotone step
    assert ["train_step" in c[1] for c in logs] == [False, False, False, True, True, True]
    assert [c[1]["train_step"] for c in logs[3:]] == [2.0, 3.0, 4.0]


# ---- the callback ----------------------------------------------------------------------------------------------------


def test_callback_is_registered_after_the_metrics_callback():
    from primus.backends.diffusion.diffusers import components, protocols
    from primus.backends.diffusion.diffusers.metrics.register import MetricsCallback

    components.load_all()
    cbs = protocols.extension_points.step_callbacks
    kinds = [type(c) for c in cbs]
    assert kinds.count(SinksCallback) == 1
    assert kinds.index(MetricsCallback) < kinds.index(SinksCallback)


def test_callback_builds_only_the_requested_sinks(fresh_options, monkeypatch):
    monkeypatch.setattr(cbmod, "TensorBoardSink", lambda: _Probe("tb"))
    monkeypatch.setattr(cbmod, "WandbSink", lambda: _Probe("wandb"))
    cb = SinksCallback()
    cb.on_train_begin(Trainer())
    assert cb.sinks == []
    options.load({SECTION: {"sinks": ["wandb"]}})
    cb.on_train_begin(Trainer())
    assert [s.tag for s in cb.sinks] == ["wandb"]
    options.load({SECTION: {"sinks": ["tensorboard", "wandb", "mlflow"]}})
    cb.on_train_begin(Trainer())
    assert [s.tag for s in cb.sinks] == ["tb", "wandb"]  # mlflow has its own callback
    cb.on_step_end(Trainer(), 1, {})
    cb.on_metrics(Trainer(), 1, {})
    cb.on_train_end(Trainer())
    cb.on_train_abort(Trainer())
    assert cb.sinks[0].events == ["begin", "step_end", "metrics", "end", "abort"]


class _Probe:
    def __init__(self, tag):
        self.tag, self.events = tag, []

    def on_train_begin(self, t):
        self.events.append("begin")

    def on_step_end(self, t, s, m):
        self.events.append("step_end")

    def on_metrics(self, t, s, m):
        self.events.append("metrics")

    def on_train_end(self, t):
        self.events.append("end")

    def on_train_abort(self, t):
        self.events.append("abort")


def test_setup_refuses_a_missing_package_and_a_bad_option(fresh_options, monkeypatch):
    cb = SinksCallback()
    options.load({SECTION: {"sinks": ["wandb"]}})
    monkeypatch.setattr(cbmod, "import_wandb", lambda: None)
    with pytest.raises(RuntimeError, match="wandb package is not installed"):
        cb.on_setup(Trainer())
    options.load({SECTION: {"sinks": ["tensorboard"]}})
    monkeypatch.setattr(cbmod, "import_writer", lambda: None)
    with pytest.raises(RuntimeError, match="tensorboard is not importable"):
        cb.on_setup(Trainer())
    options.load({SECTION: {"sinks": ["nope"]}})
    with pytest.raises(ValueError, match="unknown"):
        cb.on_setup(Trainer())
    # every rank refuses a bad canonical_names at setup, not rank 0 at train begin
    options.load({SECTION: {"canonical_names": "maybe"}})
    with pytest.raises(ValueError, match="canonical_names"):
        cb.on_setup(Trainer())
    options.load(
        {SECTION: {"sinks": ["mlflow"]}}
    )  # mlflow is not refused at setup (legacy warn-and-continue)
    cb.on_setup(Trainer())
    options.load({})
    cb.on_setup(Trainer())


# ---- through the loop ------------------------------------------------------------------------------------------------


def test_tensorboard_and_mlflow_see_the_same_names_and_values_in_sync_and_sync_free_loops(
    fresh_options, tmp_path
):
    class Mlflow:
        def __init__(self):
            self.logged = []

        def log_metrics(self, metrics, step=None, synchronous=None):
            self.logged.append((step, dict(metrics)))

    def run(sync_free):
        options.load(
            {SECTION: {"sinks": ["tensorboard"], "tensorboard_dir": str(tmp_path / f"tb{int(sync_free)}")}}
        )
        ext = ExtensionPoints()
        ml = Mlflow()
        mcb = MLflowCallback(mlflow_module=ml, enabled=True)
        mcb._mlflow, mcb._interval = ml, 1
        mcb.on_train_begin = lambda trainer: None  # keep the injected module
        ext.add_step_callback(mcb)
        ext.add_step_callback(SinksCallback())
        loop(4, sync_free, ext=ext, lag=sync_free).run(resume=False)
        return ml.logged, _tb_scalars(tmp_path / f"tb{int(sync_free)}")

    for sync_free in (False, True):
        logged, scalars = run(sync_free)
        names = {k for _, m in logged for k in m}
        assert names and set(scalars) == names, (sync_free, set(scalars) ^ names)
        for step, metrics in logged:
            for key, value in metrics.items():
                assert dict(scalars[key])[step] == pytest.approx(value, rel=1e-6), (sync_free, key, step)


# ---- the shared perf/* vocabulary (primus.tools.metrics) ---------------------------------------------------------------

_STEP = {
    "loss": 0.5,
    "step_time_ms": 250.0,
    "samples_per_s": 32.0,
    "tokens_per_s": 8000.0,
    "tflops_per_gpu": 120.0,
    "mem_peak_allocated_gb": 40.0,
    "mem_peak_reserved_gb": 50.0,
}


def test_canonical_names_come_from_the_shared_schema_and_are_per_gpu():
    from primus.backends.diffusion.diffusers.metrics import vocabulary
    from primus.tools.metrics import schema

    got = vocabulary.canonical(_STEP, 8)
    assert got == {
        schema.PERF_ITERATION_TIME_MS: 250.0,
        schema.PERF_SAMPLES_PER_SEC_PER_GPU: 4.0,
        schema.PERF_TPS_TOKENS_PER_SEC_PER_GPU: 1000.0,
        schema.PERF_THROUGHPUT_TFLOPS_PER_GPU: 120.0,
        schema.PERF_MAX_MEMORY_ALLOCATED_GB: 40.0,
    }
    assert vocabulary.canonical({"loss": 1.0}, 8) == {}  # absent metrics are omitted, not published empty


@pytest.mark.parametrize("on", [False, True])
def test_canonical_names_are_off_by_default_and_additive_when_on(fresh_options, on):
    options.load({SECTION: {"sinks": ["wandb"], **({"canonical_names": True} if on else {})}})
    fake = FakeWandb()
    sink = WandbSink(module=fake)
    t = Trainer()
    t.module_world_size = 8
    sink.on_train_begin(t)
    sink.on_step_end(t, 1, dict(_STEP))
    logged = [c[1] for c in fake.calls if c[0] == "log"][0]
    assert {k: logged[k] for k in _STEP} == _STEP  # existing keys unchanged either way
    perf = {k for k in logged if k.startswith("perf/")}
    assert bool(perf) is on
    if on:
        assert logged["perf/samples_per_sec_per_gpu"] == 4.0 and len(perf) == 5


@pytest.mark.parametrize("on", [False, True])
def test_the_run_parameters_carry_the_tflops_convention_with_the_shared_names(fresh_options, on):
    from primus.backends.diffusion.diffusers.metrics.sinks.base import run_params

    options.load({SECTION: {"sinks": ["wandb"], **({"canonical_names": True} if on else {})}})
    params = run_params(Trainer())
    assert ("tflops_convention" in params) is on
    if on:
        assert params["tflops_convention"] == "model_flops"


def test_mlflow_gets_the_same_canonical_names(fresh_options):
    class Ml:
        def __init__(self):
            self.metrics = []

        def active_run(self):
            return object()

        def log_params(self, p):
            pass

        def log_metrics(self, m, step=None, synchronous=None):
            self.metrics.append(dict(m))

    options.load({SECTION: {"mlflow": True, "canonical_names": True}})
    ml = Ml()
    cb = MLflowCallback(mlflow_module=ml)
    t = Trainer()
    t.module_world_size = 4
    cb.on_train_begin(t)
    cb.on_step_end(t, 1, dict(_STEP))
    assert ml.metrics[0]["perf/samples_per_sec_per_gpu"] == 8.0 and ml.metrics[0]["step_time_ms"] == 250.0
