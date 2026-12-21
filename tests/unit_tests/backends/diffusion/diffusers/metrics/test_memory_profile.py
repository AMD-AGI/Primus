###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Memory metrics (fake device counters, max over ranks on two gloo processes) and the profiler window option."""

import json
import os
import socket
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

import torch.multiprocessing as mp  # noqa: E402

from primus.backends.diffusion.diffusers.metrics import register  # noqa: E402
from primus.backends.diffusion.diffusers.metrics.config import (  # noqa: E402
    SECTION,
    ProfileConfig,
)
from primus.backends.diffusion.diffusers.metrics.memory import (  # noqa: E402
    GIB,
    MemoryCallback,
    max_over_ranks,
)
from primus.backends.diffusion.diffusers.metrics.profile import (  # noqa: E402
    ProfilerCallback,
    check_window,
)


# ------------------------------------------------------------------------------------------ memory
class FakeDevice:
    def __init__(self, peaks):
        self.peaks, self.resets = list(peaks), 0

    def read(self):
        return self.peaks.pop(0) if self.peaks else None

    def reset(self):
        self.resets += 1


def test_memory_is_off_by_default_and_reads_nothing(fresh_options):
    dev = FakeDevice([(1, 2)])
    cb = MemoryCallback.from_options(read=dev.read, reset=dev.reset)
    m = {}
    cb.on_train_begin(None)
    cb.on_step_end(None, 1, m)
    assert m == {} and dev.resets == 0 and dev.peaks == [(1, 2)]


def test_memory_reports_gib_at_the_interval_with_the_running_max_and_resets_every_step():
    G = 1 << 30
    # per-step peaks: step 2's is the larger one and must survive to the report at step 2 (and step 1's to the next)
    dev = FakeDevice([(1 * G, 9 * G), (2 * G, 3 * G), (4 * G, 5 * G), (1 * G, 1 * G)])
    cb = MemoryCallback(enabled=True, interval=2, read=dev.read, reset=dev.reset, reduce=list)
    cb.on_train_begin(None)
    out = []
    for step in range(1, 5):
        m = {}
        cb.on_step_end(None, step, m)
        out.append(m)
    assert out[0] == out[2] == {}
    assert out[1] == {"mem_peak_allocated_gb": 2.0, "mem_peak_reserved_gb": 9.0}  # max of steps 1 and 2
    assert out[3] == {"mem_peak_allocated_gb": 4.0, "mem_peak_reserved_gb": 5.0}  # max of steps 3 and 4
    assert dev.resets == 1 + 4  # at train begin and after every step read


def test_a_peak_in_a_skipped_step_is_not_lost():
    G = 1 << 30
    dev = FakeDevice([(8 * G, 8 * G), (1 * G, 1 * G), (1 * G, 1 * G)])  # the spike is in step 1 of 3
    cb = MemoryCallback(enabled=True, interval=3, read=dev.read, reset=dev.reset, reduce=list)
    cb.on_train_begin(None)
    m = {}
    for step in (1, 2, 3):
        m = {}
        cb.on_step_end(None, step, m)
    assert m["mem_peak_allocated_gb"] == 8.0


def test_checkpoint_save_peaks_are_included():
    G = 1 << 30
    cur = {"p": (1 * G, 1 * G)}
    cb = MemoryCallback(enabled=True, interval=2, read=lambda: cur["p"], reset=lambda: None, reduce=list)
    cb.on_train_begin(None)
    cb.on_step_end(None, 1, {})
    cur["p"] = (6 * G, 7 * G)  # the save after step 1 peaks higher
    cb.on_checkpoint(None, 1, "x")
    cur["p"] = (1 * G, 1 * G)
    m = {}
    cb.on_step_end(None, 2, m)
    assert m == {"mem_peak_allocated_gb": 6.0, "mem_peak_reserved_gb": 7.0}


def test_train_end_reduces_once_and_covers_the_final_save():
    G = 1 << 30
    cur = {"p": (2 * G, 2 * G)}
    reduced = []
    lines = []

    def reduce(v):
        reduced.append(list(v))
        return v

    cb = MemoryCallback(
        enabled=True, interval=100, read=lambda: cur["p"], reset=lambda: None, reduce=reduce, log=lines.append
    )
    cb.on_train_begin(None)
    for step in (1, 2, 3):
        cb.on_step_end(None, step, {})
    assert reduced == []  # no report step in between: no reduce
    cur["p"] = (11 * G, 12 * G)  # final save / save_pretrained
    cb.on_train_end(None)
    assert len(reduced) == 1
    assert cb.final == {"mem_peak_allocated_final_gb": 11.0, "mem_peak_reserved_final_gb": 12.0}
    assert lines and "11.00" in lines[0]


def test_abort_does_no_collective():
    reduced = []
    cb = MemoryCallback(
        enabled=True, read=lambda: (1, 1), reset=lambda: None, reduce=lambda v: reduced.append(v) or v
    )
    cb.on_train_begin(None)
    assert not hasattr(cb, "on_train_abort") or cb.on_train_abort(None) is None
    assert reduced == []


class _SyncSpy:
    """Counts every way a step could synchronize the host or run a collective."""

    def __init__(self, monkeypatch):
        self.counts = {"all_reduce": 0, "tolist": 0, "item": 0, "synchronize": 0, "barrier": 0}
        import torch.distributed as dist

        def count(name, fn=None):
            def wrapper(*a, **k):
                self.counts[name] += 1
                return fn(*a, **k) if fn else None

            return wrapper

        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dist, "get_backend", lambda *a, **k: "gloo")
        monkeypatch.setattr(dist, "all_reduce", count("all_reduce"))
        monkeypatch.setattr(dist, "barrier", count("barrier"))
        monkeypatch.setattr(torch.cuda, "synchronize", count("synchronize"))
        monkeypatch.setattr(torch.Tensor, "tolist", count("tolist", torch.Tensor.tolist))
        monkeypatch.setattr(torch.Tensor, "item", count("item", torch.Tensor.item))

    def total(self):
        return sum(self.counts.values())


def test_no_collective_and_no_host_sync_between_report_steps(monkeypatch):
    """Sync count with the real reduction on a patched process group: between reports and on every checkpoint read
    the callback does 0 collectives and 0 host reads of device values; one reduce (one all_reduce + one read-back)
    per report step and one at train end."""
    G = 1 << 30
    cb = MemoryCallback(enabled=True, interval=10, read=lambda: (G, G), reset=lambda: None)
    spy = _SyncSpy(monkeypatch)
    cb.on_train_begin(None)
    for step in range(1, 10):  # steps 1..9: no report step
        cb.on_step_end(None, step, {})
        if step == 4:
            cb.on_checkpoint(None, step, "x")
    assert spy.total() == 0, spy.counts
    m = {}
    cb.on_step_end(None, 10, m)  # the report step
    assert spy.counts["all_reduce"] == 1 and spy.counts["tolist"] == 1
    cb.on_train_end(None)  # once more at the end
    assert spy.counts["all_reduce"] == 2 and spy.counts["tolist"] == 2
    assert spy.counts["synchronize"] == spy.counts["barrier"] == spy.counts["item"] == 0


def test_memory_without_a_gpu_reports_nothing():
    cb = MemoryCallback(enabled=True, read=lambda: None, reset=lambda: None)
    m = {}
    cb.on_step_end(None, 1, m)
    assert m == {}


def test_memory_options_are_declared_and_validated(fresh_options):
    fresh_options.load({SECTION: {"memory": True, "memory_interval": 5}})
    fresh_options.validate()
    cb = MemoryCallback.from_options()
    assert cb.enabled and cb.interval == 5
    fresh_options.load({SECTION: {"memory_interval": 0}})
    with pytest.raises(ValueError, match="memory_interval"):
        MemoryCallback.from_options()


def test_the_default_reduction_is_the_identity_without_a_process_group():
    assert max_over_ranks([1.0, 2.0]) == [1.0, 2.0]


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _max_worker(rank, world, port, outdir):
    import torch.distributed as dist

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        # rank 0 has the larger reserved peak, rank 1 the larger allocated peak: each metric takes its own maximum
        peaks = {0: (3 << 30, 9 << 30), 1: (7 << 30, 4 << 30)}[rank]
        cb = MemoryCallback(enabled=True, read=lambda: peaks, reset=lambda: None)
        m = {}
        cb.on_step_end(None, 1, m)
        assert m == {"mem_peak_allocated_gb": 7.0, "mem_peak_reserved_gb": 9.0}, m
        open(os.path.join(outdir, f"ok{rank}"), "w").close()
    finally:
        dist.destroy_process_group()


def test_memory_is_the_max_over_two_gloo_ranks(tmp_path):
    mp.spawn(_max_worker, args=(2, _free_port(), str(tmp_path)), nprocs=2, join=True)
    assert (tmp_path / "ok0").exists() and (tmp_path / "ok1").exists()


# ------------------------------------------------------------------------------------------ profile option
def _load(fresh_options, profile):
    fresh_options.load({SECTION: {"profile": profile}})
    return ProfileConfig.from_options()


def test_profile_is_off_when_unset(fresh_options):
    fresh_options.load({SECTION: {}})
    assert ProfileConfig.from_options() is None


def test_profile_defaults_and_values(fresh_options):
    c = _load(fresh_options, {"start_step": 25})
    assert (c.start_step, c.num_steps, c.ranks, c.end_step) == (25, 5, (0,), 29)
    c = _load(fresh_options, {"start_step": 3, "num_steps": 2, "ranks": [0, 3]})
    assert (c.start_step, c.num_steps, c.ranks, c.end_step) == (3, 2, (0, 3), 4)
    assert _load(fresh_options, {"start_step": 3, "ranks": 2}).ranks == (2,)
    fresh_options.validate()  # the key is declared


@pytest.mark.parametrize(
    "bad,match",
    [
        ({"num_steps": 2}, "start_step is required"),
        ({"start_step": 0}, ">= 1"),
        ({"start_step": 1, "num_steps": 0}, ">= 1"),
        ({"start_step": "3"}, "integer"),
        ({"start_step": True}, "integer"),
        ({"start_step": 1, "ranks": []}, "non-empty"),
        ({"start_step": 1, "ranks": [0, 0]}, "distinct"),
        ({"start_step": 1, "ranks": [-1]}, ">= 0"),
        ({"start_step": 1, "ranks": "all"}, "list"),
        ({"start_step": 1, "stop": 3}, "unknown"),
        (7, "mapping"),
    ],
)
def test_profile_validation(fresh_options, bad, match):
    with pytest.raises(ValueError, match=match):
        _load(fresh_options, bad)


def test_profile_window_must_fit_the_run_and_have_an_output_dir():
    cfg = ProfileConfig(start_step=8, num_steps=5)
    with pytest.raises(ValueError, match="output_dir"):
        check_window(cfg, {"steps": 20})
    with pytest.raises(ValueError, match="end inside the run"):
        check_window(cfg, {"steps": 10, "output_dir": "x"})
    check_window(cfg, {"steps": 12, "output_dir": "x"})


def test_profile_ranks_are_checked_against_the_world_size():
    cfg = ProfileConfig(start_step=2, num_steps=2, ranks=(0, 8))
    training = {"steps": 10, "output_dir": "x"}
    check_window(cfg, training)  # no world given: not checked
    check_window(cfg, training, 16)
    with pytest.raises(ValueError, match=r"ranks \[8\] are not ranks of this run \(world size 8\)"):
        check_window(cfg, training, 8)


def test_profile_warmup_steps_validation_and_start(fresh_options):
    c = _load(fresh_options, {"start_step": 5, "num_steps": 2, "warmup_steps": 2})
    assert (c.warmup_steps, c.first_step, c.end_step) == (2, 3, 6)
    assert _load(fresh_options, {"start_step": 5}).warmup_steps == 0
    for bad in (5, -1):  # warm-up must leave step 1 or later as the first profiled step
        with pytest.raises(ValueError, match="warmup_steps must be 0..start_step-1"):
            _load(fresh_options, {"start_step": 5, "warmup_steps": bad})
    with pytest.raises(ValueError, match="warmup_steps must be an integer"):
        _load(fresh_options, {"start_step": 5, "warmup_steps": "1"})
    fresh_options.validate()


def test_metrics_callback_refuses_a_rank_outside_the_world_at_setup(fresh_options, tmp_path, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "4")
    cb = register.MetricsCallback()
    trainer = SimpleNamespace(
        backend_args=SimpleNamespace(sections={"training": {"steps": 10, "output_dir": str(tmp_path)}})
    )
    fresh_options.load({SECTION: {"profile": {"start_step": 2, "num_steps": 2, "ranks": [0, 4]}}})
    with pytest.raises(ValueError, match="world size 4"):
        cb.on_setup(trainer)
    fresh_options.load({SECTION: {"profile": {"start_step": 2, "num_steps": 2, "ranks": [0, 3]}}})
    cb.on_setup(trainer)


def test_metrics_callback_refuses_bad_options_at_setup(fresh_options, tmp_path):
    cb = register.MetricsCallback()
    trainer = SimpleNamespace(
        backend_args=SimpleNamespace(sections={"training": {"steps": 10, "output_dir": str(tmp_path)}})
    )
    fresh_options.load({SECTION: {"profile": {"start_step": 9, "num_steps": 5}}})
    with pytest.raises(ValueError, match="end inside the run"):
        cb.on_setup(trainer)
    fresh_options.load({SECTION: {"memory_interval": 0}})
    with pytest.raises(ValueError, match="memory_interval"):
        cb.on_setup(trainer)
    fresh_options.load({SECTION: {"profile": {"start_step": 2, "num_steps": 3}, "memory": True}})
    cb.on_setup(trainer)


# ------------------------------------------------------------------------------------------ profile window
class FakeProfiler:
    instances = []

    def __init__(self, schedule=None):
        self.events = []
        self.schedule = schedule
        FakeProfiler.instances.append(self)

    def step(self):
        self.events.append("step")

    def start(self):
        self.events.append("start")

    def stop(self):
        self.events.append("stop")

    def export_chrome_trace(self, path):
        self.events.append("export")
        with open(path, "w") as f:
            json.dump({"traceEvents": []}, f)


def _drive(cb, trainer, steps):
    cb.on_train_begin(trainer)
    for done in range(steps):  # the loop: on_step_begin(step) with the 0-based step, on_step_end(step + 1)
        trainer.step = done
        cb.on_step_begin(trainer, done)
        trainer.step = done + 1
        cb.on_step_end(trainer, done + 1, {})
    cb.on_train_end(trainer)


@pytest.fixture
def fake_profilers():
    FakeProfiler.instances = []
    return FakeProfiler


def test_window_starts_and_stops_on_the_configured_steps(tmp_path, fake_profilers):
    seen = []

    class Spy(FakeProfiler):
        def start(self):
            seen.append(("start", trainer.step))
            super().start()

        def stop(self):
            seen.append(("stop", trainer.step))
            super().stop()

    trainer = SimpleNamespace(step=0, output_dir=str(tmp_path))
    cb = ProfilerCallback(
        ProfileConfig(start_step=3, num_steps=2), make_profiler=Spy, rank=lambda: 0, log=lambda m: None
    )
    _drive(cb, trainer, 6)
    assert seen == [("start", 2), ("stop", 4)]  # begins step 3 (0-based 2), ends step 4
    assert cb.traces == [str(tmp_path / "profile" / "rank0" / "trace_steps_3-4.json")]
    assert os.path.exists(cb.traces[0]) and len(fake_profilers.instances) == 1


def test_only_selected_ranks_profile(tmp_path, fake_profilers):
    cfg = ProfileConfig(start_step=1, num_steps=1, ranks=(1,))
    for rank, expect in ((0, 0), (1, 1)):
        FakeProfiler.instances = []
        cb = ProfilerCallback(cfg, make_profiler=FakeProfiler, rank=lambda r=rank: r, log=lambda m: None)
        _drive(cb, SimpleNamespace(step=0, output_dir=str(tmp_path)), 2)
        assert len(FakeProfiler.instances) == expect
    assert (tmp_path / "profile" / "rank1" / "trace_steps_1-1.json").exists()
    assert not (tmp_path / "profile" / "rank0").exists()


def test_off_without_a_window(tmp_path, fake_profilers):
    cb = ProfilerCallback(None, make_profiler=FakeProfiler, rank=lambda: 0)
    _drive(cb, SimpleNamespace(step=0, output_dir=str(tmp_path)), 3)
    assert FakeProfiler.instances == [] and cb.traces == []


def test_a_run_ending_inside_the_window_writes_a_partial_trace(tmp_path, fake_profilers):
    cb = ProfilerCallback(
        ProfileConfig(start_step=2, num_steps=5),
        make_profiler=FakeProfiler,
        rank=lambda: 0,
        log=lambda m: None,
    )
    _drive(cb, SimpleNamespace(step=0, output_dir=str(tmp_path)), 3)
    assert cb.traces == [str(tmp_path / "profile" / "rank0" / "trace_steps_2-6_partial.json")]
    cb2 = ProfilerCallback(
        ProfileConfig(start_step=2, num_steps=5),
        make_profiler=FakeProfiler,
        rank=lambda: 0,
        log=lambda m: None,
    )
    trainer = SimpleNamespace(step=0, output_dir=str(tmp_path / "b"))
    cb2.on_step_begin(trainer, 1)
    cb2.on_train_abort(trainer)
    assert cb2.traces[0].endswith("_partial.json") and cb2._prof is None


def test_resuming_past_the_window_start_says_so(tmp_path, fake_profilers):
    lines = []
    cb = ProfilerCallback(
        ProfileConfig(start_step=2, num_steps=1), make_profiler=FakeProfiler, rank=lambda: 0, log=lines.append
    )
    cb.on_train_begin(SimpleNamespace(step=5, output_dir=str(tmp_path)))
    assert any("no trace" in line for line in lines)


def test_a_real_cpu_profile_of_two_steps_writes_a_chrome_trace(tmp_path):
    cb = ProfilerCallback(ProfileConfig(start_step=2, num_steps=2), rank=lambda: 0, log=lambda m: None)
    trainer = SimpleNamespace(step=0, output_dir=str(tmp_path))
    x = torch.randn(64, 64)
    cb.on_train_begin(trainer)
    for done in range(4):
        trainer.step = done
        cb.on_step_begin(trainer, done)
        (x @ x).sum().item()
        trainer.step = done + 1
        cb.on_step_end(trainer, done + 1, {})
    path = tmp_path / "profile" / "rank0" / "trace_steps_2-3.json"
    assert path.exists()
    events = json.loads(path.read_text())["traceEvents"]
    assert any("matmul" in e.get("name", "") or "mm" in e.get("name", "") for e in events)


def test_warmup_starts_the_profiler_early_on_a_schedule_and_the_trace_keeps_the_window(
    tmp_path, fake_profilers
):
    cb = ProfilerCallback(
        ProfileConfig(start_step=4, num_steps=2, warmup_steps=2),
        make_profiler=FakeProfiler,
        rank=lambda: 0,
        log=lambda m: None,
    )
    trainer = SimpleNamespace(step=0, output_dir=str(tmp_path))
    _drive(cb, trainer, 7)
    (prof,) = fake_profilers.instances
    # starts at step 2 (4 - 2 warm-up steps), advanced at the end of steps 2..5, stops after step 5
    assert prof.events == ["start", "step", "step", "step", "step", "stop", "export"]
    assert prof.schedule is not None
    assert cb.traces == [str(tmp_path / "profile" / "rank0" / "trace_steps_4-5.json")]


def test_no_schedule_without_warmup(tmp_path, fake_profilers):
    cb = ProfilerCallback(
        ProfileConfig(start_step=2, num_steps=1),
        make_profiler=FakeProfiler,
        rank=lambda: 0,
        log=lambda m: None,
    )
    _drive(cb, SimpleNamespace(step=0, output_dir=str(tmp_path)), 3)
    (prof,) = fake_profilers.instances
    assert prof.schedule is None and "step" not in prof.events


def test_a_real_cpu_profile_with_warmup_writes_the_active_window(tmp_path):
    cb = ProfilerCallback(
        ProfileConfig(start_step=3, num_steps=2, warmup_steps=1), rank=lambda: 0, log=lambda m: None
    )
    trainer = SimpleNamespace(step=0, output_dir=str(tmp_path))
    x = torch.randn(64, 64)
    cb.on_train_begin(trainer)
    for done in range(5):
        trainer.step = done
        cb.on_step_begin(trainer, done)
        (x @ x).sum().item()
        trainer.step = done + 1
        cb.on_step_end(trainer, done + 1, {})
    path = tmp_path / "profile" / "rank0" / "trace_steps_3-4.json"
    assert path.exists() and cb.traces == [str(path)]
    assert any(
        "mm" in e.get("name", "") or "matmul" in e.get("name", "")
        for e in json.loads(path.read_text())["traceEvents"]
    )


def test_a_failing_export_during_abort_does_not_mask_the_original_error(tmp_path, fake_profilers):
    lines = []

    class Broken(FakeProfiler):
        def export_chrome_trace(self, path):
            raise OSError("disk full")

    cb = ProfilerCallback(
        ProfileConfig(start_step=1, num_steps=3), make_profiler=Broken, rank=lambda: 0, log=lines.append
    )
    trainer = SimpleNamespace(step=0, output_dir=str(tmp_path))
    cb.on_step_begin(trainer, 0)
    cb.on_train_abort(trainer)  # must not raise
    assert cb._prof is None and any("disk full" in line for line in lines)
    # at a normal train end the same failure is still raised
    cb2 = ProfilerCallback(
        ProfileConfig(start_step=1, num_steps=3), make_profiler=Broken, rank=lambda: 0, log=lambda m: None
    )
    cb2.on_step_begin(trainer, 0)
    with pytest.raises(OSError, match="disk full"):
        cb2.on_train_end(trainer)


def test_the_original_error_survives_through_the_loop_when_the_profile_export_fails(tmp_path, fake_profilers):
    from primus.backends.diffusion.diffusers.protocols import ExtensionPoints

    class Broken(FakeProfiler):
        def export_chrome_trace(self, path):
            raise OSError("disk full")

    cb = ProfilerCallback(
        ProfileConfig(start_step=1, num_steps=3), make_profiler=Broken, rank=lambda: 0, log=lambda m: None
    )
    ext = ExtensionPoints()
    ext.add_step_callback(cb)
    trainer = SimpleNamespace(step=0, output_dir=str(tmp_path))
    cb.on_step_begin(trainer, 0)
    try:
        try:
            raise RuntimeError("the real failure")
        except BaseException:
            ext.fire_optional("on_train_abort", trainer)
            raise
    except RuntimeError as e:
        assert str(e) == "the real failure"
