###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Event step timing (fake events: lagged resolve, no sync on the step path), the data-wait metric, tokens/s and
``run_summary.json`` (schema, rank 0 only, config hash)."""

import json
import time
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from primus.backends.diffusion.diffusers.metrics.memory import (  # noqa: E402
    MemoryCallback,
)
from primus.backends.diffusion.diffusers.metrics.summary import (  # noqa: E402
    FILE_NAME,
    SCHEMA_VERSION,
    RunSummaryCallback,
    config_hash,
)
from primus.backends.diffusion.diffusers.metrics.timing import (  # noqa: E402
    HostEvent,
    StepTimingCallback,
    tokens_per_sample,
)


class FakeEvent:
    """Device-event stand-in: ``record`` stamps a fake device clock; ``query`` is true once ``ready``."""

    log = []
    clock = {"t": 0.0}
    ready_after = {}  # n-th event created -> number of step ends after which it is complete

    def __init__(self):
        self.t, self.done = 0.0, True
        self.syncs = 0

    def record(self):
        self.t = FakeEvent.clock["t"]

    def query(self):
        FakeEvent.log.append("query")
        return self.done

    def synchronize(self):
        FakeEvent.log.append("synchronize")
        self.done = True

    def elapsed_time(self, end):
        FakeEvent.log.append("elapsed")
        assert self.done and end.done, "elapsed_time on an unfinished event would block the host"
        return (end.t - self.t) * 1000.0


def _trainer(batch_size=2, latents_shape=(2, 16, 8, 60, 104), wait_s=0.0):
    latents = torch.zeros(*latents_shape)
    batch = {"latents": latents, "conditioning": None}
    eng = SimpleNamespace(get_data_parallel_size=lambda: 4, _base_model=lambda: SimpleNamespace())
    return SimpleNamespace(
        step=0, engine=eng, last_batch=batch, step_batches=[batch], last_data_wait_s=wait_s
    )


@pytest.fixture(autouse=True)
def _reset_fake():
    FakeEvent.log, FakeEvent.clock["t"] = [], 0.0


def _run_steps(cb, trainer, durations):
    out = []
    cb.on_train_begin(trainer)
    for i, d in enumerate(durations, start=1):
        cb.on_step_begin(trainer, i - 1)
        FakeEvent.clock["t"] += d
        m = {}
        cb.on_step_end(trainer, i, m)
        out.append(m)
    return out


def test_step_time_ms_and_tokens_per_s_from_events_same_step():
    cb = StepTimingCallback(make_event=FakeEvent)
    tr = _trainer()
    metrics = _run_steps(cb, tr, [0.5, 0.25])
    assert metrics[0]["step_time_ms"] == pytest.approx(500.0)
    assert "step_time_step" not in metrics[0]
    # 2 samples x dp 4 = 8 samples, 8 x 60 x 104 / 4 = 12480 tokens each
    assert tr.engine and cb.tokens_per_sample_value == 12480 and cb.samples_per_step == 8
    assert metrics[1]["tokens_per_s"] == pytest.approx(8 * 12480 / 0.25)
    cb.on_train_end(tr)
    assert [cb.records[s]["step_time_ms"] for s in (1, 2)] == [pytest.approx(500.0), pytest.approx(250.0)]


def test_a_late_event_is_resolved_one_step_late_without_blocking():
    class Late(FakeEvent):
        made = 0

        def __init__(self):
            super().__init__()
            Late.made += 1
            self.n = Late.made
            self.done = self.n not in (2, 3, 4)  # the end event of step 1 (the 2nd event) is not ready

    Late.made = 0
    cb = StepTimingCallback(make_event=Late)
    tr = _trainer()
    cb.on_train_begin(tr)
    ms = []
    for i, d in enumerate([0.1, 0.2, 0.3], start=1):
        cb.on_step_begin(tr, i - 1)
        FakeEvent.clock["t"] += d
        m = {}
        cb.on_step_end(tr, i, m)
        ms.append(m)
        if i == 1:
            # step 1's end event (2nd event made) is incomplete here; complete it before step 2's end
            assert "step_time_ms" not in m and len(cb._pending) == 1
            cb._pending[0]["end"].done = True
            cb._pending[0]["start"].done = True
    # step 2's end (4th event) is not ready; the lagged step 1 was resolved at step 2's end
    assert ms[1]["step_time_ms"] == pytest.approx(100.0) and ms[1]["step_time_step"] == 1
    assert "synchronize" not in FakeEvent.log  # nothing on the step path blocks
    for item in cb._pending:
        item["end"].done = item["start"].done = True
    cb.on_train_end(tr)
    assert sorted(cb.records) == [1, 2, 3]
    assert cb.records[3]["step_time_ms"] == pytest.approx(300.0)


def test_train_end_is_the_only_place_that_synchronizes():
    class Never(FakeEvent):
        def __init__(self):
            super().__init__()
            self.done = False

    cb = StepTimingCallback(make_event=Never)
    tr = _trainer()
    cb.on_train_begin(tr)
    for i in (1, 2, 3):
        cb.on_step_begin(tr, i - 1)
        FakeEvent.clock["t"] += 1.0
        cb.on_step_end(tr, i, {})
    assert "synchronize" not in FakeEvent.log and "elapsed" not in FakeEvent.log
    for item in cb._pending:  # the start events are complete in a real run once the end is
        item["start"].done = True
    cb.on_train_end(tr)
    # 3 end events + the 2 next-start events the begin-to-begin periods wait for
    assert FakeEvent.log.count("synchronize") == 5 and len(cb.records) == 3 and len(cb.periods) == 3


def test_disabled_does_nothing():
    cb = StepTimingCallback(enabled=False, make_event=FakeEvent)
    m = {}
    cb.on_step_begin(_trainer(), 0)
    cb.on_step_end(_trainer(), 1, m)
    assert m == {} and FakeEvent.log == []


def test_host_event_fallback_works_without_a_gpu():
    cb = StepTimingCallback(make_event=HostEvent)
    tr = _trainer(latents_shape=(1, 4, 8, 8))
    cb.on_train_begin(tr)
    cb.on_step_begin(tr, 0)
    time.sleep(0.01)
    m = {}
    cb.on_step_end(tr, 1, m)
    assert m["step_time_ms"] >= 9.0 and cb.tokens_per_sample_value == 16


def test_data_wait_is_reported_from_the_loop_measurement():
    cb = StepTimingCallback(make_event=FakeEvent)
    tr = _trainer(wait_s=0.0123)
    m = _run_steps(cb, tr, [0.1])[0]
    assert m["data_wait_ms"] == pytest.approx(12.3)


def test_tokens_per_sample_hook_and_shapes():
    def tr_with(shape, base):
        t = _trainer(latents_shape=shape)
        t.engine._base_model = lambda: base
        return t

    b = lambda shape: {"latents": torch.zeros(*shape)}  # noqa: E731
    assert (
        tokens_per_sample(
            tr_with((1, 3, 4, 8, 8), SimpleNamespace(tokens_per_sample=lambda *a: 7)), b((1, 3, 4, 8, 8))
        )
        == 7
    )
    assert tokens_per_sample(tr_with((1, 3, 4, 8, 8), SimpleNamespace()), b((1, 3, 4, 8, 8))) == 4 * 4 * 4
    patch = SimpleNamespace(config=SimpleNamespace(patch_size=(1, 4, 4)))
    assert tokens_per_sample(tr_with((1, 3, 4, 8, 8), patch), b((1, 3, 4, 8, 8))) == 4 * 2 * 2
    assert tokens_per_sample(tr_with((1, 3, 8, 8), SimpleNamespace()), b((1, 3, 8, 8))) == 16
    assert tokens_per_sample(tr_with((1, 256, 64), SimpleNamespace()), b((1, 256, 64))) == 256
    assert tokens_per_sample(None, {"latents": "x"}) is None


def test_no_device_sync_in_the_step_path_with_real_host_events(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: pytest.fail("synchronize"))
    monkeypatch.setattr(torch.Tensor, "item", lambda self: pytest.fail("item"))
    monkeypatch.setattr(torch.Tensor, "tolist", lambda self: pytest.fail("tolist"))
    cb = StepTimingCallback(make_event=HostEvent)
    tr = _trainer()
    cb.on_train_begin(tr)
    for i in (1, 2, 3):
        cb.on_step_begin(tr, i - 1)
        cb.on_step_end(tr, i, {})


# ------------------------------------------------------------------------------------------ run_summary.json
def _summary_cb(rank=0, mem=None):
    timing = StepTimingCallback(make_event=FakeEvent)
    memory = MemoryCallback(enabled=bool(mem), read=lambda: None, reset=lambda: None)
    memory.final = mem
    cb = RunSummaryCallback(
        timing, memory, rank=lambda: rank, world=lambda: 8, git=lambda: {"sha": "abc", "dirty": False}
    )
    return timing, cb


def _drive_summary(tmp_path, rank=0, mem=None, output_dir="set", objective=None):
    timing, cb = _summary_cb(rank, mem)
    tr = _trainer()
    if objective is not None:
        tr.objective = objective
    tr.output_dir = str(tmp_path) if output_dir == "set" else None
    tr.grad_accum, tr.final_save, tr.run_config = 1, False, {"training": {"steps": 3}}
    for c in (timing, cb):
        c.on_train_begin(tr)
    for i, d in enumerate([2.0, 0.5, 0.3], start=1):
        timing.on_step_begin(tr, i - 1)
        FakeEvent.clock["t"] += d
        m = {"loss": 1.0 / i, "grad_norm": 0.5, "lr": 1e-3}
        timing.on_step_end(tr, i, m)
        cb.on_step_end(tr, i, m)
        tr.step = i
    for c in (timing, cb):
        c.on_train_end(tr)
    return cb


def test_a_summary_of_an_earlier_process_is_removed_at_train_begin_on_rank_0_only(tmp_path, fresh_options):
    """The restart wrapper reads ``run_summary.json`` as "this run finished": a file left by an earlier process of the
    directory must not outlive the start of the next one. Rank 0 removes it; another rank leaves it alone."""
    stale = tmp_path / FILE_NAME
    for rank, kept in ((1, True), (0, False)):
        stale.write_text('{"steps_completed": 3}')
        _, cb = _summary_cb(rank)
        tr = _trainer()
        tr.output_dir = str(tmp_path)
        cb.on_train_begin(tr)
        assert stale.exists() is kept, rank
    _, cb = _summary_cb(0)
    cb.on_train_begin(tr)  # nothing to remove: no error
    tr.output_dir = None
    cb.on_train_begin(tr)  # no output directory: no error


def test_run_summary_schema(tmp_path, fresh_options):
    mem = {"mem_peak_allocated_final_gb": 3.0, "mem_peak_reserved_final_gb": 4.0}
    cb = _drive_summary(tmp_path, mem=mem)
    data = json.loads((tmp_path / FILE_NAME).read_text())
    assert cb.path == str(tmp_path / FILE_NAME) and not list(tmp_path.glob("*.tmp"))
    assert data["schema_version"] == SCHEMA_VERSION
    assert data["git"] == {"sha": "abc", "dirty": False} and data["world_size"] == 8 and data["dp_size"] == 4
    assert data["steps_completed"] == 3 and data["final_save"] is False and data["grad_accum"] == 1
    assert data["samples_per_step"] == 8 and data["tokens_per_sample"] == 12480
    assert data["tokens_per_step"] == 8 * 12480 and data["flops_per_sample"] is None
    assert data["peak_memory"] == mem
    assert len(data["config_hash"]) == 64 and data["run_config"] == {"training": {"steps": 3}}
    assert [s["step"] for s in data["steps"]] == [1, 2, 3]
    assert [s["loss"] for s in data["steps"]] == pytest.approx([1.0, 0.5, 1 / 3])
    assert [s["step_time_ms"] for s in data["steps"]] == pytest.approx([2000.0, 500.0, 300.0])
    assert set(data["steps"][0]) == {
        "step",
        "loss",
        "grad_norm",
        "lr",
        "step_time_ms",
        "step_period_ms",
        "data_wait_ms",
        "tokens_per_s",
    }
    # the first step (warm-up) is excluded from the aggregate
    assert data["step_time_ms"] == {"median": pytest.approx(400.0), "mean": pytest.approx(400.0), "count": 2}


def test_run_summary_carries_the_noise_ahead_counters_only_when_the_objective_keeps_them(
    tmp_path, fresh_options
):
    record = {"early_drawn": 3, "early_taken": 2, "early_dropped": 0}
    for name, objective, want in (
        ("no objective", None, None),
        ("an objective without counters", SimpleNamespace(), None),
        ("key off", SimpleNamespace(noise_ahead_record=lambda: None), None),
        ("key on", SimpleNamespace(noise_ahead_record=lambda: record), record),
    ):
        out = tmp_path / name.replace(" ", "_")
        out.mkdir()
        _drive_summary(out, objective=objective)
        data = json.loads((out / FILE_NAME).read_text())
        assert data["noise_ahead"] == want, name


def test_run_summary_only_rank_0_and_only_with_an_output_dir(tmp_path, fresh_options):
    _drive_summary(tmp_path, rank=1)
    assert not (tmp_path / FILE_NAME).exists()
    cb = _drive_summary(tmp_path, output_dir=None)
    assert cb.path is None and not (tmp_path / FILE_NAME).exists()


def test_config_hash_is_stable_and_sensitive():
    a = {"x": {"b": 1, "a": 2}}
    assert config_hash(a) == config_hash({"x": {"a": 2, "b": 1}})
    assert config_hash(a) != config_hash({"x": {"a": 2, "b": 2}})


def test_git_state_is_best_effort(tmp_path):
    from primus.backends.diffusion.diffusers.metrics.summary import git_state

    state = git_state(str(tmp_path))  # not a repository: null values, and the reason is recorded
    assert state["sha"] is None and state["dirty"] is None
    assert "git_unavailable_reason" in state and "rev-parse" in state["git_unavailable_reason"]


def test_step_period_is_begin_to_begin_and_includes_host_gaps():
    cb = StepTimingCallback(make_event=FakeEvent)
    tr = _trainer()
    cb.on_train_begin(tr)
    ms = []
    for i, (d, gap) in enumerate([(0.5, 0.1), (0.25, 0.2), (0.4, 0.0)], start=1):
        cb.on_step_begin(tr, i)
        FakeEvent.clock["t"] += d
        m = {}
        cb.on_step_end(tr, i, m)
        ms.append(m)
        FakeEvent.clock["t"] += gap  # host work between steps
    cb.on_train_end(tr)
    assert cb.periods == {1: pytest.approx(600.0), 2: pytest.approx(450.0), 3: pytest.approx(400.0)}
    assert [cb.records[s]["step_time_ms"] for s in (1, 2, 3)] == pytest.approx([500.0, 250.0, 400.0])
    assert "step_period_ms" not in ms[0] and ms[1]["step_period_ms"] == pytest.approx(600.0)
    assert ms[1]["step_period_step"] == 1
    w0, w1 = cb.first_step_begin_wall_s, cb.last_step_end_wall_s
    assert w0 is not None and w1 is not None and w1 >= w0


def test_summary_has_period_wall_clock_token_breakdown_and_path_free_hash(tmp_path, fresh_options):
    cb = _drive_summary(tmp_path)
    data = json.loads((tmp_path / FILE_NAME).read_text())
    assert [s["step_period_ms"] for s in data["steps"]] == pytest.approx([2000.0, 500.0, 300.0])
    assert data["first_step_begin_wall_s"] <= data["last_step_end_wall_s"]
    assert data["tokens_per_sample_inferred"] is True and data["image_tokens_per_sample"] == 12480
    assert data["text_tokens_per_sample"] is None and data["tokens_per_sample_with_text"] is None
    a = cb.build(SimpleNamespace(run_config={"training": {"output_dir": "/a", "steps": 3}}, engine=None))
    b = cb.build(SimpleNamespace(run_config={"training": {"output_dir": "/b", "steps": 3}}, engine=None))
    c = cb.build(SimpleNamespace(run_config={"training": {"output_dir": "/b", "steps": 4}}, engine=None))
    assert a["config_hash"] != b["config_hash"]
    assert a["config_hash_no_paths"] == b["config_hash_no_paths"] != c["config_hash_no_paths"]


def test_text_tokens_are_reported_for_packed_latents_with_text_conditioning():
    batch = {
        "latents": torch.zeros(2, 256, 64),
        "conditioning": {"encoder_hidden_states": torch.zeros(2, 512, 8)},
    }
    tr = SimpleNamespace(
        step=0,
        engine=SimpleNamespace(get_data_parallel_size=lambda: 1, _base_model=lambda: SimpleNamespace()),
        last_batch=batch,
        step_batches=[batch],
        last_data_wait_s=0.0,
    )
    cb = StepTimingCallback(make_event=FakeEvent)
    _run_steps(cb, tr, [0.1])
    assert cb.tokens_per_sample_value == 256 and cb.text_tokens_per_sample_value == 512
    assert cb.tokens_inferred is True
