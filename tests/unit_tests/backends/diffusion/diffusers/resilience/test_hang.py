###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Heartbeat, watchdog (fake clock, and real-clock stall checks) and the straggler report."""

import json
import os
import socket
import threading
import time

import pytest

torch = pytest.importorskip("torch")

import torch.multiprocessing as mp  # noqa: E402

from primus.backends.diffusion.diffusers.resilience.hang import (  # noqa: E402
    StepWatchdog,
    StragglerReport,
)


class _Trainer:
    output_dir = None
    step = 0


class _FakeClock:
    """A clock the test moves. The watchdog thread reads it, so a slow or loaded runner cannot trip a watchdog
    whose clock stands still, and a trip never depends on how long the test really slept."""

    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def advance(self, seconds):
        self.t += seconds


def test_watchdog_trips_on_a_stalled_step_and_dumps_stacks(tmp_path):
    clock = _FakeClock()
    tripped = threading.Event()
    msgs = []
    wd = StepWatchdog(30, 0.05, str(tmp_path), on_hang=lambda m: (msgs.append(m), tripped.set()), clock=clock)
    wd.on_train_begin(_Trainer())
    wd.on_step_begin(_Trainer(), 3)  # then nothing: the step never ends
    clock.advance(29)
    assert wd._stalled_for(clock()) == 29 and not tripped.is_set()  # not yet past the timeout
    clock.advance(2)
    assert tripped.wait(10), "watchdog did not fire"  # only a ceiling: the thread polls many times a second
    wd.on_train_end(_Trainer())
    assert "no step progress for 31.0s" in msgs[0] and "last step 3" in msgs[0]
    stacks = (tmp_path / "stacks_rank0.txt").read_text()
    assert "Thread" in stacks and "no step progress" in stacks


def test_the_thread_starts_with_the_first_step_not_at_train_begin(tmp_path):
    """What other callbacks do at train begin (the MLPerf warm-up, the MLflow setup) is not a step: a timeout shorter
    than that work must not abort the run before the first step."""
    clock = _FakeClock()
    tripped = threading.Event()
    wd = StepWatchdog(30, 0.05, str(tmp_path), on_hang=lambda m: tripped.set(), clock=clock)
    wd.on_train_begin(_Trainer())
    assert wd._thread is None
    clock.advance(600)  # a long train begin, far past the timeout
    time.sleep(0.3)  # a thread would have polled many times by now
    assert not tripped.is_set()
    wd.on_step_begin(_Trainer(), 1)  # the first step: the stall clock starts here
    assert wd._thread is not None and wd._stalled_for(clock()) == 0
    wd.on_step_begin(_Trainer(), 2)  # later steps find the thread running
    clock.advance(31)
    assert tripped.wait(10), "watchdog did not fire after the first step stalled"
    wd.on_train_end(_Trainer())


def test_watchdog_stays_quiet_while_steps_progress(tmp_path):
    clock = _FakeClock()
    tripped = []
    wd = StepWatchdog(30, 0.05, str(tmp_path), on_hang=tripped.append, clock=clock)
    wd.on_train_begin(_Trainer())
    for step in range(1, 9):
        clock.advance(10)  # each step is shorter than the timeout; the whole run is longer
        assert wd._stalled_for(clock()) == 10
        wd.on_step_end(_Trainer(), step, {})
    wd.on_train_end(_Trainer())
    assert tripped == [] and not wd.tripped and clock() - 1000.0 > wd.timeout_s


def test_heartbeat_file_reports_step_and_age(tmp_path):
    wd = StepWatchdog(0, 0.05, str(tmp_path), on_hang=lambda m: None)
    wd.on_train_begin(_Trainer())
    wd.on_step_begin(_Trainer(), 7)  # the first step starts the thread
    wd.on_step_end(_Trainer(), 7, {})
    deadline = time.monotonic() + 3
    path = tmp_path / "heartbeat_rank0.json"
    data = None
    while time.monotonic() < deadline:
        if path.exists():
            data = json.loads(path.read_text())
            if data["step"] == 7:
                break
        time.sleep(0.05)
    wd.on_train_end(_Trainer())
    assert data["step"] == 7 and data["rank"] == 0 and data["pid"] == os.getpid()
    assert abs(data["time"] - time.time()) < 5 and data["since_progress_s"] >= 0


def test_checkpoint_event_counts_as_progress(tmp_path):
    clock = _FakeClock()
    tripped = []
    wd = StepWatchdog(30, 0.05, str(tmp_path), on_hang=tripped.append, clock=clock)
    wd.on_train_begin(_Trainer())
    for _ in range(6):
        clock.advance(10)
        wd.on_checkpoint(_Trainer(), 1, "p")
        assert wd._stalled_for(clock()) == 0
    wd.on_train_end(_Trainer())
    assert tripped == [] and clock() - 1000.0 > wd.timeout_s


class _LoopStub:
    output_dir = None
    step = 0

    def __init__(self):
        self.busy_depth = 0
        self.last_progress_time = time.monotonic()


def _stall_check_of(tr, timeout_s=0.3):
    """A watchdog on the real clock with no thread: the tests call ``_stalled_for(now)`` with the ``now`` they
    choose, so no timing of the machine enters."""
    wd = StepWatchdog(timeout_s, 0.05, None, on_hang=lambda m: None)
    wd._trainer = tr
    wd._last_progress = tr.last_progress_time  # not the clock at construction: no real time enters the checks
    return wd


def test_busy_loop_pauses_the_watchdog_and_its_end_counts_as_progress():
    tr = _LoopStub()
    wd = _stall_check_of(tr)
    t0 = tr.last_progress_time
    tr.busy_depth = 1  # a long save / reload / export
    assert wd._stalled_for(t0 + 3600) == 0.0
    tr.busy_depth = 0
    tr.last_progress_time = t0 + 3600  # what loop.busy() does on exit
    assert wd._stalled_for(t0 + 3600.1) == pytest.approx(0.1)  # counted from the end of the busy period
    assert wd._stalled_for(t0 + 3600.5) > wd.timeout_s  # and a stall after it is still a stall


def test_loop_progress_marks_keep_a_long_accumulation_alive():
    tr = _LoopStub()
    wd = _stall_check_of(tr)
    t0 = tr.last_progress_time
    for i in range(1, 9):  # one long step made of micro-batches shorter than the timeout
        tr.last_progress_time = t0 + 0.1 * i
        assert wd._stalled_for(t0 + 0.1 * i + 0.1) == pytest.approx(0.1)
    assert wd._stalled_for(t0 + 0.9) < wd.timeout_s < 0.9  # the step took 3x the timeout; no stall in it
    assert wd._stalled_for(t0 + 1.2) > wd.timeout_s  # without a mark it is one


def test_abort_stops_the_watchdog_thread_and_nothing_fires_later(tmp_path):
    clock = _FakeClock()
    tripped = []
    wd = StepWatchdog(20, 0.05, str(tmp_path), on_hang=tripped.append, clock=clock)
    wd.on_train_begin(_Trainer())
    wd.on_step_begin(_Trainer(), 1)
    assert wd._thread is not None  # running: the abort has something to stop
    wd.on_train_abort(_Trainer())  # the loop raised
    clock.advance(600)  # far past the timeout; a thread that was left running would fire now
    time.sleep(0.2)
    assert tripped == [] and wd._thread is None


def test_summarize():
    s = StragglerReport.summarize([1.0, 1.0, 1.5, 0.5])
    assert s["slowest_rank"] == 2 and s["max"] == 1.5 and s["min"] == 0.5
    assert s["spread"] == pytest.approx(1.0)  # (1.5 - 0.5) / mean 1.0


def test_gather_single_process_is_none():
    assert StragglerReport.gather(1.0) is None


def test_report_every_n_steps_single_rank_adds_nothing():
    lines = []
    r = StragglerReport(2, log=lines.append)
    for step in range(1, 5):
        r.on_step_begin(None, step)
        m = {}
        r.on_step_end(None, step, m)
        assert m == {}
    assert lines == []


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _gather_worker(rank, world, port, outdir):
    import torch.distributed as dist

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        lines = []
        rep = StragglerReport(2, log=lines.append)
        for step in range(1, 5):
            rep.on_step_begin(None, step)
            time.sleep(0.05 if rank != 1 else 0.15)  # rank 1 is the straggler
            m = {}
            rep.on_step_end(None, step, m)
            if step % 2 == 0:
                assert m["straggler_max_s"] > 0.12 and m["straggler_spread"] > 0.5, m
        assert rep.last["slowest_rank"] == 1.0
        if rank == 0:
            assert len(lines) == 2 and "slowest rank 1" in lines[0], lines
        else:
            assert lines == []
        open(os.path.join(outdir, f"ok{rank}"), "w").close()
    finally:
        dist.destroy_process_group()


def test_straggler_gather_on_two_gloo_processes(tmp_path):
    mp.spawn(_gather_worker, args=(2, _free_port(), str(tmp_path)), nprocs=2, join=True)
    assert (tmp_path / "ok0").exists() and (tmp_path / "ok1").exists()
