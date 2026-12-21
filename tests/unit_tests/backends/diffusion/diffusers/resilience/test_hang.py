###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Heartbeat, watchdog (short timeout) and the straggler report."""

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


def test_watchdog_trips_on_a_stalled_step_and_dumps_stacks(tmp_path):
    tripped = threading.Event()
    msgs = []
    wd = StepWatchdog(0.3, 0.05, str(tmp_path), on_hang=lambda m: (msgs.append(m), tripped.set()))
    wd.on_train_begin(_Trainer())
    wd.on_step_begin(_Trainer(), 3)  # then nothing: the step never ends
    t0 = time.monotonic()
    assert tripped.wait(3), "watchdog did not fire"
    assert time.monotonic() - t0 < 1.5  # within about the timeout, not much later
    wd.on_train_end(_Trainer())
    assert "no step progress" in msgs[0] and "last step 3" in msgs[0]
    stacks = (tmp_path / "stacks_rank0.txt").read_text()
    assert "Thread" in stacks and "no step progress" in stacks


def test_watchdog_stays_quiet_while_steps_progress(tmp_path):
    tripped = []
    wd = StepWatchdog(0.4, 0.05, str(tmp_path), on_hang=tripped.append)
    wd.on_train_begin(_Trainer())
    for step in range(1, 9):
        time.sleep(0.1)  # each step is shorter than the timeout; the whole run is longer
        wd.on_step_end(_Trainer(), step, {})
    wd.on_train_end(_Trainer())
    assert tripped == [] and not wd.tripped


def test_heartbeat_file_reports_step_and_age(tmp_path):
    wd = StepWatchdog(0, 0.05, str(tmp_path), on_hang=lambda m: None)
    wd.on_train_begin(_Trainer())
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
    tripped = []
    wd = StepWatchdog(0.3, 0.05, str(tmp_path), on_hang=tripped.append)
    wd.on_train_begin(_Trainer())
    for _ in range(6):
        time.sleep(0.1)
        wd.on_checkpoint(_Trainer(), 1, "p")
    wd.on_train_end(_Trainer())
    assert tripped == []


class _LoopStub:
    output_dir = None
    step = 0

    def __init__(self):
        import time as _t

        self.busy_depth = 0
        self.last_progress_time = _t.monotonic()


def test_busy_loop_pauses_the_watchdog_and_its_end_counts_as_progress(tmp_path):
    tripped = []
    tr = _LoopStub()
    wd = StepWatchdog(0.3, 0.05, str(tmp_path), on_hang=tripped.append)
    wd.on_train_begin(tr)
    tr.busy_depth = 1  # a long save / reload / export
    time.sleep(0.8)
    assert tripped == []
    tr.busy_depth = 0
    tr.last_progress_time = time.monotonic()  # what loop.busy() does on exit
    time.sleep(0.15)
    assert tripped == []
    wd.on_train_end(tr)


def test_loop_progress_marks_keep_a_long_accumulation_alive(tmp_path):
    tripped = []
    tr = _LoopStub()
    wd = StepWatchdog(0.3, 0.05, str(tmp_path), on_hang=tripped.append)
    wd.on_train_begin(tr)
    for _ in range(8):  # one long step made of micro-batches shorter than the timeout
        time.sleep(0.1)
        tr.last_progress_time = time.monotonic()
    wd.on_train_end(tr)
    assert tripped == []


def test_abort_stops_the_watchdog_thread_and_nothing_fires_later(tmp_path):
    tripped = []
    wd = StepWatchdog(0.2, 0.05, str(tmp_path), on_hang=tripped.append)
    wd.on_train_begin(_Trainer())
    wd.on_train_abort(_Trainer())  # the loop raised
    time.sleep(0.6)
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
