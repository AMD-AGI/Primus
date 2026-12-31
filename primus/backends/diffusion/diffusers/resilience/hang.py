###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Hang detection and the straggler report.

``StepWatchdog`` runs two things on a daemon thread per rank: a heartbeat file (``heartbeat_rank<r>.json``,
rewritten every interval with the wall time, the step and the seconds since the last step progress, so an
external monitor can see a live-but-stuck rank) and the stall check: no step began, finished or saved within
``timeout_s`` means the rank is stuck (a hung collective, a dead peer, a wedged data loader). It then dumps
every thread's stack (faulthandler) to ``stacks_rank<r>.txt`` and stderr and aborts the process with
``HANG_EXIT_CODE``, because a thread blocked in a collective cannot be interrupted from Python.

The thread starts when the first step begins, not at ``on_train_begin``: what other callbacks do at train begin
(the MLPerf warm-up, the MLflow setup) is not a step and can take longer than the timeout.

The collective timeout of the process group (``collective_timeout_s``) is applied where the group is created
(the trainer); the watchdog is the second line and also catches stalls outside collectives.

``StragglerReport`` gathers each rank's mean step time every N steps (one scalar all_gather) and logs the
slowest rank and the spread. Step time includes waiting in collectives, so under FSDP every rank's time is
pulled towards the slowest; the spread shows how uneven the work or the data loading is, not which kernel is slow.
"""

from __future__ import annotations

import atexit
import faulthandler
import json
import logging
import os
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional

import torch

from primus.backends.diffusion.diffusers.protocols import BaseStepCallback

_LOG = logging.getLogger(__name__)

_ACTIVE: list = []  #: watchdogs with a running thread; one atexit hook stops them all


def _stop_active() -> None:
    for wd in list(_ACTIVE):
        wd.stop()


atexit.register(_stop_active)  # registered once, not per run

#: Exit status of the rank process that the watchdog aborts. A launcher that passes on its child's status (a plain
#: ``python`` launch, a script that ``exec``s it) hands it to a restart wrapper. ``torchrun`` does not: it lists the
#: worker's exit code (86) in its error table and exits with 1, so under ``torchrun`` the wrapper sees a hang as it
#: sees any other crash.
HANG_EXIT_CODE = 86


def _rank() -> int:
    return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0


class StepWatchdog(BaseStepCallback):
    def __init__(
        self,
        timeout_s: float,
        heartbeat_interval_s: float = 10.0,
        heartbeat_dir: Optional[str] = None,
        on_hang: Optional[Callable[[str], None]] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.timeout_s = timeout_s
        self.heartbeat_interval_s = heartbeat_interval_s
        self.heartbeat_dir = heartbeat_dir
        self.on_hang = on_hang or self._abort
        self._clock = clock
        self._last_progress = clock()
        self._trainer: Any = None
        self._step = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.tripped = False
        self.rank = 0

    # ------------------------------------------------------------------ progress (called by the loop)
    def _progress(self, step: Optional[int] = None) -> None:
        self._last_progress = self._clock()
        if step is not None:
            self._step = step

    def _stalled_for(self, now: float) -> float:
        """Seconds without progress; 0 while the loop is in a long operation (save, reload, export), which
        pauses the watchdog, and measured from the loop's own progress marks (per micro-batch) as well."""
        tr = self._trainer
        if tr is not None and getattr(tr, "busy_depth", 0) > 0:
            return 0.0
        last = self._last_progress
        if tr is not None and self._clock is time.monotonic:  # the loop stamps time.monotonic()
            last = max(last, getattr(tr, "last_progress_time", 0.0))
        return now - last

    def on_train_begin(self, trainer: Any) -> None:
        self._trainer = trainer
        self.rank = _rank()
        if self.heartbeat_dir is None and getattr(trainer, "output_dir", None):
            self.heartbeat_dir = os.path.join(trainer.output_dir, "heartbeat")
        self._progress(getattr(trainer, "step", 0))

    def on_step_begin(self, trainer: Any, step: int) -> None:
        self._progress(step)
        self.start()  # the first step starts the thread; later steps find it running

    def on_step_end(self, trainer: Any, step: int, metrics) -> None:
        self._progress(step)

    def on_checkpoint(self, trainer: Any, step: int, path: str) -> None:
        self._progress(step)

    def on_train_end(self, trainer: Any) -> None:
        self.stop()

    def on_train_abort(self, trainer: Any) -> None:
        self.stop()

    # ------------------------------------------------------------------ thread
    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        if self.heartbeat_dir:
            os.makedirs(self.heartbeat_dir, exist_ok=True)
        self._thread = threading.Thread(target=self._run, name="primus-step-watchdog", daemon=True)
        _ACTIVE.append(self)
        self._thread.start()

    def stop(self) -> None:
        if self in _ACTIVE:
            _ACTIVE.remove(self)
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def _run(self) -> None:
        period = max(0.01, min(self.heartbeat_interval_s, self.timeout_s / 4 if self.timeout_s else 1e9))
        next_beat = 0.0
        while not self._stop.wait(period):
            now = self._clock()
            if now >= next_beat:
                self.write_heartbeat()
                next_beat = now + self.heartbeat_interval_s
            stalled = self._stalled_for(now)
            if self.timeout_s and stalled > self.timeout_s and not self.tripped:
                self.tripped = True
                self._trip(stalled)
                return

    def write_heartbeat(self) -> Optional[str]:
        if not self.heartbeat_dir:
            return None
        path = os.path.join(self.heartbeat_dir, f"heartbeat_rank{self.rank}.json")
        data = {
            "rank": self.rank,
            "pid": os.getpid(),
            "time": time.time(),
            "step": self._step,
            "since_progress_s": self._clock() - self._last_progress,
        }
        tmp = path + ".tmp"
        try:
            with open(tmp, "w") as f:
                json.dump(data, f)
            os.replace(tmp, path)
        except OSError:  # a full or vanished disk must not kill training
            return None
        return path

    def _trip(self, stalled_s: float) -> None:
        msg = (
            f"[primus watchdog] rank {self.rank}: no step progress for {stalled_s:.1f}s "
            f"(timeout {self.timeout_s:g}s), last step {self._step}; dumping stacks and aborting"
        )
        _LOG.error(msg)
        print(msg, file=sys.stderr, flush=True)
        try:
            faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
            if self.heartbeat_dir:
                with open(os.path.join(self.heartbeat_dir, f"stacks_rank{self.rank}.txt"), "w") as f:
                    f.write(msg + "\n")
                    f.flush()
                    faulthandler.dump_traceback(file=f, all_threads=True)
        except Exception:  # noqa: BLE001
            _LOG.exception("could not write the stack dump")
        self.on_hang(msg)

    @staticmethod
    def _abort(msg: str) -> None:
        sys.stderr.flush()
        os._exit(HANG_EXIT_CODE)


class StragglerReport(BaseStepCallback):
    """Every ``interval`` steps: all_gather the mean step time of each rank, log the slowest and the spread."""

    def __init__(self, interval: int, log: Optional[Callable[[str], None]] = None):
        self.interval = interval
        self._log = log or _LOG.info
        self._t0 = 0.0
        self._acc = 0.0
        self._n = 0
        self.last: Dict[str, float] = {}

    def on_step_begin(self, trainer: Any, step: int) -> None:
        self._t0 = time.perf_counter()

    def on_step_end(self, trainer: Any, step: int, metrics) -> None:
        self._acc += time.perf_counter() - self._t0
        self._n += 1
        if not self.interval or step % self.interval:
            return
        times = self.gather(self._acc / max(self._n, 1))
        self._acc, self._n = 0.0, 0
        if times is None:
            return
        self.last = self.summarize(times)
        metrics.update({"straggler_max_s": self.last["max"], "straggler_spread": self.last["spread"]})
        if _rank() == 0:
            self._log(
                f"[straggler] step {step}: slowest rank {int(self.last['slowest_rank'])} "
                f"{self.last['max']:.4f}s, fastest {self.last['min']:.4f}s, mean {self.last['mean']:.4f}s, "
                f"spread {100 * self.last['spread']:.1f}%"
            )

    @staticmethod
    def gather(value: float, group=None) -> Optional[List[float]]:
        """The per-rank values, or None when there is a single rank."""
        if not torch.distributed.is_initialized() or torch.distributed.get_world_size(group) == 1:
            return None
        device = "cuda" if torch.distributed.get_backend(group) == "nccl" else "cpu"
        mine = torch.tensor([value], dtype=torch.float64, device=device)
        out = [torch.zeros_like(mine) for _ in range(torch.distributed.get_world_size(group))]
        torch.distributed.all_gather(out, mine, group=group)
        return [float(t) for t in out]

    @staticmethod
    def summarize(times: List[float]) -> Dict[str, float]:
        slowest = max(range(len(times)), key=times.__getitem__)
        lo, hi, mean = min(times), max(times), sum(times) / len(times)
        return {
            "slowest_rank": float(slowest),
            "max": hi,
            "min": lo,
            "mean": mean,
            "spread": (hi - lo) / mean if mean > 0 else 0.0,
        }
