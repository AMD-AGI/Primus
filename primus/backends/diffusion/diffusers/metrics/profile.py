###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""A torch.profiler window over a range of training steps (``primus_diffusion_metrics.profile``), off by default::

    primus_diffusion_metrics:
      profile: {start_step: 25, num_steps: 5, ranks: [0]}

Steps count from 1 as in the log. The profiler starts when step ``start_step`` begins and stops when step
``start_step + num_steps - 1`` ends. With ``warmup_steps: W`` it starts W steps earlier on a torch profiler schedule
(``wait=0, warmup=W, active=num_steps``): the first profiled step then does not carry the profiler's start-up cost and the
W warm-up steps are not in the trace. The window is validated at setup: ``warmup_steps <= start_step - 1``, every rank in
``ranks`` below the world size; each selected rank writes a Chrome trace to
``<training.output_dir>/profile/rank<R>/trace_steps_<a>-<b>.json``. A run that ends or fails inside the window writes
what it has as ``..._partial.json``. The option needs ``training.output_dir`` and a window inside ``training.steps``
(both checked at setup).
"""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, Optional

import torch

from primus.backends.diffusion.diffusers.metrics.config import SECTION, ProfileConfig
from primus.backends.diffusion.diffusers.protocols import BaseStepCallback

_LOG = logging.getLogger(__name__)


def torch_profiler(schedule=None):
    activities = [torch.profiler.ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    return torch.profiler.profile(activities=activities, schedule=schedule)


def current_rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return 0


def world_size(trainer: Any = None) -> int:
    """The launched world: the process group if it exists, else the runtime's / launcher's value (setup runs first)."""
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_world_size()
    return int(getattr(trainer, "module_world_size", 0) or 0) or int(os.environ.get("WORLD_SIZE", "1"))


def check_window(cfg: ProfileConfig, training: Any, world: Optional[int] = None) -> None:
    key = f"{SECTION}.profile"
    if world is not None:
        bad = [r for r in cfg.ranks if r >= world]
        if bad:
            raise ValueError(
                f"{key}.ranks {bad} are not ranks of this run (world size {world}): no trace would be written"
            )
    if not training.get("output_dir"):
        raise ValueError(f"{key} writes its trace under training.output_dir, which is not set")
    steps = int(training.get("steps", 100))
    if cfg.end_step > steps:
        raise ValueError(
            f"{key} covers steps {cfg.start_step}..{cfg.end_step} but training.steps is {steps}: the window must end inside the run"
        )


class ProfilerCallback(BaseStepCallback):
    def __init__(
        self,
        cfg: Optional[ProfileConfig],
        make_profiler: Callable[[], Any] = torch_profiler,
        rank: Callable[[], int] = current_rank,
        log: Callable[[str], None] = _LOG.info,
    ):
        self.cfg, self._make, self._rank, self._log = cfg, make_profiler, rank, log
        self._prof: Optional[Any] = None
        self.traces: list = []  #: paths written

    def _mine(self) -> bool:
        return self.cfg is not None and self._rank() in self.cfg.ranks

    def on_train_begin(self, trainer: Any) -> None:
        if self.cfg is not None and getattr(trainer, "step", 0) >= self.cfg.first_step:
            self._log(
                f"[profile] the run resumes at step {trainer.step}, after the profiler start {self.cfg.first_step}: no trace"
            )

    def on_step_begin(self, trainer: Any, step: int) -> None:
        if self._prof is None and self._mine() and step + 1 == self.cfg.first_step:
            if self.cfg.warmup_steps:
                schedule = torch.profiler.schedule(
                    wait=0, warmup=self.cfg.warmup_steps, active=self.cfg.num_steps, repeat=1
                )
                self._prof = self._make(schedule=schedule)
            else:
                self._prof = self._make()
            self._prof.start()
            self._log(
                f"[profile] started at step {self.cfg.first_step}"
                + (
                    f" ({self.cfg.warmup_steps} warm-up steps, window from {self.cfg.start_step})"
                    if self.cfg.warmup_steps
                    else ""
                )
            )

    def on_step_end(self, trainer: Any, step: int, metrics) -> None:
        if self._prof is not None and self.cfg.warmup_steps:
            self._prof.step()  # advance the warm-up / active schedule
        if self._prof is not None and step >= self.cfg.end_step:
            self._finish(trainer, f"trace_steps_{self.cfg.start_step}-{self.cfg.end_step}.json")

    def on_train_end(self, trainer: Any) -> None:
        self._finish_partial(trainer)

    def on_train_abort(self, trainer: Any) -> None:
        """Runs while another error is propagating: a failing export must not replace it."""
        try:
            self._finish_partial(trainer)
        except Exception as exc:  # noqa: BLE001
            self._prof = None
            self._log(f"[profile] could not write the partial trace during abort: {exc!r}")

    def _finish_partial(self, trainer: Any) -> None:
        if self._prof is not None:
            self._finish(trainer, f"trace_steps_{self.cfg.start_step}-{self.cfg.end_step}_partial.json")

    def _finish(self, trainer: Any, name: str) -> None:
        prof, self._prof = self._prof, None
        prof.stop()
        path = os.path.join(trainer.output_dir, "profile", f"rank{self._rank()}", name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        prof.export_chrome_trace(path)
        self.traces.append(path)
        self._log(f"[profile] trace written to {path}")
