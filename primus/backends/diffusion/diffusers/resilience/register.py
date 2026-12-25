###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Registers the resilience callbacks and the loss-spike guard (imported by ``components.load_all``).

Options are read when the run begins (``on_train_begin``), after the YAML sections are loaded, so a feature
that is off costs one no-op callback.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Mapping

from primus.backends.diffusion.diffusers.protocols import (
    BaseStepCallback,
    extension_points,
    register_state_provider,
    register_step_callback,
    register_step_guard,
)
from primus.backends.diffusion.diffusers.resilience.checkpoint import (
    AsyncCheckpointCallback,
)
from primus.backends.diffusion.diffusers.resilience.config import ResilienceConfig
from primus.backends.diffusion.diffusers.resilience.hang import (
    StepWatchdog,
    StragglerReport,
)
from primus.backends.diffusion.diffusers.resilience.spike import LossSpikeGuard

_LOG = logging.getLogger(__name__)


def _log(msg: str) -> None:
    try:
        from primus.core.utils.module_utils import log_rank_0

        log_rank_0(msg)
    except Exception:  # noqa: BLE001 - logging must never break a run
        _LOG.info(msg)


class ResilienceCallback(BaseStepCallback):
    """Builds the enabled features from the options at train begin and forwards the loop events to them."""

    priority = 50  #: before the metrics callback, so its keys (straggler_*) reach the metrics/MLflow

    def __init__(self) -> None:
        self.parts: list = []
        self.guard = LossSpikeGuard(factor=0.0)

    def on_train_begin(self, trainer: Any) -> None:
        for part in self.parts:  # a previous run that ended in an error never reached on_train_end
            if isinstance(part, StepWatchdog):
                part.stop()
        cfg = ResilienceConfig.from_options()
        self.parts = [AsyncCheckpointCallback(cfg.async_checkpoint, log=_log)]
        if cfg.hang_timeout_s > 0:
            self.parts.append(StepWatchdog(cfg.hang_timeout_s, cfg.heartbeat_interval_s, cfg.heartbeat_dir))
        if cfg.straggler_interval > 0:
            self.parts.append(StragglerReport(cfg.straggler_interval, log=_log))
        self.guard.factor = cfg.spike_factor
        self.guard.action = cfg.spike_action
        self.guard.min_steps = cfg.spike_min_steps
        self.guard.max_rollbacks = cfg.max_rollbacks
        self.guard.max_consecutive_skips = cfg.max_consecutive_skips
        self.guard.begin_run(cfg.spike_window)  # keeps the window a resume loaded before this call
        for part in self.parts:
            part.on_train_begin(trainer)

    def on_step_begin(self, trainer: Any, step: int) -> None:
        for part in self.parts:
            part.on_step_begin(trainer, step)

    def on_step_end(self, trainer: Any, step: int, metrics) -> None:
        for part in self.parts:
            part.on_step_end(trainer, step, metrics)

    def on_metrics(self, trainer: Any, step: int, metrics) -> None:
        for part in self.parts:
            handler = getattr(part, "on_metrics", None)
            if handler is not None:
                handler(trainer, step, metrics)

    def on_checkpoint(self, trainer: Any, step: int, path: str) -> None:
        for part in self.parts:
            part.on_checkpoint(trainer, step, path)

    def on_train_end(self, trainer: Any) -> None:
        for part in self.parts:
            part.on_train_end(trainer)
        self.parts = []
        self.guard.end_run()

    def on_train_abort(self, trainer: Any) -> None:
        for part in self.parts:
            handler = getattr(part, "on_train_abort", None)
            if handler is not None:
                handler(trainer)
        self.parts = []
        self.guard.end_run()


class _SpikeGuardAdapter:
    """The guard object is built once at import; the callback configures it per run. It is also the state provider
    that puts the guard's window and counters into every checkpoint."""

    name = "spike_guard"  #: the key of its state in ``trainer_state.pt``

    def __init__(self, callback: ResilienceCallback) -> None:
        self._cb = callback

    def state_dict(self) -> Dict[str, Any]:
        return self._cb.guard.state_dict()

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._cb.guard.load_state_dict(state)

    @property
    def needs_loss(self) -> bool:
        """Off: the guard never reads the loss (a sync-free loop then needs no host loss before the update). On: the
        sync-free loop hands it the loss one step late, see ``TrainerLoop``."""
        return self._cb.guard.factor > 0

    def check(self, trainer: Any, step: int, loss: float):
        guard = self._cb.guard
        return guard.check(trainer, step, loss) if guard.factor > 0 else None

    def on_rollback(self, restored_step: int) -> None:
        """The loop calls this on the registered guards: without it the median window keeps the losses of the
        dropped steps and sees the replayed steps twice."""
        self._cb.guard.on_rollback(restored_step)


if not any(isinstance(c, ResilienceCallback) for c in extension_points.step_callbacks):
    _callback = register_step_callback(ResilienceCallback())
    _adapter = _SpikeGuardAdapter(_callback)
    register_step_guard(_adapter)
    register_state_provider(_adapter)
