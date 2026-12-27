###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Shared pieces of the metric sinks: the host-float filter, the run parameters, the rank, one step-callback base."""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, Optional

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.metrics import vocabulary
from primus.backends.diffusion.diffusers.protocols import BaseStepCallback

_LOG = logging.getLogger(__name__)


def rank() -> int:
    import torch

    return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0


def run_params(trainer: Any) -> Dict[str, Any]:
    """The loop settings and every loaded ``primus_diffusion_*`` option, flat (what MLflow logs as parameters)."""
    params: Dict[str, Any] = {
        "steps": trainer.steps,
        "grad_accum": trainer.grad_accum,
        "save_steps": trainer.save_steps,
        "output_dir": trainer.output_dir,
    }
    for section, values in options.loaded_sections().items():
        for key, value in values.items():
            params[f"{section}.{key}"] = value
    params.update(vocabulary.run_parameters())
    return {k: v for k, v in params.items() if v is not None}


def host_numeric(metrics, step: int, label: str) -> Dict[str, float]:
    """The finite numeric entries of ``metrics`` as floats; a device tensor raises (it would be dropped silently).

    The sync-free loop delivers host floats through ``on_metrics``; a tensor here means a sync would be needed.
    """
    tensors = [k for k, v in metrics.items() if hasattr(v, "device") and hasattr(v, "item")]
    if tensors:
        raise TypeError(
            f"{label} got device tensors for {tensors} at step {step}: metrics must be host floats (the sync-free "
            "loop delivers them through on_metrics)"
        )
    return {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float)) and math.isfinite(v)}


class Sink(BaseStepCallback):
    """A rank-0 metric sink driven by the step callbacks; subclasses implement ``_open``, ``_write``, ``_close``.

    Never adds a device sync: the sync-free loop's ``on_step_end`` (device tensors still in flight) is ignored and the
    host floats arrive through ``on_metrics``. A backend error is logged and the sink turns itself off (a failed
    write stops further writes; the backend is still closed at the end); it does not stop training.
    """

    name = "sink"

    def __init__(self) -> None:
        self._open_ok = False
        self._muted = False  #: a write failed: no more writes, the backend is still closed at the end
        self._interval = 1
        self._world: Optional[int] = None  #: set at train begin when the shared perf/* names are on

    @property
    def active(self) -> bool:
        return self._open_ok and not self._muted

    def _open(self, trainer: Any) -> None:
        raise NotImplementedError

    def _write(self, step: int, numeric: Dict[str, float]) -> None:
        raise NotImplementedError

    def _close(self, failed: bool) -> None:
        raise NotImplementedError

    def on_train_begin(self, trainer: Any) -> None:
        self._open_ok = False
        self._muted = False
        self._world = None
        self._interval = max(1, int(options.integer("primus_diffusion_metrics.sinks_log_interval", 1) or 1))
        if rank() != 0:
            return
        if vocabulary.enabled():
            self._world = vocabulary.world(trainer)
        try:
            self._open(trainer)
            self._open_ok = True
        except Exception:  # noqa: BLE001 - a tracking backend must not stop training
            _LOG.exception("%s setup failed: %s logging is off", self.name, self.name)

    def on_step_end(self, trainer: Any, step: int, metrics) -> None:
        if getattr(trainer, "lagged", None) is not None:
            return
        self._log(step, metrics)

    def on_metrics(self, trainer: Any, step: int, metrics) -> None:
        self._log(step, metrics)

    def _log(self, step: int, metrics) -> None:
        if not self._open_ok or self._muted or step % self._interval:
            return
        numeric = host_numeric(metrics, step, self.name)
        if self._world is not None:
            numeric.update(vocabulary.canonical(numeric, self._world))
        try:
            self._write(step, numeric)
        except Exception:  # noqa: BLE001
            self._muted = True
            _LOG.exception("%s write failed at step %d: %s logging is off", self.name, step, self.name)

    def _finish(self, failed: bool) -> None:
        if not self._open_ok:
            return
        self._open_ok = False
        try:
            self._close(failed)
        except Exception:  # noqa: BLE001
            _LOG.exception("%s finalization failed", self.name)

    def on_train_end(self, trainer: Any) -> None:
        self._finish(False)

    def on_train_abort(self, trainer: Any) -> None:
        self._finish(True)
