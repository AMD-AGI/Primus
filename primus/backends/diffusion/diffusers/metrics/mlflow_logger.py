###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""MLflow logging as a step callback: rank 0 only, optional dependency, lazy import.

Without the ``mlflow`` package (or with ``primus_diffusion_metrics.mlflow`` off) the callback does nothing.
It logs the run's ``primus_diffusion_*`` options and loop settings as parameters at the start, every step's
metrics, and the final checkpoint path at the end. See ``primus/backends/megatron/training/global_vars.py``
for how the Megatron path starts its run; the same calls are used here.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, Optional

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.metrics.config import SECTION
from primus.backends.diffusion.diffusers.protocols import BaseStepCallback

_LOG = logging.getLogger(__name__)


def _import_mlflow():
    try:
        import mlflow

        return mlflow
    except ImportError:
        return None


class MLflowCallback(BaseStepCallback):
    def __init__(self, mlflow_module: Any = None, enabled: Optional[bool] = None):
        self._module = mlflow_module  #: injectable for tests
        self._enabled = enabled
        self._mlflow: Any = None
        self._started_run = False
        self._interval = 1

    @property
    def active(self) -> bool:
        return self._mlflow is not None

    def on_train_begin(self, trainer: Any) -> None:
        self._mlflow, self._started_run = None, False
        self._interval = int(options.integer(SECTION + ".mlflow_log_interval", 1) or 1)
        enabled = options.flag(SECTION + ".mlflow", False) if self._enabled is None else self._enabled
        if not enabled or _rank() != 0:
            return
        mlflow = self._module if self._module is not None else _import_mlflow()
        if mlflow is None:
            _LOG.warning(
                "%s.mlflow is on but the mlflow package is not installed: MLflow logging is off", SECTION
            )
            return
        try:
            uri = options.get(SECTION + ".mlflow_tracking_uri")
            if uri:
                mlflow.set_tracking_uri(uri)
            experiment = options.get(SECTION + ".mlflow_experiment")
            if experiment:
                mlflow.set_experiment(experiment)
            if mlflow.active_run() is None:
                mlflow.start_run(run_name=options.get(SECTION + ".mlflow_run_name"))
                self._started_run = True
            mlflow.log_params(self.params(trainer))
            self._mlflow = mlflow
        except Exception:  # noqa: BLE001 - tracking-server trouble must not stop training
            _LOG.exception("MLflow setup failed: MLflow logging is off")
            self._mlflow = None

    @staticmethod
    def params(trainer: Any) -> Dict[str, Any]:
        params: Dict[str, Any] = {
            "steps": trainer.steps,
            "grad_accum": trainer.grad_accum,
            "save_steps": trainer.save_steps,
            "output_dir": trainer.output_dir,
        }
        for section, values in options.loaded_sections().items():
            for key, value in values.items():
                params[f"{section}.{key}"] = value
        return {k: v for k, v in params.items() if v is not None}

    def on_step_end(self, trainer: Any, step: int, metrics) -> None:
        if getattr(trainer, "lagged", None) is not None:
            return  # sync-free loop: the numbers are not here yet; ``on_metrics`` logs them when they reach the host
        self._log(step, metrics)

    def on_metrics(self, trainer: Any, step: int, metrics) -> None:
        self._log(step, metrics)

    def _log(self, step: int, metrics) -> None:
        if self._mlflow is None or step % max(1, self._interval):
            return
        tensors = [k for k, v in metrics.items() if hasattr(v, "device") and hasattr(v, "item")]
        if tensors:  # a device tensor would be silently dropped by the numeric filter below: say so instead
            raise TypeError(
                f"MLflow got device tensors for {tensors} at step {step}: metrics must be host floats (the sync-free "
                "loop delivers them through on_metrics)"
            )
        numeric = {
            k: float(v) for k, v in metrics.items() if isinstance(v, (int, float)) and math.isfinite(v)
        }
        try:
            try:
                self._mlflow.log_metrics(
                    numeric, step=step, synchronous=False
                )  # do not block the step on the server
            except TypeError:  # an mlflow without the synchronous argument
                self._mlflow.log_metrics(numeric, step=step)
        except Exception:  # noqa: BLE001
            _LOG.exception("MLflow log_metrics failed at step %d", step)

    def on_train_abort(self, trainer: Any) -> None:
        if self._mlflow is not None and self._started_run:
            try:
                self._mlflow.end_run("FAILED")
            except Exception:  # noqa: BLE001 - the run is already failing
                _LOG.debug("mlflow end_run failed", exc_info=True)
        self._mlflow = None

    def on_train_end(self, trainer: Any) -> None:
        if self._mlflow is None:
            return
        try:
            if trainer.last_checkpoint:
                self._mlflow.log_param("final_checkpoint", trainer.last_checkpoint)
            if self._started_run:
                self._mlflow.end_run()
        except Exception:  # noqa: BLE001
            _LOG.exception("MLflow finalization failed")
        self._mlflow = None


def _rank() -> int:
    import torch

    return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
