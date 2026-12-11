###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Weights & Biases sink: optional ``wandb`` import, rank 0, the same metric names as MLflow."""

from __future__ import annotations

from typing import Any, Dict

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.metrics.config import SECTION
from primus.backends.diffusion.diffusers.metrics.sinks.base import Sink, run_params


def import_wandb():
    try:
        import wandb

        return wandb
    except ImportError:
        return None


class WandbSink(Sink):
    name = "wandb"

    def __init__(self, module: Any = None) -> None:
        super().__init__()
        self._module = module  #: injectable for tests
        self._wandb: Any = None
        self._run: Any = None
        self._last_step = 0  #: highest W&B step written; wandb ignores a lower one

    def _open(self, trainer: Any) -> None:
        wandb = self._module or import_wandb()
        if wandb is None:
            raise ImportError("the wandb package is not installed (pip install wandb)")
        kwargs: Dict[str, Any] = {
            "config": run_params(trainer),
            "dir": options.get(SECTION + ".wandb_dir") or trainer.output_dir,
        }
        for opt, arg in (
            ("wandb_project", "project"),
            ("wandb_entity", "entity"),
            ("wandb_run_name", "name"),
            ("wandb_mode", "mode"),
        ):
            value = options.get(f"{SECTION}.{opt}")
            if value is not None:
                kwargs[arg] = value
        self._last_step = 0
        self._run = wandb.init(**kwargs)
        self._wandb = wandb

    def _write(self, step: int, numeric: Dict[str, float]) -> None:
        # A rollback replays step numbers already logged and wandb drops a step lower than its current one: log the
        # replayed values at the next free step and keep the training step in `train_step`.
        wandb_step = max(step, self._last_step + 1)
        if wandb_step != step:
            numeric = {**numeric, "train_step": float(step)}
        self._last_step = wandb_step
        self._wandb.log(numeric, step=wandb_step)

    def _close(self, failed: bool) -> None:
        wandb, self._wandb, self._run = self._wandb, None, None
        if wandb is not None:
            wandb.finish(exit_code=1 if failed else 0)
