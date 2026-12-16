###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Registers the metrics callbacks (imported by ``components.load_all``): profiler window, step timing, throughput/MFU, memory, run summary, then MLflow."""

from __future__ import annotations

import logging
from typing import Any

from primus.backends.diffusion.diffusers.metrics.attention_calls import (
    AttentionCallsCallback,
)
from primus.backends.diffusion.diffusers.metrics.config import ProfileConfig
from primus.backends.diffusion.diffusers.metrics.memory import MemoryCallback
from primus.backends.diffusion.diffusers.metrics.mlflow_logger import MLflowCallback
from primus.backends.diffusion.diffusers.metrics.profile import (
    ProfilerCallback,
    check_window,
    world_size,
)
from primus.backends.diffusion.diffusers.metrics.summary import RunSummaryCallback
from primus.backends.diffusion.diffusers.metrics.throughput import ThroughputCallback
from primus.backends.diffusion.diffusers.metrics.timing import StepTimingCallback
from primus.backends.diffusion.diffusers.metrics.tp_replica import (
    TpReplicaCheckCallback,
)
from primus.backends.diffusion.diffusers.protocols import (
    BaseStepCallback,
    extension_points,
    register_step_callback,
)


def _log(msg: str) -> None:
    try:
        from primus.core.utils.module_utils import log_rank_0

        log_rank_0(msg)
    except Exception:  # noqa: BLE001
        logging.getLogger(__name__).info(msg)


class MetricsCallback(BaseStepCallback):
    """Reads the options at train begin; the throughput numbers are in the metrics before MLflow logs them."""

    priority = 100

    def __init__(self) -> None:
        self.parts: list = []

    def on_setup(self, trainer: Any) -> None:
        """Refuse a bad memory / profile option at setup, before the model is built."""
        MemoryCallback.from_options()
        AttentionCallsCallback.from_options()
        TpReplicaCheckCallback.from_options()
        cfg = ProfileConfig.from_options()
        if cfg is not None:
            check_window(cfg, trainer.backend_args.sections["training"], world_size(trainer))

    def on_train_begin(self, trainer: Any) -> None:
        timing = StepTimingCallback.from_options()
        memory = MemoryCallback.from_options(log=_log)
        throughput = ThroughputCallback.from_options(log=_log)
        self.parts = [
            ProfilerCallback(ProfileConfig.from_options(), log=_log),
            timing,
            throughput,
            memory,
            AttentionCallsCallback.from_options(),  # off unless primus_diffusion_metrics.attention_calls
            TpReplicaCheckCallback.from_options(log=_log),
            # after memory: it reads the train-end reduce; its FLOPs per sample come from the throughput part
            RunSummaryCallback(timing, memory, log=_log, throughput=throughput),
            MLflowCallback(),
        ]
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

    def on_train_abort(self, trainer: Any) -> None:
        for part in self.parts:
            handler = getattr(part, "on_train_abort", None)
            if handler is not None:
                handler(trainer)


if not any(isinstance(c, MetricsCallback) for c in extension_points.step_callbacks):
    register_step_callback(MetricsCallback())
