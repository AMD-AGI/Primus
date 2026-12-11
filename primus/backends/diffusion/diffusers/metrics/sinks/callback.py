###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The step callback that runs the enabled TensorBoard / W&B sinks (MLflow keeps its own callback).

Priority 101: after the metrics callback (100) has added throughput / MFU / memory to the dict and resilience (50) its
keys, so every sink sees the same metric set. A requested sink whose package is missing is refused at setup (before the
model is built), unlike MLflow's legacy warn-and-continue.
"""

from __future__ import annotations

from typing import Any, List

from primus.backends.diffusion.diffusers.metrics.config import parse_sinks
from primus.backends.diffusion.diffusers.metrics.sinks.tensorboard import (
    TensorBoardSink,
    import_writer,
)
from primus.backends.diffusion.diffusers.metrics.sinks.wandb import (
    WandbSink,
    import_wandb,
)
from primus.backends.diffusion.diffusers.protocols import (
    BaseStepCallback,
    extension_points,
    register_step_callback,
)


class SinksCallback(BaseStepCallback):
    priority = 101

    def __init__(self) -> None:
        self.sinks: List[Any] = []

    def on_setup(self, trainer: Any) -> None:
        sinks = parse_sinks()
        if "tensorboard" in sinks and import_writer() is None:
            raise RuntimeError(
                "primus_diffusion_metrics.sinks has tensorboard but torch.utils.tensorboard is not importable: "
                "install tensorboard or remove it from sinks"
            )
        if "wandb" in sinks and import_wandb() is None:
            raise RuntimeError(
                "primus_diffusion_metrics.sinks has wandb but the wandb package is not installed: "
                "pip install wandb or remove it from sinks"
            )

    def on_train_begin(self, trainer: Any) -> None:
        sinks = parse_sinks()
        self.sinks = []
        if "tensorboard" in sinks:
            self.sinks.append(TensorBoardSink())
        if "wandb" in sinks:
            self.sinks.append(WandbSink())
        for sink in self.sinks:
            sink.on_train_begin(trainer)

    def on_step_end(self, trainer: Any, step: int, metrics) -> None:
        for sink in self.sinks:
            sink.on_step_end(trainer, step, metrics)

    def on_metrics(self, trainer: Any, step: int, metrics) -> None:
        for sink in self.sinks:
            sink.on_metrics(trainer, step, metrics)

    def on_train_end(self, trainer: Any) -> None:
        for sink in self.sinks:
            sink.on_train_end(trainer)

    def on_train_abort(self, trainer: Any) -> None:
        for sink in self.sinks:
            sink.on_train_abort(trainer)


if not any(isinstance(c, SinksCallback) for c in extension_points.step_callbacks):
    register_step_callback(SinksCallback())
