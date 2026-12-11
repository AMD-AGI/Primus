###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""TensorBoard sink: ``torch.utils.tensorboard.SummaryWriter``, rank 0, one scalar per metric name (as MLflow logs)."""

from __future__ import annotations

import json
import os
from typing import Any, Dict

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.metrics.config import SECTION
from primus.backends.diffusion.diffusers.metrics.sinks.base import Sink, run_params


def import_writer():
    """The ``SummaryWriter`` class, or ``None`` when TensorBoard (or its torch glue) is not importable."""
    try:
        from torch.utils.tensorboard import SummaryWriter

        return SummaryWriter
    except ImportError:
        return None


class TensorBoardSink(Sink):
    name = "tensorboard"

    def __init__(self, writer_cls: Any = None) -> None:
        super().__init__()
        self._writer_cls = writer_cls  #: injectable for tests
        self._writer: Any = None

    def _open(self, trainer: Any) -> None:
        cls = self._writer_cls or import_writer()
        if cls is None:
            raise ImportError("torch.utils.tensorboard is not importable (pip install tensorboard)")
        logdir = options.get(SECTION + ".tensorboard_dir") or os.path.join(
            trainer.output_dir or ".", "tensorboard"
        )
        self._writer = cls(log_dir=logdir)
        self._writer.add_text(
            "run/params", json.dumps(run_params(trainer), default=str, indent=1, sort_keys=True), 0
        )

    def _write(self, step: int, numeric: Dict[str, float]) -> None:
        for key, value in numeric.items():
            self._writer.add_scalar(key, value, step)

    def _close(self, failed: bool) -> None:
        writer, self._writer = self._writer, None
        if writer is not None:
            writer.flush()
            writer.close()
