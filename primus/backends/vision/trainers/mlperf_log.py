###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MLPerf Training result log (mllog) for the vision trainer.

Off unless ``mlperf_logging`` is set. Only rank 0 writes, to ``<output_dir>/mlperf_result.log``
(or ``mlperf_log_file``). Needs the ``mlperf-logging`` package when it is on.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

_LOGGER: "MLPerfLogger | None" = None


def as_bool(value: Any) -> bool:
    """A config or environment flag: "1", "true", "yes" and "on" (any case) are true."""
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def rank() -> int:
    """This process's rank; ``RANK`` before torch.distributed is initialised (the logger starts first)."""
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return int(os.environ.get("RANK", "0"))


class MLPerfLogger:
    def __init__(self, args: dict):
        self.enabled = as_bool(args.get("mlperf_logging", False))
        self.constants = None
        self._mllogger = None
        if not self.enabled:
            return
        try:
            from mlperf_logging import mllog
        except ImportError as exc:
            raise RuntimeError(
                "mlperf_logging is on but the mlperf-logging package is not installed (pip install mlperf-logging)."
            ) from exc
        self.constants = mllog.constants
        if rank() != 0:
            return
        path = Path(args.get("mlperf_log_file") or Path(args["output_dir"]) / "mlperf_result.log")
        path.parent.mkdir(parents=True, exist_ok=True)
        mllog.config(filename=str(path))
        self._mllogger = mllog.get_mllogger()

    def event(self, key: str, value: Any = None, metadata: dict | None = None) -> None:
        if self._mllogger is not None:
            self._mllogger.event(key=key, value=value, metadata=metadata, stack_offset=2)

    def start(self, key: str, value: Any = None, metadata: dict | None = None) -> None:
        if self._mllogger is not None:
            self._mllogger.start(key=key, value=value, metadata=metadata, stack_offset=2)

    def end(self, key: str, value: Any = None, metadata: dict | None = None) -> None:
        if self._mllogger is not None:
            self._mllogger.end(key=key, value=value, metadata=metadata, stack_offset=2)


def configure(args: dict) -> MLPerfLogger:
    global _LOGGER
    _LOGGER = MLPerfLogger(args)
    return _LOGGER


def get() -> MLPerfLogger:
    global _LOGGER
    if _LOGGER is None:
        _LOGGER = MLPerfLogger({})
    return _LOGGER
