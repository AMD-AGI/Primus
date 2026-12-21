###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Async checkpointing as a step callback.

The mechanism is in the engine (``DiffusersEngine.save_checkpoint(async_save=...)`` stages the state to CPU
and returns; ``wait_for_checkpoint`` finishes the save and writes the COMPLETE marker). This callback turns it
on from the option, reports how long each save blocked the training loop, and makes sure the last save is
finished before the run ends.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

from primus.backends.diffusion.diffusers.protocols import BaseStepCallback

_LOG = logging.getLogger(__name__)


class AsyncCheckpointCallback(BaseStepCallback):
    def __init__(self, enabled: bool, log: Optional[Callable[[str], None]] = None):
        self.enabled = enabled
        self._log = log or _LOG.info
        self.blocking_s: list = []

    def on_train_begin(self, trainer: Any) -> None:
        trainer.engine.async_checkpoint = self.enabled  # not sticky: an earlier run's setting is replaced

    def on_checkpoint(self, trainer: Any, step: int, path: str) -> None:
        stats = getattr(trainer.engine, "checkpoint_stats", None) or {}
        if "blocking_s" not in stats:
            return
        self.blocking_s.append(stats["blocking_s"])
        self._log(
            f"[checkpoint] step {step} {'async' if stats.get('async') else 'sync'}: blocked the loop "
            f"{stats['blocking_s']:.3f}s ({path})"
        )

    def on_train_end(self, trainer: Any) -> None:
        trainer.wait_for_saves()  # the loop already waited; this covers a loop without an output_dir change
        stats = getattr(trainer.engine, "checkpoint_stats", None) or {}
        if stats.get("async") and "total_s" in stats:
            self._log(f"[checkpoint] last save finished {stats['total_s']:.3f}s after it started")
