###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Loss-spike detection: skip the step or roll back to the latest complete checkpoint.

The engine already drops a step whose gradient is non-finite. This guard looks at the (data-parallel mean)
loss: a non-finite loss, or one above ``factor`` x the running median of the accepted losses, is a spike. The
loss is the same on every rank, so every rank takes the same decision and no extra communication is needed.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from statistics import median
from typing import Deque, Optional, Tuple

_LOG = logging.getLogger(__name__)


class LossSpikeGuard:
    """A :class:`~primus.backends.diffusion.diffusers.protocols.StepGuard`."""

    def __init__(
        self,
        factor: float,
        action: str = "skip",
        window: int = 50,
        min_steps: int = 10,
        max_rollbacks: int = 3,
    ):
        if action not in ("skip", "rollback"):
            raise ValueError(f"unknown spike action {action!r}")
        self.factor = factor
        self.action = action
        self.min_steps = min_steps
        self.max_rollbacks = max_rollbacks
        self.history: Deque[Tuple[int, float]] = deque(maxlen=max(1, window))  # (step, accepted loss)
        self.spikes = 0
        self.consecutive_rollbacks = 0
        self._rolled_back_from = -1

    def is_spike(self, loss: float) -> bool:
        if not math.isfinite(loss):
            return True
        if not self.history or len(self.history) < self.min_steps:
            return False
        med = median(v for _, v in self.history)
        return med > 0 and loss > self.factor * med

    def check(self, trainer, step: int, loss: float) -> Optional[str]:
        if not self.is_spike(loss):
            self.history.append(
                (step, loss)
            )  # only accepted losses feed the median, so a spike cannot raise the bar
            if step > self._rolled_back_from:
                self.consecutive_rollbacks = 0  # got past the step that forced the last rollback
            return None
        self.spikes += 1
        med = median(v for _, v in self.history) if self.history else float("nan")
        _LOG.warning("loss spike at step %d: loss=%g, running median=%g -> %s", step, loss, med, self.action)
        if self.action == "rollback":
            self.consecutive_rollbacks += 1
            self._rolled_back_from = max(self._rolled_back_from, step)
            if self.consecutive_rollbacks > self.max_rollbacks:
                raise RuntimeError(
                    f"loss spike at step {step} persists after {self.max_rollbacks} rollbacks "
                    f"(loss={loss:g}, running median={med:g}); stopping"
                )
        return self.action

    def on_rollback(self, restored_step: int) -> None:
        """The loop restored ``restored_step``: forget the losses seen after it (those steps are dropped)."""
        kept = [(s, v) for s, v in self.history if s <= restored_step]
        self.history.clear()
        self.history.extend(kept)

    def reset_run_state(self, window: Optional[int] = None) -> None:
        """Start of a run: no history, no rollback bookkeeping from an earlier run."""
        if window is not None:
            self.history = deque(maxlen=max(1, window))
        self.history.clear()
        self.spikes = 0
        self.consecutive_rollbacks = 0
        self._rolled_back_from = -1
