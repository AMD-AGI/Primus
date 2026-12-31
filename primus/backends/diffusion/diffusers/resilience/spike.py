###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Loss-spike detection: skip the step or roll back to the latest complete checkpoint.

The engine already drops a step whose gradient is non-finite. This guard looks at the (data-parallel mean)
loss: a non-finite loss, or one above ``factor`` x the running median of the accepted losses, is a spike. The
loss is the same on every rank, so every rank takes the same decision and no extra communication is needed.

Both actions are bounded: ``rollback`` stops the run after ``max_rollbacks`` rollbacks in a row, ``skip``
after ``max_consecutive_skips`` skipped steps in a row (an accepted loss resets the count). Skipped losses
never enter the median, so after a permanent shift of the loss level, or a loss that stays NaN, every later
step would be skipped and the run would end with no updates.

The window of accepted losses and the counters are part of a checkpoint (``state_dict`` / ``load_state_dict``, the
state provider of ``register.py``), so a run resumed from it decides as the uninterrupted run would: it does not
refill the window and wait out ``min_steps`` again before it can see a spike.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from statistics import median
from typing import Any, Deque, Dict, Mapping, Optional, Tuple

from primus.backends.diffusion.diffusers.resilience.restart import NO_RETRY_EXIT_CODE

_LOG = logging.getLogger(__name__)


class PersistingLossSpike(RuntimeError):
    """The spike is still there after the rollbacks or skips the guard is allowed: the same checkpoint, data and
    settings give it again, so a relaunch cannot help. ``exit_status`` is the status the process should end with
    (``DiffusersTrainer.train`` turns an exception that carries one into ``SystemExit``), which the restart wrapper
    reads as final."""

    exit_status = NO_RETRY_EXIT_CODE


class LossSpikeGuard:
    """A :class:`~primus.backends.diffusion.diffusers.protocols.StepGuard`."""

    def __init__(
        self,
        factor: float,
        action: str = "skip",
        window: int = 50,
        min_steps: int = 10,
        max_rollbacks: int = 3,
        max_consecutive_skips: int = 20,
    ):
        if action not in ("skip", "rollback"):
            raise ValueError(f"unknown spike action {action!r}")
        self.factor = factor
        self.action = action
        self.min_steps = min_steps
        self.max_rollbacks = max_rollbacks
        self.max_consecutive_skips = max_consecutive_skips  #: 0 = no cap
        self.history: Deque[Tuple[int, float]] = deque(maxlen=max(1, window))  # (step, accepted loss)
        self.spikes = 0
        self.consecutive_rollbacks = 0
        self.consecutive_skips = 0
        self._rolled_back_from = -1
        self._in_run = False  #: between ``begin_run`` and ``end_run``: a state load is then a rollback's
        self._restored = False  #: a state was loaded before the run began: ``begin_run`` keeps it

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
            self.consecutive_skips = 0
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
                raise PersistingLossSpike(
                    f"loss spike at step {step} persists after {self.max_rollbacks} rollbacks "
                    f"(loss={loss:g}, running median={med:g}); stopping"
                )
        else:
            self.consecutive_skips += 1
            if self.max_consecutive_skips and self.consecutive_skips > self.max_consecutive_skips:
                raise PersistingLossSpike(
                    f"loss spike at step {step} persists after {self.max_consecutive_skips} consecutive "
                    f"skipped steps (loss={loss:g}, running median={med:g}); stopping"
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
        self.consecutive_skips = 0
        self._rolled_back_from = -1

    # ------------------------------------------------------------------ run boundaries and checkpoint state
    def begin_run(self, window: int) -> None:
        """Train begin. A run that resumed from a checkpoint continues the saved window and counters (the loop
        loads them before this call); any other run starts empty. ``window`` is the configured size, which may
        differ from the saved run's (the newest losses are kept)."""
        if self._restored:
            self.history = deque(self.history, maxlen=max(1, window))
        else:
            self.reset_run_state(window)
        self._restored = False
        self._in_run = True

    def end_run(self) -> None:
        """Train end or abort."""
        self._restored = False
        self._in_run = False

    def state_dict(self) -> Dict[str, Any]:
        """The window and the counters, as plain lists and numbers (a new copy on every call)."""
        return {
            "history": [[s, v] for s, v in self.history],
            "spikes": self.spikes,
            "consecutive_rollbacks": self.consecutive_rollbacks,
            "consecutive_skips": self.consecutive_skips,
            "rolled_back_from": self._rolled_back_from,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore a saved state. Before the run begins (a resume) everything comes back. During a run it is a
        rollback restoring its checkpoint: only the window does (at the run's configured size), because the
        counters of the rollbacks since then are what bound the retries (restoring them would let a persistent
        spike roll back for ever)."""
        saved = [(int(s), float(v)) for s, v in state["history"]]
        # A resume does not cut to the current size: ``begin_run`` sets the configured one, keeping the newest
        # losses. A rollback runs after that, so it keeps the size the run uses (a checkpoint written with a larger
        # window would otherwise bring that window back for the rest of the run).
        keep = self.history.maxlen if self._in_run else max(self.history.maxlen or 1, len(saved))
        self.history = deque(saved, maxlen=keep)
        if self._in_run:
            return
        self.spikes = int(state["spikes"])
        self.consecutive_rollbacks = int(state["consecutive_rollbacks"])
        self.consecutive_skips = int(state["consecutive_skips"])
        self._rolled_back_from = int(state["rolled_back_from"])
        self._restored = True
