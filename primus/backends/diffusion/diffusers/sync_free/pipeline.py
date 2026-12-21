###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Per-step device metrics, one packed collective per interval, a host read one step late.

The sync-free loop keeps every number of a step on the device: the (accumulated) loss, the global gradient norm, the
``ok`` flag (``isfinite(norm)``), the objective's metric scalars. At the end of a step :meth:`LaggedMetrics.record`
takes them; every ``interval`` steps (by step number, so every rank agrees) the window of steps is **packed** into one
fp64 matrix, gathered over the world with a single all-reduce (each rank writes its own slot of a zero tensor: the sum
is exact), copied to pinned host memory with ``non_blocking=True`` and an event is recorded behind the copy.

The host read is **event-gated**: :meth:`poll` resolves a window only when its event reports ``query() == True``; it
never blocks. So a window is read at least one step after it was enqueued, as late as the GPU needs. That timing is
rank-local, so no decision may depend on it. The blocking calls are explicit: :meth:`flush` (checkpoint, evaluation, train
end) and ``poll(keep=1)``, which waits for exactly all but the newest window and never consults ``query()``: the resolved
step is a function of the step number alone, so every rank decides (loss guard, MLPerf raise) at the same loop step. With
``interval == 1`` that is exactly one step behind; with a larger interval the decision arrives up to ``interval`` steps
late (the loop therefore uses ``interval = 1`` whenever a loss guard is active). The GPU queue still holds the next
step, so there is no bubble.

What the packed collective carries (so no other collective is needed):

* ``loss`` and the objective metric scalars: the mean over the data-parallel ranks. Ranks of a context-parallel group
  hold the same value; only the ranks with ``weight == 1`` (one per group) are averaged.
* ``grad_norm``: already global (a DTensor norm is gathered by the engine); rank 0's value is used.
* ``ok``: every rank must report finite.
* extras (:meth:`add_extra_keys` / :meth:`contribute`): host floats a callback adds for the step, reduced with ``max`` over
  the ranks. The memory callback's peak allocated / reserved bytes ride here, so its cross-rank maximum costs no
  collective of its own.

On a rank-local exception :meth:`drop` forgets everything: nothing is resolved and no collective is issued (a dying rank
must not wait on its peers).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional

import torch

from primus.backends.diffusion.diffusers.sync_free.census import boundary

#: columns before the objective metrics: loss, grad_norm, ok, weight
_BASE = 4


class _HostEvent:
    """CPU stand-in for ``torch.cuda.Event``: always complete."""

    def record(self) -> None:
        pass

    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        pass


def default_event() -> Any:
    return torch.cuda.Event() if torch.cuda.is_available() else _HostEvent()


@dataclass
class Record:
    """The values of one step, still on the device."""

    step: int
    metrics: Dict[
        str, Any
    ]  #: the host dict the step callbacks add to; the resolved numbers are merged into it
    loss: torch.Tensor  #: 0-d, the accumulated (micro-batch mean) loss of this rank, fp64
    grad_norm: Optional[torch.Tensor]  #: 0-d global norm, None when the step was dropped on the host
    ok: Optional[torch.Tensor]  #: 0-d bool, None when the step was dropped on the host
    device_metrics: Dict[str, torch.Tensor] = field(default_factory=dict)
    host_skipped: bool = False
    extras: Dict[str, float] = field(default_factory=dict)


@dataclass
class Resolved:
    """A step whose numbers reached the host. ``metrics`` is the dict of the step's callbacks, now complete."""

    step: int
    metrics: Dict[str, Any]
    loss: float
    grad_norm: float
    skipped: bool  #: dropped on the device (non-finite) or on the host (a guard)
    nonfinite: bool  #: the gradient norm was not finite (a device-gated skip)
    host_skipped: bool = False


@dataclass
class _Flight:
    records: List[Record]
    host: torch.Tensor  #: [world, n, K] pinned
    event: Any
    keys: List[str]


class LaggedMetrics:
    def __init__(
        self,
        *,
        interval: int = 1,
        rank: int = 0,
        world: int = 1,
        group: Any = None,
        is_source: bool = True,
        make_event: Callable[[], Any] = default_event,
        all_reduce: Optional[Callable[[torch.Tensor], None]] = None,
    ):
        if interval < 1:
            raise ValueError(f"the metrics interval must be >= 1, got {interval}")
        self.interval = interval
        self.rank, self.world, self.group, self.is_source = rank, world, group, is_source
        self._make_event = make_event
        self._all_reduce = all_reduce
        self._extra_keys: List[str] = []
        self._current: Optional[Record] = None
        self._window: List[Record] = []
        self._flights: Deque[_Flight] = deque()
        self.launched = 0  #: windows packed (and reduced) so far
        self.resolved_count = 0

    # ------------------------------------------------------------------ extras
    def add_extra_keys(self, *keys: str) -> None:
        """Declare metric keys a callback will :meth:`contribute` (same on every rank, before the first record)."""
        for key in keys:
            if key not in self._extra_keys:
                self._extra_keys.append(key)

    def contribute(self, values: Dict[str, float]) -> None:
        """Add host floats to the step being recorded; they are max-reduced over the ranks with the window."""
        if self._current is None:
            raise RuntimeError("contribute() outside a recorded step")
        unknown = set(values) - set(self._extra_keys)
        if unknown:
            raise KeyError(f"metric keys {sorted(unknown)} were not declared with add_extra_keys")
        self._current.extras.update({k: float(v) for k, v in values.items()})

    # ------------------------------------------------------------------ recording
    def record(self, rec: Record) -> None:
        self._current = rec

    def commit(self) -> None:
        """The step's callbacks are done: it joins the window; a full window is packed and sent."""
        rec, self._current = self._current, None
        if rec is None:
            return
        self._window.append(rec)
        if rec.step % self.interval == 0:
            self._launch()

    def _launch(self) -> None:
        window, self._window = self._window, []
        if not window:
            return
        dev = window[0].loss.device
        keys = sorted(window[0].device_metrics)
        for rec in window:
            if sorted(rec.device_metrics) != keys:
                raise ValueError(
                    f"the objective's metric keys changed inside a window: {sorted(rec.device_metrics)} vs {keys}; "
                    "every rank and every step must report the same keys"
                )
        nan = torch.full((), math.nan, dtype=torch.float64, device=dev)
        one = torch.ones((), dtype=torch.float64, device=dev)
        zero = torch.zeros((), dtype=torch.float64, device=dev)
        weight = one if self.is_source else zero
        rows = []
        for rec in window:
            ok = zero if rec.ok is None else rec.ok.to(torch.float64)
            gn = nan if rec.grad_norm is None else rec.grad_norm.to(torch.float64)
            cols = [rec.loss.reshape(()).to(torch.float64), gn.reshape(()), ok.reshape(()), weight]
            cols += [rec.device_metrics[k].reshape(()).to(torch.float64) for k in keys]
            rows.append(torch.stack(cols))
        local = torch.stack(rows)  # [n, K0]
        if self._extra_keys:
            pinned = dev.type == "cuda"
            ext = torch.tensor(
                [[rec.extras.get(k, math.nan) for k in self._extra_keys] for rec in window],
                dtype=torch.float64,
            )
            if pinned:
                ext = ext.pin_memory()
            local = torch.cat([local, ext.to(dev, non_blocking=pinned)], dim=1)
        if self.world > 1:
            full = torch.zeros((self.world,) + tuple(local.shape), dtype=torch.float64, device=dev)
            full[self.rank] = local
            self._reduce(full)
        else:
            full = local.unsqueeze(0)
        host = torch.empty(full.shape, dtype=torch.float64, device="cpu", pin_memory=dev.type == "cuda")
        host.copy_(full, non_blocking=True)
        event = self._make_event()
        event.record()
        self._flights.append(_Flight(window, host, event, keys))
        self.launched += 1

    def _reduce(self, full: torch.Tensor) -> None:
        if self._all_reduce is not None:
            self._all_reduce(full)
        else:
            torch.distributed.all_reduce(full, group=self.group)

    # ------------------------------------------------------------------ reading
    @property
    def in_flight(self) -> int:
        return len(self._flights)

    @property
    def pending_steps(self) -> List[int]:
        return [r.step for f in self._flights for r in f.records] + [r.step for r in self._window]

    def poll(self, keep: Optional[int] = None) -> List[Resolved]:
        """Resolve windows without blocking on the newest ones (``keep=None``), or deterministically (``keep=N``).

        ``keep=None``: resolve the windows whose event completed (``query()``); never blocks. What is resolved at a given
        poll depends on this rank's GPU timing, so it is for logging only, never for a decision.

        ``keep=N``: wait for (``synchronize``) and resolve exactly ``len(in flight) - N`` windows, oldest first, and never
        ask ``query()`` about the rest. The set of resolved windows then depends only on the step number (windows are
        launched by step number), not on timing, so every rank resolves the same steps at the same loop step. Use it
        whenever a decision (a loss guard, the MLPerf raise) is taken from the resolved values."""
        out: List[Resolved] = []
        if keep is not None:
            while len(self._flights) > keep:
                head = self._flights.popleft()
                head.event.synchronize()
                out.extend(self._resolve(head))
            return out
        while self._flights:
            head = self._flights[0]
            if not head.event.query():
                break
            out.extend(self._resolve(self._flights.popleft()))
        return out

    def flush(self) -> List[Resolved]:
        """Pack the partial window, wait for everything and resolve it (a blocking boundary: save, eval, train end)."""
        self._launch()
        return self.resolve_in_flight()

    def resolve_in_flight(self) -> List[Resolved]:
        """Wait for the windows already sent and resolve them; the unsent partial window stays (no collective here)."""
        out: List[Resolved] = []
        while self._flights:
            flight = self._flights.popleft()
            flight.event.synchronize()
            out.extend(self._resolve(flight))
        return out

    def drop(self) -> None:
        """Forget everything pending (a rank-local exception, a rollback): no read, no collective."""
        self._current = None
        self._window.clear()
        self._flights.clear()

    def _resolve(self, flight: _Flight) -> List[Resolved]:
        with boundary("lagged_metrics"):
            vals = flight.host.tolist()  # pinned host memory: the copy is done (the event completed)
        world = len(vals)
        keys = flight.keys
        out: List[Resolved] = []
        for i, rec in enumerate(flight.records):
            col = lambda r, c: vals[r][i][c]  # noqa: E731
            sources = [r for r in range(world) if col(r, 3) == 1.0]

            def mean(c: int) -> float:
                vs = [col(r, c) for r in sources]
                return vs[0] if len(vs) == 1 else sum(vs) / len(vs)

            loss = mean(0)
            gn = col(0, 1)
            ok = all(col(r, 2) == 1.0 for r in range(world))
            m = rec.metrics
            m["loss"] = loss
            m["grad_norm"] = gn
            for j, key in enumerate(keys):
                if key != "loss":
                    m[key] = mean(_BASE + j)
            base = _BASE + len(keys)
            for j, key in enumerate(self._extra_keys):
                vs = [col(r, base + j) for r in range(world) if not math.isnan(col(r, base + j))]
                if vs:
                    m[key] = max(vs)
            skipped = rec.host_skipped or not ok
            if skipped:
                m["skipped"] = 1.0
            out.append(
                Resolved(
                    rec.step,
                    m,
                    loss,
                    gn,
                    skipped,
                    nonfinite=(not rec.host_skipped and not ok),
                    host_skipped=rec.host_skipped,
                )
            )
            self.resolved_count += 1
        return out
