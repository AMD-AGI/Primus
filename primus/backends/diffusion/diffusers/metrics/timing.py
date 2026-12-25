###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Per-step timing from device events, and the data-wait metric (both host-sync-free).

``step_time_ms``. An event is recorded on the current stream when a step begins and another when it ends. The step's
time is the elapsed time between them, read **only when the end event has completed** (``query()``, which does not
block). Its end event is usually still pending when ``on_step_end`` runs (the loop's host read of the gradient norm
comes before the optimizer kernels finish), so even in a sync loop the log line typically carries the step before
(``step_time_step`` says which); in a sync-free loop it is also resolved late. The per-step array in
``run_summary.json`` is keyed by the step it measures, so consumers of the summary never see the lag. Nothing here calls ``synchronize`` on the step path;
``on_train_end`` waits for the last events. A step's metrics carry the newest resolved time as ``step_time_ms`` and
``tokens_per_s`` (tokens of that step over its time); when that is not the current step ``step_time_step`` names the
step it belongs to. The per-step results are kept in ``StepTimingCallback.records`` for ``run_summary.json``. Without a
GPU the events are host ``perf_counter`` stamps, so the callback works (and is tested) on CPU.

``step_period_ms``. ``step_time_ms`` covers only the span between the two events; the host work between a step's end
event and the next step's start event (other callbacks, the log line, saves) is not in it. The period is the device
time from one step's start event to the next step's start event: contiguous, so the periods sum to wall time (the
last step's period is its start-to-end span). It is resolved the same non-blocking way, reported as
``step_period_ms`` (with ``step_period_step`` when it belongs to another step) and kept in ``StepTimingCallback.periods``.
``first_step_begin_wall_s`` / ``last_step_end_wall_s`` are ``time.time()`` stamps (rank-local) at the first step's begin
and the last step's end, to check the window against an outer wrapper's clock.

``data_wait_ms``. The time the loop spent blocked in the data iterator during the step (``next(it)``, summed over the
accumulation micro-batches), measured on the host with ``perf_counter``: no device sync, ~0 for a source with no
loader thread (``synthetic_latents``), the real wait for a prefetching source that cannot keep up.

Tokens of a step: ``model.tokens_per_sample(latents, conditioning)`` when the model provides it, else inferred from the
latent shape (``[B, C, T, H, W]``: ``T*H*W`` over the model patch (default 1 x 2 x 2); ``[B, C, H, W]``: ``H*W/4``;
packed ``[B, N, C]``: ``N``); times the global samples per step. Both are reported by the throughput option
(``primus_diffusion_metrics.throughput``, default on).
"""

from __future__ import annotations

import logging
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional

import torch

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.metrics.config import SECTION
from primus.backends.diffusion.diffusers.protocols import BaseStepCallback


class HostEvent:
    """``torch.cuda.Event`` stand-in on a host clock (no GPU): always complete."""

    def __init__(self, clock: Callable[[], float] = time.perf_counter):
        self._clock, self.t = clock, 0.0

    def record(self) -> None:
        self.t = self._clock()

    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        pass

    def elapsed_time(self, end: "HostEvent") -> float:
        return (end.t - self.t) * 1000.0


def default_event() -> Any:
    if torch.cuda.is_available():
        return torch.cuda.Event(enable_timing=True)
    return HostEvent()


def _local_samples(batches: List[Any]) -> int:
    return sum(int(b["latents"].shape[0]) for b in batches if isinstance(b, dict) and "latents" in b)


def text_tokens_per_sample(batch: Any) -> Optional[int]:
    """Text tokens of one sample (``conditioning['encoder_hidden_states']`` is ``[B, L, D]``), or None when unknown."""
    cond = batch.get("conditioning") if isinstance(batch, dict) else None
    txt = cond.get("encoder_hidden_states") if isinstance(cond, dict) else None
    if torch.is_tensor(txt) and txt.dim() == 3:
        return int(txt.shape[1])
    return None


def tokens_per_sample(trainer: Any, batch: Any) -> Optional[int]:
    """Transformer sequence tokens of one sample of ``batch`` (text excluded), or None when unknown."""
    return tokens_per_sample_ex(trainer, batch)[0]


def tokens_per_sample_ex(trainer: Any, batch: Any) -> "tuple[Optional[int], bool]":
    """``(tokens, inferred)``: ``inferred`` is False only when the model's ``tokens_per_sample`` hook gave the value."""
    if not isinstance(batch, dict) or "latents" not in batch or not torch.is_tensor(batch["latents"]):
        return None, False
    latents = batch["latents"]
    base = None
    try:
        base = trainer.engine._base_model()
        hook = getattr(base, "tokens_per_sample", None)
        if hook is not None:
            value = hook(latents, batch.get("conditioning"))
            return (None if value is None else int(value)), False
    except Exception:  # noqa: BLE001 - metrics must never stop a run
        logging.getLogger(__name__).debug("tokens_per_sample hook failed", exc_info=True)
    shape = tuple(latents.shape)
    if len(shape) == 5:
        patch = getattr(getattr(base, "config", None), "patch_size", None) or (1, 2, 2)
        pt, ph, pw = (1, patch, patch) if isinstance(patch, int) else tuple(patch)[:3]
        return (shape[2] // pt) * (shape[3] // ph) * (shape[4] // pw), True
    if len(shape) == 4:
        return (shape[2] // 2) * (shape[3] // 2), True
    if len(shape) == 3:
        return shape[1], True
    return None, True


class StepTimingCallback(BaseStepCallback):
    def __init__(
        self,
        enabled: bool = True,
        make_event: Callable[[], Any] = default_event,
        dp_size: Optional[Callable[[Any], int]] = None,
    ):
        self.enabled, self._make = enabled, make_event
        self._dp = dp_size
        self._open: Optional[Any] = None  #: start event of the running step
        self._pending: Deque[Dict[str, Any]] = deque()
        self.records: Dict[int, Dict[str, Any]] = {}  #: step -> {step_time_ms, data_wait_ms, tokens, samples}
        self.tokens_per_sample_value: Optional[int] = None
        self.samples_per_step: Optional[int] = None
        self.tokens_inferred: Optional[bool] = None  #: True when the token count came from the latent shape
        self.text_tokens_per_sample_value: Optional[int] = None
        self._last_start: Optional[Any] = None  #: (step, start event) of the previous step, for the period
        self._periods_pending: Deque[Any] = deque()  #: (step, start, next start)
        self.periods: Dict[int, float] = {}  #: step -> begin-to-begin ms
        self.first_step_begin_wall_s: Optional[float] = None
        self.last_step_end_wall_s: Optional[float] = None

    @classmethod
    def from_options(cls, **kwargs: Any) -> "StepTimingCallback":
        return cls(enabled=options.flag(SECTION + ".throughput", True), **kwargs)

    def on_train_begin(self, trainer: Any) -> None:
        self._open, self._pending, self.records = None, deque(), {}
        self._last_start, self._periods_pending, self.periods = None, deque(), {}
        self.first_step_begin_wall_s = self.last_step_end_wall_s = None

    def on_step_begin(self, trainer: Any, step: int) -> None:
        if not self.enabled:
            return
        ev = self._make()
        ev.record()
        if self.first_step_begin_wall_s is None:
            self.first_step_begin_wall_s = time.time()
        if self._last_start is not None:
            self._periods_pending.append((self._last_start[0], self._last_start[1], ev))
        self._last_start = [step, ev]  # the step is re-keyed to the one that ends (see on_step_end)
        self._open = ev

    def _global_samples(self, trainer: Any, batches: List[Any]) -> int:
        dp = 1
        try:
            dp = int(self._dp(trainer)) if self._dp else int(trainer.engine.get_data_parallel_size())
        except Exception:  # noqa: BLE001
            dp = 1
        return _local_samples(batches) * dp

    def on_step_end(self, trainer: Any, step: int, metrics) -> None:
        if not self.enabled or self._open is None:
            return
        end = self._make()
        end.record()
        self.last_step_end_wall_s = time.time()
        if self._last_start is not None and self._last_start[1] is self._open:
            self._last_start[0] = step
        batches = [
            b for b in (getattr(trainer, "step_batches", None) or [trainer.last_batch]) if b is not None
        ]
        samples = self._global_samples(trainer, batches)
        tps, inferred = tokens_per_sample_ex(trainer, batches[0]) if batches else (None, False)
        if tps is not None:
            self.tokens_per_sample_value, self.tokens_inferred = tps, inferred
            self.text_tokens_per_sample_value = text_tokens_per_sample(batches[0])
        self.samples_per_step = samples or self.samples_per_step
        wait_ms = float(getattr(trainer, "last_data_wait_s", 0.0)) * 1000.0
        self._pending.append(
            {
                "step": step,
                "start": self._open,
                "end": end,
                "data_wait_ms": wait_ms,
                "samples": samples,
                "tokens": None if tps is None else tps * samples,
            }
        )
        self._open = None
        metrics["data_wait_ms"] = wait_ms
        latest = None
        while self._pending and self._pending[0]["end"].query():  # never blocks
            latest = self._resolve(self._pending.popleft())
        if latest is not None:
            metrics["step_time_ms"] = latest["step_time_ms"]
            if latest.get("tokens_per_s") is not None:
                metrics["tokens_per_s"] = latest["tokens_per_s"]
            if latest["step"] != step:
                metrics["step_time_step"] = latest["step"]
        period = None
        while self._periods_pending and self._periods_pending[0][2].query():  # never blocks
            period = self._resolve_period(self._periods_pending.popleft())
        if period is not None:
            metrics["step_period_ms"] = period[1]
            if period[0] != step:
                metrics["step_period_step"] = period[0]

    def _resolve_period(self, item: Any) -> Any:
        step, start, nxt = item
        self.periods[step] = float(start.elapsed_time(nxt))
        return step, self.periods[step]

    def _resolve(self, item: Dict[str, Any]) -> Dict[str, Any]:
        ms = float(item["start"].elapsed_time(item["end"]))
        rec = {
            "step": item["step"],
            "step_time_ms": ms,
            "data_wait_ms": item["data_wait_ms"],
            "samples": item["samples"],
            "tokens": item["tokens"],
            "tokens_per_s": (item["tokens"] / (ms / 1000.0)) if item["tokens"] and ms > 0 else None,
        }
        self.records[item["step"]] = rec
        return rec

    def on_train_end(self, trainer: Any) -> None:
        """Wait for the last events (the one place that may block) and resolve what is left."""
        while self._pending:
            item = self._pending.popleft()
            item["end"].synchronize()
            self._resolve(item)
        while self._periods_pending:
            item = self._periods_pending.popleft()
            item[2].synchronize()
            self._resolve_period(item)
        if self._last_start is not None and self._last_start[0] in self.records:
            # the last step has no next start: its period is its own start-to-end span
            self.periods.setdefault(self._last_start[0], self.records[self._last_start[0]]["step_time_ms"])
