###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Peak GPU memory, added to the step metrics (so it reaches the log and MLflow like the other metrics).

Reading is host-only and every step: the allocator's peak counters (``max_memory_allocated`` / ``max_memory_reserved``,
then ``reset_peak_memory_stats``) are plain host calls, so there is no collective and no device sync on the step path.
Each read is folded into a running maximum **since the last report**, so a ``memory_interval`` above 1 never loses a
peak of a skipped step. A checkpoint save is read as soon as it ends (``on_checkpoint``) and folded in the same way.

In a sync-free loop (``primus_diffusion_perf.sync_free``) the report step contributes its local maximum to the lagged
packed collective instead: no collective and no host read of its own, the metric arrives one step late with the
window's other numbers. The train-end reduce below is a blocking boundary and stays.

The cross-rank maximum (one small all-reduce, read back to the host) happens only at report steps (every
``memory_interval``-th step, counted by step number so all ranks reach the same ones) and once at train end. A report
publishes ``mem_peak_allocated_gb`` / ``mem_peak_reserved_gb`` (GiB) and clears the running maximum. The train-end
reduce covers the whole run including the final save, export and ``save_pretrained``; it is kept in
``MemoryCallback.final`` (GiB, max over ranks) for ``run_summary.json`` and logged. A run that aborts reduces nothing
(no collective on a dying run). Off by default (``primus_diffusion_metrics.memory``). Without a GPU the callback
reports nothing.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import torch

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.metrics.config import SECTION
from primus.backends.diffusion.diffusers.protocols import BaseStepCallback

GIB = float(1 << 30)


def device_peaks() -> Optional[Tuple[int, int]]:
    """``(peak allocated, peak reserved)`` bytes of the current device since the last reset, or ``None`` without a GPU."""
    if not torch.cuda.is_available():
        return None
    return int(torch.cuda.max_memory_allocated()), int(torch.cuda.max_memory_reserved())


def reset_device_peaks() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def max_over_ranks(values: Sequence[float]) -> Sequence[float]:
    """Element-wise maximum of ``values`` over the process group (identity in a single process)."""
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return list(values)
    on_gpu = torch.distributed.get_backend() != "gloo" and torch.cuda.is_available()
    t = torch.tensor(list(values), dtype=torch.float64, device="cuda" if on_gpu else "cpu")
    torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX)
    return t.tolist()


class MemoryCallback(BaseStepCallback):
    def __init__(
        self,
        enabled: bool = False,
        interval: int = 1,
        read: Callable[[], Optional[Tuple[int, int]]] = device_peaks,
        reset: Callable[[], None] = reset_device_peaks,
        reduce: Callable[[Sequence[float]], Sequence[float]] = max_over_ranks,
        log: Optional[Callable[[str], None]] = None,
    ):
        if interval < 1:
            raise ValueError(f"{SECTION}.memory_interval must be >= 1, got {interval}")
        self.enabled, self.interval = enabled, interval
        self._read, self._reset, self._reduce, self._log = read, reset, reduce, log
        self._since = [0, 0]  #: running max (bytes) since the last report: allocated, reserved
        self._overall = [0, 0]  #: running max (bytes) since train begin
        self.final: Optional[Dict[str, float]] = None  #: GiB, max over ranks, set at train end

    @classmethod
    def from_options(cls, **kwargs: Any) -> "MemoryCallback":
        return cls(
            enabled=options.flag(SECTION + ".memory", False),
            interval=options.integer(SECTION + ".memory_interval", 1),
            **kwargs,
        )

    def _absorb(self) -> None:
        """Host-only: fold the allocator peaks since the last reset into the running maxima, then reset."""
        peaks = self._read()
        if peaks is not None:
            for i in (0, 1):
                self._since[i] = max(self._since[i], int(peaks[i]))
                self._overall[i] = max(self._overall[i], int(peaks[i]))
        self._reset()

    def on_train_begin(self, trainer: Any) -> None:
        if self.enabled:
            self._since, self._overall = [0, 0], [0, 0]
            self._reset()  # model build and the first batches are not part of step 1's peak
            lagged = getattr(trainer, "lagged", None)
            if (
                lagged is not None
            ):  # sync-free loop: the cross-rank maximum rides the lagged packed collective
                lagged.add_extra_keys("mem_peak_allocated_gb", "mem_peak_reserved_gb")

    def on_step_end(self, trainer: Any, step: int, metrics) -> None:
        if not self.enabled:
            return
        self._absorb()
        lagged = getattr(trainer, "lagged", None)
        if lagged is not None:
            # sync-free: no collective and no host read here. The local maximum goes into the step's record; the
            # window's packed all-reduce takes its max over the ranks and the metrics get it one step late
            if step % self.interval == 0 and any(self._since):
                lagged.contribute(
                    {
                        "mem_peak_allocated_gb": self._since[0] / GIB,
                        "mem_peak_reserved_gb": self._since[1] / GIB,
                    }
                )
                self._since = [0, 0]
            return
        if step % self.interval == 0 and any(self._since):
            alloc, reserved = self._reduce([float(self._since[0]), float(self._since[1])])
            metrics["mem_peak_allocated_gb"] = alloc / GIB
            metrics["mem_peak_reserved_gb"] = reserved / GIB
            self._since = [0, 0]

    def on_checkpoint(self, trainer: Any, step: int, path: str) -> None:
        if self.enabled:
            self._absorb()  # the save's own peak: reported with the next report

    def on_train_end(self, trainer: Any) -> None:
        if not self.enabled:
            return
        self._absorb()  # the final save / save_pretrained / export
        if any(self._overall):
            alloc, reserved = self._reduce([float(self._overall[0]), float(self._overall[1])])
            self.final = {
                "mem_peak_allocated_final_gb": alloc / GIB,
                "mem_peak_reserved_final_gb": reserved / GIB,
            }
            if self._log is not None:
                self._log(
                    f"[memory] run peak (max over ranks, incl. saves) allocated {alloc / GIB:.2f} GiB, "
                    f"reserved {reserved / GIB:.2f} GiB"
                )
