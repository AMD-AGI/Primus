###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Per-step throughput: samples/s, TFLOPs per GPU and MFU, added to the step metrics.

FLOPs come from the model's ``flops_per_sample(latents, conditioning)`` hook (``None``: only samples/s and
step time are reported). In the sync loop the step time is the host wall time from ``on_step_begin`` to
``on_step_end``. That is an estimate: the loop has read the gradient norm on the host by then, but the
optimizer kernels of the step may still be running, so the interval leaves out the tail of this step and
includes the tail of the previous one. The per-step ``samples_per_s``, ``tflops_per_gpu`` and ``mfu`` are
shifted by about one optimizer update; their mean over the steps is not affected. The device-event time of
``StepTimingCallback`` (``step_time_ms``, see ``timing.py``) is exact. In a sync-free loop it feeds these
figures instead (host time would be enqueue time), resolved a step late. The first step includes warm-up.

Samples per step = this rank's micro-batch sizes (all of the step's ``trainer.step_batches``, each counted with its
own shapes) x data-parallel size; FLOPs per GPU divide the whole job's model FLOPs by the world size, so
context-parallel and tensor-parallel ranks (which share samples; the data-parallel size excludes both, the world size
includes them, so each GPU is credited 1/(cp x tp) of a sample's model FLOPs) count correctly. Other data-parallel ranks are assumed to see the same
shapes: with bucketed or variable-size data the figure is an estimate. The peak is the device's dense peak for
the precision of the linears (``primus_diffusion_precision.linear``: bf16, fp8 or fp4 row) unless ``peak_dtype`` or
``peak_tflops`` is set.
"""

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from typing import Any, Callable, Dict, Optional, Tuple

import torch

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.metrics import flops as flops_lib
from primus.backends.diffusion.diffusers.metrics.config import SECTION
from primus.backends.diffusion.diffusers.protocols import BaseStepCallback

_LOG = logging.getLogger(__name__)


def _shape_key(obj: Any):
    if torch.is_tensor(obj):
        return tuple(obj.shape)
    if isinstance(obj, dict):
        return tuple(sorted((k, _shape_key(v)) for k, v in obj.items()))
    if isinstance(obj, (list, tuple)):
        return tuple(_shape_key(v) for v in obj)
    return obj if isinstance(obj, (int, float, str, bool, type(None))) else type(obj).__name__


class ThroughputCallback(BaseStepCallback):
    def __init__(
        self,
        enabled: bool = True,
        peak_tflops: Optional[float] = None,
        peak_dtype: Optional[str] = None,
        log: Optional[Callable[[str], None]] = None,
    ):
        self.enabled = enabled
        self.peak_override = peak_tflops
        self.peak_dtype = peak_dtype  #: None: derived from primus_diffusion_precision.linear
        self.peak_tflops: Optional[float] = peak_tflops
        self._log = log or _LOG.info
        self._t0 = 0.0
        self._cache: "OrderedDict[Any, Optional[float]]" = OrderedDict()
        self._warned: set = set()

    @classmethod
    def from_options(cls, log: Optional[Callable[[str], None]] = None) -> "ThroughputCallback":
        return cls(
            enabled=options.flag(SECTION + ".throughput", True),
            peak_tflops=options.number(SECTION + ".peak_tflops", None),
            peak_dtype=options.get(SECTION + ".peak_dtype"),
            log=log,
        )

    def _warn_once(self, key: str, msg: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            _LOG.warning(msg)

    def on_train_begin(self, trainer: Any) -> None:
        arch = flops_lib.current_device_arch()
        dtype = self.peak_dtype or flops_lib.precision_peak_dtype(
            options.get("primus_diffusion_precision.linear")
        )
        self.peak_tflops = self.peak_override or flops_lib.device_peak_tflops(arch, dtype)
        model = flops_lib.device_model(arch)
        if self.peak_tflops:
            src = "peak_tflops option" if self.peak_override else f"{model or arch} {dtype} table (dense)"
            self._log(f"[mfu] peak {self.peak_tflops:g} TFLOPs per GPU from the {src}; device arch {arch}")
            if not self.peak_override and arch and arch.startswith("gfx950"):
                self._log(
                    "[mfu] gfx950 is assumed to be an MI355X (an MI350X has a lower peak: set peak_tflops)"
                )
        else:
            self._log(f"[mfu] no peak for device {arch!r} ({dtype}): MFU is not reported; set peak_tflops")
        self._cache.clear()

    def on_step_begin(self, trainer: Any, step: int) -> None:
        self._t0 = time.perf_counter()

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def world_and_dp(trainer: Any) -> Tuple[int, int]:
        world = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
        try:
            dp = trainer.engine.get_data_parallel_size()
        except Exception:  # noqa: BLE001
            dp = world
        return world, dp

    #: FLOPs of a DPO pair relative to one hook "sample" (a LoRA-frozen-base forward + activation-gradient pass, F).
    #: A pair runs the policy forward and backward on chosen and rejected (2F) and the adapter-off reference forward on
    #: both (2 x F/2 = F): 3F, so the hook's per-sample count times the batch size undercounts by this factor.
    DPO_PAIR_FACTOR = 3.0

    #: Most shapes whose FLOPs count the callback keeps (the least recently used one goes first). Batches of packed
    #: text carry the lengths of the packed prompts in their conditioning, so a run can see a new key every step and an
    #: unbounded cache would grow with the run. A dropped count is computed again the next time its shape comes.
    CACHE_ENTRIES = 256

    def _batch_flops(self, trainer: Any, batch: Any) -> Optional[float]:
        """Training FLOPs per sample of this batch's shapes (cached); None when unknown or the hook fails. A
        preference batch (``rejected_latents``) counts :attr:`DPO_PAIR_FACTOR` x the hook's per-sample FLOPs
        (an estimate, exact only for LoRA with the adapter-off reference)."""
        if not isinstance(batch, dict) or "latents" not in batch:
            return None
        key = (_shape_key(batch["latents"]), _shape_key(batch.get("conditioning")))
        if key in self._cache:
            self._cache.move_to_end(key)
        else:
            value = None
            try:
                hook = getattr(trainer.engine._base_model(), "flops_per_sample", None)
                value = hook(batch["latents"], batch.get("conditioning")) if hook else None
            except Exception as exc:  # noqa: BLE001 - metrics must never stop a run
                self._warn_once("hook", f"flops_per_sample failed ({exc!r}): no TFLOPs/MFU will be reported")
            self._cache[key] = value
            while len(self._cache) > self.CACHE_ENTRIES:
                self._cache.popitem(last=False)
        value = self._cache[key]
        if value is not None and "rejected_latents" in batch:
            value = value * self.DPO_PAIR_FACTOR
        return value

    def flops_per_sample(self, trainer: Any) -> Optional[float]:
        return self._batch_flops(trainer, getattr(trainer, "last_batch", None))

    def compute(self, trainer: Any, dt: float) -> Dict[str, float]:
        out: Dict[str, float] = {"step_time_s": dt}
        batches = [
            b for b in (getattr(trainer, "step_batches", None) or [trainer.last_batch]) if b is not None
        ]
        batches = [b for b in batches if isinstance(b, dict) and "latents" in b]
        if dt <= 0 or not batches:
            return out
        world, dp = self.world_and_dp(trainer)
        # this rank's micro-batches of the step; the other data-parallel ranks are assumed to see the same
        # shapes (bucketed or variable-size data makes this an estimate)
        local = sum(int(b["latents"].shape[0]) for b in batches)
        out["samples_per_s"] = local * dp / dt
        total = 0.0
        for b in batches:
            per_sample = self._batch_flops(trainer, b)
            if per_sample is None:
                return out
            total += per_sample * int(b["latents"].shape[0])
        tflops = total * dp / dt / world / 1e12
        out["tflops_per_gpu"] = tflops
        util = flops_lib.mfu(tflops, self.peak_tflops)
        if util is not None:
            out["mfu"] = util
        return out

    def on_step_end(self, trainer: Any, step: int, metrics) -> None:
        if self.enabled:
            try:
                if getattr(trainer, "lagged", None) is not None:
                    # sync-free: the host clock between on_step_begin and here is enqueue time, not step time. The
                    # device-event step time (StepTimingCallback, resolved late, ``step_time_step`` names its step)
                    # feeds the figures instead; none while the first event has not completed
                    ms = metrics.get("step_time_ms")
                    if ms is not None:
                        metrics.update(self.compute(trainer, float(ms) / 1000.0))
                    return
                metrics.update(self.compute(trainer, time.perf_counter() - self._t0))
            except Exception as exc:  # noqa: BLE001
                self._warn_once("compute", f"throughput metrics failed ({exc!r}); they are off for this run")
                self.enabled = False
