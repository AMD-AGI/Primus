###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Attention call counts per step, added to the step metrics (``primus_diffusion_metrics.attention_calls``, off by default).

The Primus-Turbo attention override (``attention/diffusers_backend.py``) counts, per rank, the context-parallel calls it
served with Primus-Turbo's usp kernel (forward and backward) and the calls it sent to a fallback. This callback
resets the counts at step begin and, at step end, publishes them over all ranks of the job: the minimum and maximum of each,
so that equal keys prove every rank did the same (one small all-reduce per step, read back to the host; nothing when off).

Keys (counts of the whole step, all micro-batches, the activation-checkpoint recompute included):

* ``attn_calls_usp_fwd_min`` / ``attn_calls_usp_fwd_max``: forward calls served by the usp kernel (a full-AC block counts its
  recompute too: 32 blocks give 64);
* ``attn_calls_usp_bwd_min`` / ``attn_calls_usp_bwd_max``: backward executions of those calls (32 blocks give 32);
* ``attn_calls_fallback_max``: calls that took a fallback (torch SDPA or the original kernel), any reason (0 means no rank fell back).

Not supported with the sync-free loop (it publishes only maxima through its lagged collective): ``on_train_begin`` refuses it.
A compiled attention call is not counted (``torch.compile`` is refused together with context parallelism, the only path the
counter covers).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Sequence

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.attention import diffusers_backend as db
from primus.backends.diffusion.diffusers.metrics.config import SECTION
from primus.backends.diffusion.diffusers.metrics.memory import max_over_ranks
from primus.backends.diffusion.diffusers.protocols import BaseStepCallback


def reduce_counts(
    counts: Dict[str, int],
    reduce: Callable[[Sequence[float]], Sequence[float]] = max_over_ranks,
) -> Dict[str, float]:
    """The metric keys from one rank's counts. ``reduce`` is an element-wise maximum over the ranks: the minima ride on it
    as negated values."""
    fwd, bwd, fb = (float(counts[k]) for k in ("usp_fwd", "usp_bwd", "fallback"))
    max_fwd, max_bwd, max_fb, neg_fwd, neg_bwd = reduce([fwd, bwd, fb, -fwd, -bwd])
    return {
        "attn_calls_usp_fwd_min": -neg_fwd,
        "attn_calls_usp_fwd_max": max_fwd,
        "attn_calls_usp_bwd_min": -neg_bwd,
        "attn_calls_usp_bwd_max": max_bwd,
        "attn_calls_fallback_max": max_fb,
    }


class AttentionCallsCallback(BaseStepCallback):
    def __init__(
        self,
        enabled: bool = False,
        reduce: Callable[[Sequence[float]], Sequence[float]] = max_over_ranks,
    ):
        self.enabled = enabled
        self._reduce = reduce

    @classmethod
    def from_options(cls, **kwargs: Any) -> "AttentionCallsCallback":
        return cls(enabled=options.flag(SECTION + ".attention_calls", False), **kwargs)

    def on_train_begin(self, trainer: Any) -> None:
        if not self.enabled:
            return
        if getattr(trainer, "sync_free", False):
            raise ValueError(
                f"{SECTION}.attention_calls is refused with the sync-free loop: the per-step all-reduce of the counts "
                "would be a host read in every step (set primus_diffusion_perf.sync_free: false)"
            )
        db.set_call_counting(True)

    def on_step_begin(self, trainer: Any, step: int) -> None:
        if self.enabled:
            db.reset_call_counts()

    def on_step_end(self, trainer: Any, step: int, metrics) -> None:
        if self.enabled:
            metrics.update(reduce_counts(db.call_counts(), self._reduce))

    def on_train_end(self, trainer: Any) -> None:
        if self.enabled:
            db.set_call_counting(False)

    def on_train_abort(self, trainer: Any) -> None:
        if self.enabled:
            db.set_call_counting(False)
