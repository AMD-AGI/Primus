###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""TP-replica consistency check: an opt-in validation step for tensor-parallel runs.

The norms, embedders, modulation tables and row-parallel biases are replicated across the TP group, and FSDP keeps one copy per ``tp`` coordinate. FSDP does not exchange them over ``tp``; the engine
averages their gradients over the TP group before the norm and the clip (``tp.sync_tp_replicated_grads``), so the copies
stay equal by construction, and this check is the monitor that checks it. At
the steps in ``primus_diffusion_metrics.tp_replica_check_steps`` (for example ``[1, 100, 200]``) this callback compares
those copies across the TP group (``distributed/tp.py tp_replica_diffs``) and publishes the largest absolute
difference (max over all ranks) as the metric ``tp_replica_diff``; 0.0 is bitwise equal. It costs two all-reduces
per replicated parameter at those steps only, and nothing otherwise. Without TP (or an unset option) it does nothing.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence, Tuple

from primus.backends.diffusion.diffusers.metrics.config import tp_replica_check_steps
from primus.backends.diffusion.diffusers.protocols import BaseStepCallback

METRIC = "tp_replica_diff"


def _max_over_ranks(values: Sequence[float]) -> Sequence[float]:
    from primus.backends.diffusion.diffusers.metrics.memory import max_over_ranks

    return max_over_ranks(values)


class TpReplicaCheckCallback(BaseStepCallback):
    def __init__(
        self,
        steps: Tuple[int, ...] = (),
        log: Optional[Callable[[str], None]] = None,
        reduce: Callable[[Sequence[float]], Sequence[float]] = _max_over_ranks,
    ):
        self.steps = tuple(steps)
        self._log = log
        self._reduce = reduce
        self.results: dict = {}  #: step -> (max diff over ranks, name of this rank's worst parameter)

    @classmethod
    def from_options(cls, **kwargs: Any) -> "TpReplicaCheckCallback":
        return cls(steps=tp_replica_check_steps(), **kwargs)

    def on_step_end(self, trainer: Any, step: int, metrics) -> None:
        if step not in self.steps:
            return
        from primus.backends.diffusion.diffusers.distributed.state import (
            get_parallel_mesh,
        )
        from primus.backends.diffusion.diffusers.distributed.tp import tp_replica_diffs

        pmesh = get_parallel_mesh()
        if pmesh is None or pmesh.tp_group is None:
            return
        diffs = tp_replica_diffs(trainer.engine.module, pmesh.tp_group)
        worst = max(diffs, key=diffs.get, default="")
        value = float(self._reduce([diffs.get(worst, 0.0)])[0])
        metrics[METRIC] = value
        self.results[step] = (value, worst)
        if self._log is not None:
            self._log(
                f"[tp_replica] step {step}: max |difference| between TP peers' replicated parameters = "
                f"{value:.3e} ({len(diffs)} parameters checked; worst on this rank: {worst or '-'})"
            )
