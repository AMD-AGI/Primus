###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The diffusers step metrics under the shared ``perf/*`` vocabulary of ``primus.tools.metrics``.

Names, units and the record-key -> name table (``METRIC_SCHEMA["diffusers"]``) live there; this module only turns
this backend's step dict into the record that table reads. Off unless ``primus_diffusion_metrics.canonical_names``
is true; when on, the names are added beside the existing keys, none is renamed or dropped.

Conversions (the shared names are per GPU, ours are not):
    step_time_ms            -> perf/iteration_time_ms              (same unit)
    samples_per_s / world   -> perf/samples_per_sec_per_gpu        (ours is global)
    tokens_per_s / world    -> perf/tps_tokens_per_sec_per_gpu     (ours is global)
    tflops_per_gpu          -> perf/throughput_tflops_per_gpu      (model FLOPs, as ours)
    mem_peak_allocated_gb   -> perf/max_memory_allocated_gb        (already the max over ranks)

A TFLOP/s figure is meaningless without its convention, so the run parameters carry ``tflops_convention=model_flops``
whenever the shared names are on (:func:`run_parameters`).
"""

from __future__ import annotations

from typing import Any, Dict, Mapping

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.metrics.config import SECTION
from primus.tools.metrics.schema import (
    TFLOPS_CONVENTION_MODEL,
    TFLOPS_CONVENTION_TAG,
    canonical_metrics,
)

BACKEND = "diffusers"


def enabled() -> bool:
    return options.flag(SECTION + ".canonical_names", False)


def run_parameters() -> Dict[str, str]:
    """The run parameter that goes beside the shared names: the TFLOP/s figure counts model FLOPs. Empty when the
    shared names are off."""
    return {TFLOPS_CONVENTION_TAG: TFLOPS_CONVENTION_MODEL} if enabled() else {}


def world(trainer: Any) -> int:
    """The launched world size (the divisor for the per-GPU names)."""
    from primus.backends.diffusion.diffusers.metrics.profile import world_size

    return world_size(trainer)


def canonical(numeric: Mapping[str, float], world_size: int) -> Dict[str, float]:
    """The ``perf/*`` metrics derivable from one step's numeric metrics (only those present)."""
    divisor = max(1, int(world_size))

    def per_gpu(key: str):
        return numeric[key] / divisor if key in numeric else None

    record: Dict[str, Any] = {
        "step_time_ms": numeric.get("step_time_ms"),
        "samples_gpu": per_gpu("samples_per_s"),
        "tflops_gpu": numeric.get("tflops_per_gpu"),
        "tokens_gpu": per_gpu("tokens_per_s"),
        "mem_gb": numeric.get("mem_peak_allocated_gb"),
    }
    return canonical_metrics(BACKEND, record)
