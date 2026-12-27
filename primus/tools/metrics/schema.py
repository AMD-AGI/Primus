###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""One metric vocabulary, shared by every consumer that publishes a number.

Primus already has an MLflow metric namespace: it is documented in
``primus/configs/modules/megatron/primus_megatron_module.yaml`` under the
``mlflow_upload_performance_metrics`` block. This schema extends that namespace
rather than competing with it, so a diffusion run and an LLM run are directly
comparable in one MLflow experiment.

This module lives under ``primus/`` rather than next to ``tools/auto_benchmark``
deliberately. ``pyproject.toml`` ships ``packages = ["primus"]``, so anything in
``tools/`` is absent from an installed wheel -- and MAD's extractor consumes
this from a Primus install, not from a source checkout.

A TFLOP/s figure is meaningless without its convention: model FLOPs and hardware
FLOPs differ under the activation checkpointing every benchmark config enables, so
the convention travels as a tag beside the number. The tag, and the ``[PERF]`` line
that carries it, are defined once in ``automodel_log`` -- the standard-library-only
module that log readers load on their own -- and re-exported here so this stays the
one place to look up a name.
"""

from primus.tools.metrics.automodel_log import (
    PERF_LINE_PREFIX,
    PERF_TFLOPS_PER_SAMPLE_KEY,
    TFLOPS_CONVENTION_MODEL,
    TFLOPS_CONVENTION_TAG,
    format_perf_line,
)

# The first five names are re-exported from automodel_log (see the module docstring).
__all__ = [
    "PERF_LINE_PREFIX",
    "PERF_TFLOPS_PER_SAMPLE_KEY",
    "TFLOPS_CONVENTION_MODEL",
    "TFLOPS_CONVENTION_TAG",
    "format_perf_line",
    "PERF_ITERATION_TIME_MS",
    "PERF_THROUGHPUT_TFLOPS_PER_GPU",
    "PERF_TPS_TOKENS_PER_SEC_PER_GPU",
    "PERF_SAMPLES_PER_SEC_PER_GPU",
    "PERF_MAX_MEMORY_ALLOCATED_GB",
    "METRIC_SCHEMA",
    "canonical_metrics",
]

# perf/samples_per_sec_per_gpu is the only name diffusion needs that the
# existing namespace does not already define. It deliberately matches the key
# the AutoModel recipe itself computes (`samples_per_sec_per_gpu` in
# _calculate_throughput_metrics), so no renaming happens anywhere in the chain.
PERF_ITERATION_TIME_MS = "perf/iteration_time_ms"
PERF_THROUGHPUT_TFLOPS_PER_GPU = "perf/throughput_tflops_per_gpu"
PERF_TPS_TOKENS_PER_SEC_PER_GPU = "perf/tps_tokens_per_sec_per_gpu"
PERF_SAMPLES_PER_SEC_PER_GPU = "perf/samples_per_sec_per_gpu"
PERF_MAX_MEMORY_ALLOCATED_GB = "perf/max_memory_allocated_gb"


# Per-backend record key -> canonical perf/* name. Consumers map through this table so
# each metric is published under one name regardless of which backend produced
# it. A backend that does not emit a metric simply has no entry for it.
METRIC_SCHEMA = {
    "megatron": {
        "elapsed_ms": PERF_ITERATION_TIME_MS,
        "tflops_gpu": PERF_THROUGHPUT_TFLOPS_PER_GPU,
        "tokens_gpu": PERF_TPS_TOKENS_PER_SEC_PER_GPU,
    },
    "megatron_bridge": {
        "elapsed_ms": PERF_ITERATION_TIME_MS,
        "tflops_gpu": PERF_THROUGHPUT_TFLOPS_PER_GPU,
    },
    "torchtitan": {
        "tps": PERF_TPS_TOKENS_PER_SEC_PER_GPU,
        "tflops": PERF_THROUGHPUT_TFLOPS_PER_GPU,
    },
    "automodel": {
        "step_time_ms": PERF_ITERATION_TIME_MS,
        "samples_gpu": PERF_SAMPLES_PER_SEC_PER_GPU,
        # Per-window peak on a parsed record; the run's peak (max over windows) in
        # compute_averages' summary.
        "mem_gb": PERF_MAX_MEMORY_ALLOCATED_GB,
        # Absent from the recipe's own log line; derived from samples/s and the
        # ported per-sample FLOPs count. See primus/tools/metrics/flops.py.
        "tflops_gpu": PERF_THROUGHPUT_TFLOPS_PER_GPU,
    },
    # The in-tree diffusers backend (primus/backends/diffusion/diffusers/metrics/vocabulary.py): its step
    # callbacks log global samples/s and tokens/s, so the consumer divides by the world size first.
    "diffusers": {
        "step_time_ms": PERF_ITERATION_TIME_MS,
        "samples_gpu": PERF_SAMPLES_PER_SEC_PER_GPU,
        "tflops_gpu": PERF_THROUGHPUT_TFLOPS_PER_GPU,
        "tokens_gpu": PERF_TPS_TOKENS_PER_SEC_PER_GPU,
        "mem_gb": PERF_MAX_MEMORY_ALLOCATED_GB,
    },
    # MaxText/MaxDiffusion report per-device rather than per-GPU; the names are
    # the closest equivalent and are reported as such.
    "maxtext": {
        "tflops": PERF_THROUGHPUT_TFLOPS_PER_GPU,
        "tokens": PERF_TPS_TOKENS_PER_SEC_PER_GPU,
        "samples": PERF_SAMPLES_PER_SEC_PER_GPU,
    },
    "maxdiffusion": {
        "tflops": PERF_THROUGHPUT_TFLOPS_PER_GPU,
        "tokens": PERF_TPS_TOKENS_PER_SEC_PER_GPU,
        "samples": PERF_SAMPLES_PER_SEC_PER_GPU,
    },
}


def canonical_metrics(backend, stats):
    """Map one backend's stats dict onto the canonical perf/* metric names.

    Returns only the metrics the backend actually produced: a key whose value is
    None is omitted rather than published as an empty metric. Works on a summary
    from ``automodel_log.compute_averages`` and on a single parsed record alike.
    """
    mapping = METRIC_SCHEMA.get(backend, {})
    if not stats:
        return {}
    return {canonical: stats[key] for key, canonical in mapping.items() if stats.get(key) is not None}
