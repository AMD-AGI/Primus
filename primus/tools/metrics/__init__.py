###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Shared benchmark-metric vocabulary, log parsing and FLOPs accounting.

One implementation, three consumers: the MLflow run summary, the release
benchmark suite in ``tools/auto_benchmark``, and MAD's extractor -- which
imports this from an installed Primus, which is why it lives under ``primus/``
and not beside the suite that first needed it.
"""

from primus.tools.metrics.automodel_log import (
    WARMUP_SKIP,
    compute_averages,
    parse_line,
    parse_log_file,
)
from primus.tools.metrics.flops import WanGeometry, wan_flops, wan_tflops_per_sample
from primus.tools.metrics.schema import (
    METRIC_SCHEMA,
    PERF_ITERATION_TIME_MS,
    PERF_MAX_MEMORY_ALLOCATED_GB,
    PERF_SAMPLES_PER_SEC_PER_GPU,
    PERF_THROUGHPUT_TFLOPS_PER_GPU,
    PERF_TPS_TOKENS_PER_SEC_PER_GPU,
    TFLOPS_CONVENTION_MODEL,
    TFLOPS_CONVENTION_TAG,
    canonical_metrics,
)

__all__ = [
    "METRIC_SCHEMA",
    "PERF_ITERATION_TIME_MS",
    "PERF_MAX_MEMORY_ALLOCATED_GB",
    "PERF_SAMPLES_PER_SEC_PER_GPU",
    "PERF_THROUGHPUT_TFLOPS_PER_GPU",
    "PERF_TPS_TOKENS_PER_SEC_PER_GPU",
    "TFLOPS_CONVENTION_MODEL",
    "TFLOPS_CONVENTION_TAG",
    "WARMUP_SKIP",
    "WanGeometry",
    "canonical_metrics",
    "compute_averages",
    "parse_line",
    "parse_log_file",
    "wan_flops",
    "wan_tflops_per_sample",
]
