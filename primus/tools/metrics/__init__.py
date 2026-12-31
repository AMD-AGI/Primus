###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Shared benchmark-metric vocabulary, log parsing and FLOPs accounting.

Meant as the one implementation for every reader of AutoModel diffusion logs
(the release suite in ``tools/auto_benchmark``, the ``tools/perf`` catalog, MAD's
extractor and Constellation's QA parser); moving those over is follow-up work.
It lives under ``primus/`` rather than beside a tool because ``tools/`` is not
part of an installed Primus, and MAD's extractor reads from one.
"""

from primus.tools.metrics.automodel_log import (
    PERF_LINE_PREFIX,
    PERF_TFLOPS_PER_SAMPLE_KEY,
    WARMUP_SKIP,
    compute_averages,
    find_tflops_per_sample,
    format_perf_line,
    harmonic_mean,
    parse_line,
    parse_log_file,
)
from primus.tools.metrics.flops import (
    FluxGeometry,
    WanGeometry,
    flux_tflops_per_sample,
    wan_flops,
    wan_tflops_per_sample,
)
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
    "PERF_LINE_PREFIX",
    "PERF_MAX_MEMORY_ALLOCATED_GB",
    "PERF_SAMPLES_PER_SEC_PER_GPU",
    "PERF_TFLOPS_PER_SAMPLE_KEY",
    "PERF_THROUGHPUT_TFLOPS_PER_GPU",
    "PERF_TPS_TOKENS_PER_SEC_PER_GPU",
    "TFLOPS_CONVENTION_MODEL",
    "TFLOPS_CONVENTION_TAG",
    "WARMUP_SKIP",
    "FluxGeometry",
    "WanGeometry",
    "canonical_metrics",
    "compute_averages",
    "find_tflops_per_sample",
    "flux_tflops_per_sample",
    "format_perf_line",
    "harmonic_mean",
    "parse_line",
    "parse_log_file",
    "wan_flops",
    "wan_tflops_per_sample",
]
