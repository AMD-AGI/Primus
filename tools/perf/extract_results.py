#!/usr/bin/env python3
###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Extract benchmarking results from Primus training log files.

Usage::

    python3 tools/perf/extract_results.py [--quiet] <result_dir>

Writes ``results.csv`` and ``results.json`` into ``<result_dir>``, replacing
any previous ones: both are derived from every log in the directory, so
re-running is always safe. The batch runners call this automatically at the
end of a batch. ``results.json`` carries the same rows plus the parser
version, and keeps list-valued fields (warnings) as lists.

Every row has a ``status``: ``ok``, ``failed``, ``interrupted``,
``incomplete`` (no footer: still running, or the batch was killed) or
``unknown`` (legacy logs without a footer). Rows that are not ``ok`` also get
a ``failure_reason`` and the log line behind it (``failure_detail``). The
runner's own verdict (``timeout``, ``idle``, ``interrupted``) is taken from
the log footer; otherwise the run output is searched for the cause:
``nic_error``, ``oom``, ``gpu_contended`` (an out-of-memory error while
PyTorch itself held less than half the GPU, i.e. another process had it),
``segfault``, ``nccl_error`` or ``python_error``, whose detail is the exception
that stopped the run when there is one (the root of the traceback chain
before ``[Primus] Error:``, see _fatal_exception), else an NCCL line or an
exception line; failing that ``killed`` (SIGKILL with no error in the log),
``signal``, ``fail_pattern`` or ``exit``. A training run that exited 0
without logging a step is ``failed`` with ``no_metrics``, and ``failed_at``
says whether a run that failed got past setup. That analysis lives in
failure.py.

Supported header formats:

1. Batch-runner format - logs start with a structured ``# Primus Benchmark
   Run`` banner (``run_batch.sh``, single node) or ``# Primus Multi-Node
   Benchmark Run`` (``run_batch_multinode.sh``), followed by the full YAML
   config dump and the run output. The two share the same key/value layout,
   so provenance fields (image digest, submodule pins, world size, ...) are
   read the same way from both. Older logs that predate a given field simply
   leave its column empty.
2. Legacy formats (``EXP=examples/...`` and ``print config file:`` headers)
   produced by older runners. Kept so historical result directories still
   parse.

Supported Megatron per-iteration layouts. The format has changed twice, and
all three spellings still appear -- sometimes within a single run, because
the first few warmup iterations are emitted in the legacy form::

    throughput per GPU (TFLOP/s/GPU): 346.3 | tokens per GPU (tokens/s/GPU): 20502.6
    throughput per GPU (TFLOP/s/GPU): 346.3/340.8 | tokens/s/GPU inst/harmonic mean: 20502.6/20151.0
    compute per GPU (TFLOP/s/GPU): 615.5 (avg 615.5) | tokens/s/GPU inst/harmonic mean: 11941.8/11941.8

In the latter two the first number is the instantaneous per-step value and
the second is the backend's running average; the instantaneous value is what
gets captured, so this script computes its own harmonic mean over the
post-warmup window.

Per-iteration metrics are parsed for megatron, megatron_bridge, torchtitan,
maxtext, maxdiffusion, diffusion, recommendation (DLRMv4) and automodel backends. Megatron-Bridge only logs TFLOP/s/GPU,
as the number immediately before ``MODEL_TFLOP/s/GPU`` (no space between
the value and the unit). That number is an estimate that counts every sample
as ``seq_length`` tokens, which post-training without packed sequences does
not process, so for those runs it is kept as ``hmean_nominal_tflops``
rather than TFLOP/s, with samples/s/GPU from the iteration lines and a
``throughput_note`` saying why. At least the
first three unique logged steps are always dropped before aggregates
(compile / autotune / ramp); a larger configured warmup is still honored
when it leaves some steps behind. For
megatron the warmup prefers ``log_avg_skip_iterations`` (the steps the
throughput patch itself skips) over ``lr_warmup_iters``; for diffusion it is
the five steps AMDiffusionBenchmark skips, for recommendation the first
20 (kernel builds and FP8 calibration), and for automodel the first
10 (torch.compile and its autotuning). AutoModel logs samples/s per GPU and
its peak memory in GiB, and no TFLOP/s. DLRMv4 logs samples/s per GPU, and
TFLOP/s both as executed on its sequences and as nominal TFLOP/s at the full
sequence length (``hmean_nominal_tflops``, with a ``throughput_note``). Throughput metrics
use the harmonic mean, and memory metrics use the arithmetic mean. Results
are written to results.csv / results.json in the input directory. MaxDiffusion also
reports sample/s and (WAN) frame/s, and diffusion sample/s and its peak memory
in GB; those extra columns are empty for other backends.

For multi-node runs every rank's stdout is interleaved into a single log
file. Different backends behave differently:

* torchtitan emits per-step lines from every rank (so step 1 appears in
  dozens of lines on an 8-node job),
* Primus-patched megatron uses ``print_rank_last`` and therefore only
  emits per-iteration lines from the last rank in the world (e.g.
  ``rank-63/64``), not ``rank-0``,
* maxtext and maxdiffusion log only from JAX process 0.

To keep ``num_iterations`` and the throughput aggregates honest, the
parsers filter to a single rank: ``rank-0`` when it emits any iteration
lines, otherwise the lowest rank that does. Legacy logs that have no
``[rank-N/M]`` tag are not filtered.

A ``diffusion_dlrm`` log (one diffusion_bench run covering several models)
becomes one row per diffusion model and DLRM precision, with backend
``diffusion`` or ``dlrm``, plus one per failed setup or download step, with
backend ``diffusion_dlrm``. Their numbers come from diffusion_bench's own
parser (``diffusion_bench/parse_results.py``), so they match its
``summary.md``: TFLOP/s and samples/s per GPU are AMDiffusionBenchmark's
averages rather than this script's harmonic means, and ``rec_per_s`` is
DLRMBenchmark's recommendations/s. ``exit_code``, ``elapsed_sec``, status and
failure reason are the step's, and ``step_log`` points at its log. Besides
the reasons above, a step can be ``timeout`` (diffusion_bench's
step_timeout), ``killed`` (SIGKILL before it), ``no_metrics`` (succeeded
without a throughput), ``config_error`` (Hydra rejected the overrides) or
``not_run``; a diffusion_dlrm run that failed as a whole has ``steps``.

An ``mlperf`` log (an MLPerf Training benchmark run to its quality target by
its examples/mlperf recipe) is one row whose numbers come from the MLPerf log
(``:::MLLOG`` lines): ``time_to_train_min`` from run_start to run_stop (the
benchmark's result; lower is better), ``mlperf_status`` (run_stop's status),
``mlperf_samples`` (samples at run_stop), ``mlperf_evals`` and
``mlperf_last_eval`` (the evaluations and the last eval_accuracy),
``mlperf_seed``, ``mlperf_benchmark`` and ``mlperf_compliance`` (the
compliance checker's verdict). A trial that exited 0 without a successful
run_stop is ``failed``: ``not_converged`` (another status) or ``no_metrics``
(no run_stop). One that logged another seed than the runner asked for
(``# MLPerf seed requested``) is ``failed`` with ``seed_mismatch``.
"""

# Keeps the annotations below unevaluated, so the batch runners can call this
# script on hosts whose python3 predates 3.10.
from __future__ import annotations

import argparse
import csv
import glob
import importlib.util
import json
import os
import re
import statistics
import subprocess
import sys
from datetime import datetime


def _load_failure_module():
    """tools/perf/failure.py. Loaded by path: report.py loads this file the same
    way, so its directory is not on sys.path."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "failure.py")
    spec = importlib.util.spec_from_file_location("perf_failure", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


failure = _load_failure_module()
strip_ansi = failure.strip_ansi

# Bumped whenever a column is added or its meaning changes.
PARSER_VERSION = 10

BANNER_KV_RE = re.compile(r"^#\s*([^:]+?)\s*:\s*(.*?)\s*$")
PLACEHOLDER_RE = re.compile(r"^\$\{[^:}]+:([^}]*)\}$")
RANK_TAG_RE = re.compile(r"\[rank-(\d+)/\d+\]")

# Minimum number of unique logged steps dropped before harmonic/arithmetic
# means. Step 0 (and the next couple) are typically JIT/compile + autotune
# and would otherwise poison the aggregates, including for maxtext /
# maxdiffusion where there is no configured perf-warmup.
MIN_PERF_SKIP_STEPS = 3


def _detect_iter_logging_rank(lines: list[str], iter_marker: str) -> int | None:
    """Pick which rank's per-step lines to keep in a multi-rank log.

    Scans ``lines`` for occurrences of ``iter_marker`` (a backend-specific
    substring that uniquely identifies per-iteration log lines, e.g.
    ``"elapsed time per iteration"`` or ``"tflops:"``) and returns:

    * ``0`` if any matching line is tagged ``[rank-0/N]``,
    * otherwise the lowest rank that emits such lines (so Primus-patched
      megatron, where only ``rank-N-1`` prints, still works),
    * ``None`` if no matching line carries a ``[rank-X/Y]`` tag (legacy
      single-rank logs).

    A ``None`` return tells the per-backend parser not to filter.
    """
    has_tag = False
    ranks: set[int] = set()
    for line in lines:
        clean = strip_ansi(line)
        if iter_marker not in clean:
            continue
        m = RANK_TAG_RE.search(clean)
        if not m:
            continue
        has_tag = True
        rank = int(m.group(1))
        if rank == 0:
            return 0
        ranks.add(rank)
    if not has_tag:
        return None
    return min(ranks) if ranks else None


def _line_matches_rank(clean_line: str, keep_rank: int | None) -> bool:
    """Return True if ``clean_line`` should be kept for ``keep_rank``.

    If ``keep_rank`` is None, every line passes. Otherwise lines tagged
    ``[rank-X/Y]`` are kept only when ``X == keep_rank``; lines without
    a rank tag are always kept (they're not multi-rank duplicates).
    """
    if keep_rank is None:
        return True
    m = RANK_TAG_RE.search(clean_line)
    if m is None:
        return True
    return int(m.group(1)) == keep_rank


def harmonic_mean(values: list[float]) -> float | None:
    if not values or any(v <= 0 for v in values):
        return None
    return len(values) / sum(1.0 / v for v in values)


def arithmetic_mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _resolve_placeholder(value: str | None) -> str | None:
    """Resolve a ``${VAR:default}`` shell-style placeholder to its default.

    Returns the value unchanged if it's not a placeholder. Used because some
    YAML fields (e.g. ``seq_length: ${PRIMUS_SEQ_LENGTH:4096}``) are dumped
    into logs without env-substitution.
    """
    if value is None:
        return None
    m = PLACEHOLDER_RE.match(value.strip())
    return m.group(1) if m else value


def _maybe_int(value: str | None) -> int | None:
    if value is None:
        return None
    resolved = _resolve_placeholder(value)
    if resolved is None or resolved == "" or resolved.upper() in ("N/A", "NA", "NULL", "NONE"):
        return None
    try:
        return int(resolved)
    except (TypeError, ValueError):
        # Banner fields often look like ``20 (CLI override; yaml=50)``, or
        # ``${PRIMUS_TRAIN_ITERS:200} (TRAIN_STEPS=20 not applied to ...)``.
        m = re.match(r"^\s*(?:\$\{[^:}]+:)?(-?\d+)", resolved)
        if m:
            return int(m.group(1))
        return None


def _maybe_number(value: str | None) -> int | float | None:
    """Like ``_maybe_int``, but keeps a fractional value such as MaxText's
    ``per_device_batch_size: 0.5`` instead of truncating it to 0."""
    if value is None:
        return None
    resolved = _resolve_placeholder(value)
    m = re.match(r"^\s*(-?\d+(?:\.\d+)?)\s*(?:$|\()", resolved or "")
    if not m:
        return _maybe_int(value)
    number = float(m.group(1))
    return int(number) if number.is_integer() else number


def parse_config_section(lines: list[str]) -> str:
    """Extract the YAML config dump from a log file.

    Handles both the new ``########## Begin Config File Dump ##########`` /
    ``########## End Config File Dump ##########`` markers and the older
    ``=====`` / ``-----`` separator style anchored on a
    ``print config file:`` line.
    """
    begin_re = re.compile(r"Begin Config File Dump")
    end_re = re.compile(r"End Config File Dump")
    in_block = False
    out: list[str] = []
    for line in lines:
        clean = strip_ansi(line)
        if not in_block:
            if begin_re.search(clean):
                in_block = True
            continue
        if end_re.search(clean):
            return "".join(out)
        out.append(line)
    if out:
        return "".join(out)

    sep_re = re.compile(r"^[=-]{5,}$")
    print_cfg_re = re.compile(r"print (?:the )?config file:", re.IGNORECASE)
    found_print_config = False
    config_start = False
    config_lines: list[str] = []
    for line in lines:
        stripped = strip_ansi(line.strip())
        if not found_print_config:
            if print_cfg_re.search(stripped):
                found_print_config = True
            continue
        if sep_re.match(stripped):
            if not config_start:
                config_start = True
                continue
            else:
                break
        if config_start:
            config_lines.append(line)
    return "".join(config_lines)


def parse_cmd_params(cmd_line: str) -> dict:
    """Extract key-value pairs from a CMD: line (--key value)."""
    params = {}
    for m in re.finditer(r"--(\S+)\s+(\S+)", cmd_line):
        params[m.group(1)] = m.group(2)
    return params


def parse_run_footer(lines: list[str]) -> dict:
    """Extract ``exit_code`` / ``elapsed_sec`` from the new format footer.

    The batch runner appends a small ``# Run finished at ...`` footer to every
    log. We scan from the bottom up so we don't accidentally parse other
    ``Exit code:`` strings that may appear earlier in the run output.
    """
    out: dict = {}
    for line in reversed(lines[-50:]):
        clean = strip_ansi(line.rstrip())
        if clean.startswith("# Failure reason") and "failure_reason" not in out:
            m = re.match(r"# Failure reason\s*:\s*(.*)$", clean)
            if m:
                out["failure_reason"] = m.group(1).strip()
        elif clean.startswith("# Failure pattern?") and "failure_pattern_flag" not in out:
            # Footer of the multi-node runner before "Failure reason" existed.
            out["failure_pattern_flag"] = clean.split(":", 1)[-1].strip().lower()
        elif "Exit code" in clean and "exit_code" not in out:
            m = re.search(r"Exit code\s*:\s*(-?\d+)", clean)
            if m:
                out["exit_code"] = int(m.group(1))
        elif "Elapsed (sec)" in clean and "elapsed_sec" not in out:
            m = re.search(r"Elapsed \(sec\)\s*:\s*(\d+)", clean)
            if m:
                out["elapsed_sec"] = int(m.group(1))
        if "exit_code" in out and "elapsed_sec" in out:
            break
    return out


def parse_new_banner(lines: list[str]) -> dict | None:
    """Parse the new batch-runner banner.

    The banner is a contiguous block of ``# key : value`` lines bracketed by
    ``###...`` separator rows, starting on line 1 with either
    ``# Primus Benchmark Run`` (single-node, ``run_batch.sh``) or
    ``# Primus Multi-Node Benchmark Run`` (multi-node,
    ``run_batch_multinode.sh``), and ending at the
    ``Begin Config File Dump`` marker. Returns the collected key/value pairs,
    or ``None`` if this log is not in the new format.
    """
    if len(lines) < 3:
        return None
    if not lines[0].lstrip().startswith("#"):
        return None
    # Accept both single-node ("Primus Benchmark Run") and multi-node
    # ("Primus Multi-Node Benchmark Run") banner titles. The two batch
    # runners share the same banner layout otherwise, so anything that
    # contains both "Primus" and "Benchmark Run" on line 2 is treated as
    # a Primus run log.
    header = lines[1]
    if "Primus" not in header or "Benchmark Run" not in header:
        return None

    banner: dict[str, str] = {}
    for line in lines[1:200]:
        clean = strip_ansi(line.rstrip())
        if "Begin Config File Dump" in clean:
            break
        if not clean.startswith("#"):
            continue
        m = BANNER_KV_RE.match(clean)
        if not m:
            continue
        key = m.group(1).strip()
        val = m.group(2).strip()
        if not key or key.startswith("---") or key.startswith("==="):
            continue
        banner[key] = val
    return banner or None


def parse_megatron_iterations(lines: list[str], keep_rank: int | None = None) -> list[dict]:
    """Parse Primus-megatron per-iteration lines.

    Three on-disk formats are supported:

    * Legacy single-value fields, e.g.::

        throughput per GPU (TFLOP/s/GPU): 346.3 | tokens per GPU (tokens/s/GPU): 20502.6

    * ``inst/harmonic mean`` dual-value fields, e.g.::

        elapsed time per iteration (ms): 1997.8/2032.7 |
        throughput per GPU (TFLOP/s/GPU): 346.3/340.8 |
        tokens/s/GPU inst/harmonic mean: 20502.6/20151.0

    * Current ``print_rank_last`` throughput patch, which renamed the TFLOP
      field to ``compute per GPU`` and switched it to an ``X (avg Y)``
      layout, e.g.::

        elapsed time per iteration (ms): 10975.9/10975.9 |
        compute per GPU (TFLOP/s/GPU): 615.5 (avg 615.5) |
        tokens/s/GPU inst/harmonic mean: 11941.8/11941.8

    In the two newer formats the first number is the instantaneous per-step
    value and the second is the backend's running average. We capture the
    instantaneous value (the leading number) so the script can compute its
    own harmonic mean over the post-warmup window, matching legacy
    behaviour. The tokens field was also renamed from
    ``tokens per GPU (tokens/s/GPU)`` to ``tokens/s/GPU inst/harmonic mean``.

    Note the very first ``log_avg_skip_iterations`` steps are still logged in
    the legacy single-value form (no tokens field, warmup/compile TFLOPs), so
    multiple patterns can appear within one run.
    """
    iterations = []
    for line in lines:
        clean = strip_ansi(line)
        if "iteration" not in clean or "elapsed time per iteration" not in clean:
            continue
        if not _line_matches_rank(clean, keep_rank):
            continue

        it = {}
        m = re.search(r"iteration\s+(\d+)/", clean)
        if m:
            it["step"] = int(m.group(1))

        # Capture the leading number, so "346.3", "346.3/340.8" and
        # "346.3 (avg 340.8)" all yield the instantaneous per-step value.
        m = re.search(r"(?:compute|throughput) per GPU \(TFLOP/s/GPU\):\s*([\d.]+)", clean)
        if m:
            it["tflops"] = float(m.group(1))

        # Legacy key: "tokens per GPU (tokens/s/GPU): X".
        # New key:    "tokens/s/GPU inst/harmonic mean: X/Y".
        m = re.search(r"tokens per GPU \(tokens/s/GPU\):\s*([\d.]+)", clean)
        if not m:
            m = re.search(r"tokens/s/GPU inst/harmonic mean:\s*([\d.]+)", clean)
        if m:
            it["tps_per_gpu"] = float(m.group(1))

        m = re.search(
            r"hip mem usage/free/total/usage_ratio:\s*([\d.]+)GB/[\d.]+GB/[\d.]+GB/([\d.]+)%",
            clean,
        )
        if m:
            it["memory_usage"] = float(m.group(1))
            it["memory_usage_pct"] = float(m.group(2))

        if "step" in it:
            iterations.append(it)
    return iterations


def parse_megatron_bridge_iterations(lines: list[str], keep_rank: int | None = None) -> list[dict]:
    """Parse Megatron-Bridge per-step TFLOP lines.

    The value is glued to the unit, with no separator::

        Step Time : 0.79s GPU utilization: 9013.4MODEL_TFLOP/s/GPU

    These lines carry no step index, so steps are numbered in log order
    starting at 1. That lets the shared warmup skip drop the first compile
    steps before the harmonic mean. Tokens and memory are not logged here.
    """
    iterations = []
    step = 0
    for line in lines:
        clean = strip_ansi(line)
        if "MODEL_TFLOP/s/GPU" not in clean:
            continue
        if not _line_matches_rank(clean, keep_rank):
            continue

        m = re.search(r"([\d.]+)\s*MODEL_TFLOP/s/GPU", clean)
        if not m:
            continue
        step += 1
        iterations.append({"step": step, "tflops": float(m.group(1))})
    return iterations


def parse_megatron_bridge_sample_rates(
    lines: list[str], world_size: int | None, keep_rank: int | None = None
) -> list[dict]:
    """Samples/s per GPU of each Megatron-Bridge step, from its iteration lines::

        iteration        3/     200 | consumed samples:           24 | elapsed time
            per iteration (ms): 1976.7 | ... | global batch size:     8 | ...

    Used where its MODEL_TFLOP/s/GPU estimate does not describe the run (see
    _bridge_tflops_apply).
    """
    iterations = []
    if not world_size:
        return iterations
    for line in lines:
        clean = strip_ansi(line)
        if "elapsed time per iteration" not in clean or not _line_matches_rank(clean, keep_rank):
            continue
        step = re.search(r"iteration\s+(\d+)/", clean)
        ms = re.search(r"elapsed time per iteration \(ms\):\s*([\d.]+)", clean)
        gbs = re.search(r"global batch size:\s*(\d+)", clean)
        if step and ms and gbs and float(ms.group(1)) > 0:
            iterations.append(
                {
                    "step": int(step.group(1)),
                    "samples_per_gpu": int(gbs.group(1)) / (float(ms.group(1)) / 1000) / world_size,
                }
            )
    return iterations


# Primus prints the resolved module config at start-up: "packed_sequence : False (bool)".
_RESOLVED_PACKED_RE = re.compile(r"\bpacked_sequence\s+:\s*(True|False)\b")
_CONFIG_PACKED_RE = re.compile(r"^\s*packed_sequence:\s*(\w+)", re.MULTILINE)


def _bridge_tflops_apply(banner: dict | None, config_text: str, run_lines: list[str]) -> bool:
    """Whether Megatron-Bridge's MODEL_TFLOP/s/GPU describes the run.

    It is not measured: global batch x seq_length x the FLOPs of one training
    token, divided by the step time, so it counts every sample as seq_length
    tokens. Pretraining and packed post-training fill their sequences. Without
    packed sequences, post-training pads each micro-batch only to its longest
    sample (a few hundred tokens for SQuAD), and the estimate overstates the
    work many times over. Megatron-Bridge does not pack by default.
    """
    module = (banner or {}).get("Train Module", "")
    if module:
        post_training = module.startswith("post_trainer")
    else:
        post_training = bool(re.search(r"^\s*post_trainer:", config_text, re.MULTILINE))
    if not post_training:
        return True
    for line in run_lines:
        m = _RESOLVED_PACKED_RE.search(strip_ansi(line))
        if m:
            return m.group(1) == "True"
    m = _CONFIG_PACKED_RE.search(config_text)
    return bool(m) and m.group(1).lower() == "true"


def parse_torchtitan_iterations(lines: list[str], keep_rank: int | None = None) -> list[dict]:
    iterations = []
    for line in lines:
        clean = strip_ansi(line)
        if not re.search(r"step:\s*\d+", clean) or "tflops:" not in clean:
            continue
        if not _line_matches_rank(clean, keep_rank):
            continue

        it = {}
        m = re.search(r"step:\s*(\d+)", clean)
        if m:
            it["step"] = int(m.group(1))

        m = re.search(r"memory:\s*([\d.]+)GiB\(([\d.]+)%\)", clean)
        if m:
            it["memory_usage"] = float(m.group(1))
            it["memory_usage_pct"] = float(m.group(2))

        # Both carry a thousands separator: "tps: 12,345  tflops: 1,293.62".
        m = re.search(r"tps:\s*([\d,]+)", clean)
        if m:
            it["tps_per_gpu"] = float(m.group(1).replace(",", ""))

        m = re.search(r"tflops:\s*([\d,.]+)", clean)
        if m:
            it["tflops"] = float(m.group(1).replace(",", ""))

        if "step" in it:
            iterations.append(it)
    return iterations


def parse_maxtext_iterations(lines: list[str], keep_rank: int | None = None) -> list[dict]:
    """Parse MaxText / MaxDiffusion ``completed step:`` lines.

    MaxText example (ANSI-stripped)::

        completed step: 0, seconds: 18.903, TFLOP/s/device: 89.225,
            Tokens/s/device: 1733.519, total_weights: 262144, loss: 12.262

    MaxDiffusion (Primus throughput patch) adds sample/frame rates::

        completed step: 0, seconds: 82.797, TFLOP/s/device: 49.347,
            Tokens/s/device: 956.555, Samples/s/device: 0.0121,
            Frames/s/device: 1.027, loss: 3.018

    Flux logs omit ``Frames/s/device``. Neither backend reports per-step
    memory on this line, so those CSV cells stay empty.
    """
    iterations = []
    for line in lines:
        clean = strip_ansi(line)
        if "completed step:" not in clean or "TFLOP/s/device" not in clean:
            continue
        if not _line_matches_rank(clean, keep_rank):
            continue

        it = {}
        m = re.search(r"completed step:\s*(\d+)", clean)
        if m:
            it["step"] = int(m.group(1))

        m = re.search(r"seconds:\s*([\d.]+)", clean)
        if m:
            it["seconds"] = float(m.group(1))

        m = re.search(r"TFLOP/s/device:\s*([\d.]+)", clean)
        if m:
            it["tflops"] = float(m.group(1))

        m = re.search(r"Tokens/s/device:\s*([\d.,]+)", clean)
        if m:
            it["tps_per_gpu"] = float(m.group(1).replace(",", ""))

        m = re.search(r"loss:\s*([\d.]+)", clean)
        if m:
            it["loss"] = float(m.group(1))

        m = re.search(r"Samples/s/device:\s*([\d.]+)", clean)
        if m:
            it["samples_per_gpu"] = float(m.group(1))

        m = re.search(r"Frames/s/device:\s*([\d.]+)", clean)
        if m:
            it["frames_per_gpu"] = float(m.group(1))

        if "step" in it:
            iterations.append(it)
    return iterations


# The diffusion benchmark configs' perf warmup: AMDiffusionBenchmark leaves the
# first five optimizer steps out of its averages, and so does this script.
DIFFUSION_WARMUP_STEPS = 5
DIFFUSION_STEP_RE = re.compile(r"(?:^|[\s\]])step=(\d+)\s")


def parse_diffusion_iterations(lines: list[str], keep_rank: int | None = None) -> list[dict]:
    """Parse the diffusion backend's per-step lines (rank 0 only).

    The AMDiffusionBenchmark workloads (ANSI-stripped, one line)::

        step=12 step_loss=0.412345 train_loss=0.401234 mem=30.12/41.00GB
            peak_mem=38.50GB grad_norm=0.1234 step_time_total=1.234567s
            step_time_gpu=1.200000s fps_gpu=13.3333 tflops/s=456.7890
            elapsed=0.25m eta=1.80m

    ``fps_gpu`` is samples (images or clips) per second per GPU, as in
    diffusion_bench's rows. The other diffusion trainers log
    ``throughput=<x>samples/gpu/s`` and no TFLOP/s. ``peak_mem`` is in GB
    (10^9 bytes).
    """
    iterations = []
    for line in lines:
        clean = strip_ansi(line)
        if "peak_mem=" not in clean:
            continue
        m = DIFFUSION_STEP_RE.search(clean)
        if not m or not _line_matches_rank(clean, keep_rank):
            continue

        it = {"step": int(m.group(1))}

        m = re.search(r"peak_mem=([\d.]+)GB", clean)
        if m:
            it["memory_usage"] = float(m.group(1))

        m = re.search(r"fps_gpu=([\d.]+)", clean) or re.search(r"throughput=([\d.]+)samples/gpu/s", clean)
        if m:
            it["samples_per_gpu"] = float(m.group(1))

        m = re.search(r"tflops/s=([\d.]+)", clean)
        if m:
            it["tflops"] = float(m.group(1))

        iterations.append(it)
    return iterations


# DLRMv4 (backend recommendation) logs its throughput every METRIC_LOG_FREQ steps.
# The first window holds the HIP / Triton builds and the FP8 calibration steps
# (minutes); the steps up to 20 are left out.
RECOMMENDATION_WARMUP_STEPS = 20
RECOMMENDATION_PERF_RE = re.compile(r"train - Step (\d+) perf: (.*)$")
RECOMMENDATION_KV_RE = re.compile(r"(\S+?)=(-?[\d.]+(?:[eE][-+]?\d+)?)%?(?=\s|$)")
RECOMMENDATION_NOTE = (
    "TFLOP/s counts the FLOPs of each batch's sequences as they are (DLRMv4's tflops_real); "
    "nominal TFLOP/s prices every sample at the full 4096-token sequence (its tflops_algo, the MFU yardstick)"
)


def parse_recommendation_iterations(lines: list[str]) -> list[dict]:
    """Parse the DLRMv4 trainer's perf lines (backend recommendation)::

        INFO:utils:train - Step 200 perf: local_sps=8693.4 global_sps=69547.1
            step_ms=117.79 elapsed_sec=370.1 total_samples=204800 wall_step_ms=117.79
            eval_ms=0.0 ckpt_ms=0.0 tflops_algo/gpu=2744.3 mfu=109.8%
            tflops_real/gpu=1058.2 hfu=42.3% fill=53.8% exec=38.6%

    Each covers the steps since the previous one, eval and checkpoint time left
    out. Every rank prints its own (with no rank tag), so a step's samples/s and
    TFLOP/s per GPU are the means over its lines: ``local_sps``,
    ``tflops_real/gpu`` (the FLOPs of the batch's sequences as they are) and
    ``tflops_algo/gpu`` as nominal TFLOP/s (every sample priced at the full
    sequence length).
    """
    per_step: dict[int, list[dict]] = {}
    for line in lines:
        m = RECOMMENDATION_PERF_RE.search(strip_ansi(line))
        if not m:
            continue
        values = {k: float(v) for k, v in RECOMMENDATION_KV_RE.findall(m.group(2))}
        if "local_sps" in values:
            per_step.setdefault(int(m.group(1)), []).append(values)
    iterations = []
    for step in sorted(per_step):
        ranks = per_step[step]
        it = {"step": step}
        for key, name in (
            ("local_sps", "samples_per_gpu"),
            ("tflops_real/gpu", "tflops"),
            ("tflops_algo/gpu", "nominal_tflops"),
        ):
            vals = [r[key] for r in ranks if key in r]
            if vals:
                it[name] = sum(vals) / len(vals)
        iterations.append(it)
    return iterations


# AutoModel's diffusion recipe (backend automodel) logs a [TRAIN] line on rank 0
# every step_scheduler.log_remote_every_steps steps, with the throughput of the
# steps since the previous one. The first steps hold torch.compile and its
# autotuning; the steps up to AUTOMODEL_WARMUP_STEPS are left out.
AUTOMODEL_WARMUP_STEPS = 10
AUTOMODEL_TRAIN_RE = re.compile(r"\[TRAIN\] step=(\d+)\s(.*)$")
AUTOMODEL_LOW_PRECISION_RE = re.compile(
    r"^\s*(?:(fp8|mxfp4)_linear|transformer_engine_(fp8)):\s*true\b", re.MULTILINE | re.IGNORECASE
)


def parse_automodel_iterations(lines: list[str], keep_rank: int | None = None) -> list[dict]:
    """Parse the ``[TRAIN]`` lines of AutoModel's diffusion recipe (backend automodel)::

        [TRAIN] step=24 epoch=0 loss=0.512345 avg_loss=0.523456 lr=2.000e-05
            grad_norm=0.123 step_time=0.873s samples_per_sec=293.21
            samples_per_sec_per_gpu=36.65 mem=101.23GB

    Each covers the optimizer steps since the previous one: ``step_time`` is
    their mean, ``samples_per_sec_per_gpu`` the samples (images or clips) per
    second per GPU over them. ``mem`` is the peak memory PyTorch allocated, the
    maximum over the ranks, in GiB.
    """
    iterations = []
    for line in lines:
        clean = strip_ansi(line)
        m = AUTOMODEL_TRAIN_RE.search(clean)
        if not m or not _line_matches_rank(clean, keep_rank):
            continue
        it = {"step": int(m.group(1))}
        fields = m.group(2)
        mm = re.search(r"samples_per_sec_per_gpu=([\d.]+)", fields)
        if mm:
            it["samples_per_gpu"] = float(mm.group(1))
        mm = re.search(r"step_time=([\d.]+)s", fields)
        if mm:
            it["seconds"] = float(mm.group(1))
        mm = re.search(r"\bmem=([\d.]+)GB", fields)
        if mm:
            it["memory_usage"] = float(mm.group(1))
        iterations.append(it)
    return iterations


# Precision tokens as they appear in config names. Order matters: the longer
# spellings must be tried first so ``nanoo_fp8`` is not truncated to ``fp8``
# and ``mxfp8`` / ``mxfp4`` not to ``fp8`` / ``fp4``.
PRECISION_TOKENS = (
    "nanoo_fp8",
    "mxfp8",
    "mxfp4",
    "bf16",
    "fp16",
    "fp8",
    "fp4",
    "bf8",
    "int8",
)

# Only the train-suite suffix is stripped. A ``_sft`` / ``_lora`` marker is
# kept, because it distinguishes two different workloads on the same model
# (qwen3_32b_sft_posttrain vs qwen3_32b_lora_posttrain).
_SUITE_SUFFIX_RE = re.compile(r"[-_](?:pre|post)train$", re.IGNORECASE)


def _split_model_precision(config_name: str) -> tuple[str, str | None]:
    """Split a config name into model and precision.

    The precision token is not always fenced by hyphens. Real examples::

        llama3.1_8B-BF16-pretrain     -> (llama3.1_8B, BF16)
        gdn_1B_BF16-pretrain          -> (gdn_1B,      BF16)
        llama3.1_405B-pretrain-FP8    -> (llama3.1_405B, FP8)
        llama3_8B-nanoo_fp8-pretrain  -> (llama3_8B,  NANOO_FP8)
        mamba_370M-pretrain           -> (mamba_370M, None)

    The previous implementation required the ``-<PREC>-pretrain`` shape, so
    the very common ``<model>_BF16-pretrain`` spelling left precision empty
    and glued into the model name, making BF16 and FP8 rows of the same model
    indistinguishable in the CSV.
    """
    if "/" in config_name:
        config_name = config_name.rsplit("/", 1)[1]

    stem = config_name
    precision: str | None = None

    for token in PRECISION_TOKENS:
        m = re.search(rf"(?:^|[-_]){re.escape(token)}(?=[-_]|$)", stem, re.IGNORECASE)
        if m:
            precision = token.upper()
            stem = stem[: m.start()] + stem[m.end() :]
            break

    # Strip the suite suffix after the precision token has been removed, so
    # "llama3.1_405B-pretrain-FP8" reduces cleanly to "llama3.1_405B".
    stem = _SUITE_SUFFIX_RE.sub("", stem).strip("-_")
    return (stem or config_name), precision


def _precision_from_config(config_text: str) -> str | None:
    """Infer precision from the config body when the name does not say.

    Megatron marks low precision with ``fp8: hybrid``; MaxText uses
    ``quantization: "nanoo_fp8"``. Absence of both is left as unknown rather
    than assumed to be BF16, since the experiment YAML does not always carry
    the dtype -- it can come from the merged model config.
    """
    m = re.search(r"^\s*quantization:\s*[\"']?([A-Za-z0-9_]+)", config_text, re.MULTILINE)
    if m and m.group(1).lower() not in ("none", "null", ""):
        return m.group(1).upper()
    if re.search(r"^\s*fp8:\s*\S", config_text, re.MULTILINE):
        return "FP8"
    return None


def _banner_value(banner: dict, key: str) -> str | None:
    """Read a banner field, mapping the not-available markers to empty.

    The runner writes human-readable placeholders such as
    ``unknown (image not present locally)`` or ``<unset; ...>`` when a value
    could not be determined. Those read fine in a log but are noise in a CSV
    cell, so they become empty here.
    """
    value = (banner.get(key) or "").strip()
    if not value or value.startswith("<") or value.lower().startswith(("unknown", "n/a", "none")):
        return None
    return value


# The platform of the node that ran the batch (tools/perf/lib/common.sh):
# column -> banner key. "system_description" is the one-sentence summary that
# results are quoted with; "host_check" says whether every node of a
# multi-node batch reported the same platform.
PLATFORM_BANNER_KEYS = {
    "system_description": "System",
    "host_check": "Host check",
    "server": "Server",
    "bios": "BIOS",
    "os": "OS",
    "kernel": "Kernel",
    "kernel_cmdline": "Kernel cmdline",
    "cpu_model": "CPU",
    "cpu_topology": "CPU topology",
    "cpu_frequency": "CPU frequency",
    "cpu_idle": "CPU idle states",
    "host_memory": "Host memory",
    "gpu_vram": "GPU VRAM",
    "gpu_power_cap": "GPU power cap",
    "gpu_partition": "GPU partition",
    "gpu_clocks": "GPU clocks",
    "gpu_vbios": "GPU VBIOS",
    "gpu_driver": "Host GPU driver",
    "rdma_nics": "RDMA NICs",
}


def _populate_from_new_banner(result: dict, banner: dict, config_text: str) -> None:
    """Fill ``result`` from a parsed new-format banner + YAML dump fallback."""
    result["backend"] = banner.get("Framework") or None
    result["config_hash"] = banner.get("Config Hash", "").split()[0] or None
    result["host"] = banner.get("Hostname") or None
    result["timestamp"] = banner.get("Timestamp") or None

    config_name = banner.get("Config Name") or ""
    model_name, precision = _split_model_precision(config_name)
    result["model_name"] = model_name or None
    result["precision"] = precision or _precision_from_config(config_text)
    result["config_path"] = config_name or None
    result["batch_stamp"] = banner.get("Batch Stamp") or None
    result["gpu_check"] = banner.get("GPU check") or None
    attempt = banner.get("Attempt", "")
    result["attempt"] = _maybe_int(attempt.split("/")[0]) if attempt else None

    # Provenance emitted by tools/perf/lib/common.sh. Absent from older logs,
    # which simply leave these columns empty.
    result["docker_image"] = _banner_value(banner, "Docker image")
    result["image_digest"] = _banner_value(banner, "Image digest")
    result["primus_commit"] = _banner_value(banner, "Primus commit")
    result["submodule_pins"] = _banner_value(banner, "Submodule pins")
    result["gpu_model"] = _banner_value(banner, "GPU model")
    # The host's ROCm; logs before the container's was recorded too called it
    # "ROCm version".
    result["rocm_version"] = _banner_value(banner, "ROCm (host)") or _banner_value(banner, "ROCm version")
    result["torch_version"] = _banner_value(banner, "Torch version")
    result["jax_version"] = _banner_value(banner, "JAX version")
    result["slurm_job_id"] = _banner_value(banner, "SLURM job")
    result["nodelist"] = _banner_value(banner, "SLURM nodes")
    result["image_id"] = _banner_value(banner, "Image ID")
    result["container_rocm_version"] = _banner_value(banner, "Container ROCm")
    result["container_hip_version"] = _banner_value(banner, "Container HIP")
    result["cpu_governor"] = _banner_value(banner, "CPU governor")
    result["numa_balancing"] = _banner_value(banner, "NUMA balancing")
    result["transparent_hugepages"] = _banner_value(banner, "Transparent HP")
    result["iommu"] = _banner_value(banner, "IOMMU")
    result["amdgpu_version"] = _banner_value(banner, "amdgpu driver")
    for field, key in PLATFORM_BANNER_KEYS.items():
        result[field] = _banner_value(banner, key)

    # Cluster shape. "World size" is emitted as "8  (NNODES=1 x GPUS_PER_NODE=8)";
    # the Cluster line is the older format and is parsed as a fallback so
    # existing logs still yield a world size.
    world = banner.get("World size", "")
    result["world_size"] = _maybe_int(world.split()[0]) if world else None

    cluster = banner.get("Cluster", "")
    m = re.search(r"NNODES=(\d+)", cluster) or re.search(r"NNODES=(\d+)", world)
    if m:
        result["nnodes"] = int(m.group(1))
    m = re.search(r"GPUS_PER_NODE=(\d+)", cluster) or re.search(r"GPUS_PER_NODE=(\d+)", world)
    if m:
        result["gpus_per_node"] = int(m.group(1))
    if result["world_size"] is None and result["nnodes"] and result["gpus_per_node"]:
        result["world_size"] = result["nnodes"] * result["gpus_per_node"]

    result["micro_batch_size"] = _maybe_number(banner.get("Micro Batch Size"))
    result["global_batch_size"] = _maybe_number(banner.get("Global Batch Size"))
    result["seq_len"] = _maybe_int(banner.get("Sequence Length"))
    result["total_steps"] = _maybe_int(banner.get("Train Steps/Iters"))

    rep = banner.get("Repetition", "")
    m = re.match(r"\s*(\d+)\s*(?:/\s*(\d+))?", rep)
    if m:
        result["repeat"] = int(m.group(1))
        if m.group(2):
            result["num_reps"] = int(m.group(2))

    backend = result["backend"]
    if backend == "megatron":
        if result["micro_batch_size"] is None:
            mm = re.search(r"micro_batch_size:\s*(\S+)", config_text)
            if mm:
                result["micro_batch_size"] = _maybe_int(mm.group(1))
        if result["global_batch_size"] is None:
            mm = re.search(r"global_batch_size:\s*(\S+)", config_text)
            if mm:
                result["global_batch_size"] = _maybe_int(mm.group(1))
        if result["total_steps"] is None:
            mm = re.search(r"train_iters:\s*(\S+)", config_text)
            if mm:
                result["total_steps"] = _maybe_int(mm.group(1))
        if result["seq_len"] is None:
            mm = re.search(r"seq_length:\s*(\S+)", config_text)
            if mm:
                result["seq_len"] = _maybe_int(mm.group(1))
        # Perf warmup: the updated throughput patch skips the first
        # ``log_avg_skip_iterations`` steps (compile/tuning) from its running
        # harmonic mean, so prefer that value. Fall back to lr_warmup_iters
        # for older logs that don't expose the skip setting.
        mm = re.search(r"log_avg_skip_iterations:\s*(\d+)", config_text)
        if mm:
            result["warmup_steps"] = int(mm.group(1))
        else:
            mm = re.search(r"lr_warmup_iters:\s*(\d+)", config_text)
            if mm:
                result["warmup_steps"] = int(mm.group(1))

    elif backend == "torchtitan":
        if result["micro_batch_size"] is None:
            mm = re.search(r"local_batch_size:\s*(\S+)", config_text)
            if mm:
                result["micro_batch_size"] = _maybe_int(mm.group(1))
        if result["total_steps"] is None:
            mm = re.search(r"\bsteps:\s*(\S+)", config_text)
            if mm:
                result["total_steps"] = _maybe_int(mm.group(1))
        if result["seq_len"] is None:
            mm = re.search(r"seq_len:\s*(\S+)", config_text)
            if mm:
                result["seq_len"] = _maybe_int(mm.group(1))
        mm = re.search(r"warmup_steps:\s*(\d+)", config_text)
        if mm:
            result["warmup_steps"] = int(mm.group(1))

    elif backend == "maxtext":
        # MaxText keys differ from the others:
        #   per_device_batch_size -> micro_batch_size (per-device batch)
        #   max_target_length     -> seq_len
        #   steps                 -> total_steps
        # GBS is computed by the batch runner as MBS * NNODES * GPUS_PER_NODE
        # and lives in the banner; the YAML itself has no global_batch_size
        # field so there's no fallback for it here.
        if result["micro_batch_size"] is None:
            mm = re.search(r"per_device_batch_size:\s*(\S+)", config_text)
            if mm:
                result["micro_batch_size"] = _maybe_number(mm.group(1))
        if result["total_steps"] is None:
            mm = re.search(r"\bsteps:\s*(\S+)", config_text)
            if mm:
                result["total_steps"] = _maybe_int(mm.group(1))
        if result["seq_len"] is None:
            mm = re.search(r"max_target_length:\s*(\S+)", config_text)
            if mm:
                result["seq_len"] = _maybe_int(mm.group(1))
        # MaxText has no explicit perf-warmup setting. The first
        # MIN_PERF_SKIP_STEPS unique logged steps (JIT + autotune) are
        # dropped downstream; leave result["warmup_steps"] as None here so
        # the CSV records the skip that was actually applied.

    elif backend == "diffusion":
        # MBS, GBS and the step count come from the banner, where the runner
        # has resolved the configs' ${VAR:default} placeholders. The perf
        # warmup is AMDiffusionBenchmark's, not the LR schedule's
        # lr_scheduler.warmup_steps (100 for SDXL on MI300X / MI325X).
        result["warmup_steps"] = DIFFUSION_WARMUP_STEPS

    elif backend == "recommendation":
        # MBS (per GPU), GBS and the step count come from the banner.
        result["warmup_steps"] = RECOMMENDATION_WARMUP_STEPS

    elif backend == "automodel":
        # MBS (per GPU), GBS and the step count come from the banner. Every
        # AutoModel model preset computes in bf16; the FP8 / MXFP4 linears are
        # Primus settings (primus_turbo / primus_te sections) or AutoModel's
        # model.transformer_engine_fp8.
        result["warmup_steps"] = AUTOMODEL_WARMUP_STEPS
        if result["precision"] is None:
            m = AUTOMODEL_LOW_PRECISION_RE.search(config_text)
            result["precision"] = (m.group(1) or m.group(2)).upper() if m else "BF16"

    elif backend == "maxdiffusion":
        # Diffusion configs have no sequence length / GBS in the banner
        # (logged as N/A). Train length is ``max_train_steps``; MBS is
        # ``per_device_batch_size``. Same minimum step skip as maxtext.
        if result["micro_batch_size"] is None:
            mm = re.search(r"per_device_batch_size:\s*(\S+)", config_text)
            if mm:
                result["micro_batch_size"] = _maybe_number(mm.group(1))
        if result["total_steps"] is None:
            mm = re.search(r"max_train_steps:\s*(\S+)", config_text)
            if mm:
                result["total_steps"] = _maybe_int(mm.group(1))


def _populate_from_legacy_header(result: dict, lines: list[str], config_text: str) -> bool:
    """Fill ``result`` from a legacy-format header. Return ``False`` if unrecognised."""
    if len(lines) < 6:
        return False

    line1 = strip_ansi(lines[0].strip())
    line3 = strip_ansi(lines[2].strip())
    line4 = strip_ansi(lines[3].strip()) if len(lines) > 3 else ""

    cmd_params: dict = {}
    config_name = ""

    if re.match(r"EXP=examples/", line4):
        m = re.search(r"seq_len=(\d+)", line3)
        if m:
            result["seq_len"] = int(m.group(1))

        exp_match = re.match(r"EXP=examples/(\w+)/configs/[^/]+/(.+)\.yaml", line4)
        if not exp_match:
            return False
        result["backend"] = exp_match.group(1)
        config_name = exp_match.group(2)

        line5 = strip_ansi(lines[4].strip())
        cmd_params = parse_cmd_params(line5)

        line6 = strip_ansi(lines[5].strip())
        m = re.search(r"repeat:\s*(\d+)", line6)
        if m:
            result["repeat"] = int(m.group(1))

    elif re.search(r"print (?:the )?config file:\s*examples/", line3):
        cfg_match = re.search(
            r"print (?:the )?config file:\s*examples/(\w+)/configs/[^/]+/(.+)\.yaml",
            line3,
        )
        if not cfg_match:
            return False
        result["backend"] = cfg_match.group(1)
        config_name = cfg_match.group(2)

        m = re.search(r"for rep\s+(\d+)", line1)
        if m:
            result["repeat"] = int(m.group(1))

    else:
        return False

    model_name, precision = _split_model_precision(config_name)
    result["model_name"] = model_name
    result["precision"] = precision

    backend = result["backend"]
    if backend == "megatron":
        result["micro_batch_size"] = _int_from_cmd_or_config(
            cmd_params, "micro_batch_size", config_text, r"micro_batch_size:\s*(\d+)"
        )
        result["global_batch_size"] = _int_from_cmd_or_config(
            cmd_params, "global_batch_size", config_text, r"global_batch_size:\s*(\d+)"
        )
        result["total_steps"] = _int_from_cmd_or_config(
            cmd_params, "train_iters", config_text, r"train_iters:\s*(\d+)"
        )
        if result["seq_len"] is None:
            m = re.search(r"seq_length:\s*(\d+)", config_text)
            if m:
                result["seq_len"] = int(m.group(1))
        m = re.search(r"lr_warmup_iters:\s*(\d+)", config_text)
        if m:
            result["warmup_steps"] = int(m.group(1))

    elif backend == "torchtitan":
        local_bs = cmd_params.get("training.local_batch_size")
        if local_bs and local_bs.isdigit():
            result["micro_batch_size"] = int(local_bs)
        else:
            m = re.search(r"local_batch_size:\s*(\d+)", config_text)
            if m:
                result["micro_batch_size"] = int(m.group(1))

        steps = cmd_params.get("training.steps")
        if steps and steps.isdigit():
            result["total_steps"] = int(steps)
        else:
            m = re.search(r"\bsteps:\s*(\d+)", config_text)
            if m:
                result["total_steps"] = int(m.group(1))

        if result["seq_len"] is None:
            m = re.search(r"seq_len:\s*(\d+)", config_text)
            if m:
                result["seq_len"] = int(m.group(1))

        m = re.search(r"warmup_steps:\s*(\d+)", config_text)
        if m:
            result["warmup_steps"] = int(m.group(1))

    return True


def _int_from_cmd_or_config(
    cmd_params: dict, cmd_key: str, config_text: str, config_pattern: str
) -> int | None:
    """Get an integer from CMD params first, falling back to config regex."""
    val = cmd_params.get(cmd_key)
    if val and val.isdigit():
        return int(val)
    m = re.search(config_pattern, config_text)
    if m:
        return int(m.group(1))
    return None


# --------------------------------------------------------------------------
# Run output and warnings worth surfacing (why a run failed is in failure.py)
# --------------------------------------------------------------------------

VERSION_WARNING_RE = re.compile(r"([\w.\-]*\s*version mismatch\b.*)", re.IGNORECASE)


def run_output_lines(lines: list[str]) -> list[str]:
    """The launcher's output, without banner, config dump or footer."""
    start = end = None
    for i, line in enumerate(lines):
        if start is None and "Begin Run Output" in line:
            start = i + 1
        elif start is not None and "End Run Output" in line:
            end = i
    if start is None:
        return lines
    return lines[start:end]


def version_warnings(run_lines: list[str], limit: int = 10) -> list[str]:
    """Distinct ``... version mismatch ...`` messages (e.g. aiter installed vs
    expected), which affect performance but never fail a run."""
    seen: list[str] = []
    for line in run_lines:
        if "mismatch" not in line or failure.PRIMUS_NOISE in line:
            continue
        m = VERSION_WARNING_RE.search(strip_ansi(line))
        if m:
            text = m.group(1).strip()[: failure.MAX_DETAIL_CHARS]
            if text not in seen:
                seen.append(text)
                if len(seen) >= limit:
                    break
    return seen


def _spread(values: list[float]) -> dict:
    """min / max / sample stdev / coefficient of variation of per-step values."""
    if not values:
        return {"min": None, "max": None, "stdev": None, "cv": None}
    stdev = statistics.stdev(values) if len(values) > 1 else 0.0
    mean = statistics.fmean(values)
    return {"min": min(values), "max": max(values), "stdev": stdev, "cv": stdev / mean if mean else None}


FAILED_ATTEMPT_RE = re.compile(r"-failed-attempt(\d+)_")


# ---------------------------------------------------------------------------
# mlperf: an MLPerf Training benchmark to its quality target (lib/mlperf.sh)
# ---------------------------------------------------------------------------

MLPERF_BACKEND = "mlperf"
MLPERF_FIELDS = (
    "mlperf_benchmark",
    "mlperf_seed",
    "time_to_train_min",
    "mlperf_status",
    "mlperf_samples",
    "mlperf_evals",
    "mlperf_last_eval",
    "mlperf_compliance",
)
MLLOG_RE = re.compile(r":::MLLOG\s+(\{.*\})\s*$")
MLPERF_COMPLIANCE_RE = re.compile(r"^# MLPerf compliance \([^)]*\):\s*(.*?)\s*$")
MLPERF_SEED_REQUESTED_RE = re.compile(r"^# MLPerf seed requested:\s*(\d+)\s*$")


def parse_mllog(lines: list[str]) -> list[dict]:
    """The MLPerf log events in ``lines`` (``:::MLLOG {json}``), in order."""
    events = []
    for line in lines:
        m = MLLOG_RE.search(strip_ansi(line.rstrip()))
        if not m:
            continue
        try:
            event = json.loads(m.group(1))
        except ValueError:
            continue
        if isinstance(event, dict) and "key" in event:
            events.append(event)
    return events


def mlperf_summary(events: list[dict]) -> dict:
    """What a trial's MLPerf log says: benchmark, seed, time to train (run_start
    to the last run_stop, minutes), run_stop status and samples, evaluations."""
    first: dict = {}
    last: dict = {}
    evals = []
    for event in events:
        first.setdefault(event["key"], event)
        last[event["key"]] = event
        if event["key"] == "eval_accuracy":
            evals.append(event.get("value"))
    start, stop = first.get("run_start"), last.get("run_stop")
    meta = (stop or {}).get("metadata") or {}
    minutes = None
    if (
        start
        and stop
        and isinstance(start.get("time_ms"), (int, float))
        and isinstance(stop.get("time_ms"), (int, float))
    ):
        minutes = round((stop["time_ms"] - start["time_ms"]) / 60000.0, 3)
    return {
        "mlperf_benchmark": (first.get("submission_benchmark") or {}).get("value"),
        "mlperf_seed": (first.get("seed") or {}).get("value"),
        "time_to_train_min": minutes,
        "mlperf_status": meta.get("status") if stop else None,
        "mlperf_samples": meta.get("samples_count"),
        "mlperf_evals": len(evals),
        "mlperf_last_eval": evals[-1] if evals else None,
        "run_started": start is not None,
    }


def _populate_mlperf(result: dict, banner: dict, lines: list[str]) -> None:
    """Fill an mlperf row from its MLPerf log, and settle its status: a trial
    that exited 0 passed only with a successful run_stop."""
    summary = mlperf_summary(parse_mllog(lines))
    started = summary.pop("run_started")
    result.update(summary)
    # The benchmark (the recipe's folder) names the row, not its YAML.
    result["model_name"] = banner.get("Model") or result["model_name"]
    requested = None
    for line in reversed(lines[-200:]):
        clean = strip_ansi(line.rstrip())
        m = MLPERF_COMPLIANCE_RE.match(clean)
        if m and result["mlperf_compliance"] is None:
            result["mlperf_compliance"] = m.group(1) or None
        m = MLPERF_SEED_REQUESTED_RE.match(clean)
        if m and requested is None:
            requested = int(m.group(1))
    status = summary["mlperf_status"]
    logged = summary["mlperf_seed"]
    if result["status"] == "ok" and requested is not None and logged is not None and logged != requested:
        # The recipe ignored SEED (e.g. a launcher that always passes $RANDOM):
        # the number is not the one asked for, whatever the outcome.
        result["status"] = "failed"
        result["failure_reason"] = "seed_mismatch"
        result["failure_detail"] = f"the trial logged seed {logged}, the runner asked for {requested}"
    elif result["status"] == "ok" and status != "success":
        result["status"] = "failed"
        if status:
            result["failure_reason"] = "not_converged"
            result["failure_detail"] = (
                f"run_stop status {status} after {summary['mlperf_samples']} samples, "
                f"{summary['mlperf_evals']} evaluations (last eval_accuracy {summary['mlperf_last_eval']})"
            )
        else:
            result["failure_reason"] = "no_metrics"
            result["failure_detail"] = "the trial exited 0 but its MLPerf log has no run_stop"
    if result["status"] in ("failed", "interrupted", "incomplete") and result["failure_reason"] != "not_run":
        if summary["mlperf_evals"]:
            result["failed_at"] = f"after {summary['mlperf_evals']} evaluations"
        elif started:
            result["failed_at"] = "training"
        else:
            result["failed_at"] = "setup"


def parse_log_file(filepath: str) -> dict | None:
    """Parse a single log file and return extracted metadata + statistics."""
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    if len(lines) < 6:
        return None

    result: dict = {
        "filename": os.path.basename(filepath),
        "backend": None,
        "model_name": None,
        "precision": None,
        "seq_len": None,
        "micro_batch_size": None,
        "global_batch_size": None,
        "warmup_steps": None,
        "repeat": None,
        "total_steps": None,
        "config_hash": None,
        "host": None,
        "timestamp": None,
        "nnodes": None,
        "gpus_per_node": None,
        "world_size": None,
        "docker_image": None,
        "image_digest": None,
        "primus_commit": None,
        "submodule_pins": None,
        "gpu_model": None,
        "rocm_version": None,
        "torch_version": None,
        "jax_version": None,
        "slurm_job_id": None,
        "nodelist": None,
        "exit_code": None,
        "elapsed_sec": None,
        "num_iterations": 0,
        "num_post_warmup": 0,
        "hmean_tps_per_gpu": None,
        "hmean_tflops": None,
        "hmean_samples_per_gpu": None,
        "hmean_frames_per_gpu": None,
        "amean_memory_usage": None,
        "amean_memory_usage_pct": None,
        "status": None,
        "failure_reason": None,
        "failure_detail": None,
        "attempt": None,
        "failed_attempt": None,
        "config_path": None,
        "batch_stamp": None,
        "num_reps": None,
        "gpu_check": None,
        "tps_per_gpu_min": None,
        "tps_per_gpu_max": None,
        "tps_per_gpu_stdev": None,
        "tps_per_gpu_cv": None,
        "tflops_min": None,
        "tflops_max": None,
        "tflops_stdev": None,
        "tflops_cv": None,
        "version_warnings": [],
        "parser_version": PARSER_VERSION,
        "image_id": None,
        "container_rocm_version": None,
        "container_hip_version": None,
        "cpu_governor": None,
        "numa_balancing": None,
        "transparent_hugepages": None,
        "iommu": None,
        "amdgpu_version": None,
        "rec_per_s": None,
        "rec_per_s_cv": None,
        "step_log": None,
        **{field: None for field in PLATFORM_BANNER_KEYS},
        "hmean_nominal_tflops": None,
        "throughput_note": None,
        "failed_at": None,
        "failing_rank": None,
        "failing_host": None,
        **{field: None for field in MLPERF_FIELDS},
    }

    config_text = parse_config_section(lines)

    banner = parse_new_banner(lines)
    if banner:
        _populate_from_new_banner(result, banner, config_text)
    else:
        if not _populate_from_legacy_header(result, lines, config_text):
            return None

    footer = parse_run_footer(lines)
    result["exit_code"] = footer.get("exit_code")
    result["elapsed_sec"] = footer.get("elapsed_sec")

    m = FAILED_ATTEMPT_RE.search(result["filename"])
    if m:
        result["failed_attempt"] = int(m.group(1))

    run_lines = run_output_lines(lines)
    exit_code = result["exit_code"]
    footer_reason = footer.get("failure_reason") or None
    if footer_reason is None:
        footer_reason = failure.legacy_footer_reason(footer, run_lines, exit_code)
    if exit_code is None:
        result["status"] = "incomplete" if banner else "unknown"
    elif footer_reason and footer_reason.startswith("interrupted"):
        result["status"] = "interrupted"
    elif exit_code == 0 and footer_reason in (None, "none") and result["failed_attempt"] is None:
        result["status"] = "ok"
    else:
        result["status"] = "failed"
    rank_output = failure.failing_rank_output(lines)
    if rank_output:
        result["failing_rank"], result["failing_host"] = rank_output["rank"], rank_output["host"]
        # Its debug.log lines can be another rank's iteration lines.
        first, last = rank_output["span"]
        lines = lines[:first] + lines[last + 1 :]
    if result["status"] in ("failed", "interrupted"):
        result["failure_reason"], result["failure_detail"] = failure.classify_failure(
            run_lines, footer_reason, exit_code, rank_output["lines"] if rank_output else None
        )
    elif result["status"] == "incomplete":
        # Still running, or the batch was killed: only a cause visible in the
        # output is worth reporting. Legacy logs without a footer ("unknown")
        # are not scanned at all, since they may well have succeeded.
        result["failure_reason"], result["failure_detail"] = failure.scan_failure_text(run_lines)
    result["version_warnings"] = version_warnings(run_lines)

    backend = result["backend"]
    if backend == "megatron":
        keep_rank = _detect_iter_logging_rank(lines, "elapsed time per iteration")
        iterations = parse_megatron_iterations(lines, keep_rank=keep_rank)
    elif backend == "megatron_bridge":
        if _bridge_tflops_apply(banner, config_text, run_lines):
            keep_rank = _detect_iter_logging_rank(lines, "MODEL_TFLOP/s/GPU")
            iterations = parse_megatron_bridge_iterations(lines, keep_rank=keep_rank)
        else:
            keep_rank = _detect_iter_logging_rank(lines, "elapsed time per iteration")
            iterations = parse_megatron_bridge_sample_rates(lines, result["world_size"], keep_rank=keep_rank)
            # The estimate is printed with every iteration line, so the two
            # pair up in log order.
            estimates = parse_megatron_bridge_iterations(
                lines, keep_rank=_detect_iter_logging_rank(lines, "MODEL_TFLOP/s/GPU")
            )
            for it, estimate in zip(iterations, estimates):
                it["nominal_tflops"] = estimate["tflops"]
            result["throughput_note"] = (
                f"nominal TFLOP/s, not TFLOP/s: Megatron-Bridge's estimate counts every sample as "
                f"{result['seq_len'] or 'seq_length'} tokens, which post-training without "
                "packed sequences does not process"
            )
    elif backend == "torchtitan":
        keep_rank = _detect_iter_logging_rank(lines, "tflops:")
        iterations = parse_torchtitan_iterations(lines, keep_rank=keep_rank)
    elif backend in ("maxtext", "maxdiffusion"):
        keep_rank = _detect_iter_logging_rank(lines, "TFLOP/s/device")
        iterations = parse_maxtext_iterations(lines, keep_rank=keep_rank)
    elif backend == "diffusion":
        keep_rank = _detect_iter_logging_rank(lines, "peak_mem=")
        iterations = parse_diffusion_iterations(lines, keep_rank=keep_rank)
    elif backend == "automodel":
        keep_rank = _detect_iter_logging_rank(lines, "[TRAIN] step=")
        iterations = parse_automodel_iterations(lines, keep_rank=keep_rank)
    elif backend == "recommendation":
        iterations = parse_recommendation_iterations(lines)
        if any("nominal_tflops" in it for it in iterations):
            result["throughput_note"] = RECOMMENDATION_NOTE
    elif backend == DIFFUSION_DLRM_BACKEND:
        # Expanded into one row per model by parse_log.
        return result
    elif backend == MLPERF_BACKEND:
        _populate_mlperf(result, banner or {}, lines)
        return result
    else:
        return None

    result["num_iterations"] = len(iterations)
    failure.settle_outcome(result, iterations)
    if not iterations:
        return result

    warmup = result["warmup_steps"] or 0

    steps_present = [it.get("step", 0) for it in iterations]
    max_step = max(steps_present) if steps_present else 0
    sorted_steps = sorted(set(steps_present))

    # Drop at least the first MIN_PERF_SKIP_STEPS unique logged steps.
    # ``step > threshold`` with threshold = sorted_steps[N-1] excludes those
    # N steps whether numbering is 0-based (maxtext) or 1-based (megatron).
    if len(sorted_steps) > MIN_PERF_SKIP_STEPS:
        min_threshold = sorted_steps[MIN_PERF_SKIP_STEPS - 1]
    elif len(sorted_steps) >= 2:
        min_threshold = sorted_steps[-2]
    else:
        min_threshold = -1

    # A configured warmup can be unrelated to perf measurement and larger than
    # the (often short) benchmark run -- e.g. torchtitan reports the LR-schedule
    # ``lr_scheduler.warmup_steps`` (commonly 200) while the benchmark runs only
    # ~20 steps. When it would exclude every logged step, fall back to the
    # minimum skip instead of dropping everything.
    if warmup >= max_step:
        warmup = min_threshold
    else:
        warmup = max(warmup, min_threshold)

    post_warmup = [it for it in iterations if it.get("step", 0) > warmup]
    if not post_warmup:
        post_warmup = iterations

    # Reflect the perf-warmup actually applied so the CSV stays self-consistent
    # with ``num_post_warmup`` (the configured LR warmup may have been clamped).
    result["warmup_steps"] = warmup

    tps_vals = [it["tps_per_gpu"] for it in post_warmup if it.get("tps_per_gpu", 0) > 0]
    tflops_vals = [it["tflops"] for it in post_warmup if it.get("tflops", 0) > 0]
    samples_vals = [it["samples_per_gpu"] for it in post_warmup if it.get("samples_per_gpu", 0) > 0]
    frames_vals = [it["frames_per_gpu"] for it in post_warmup if it.get("frames_per_gpu", 0) > 0]
    nominal_vals = [it["nominal_tflops"] for it in post_warmup if it.get("nominal_tflops", 0) > 0]
    mem_vals = [it["memory_usage"] for it in post_warmup if "memory_usage" in it]
    mem_pct_vals = [it["memory_usage_pct"] for it in post_warmup if "memory_usage_pct" in it]

    result["num_post_warmup"] = len(post_warmup)
    result["hmean_tps_per_gpu"] = harmonic_mean(tps_vals)
    result["hmean_tflops"] = harmonic_mean(tflops_vals)
    result["hmean_samples_per_gpu"] = harmonic_mean(samples_vals)
    result["hmean_frames_per_gpu"] = harmonic_mean(frames_vals)
    result["hmean_nominal_tflops"] = harmonic_mean(nominal_vals)
    result["amean_memory_usage"] = arithmetic_mean(mem_vals)
    result["amean_memory_usage_pct"] = arithmetic_mean(mem_pct_vals)

    # Spread across post-warmup steps: a low mean from a few slow steps reads
    # very differently from a uniformly slow run.
    for prefix, values in (("tps_per_gpu", tps_vals), ("tflops", tflops_vals)):
        for stat, value in _spread(values).items():
            result[f"{prefix}_{stat}"] = value

    return result


# ---------------------------------------------------------------------------
# diffusion_dlrm: one run log, one row per diffusion model / DLRM precision
# ---------------------------------------------------------------------------

DIFFUSION_DLRM_BACKEND = "diffusion_dlrm"
# run_benchmarks.sh logs the results folder it creates, then its plan:
#   [diffusion_bench 2026-10-14 18:24:21] Results  : /path/to/folder
#   [diffusion_bench 2026-10-14 18:24:21] Diffusion: flux-dev  batch size 16  ...
#   [diffusion_bench 2026-10-14 18:24:21] DLRM     : TF32[  batch size 32768]
DIFFUSION_BENCH_RESULTS_RE = re.compile(r"^\[diffusion_bench [^\]]*\] Results\s+:\s+(\S.*?)\s*$")
DIFFUSION_BENCH_PLAN_DIFFUSION_RE = re.compile(
    r"^\[diffusion_bench [^\]]*\] Diffusion: (\S+)\s+batch size (\d+)"
)
DIFFUSION_BENCH_PLAN_DLRM_RE = re.compile(
    r"^\[diffusion_bench [^\]]*\] DLRM\s+: (\S+)(?:\s+batch size (\d+))?"
)
DIFFUSION_BENCH_MODEL_STEPS = ("diffusion_", "dlrm_")
_diffusion_bench_parser = None


def _load_diffusion_bench_parser():
    """``diffusion_bench/parse_results.py``, which knows its folder layout."""
    global _diffusion_bench_parser
    if _diffusion_bench_parser is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "diffusion_bench", "parse_results.py")
        spec = importlib.util.spec_from_file_location("diffusion_bench_parse_results", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _diffusion_bench_parser = module
    return _diffusion_bench_parser


def _diffusion_bench_run_dir(run_lines: list[str], log_dir: str) -> str | None:
    for line in run_lines:
        m = DIFFUSION_BENCH_RESULTS_RE.match(strip_ansi(line).strip())
        if not m:
            continue
        path = m.group(1)
        # Next to the log first, so a moved or copied result directory reads
        # its own folder rather than the original's.
        local = os.path.join(log_dir, DIFFUSION_DLRM_BACKEND, os.path.basename(path.rstrip("/")))
        if os.path.isdir(local):
            return local
        return path if os.path.isdir(path) else None
    return None


def _diffusion_bench_plan(run_lines: list[str]) -> list[dict]:
    """The steps diffusion_bench announced, in order, as parse_results-style rows."""
    plan = []
    for line in run_lines:
        clean = strip_ansi(line).strip()
        m = DIFFUSION_BENCH_PLAN_DIFFUSION_RE.match(clean)
        if m:
            plan.append(
                {"suite": "diffusion", "benchmark": m.group(1), "batch_size": m.group(2), "precision": "bf16"}
            )
            continue
        m = DIFFUSION_BENCH_PLAN_DLRM_RE.match(clean)
        if m:
            plan.append(
                {"suite": "dlrm", "benchmark": "dlrm-v2", "batch_size": m.group(2), "precision": m.group(1)}
            )
    return plan


def _diffusion_bench_step(r: dict) -> str:
    """diffusion_bench's step name (status.tsv, logs/) for a result row."""
    if r["suite"] == "diffusion":
        return f"diffusion_{r['benchmark']}_bs{r['batch_size']}"
    return f"dlrm_{r['precision']}"


def _row_from_step_name(step: str) -> dict:
    if not step.startswith(DIFFUSION_BENCH_MODEL_STEPS):
        # setup, setup_dlrm or download
        return {"suite": DIFFUSION_DLRM_BACKEND, "benchmark": step, "batch_size": None, "precision": None}
    if step.startswith("dlrm_"):
        return {
            "suite": "dlrm",
            "benchmark": "dlrm-v2",
            "batch_size": None,
            "precision": step[len("dlrm_") :],
        }
    model, _, bs = step[len("diffusion_") :].rpartition("_bs")
    return {"suite": "diffusion", "benchmark": model, "batch_size": bs or None, "precision": "bf16"}


def _runs_summary_iterations(run_dir: str, r: dict) -> int | None:
    path = os.path.join(run_dir, "diffusion", f"{r['benchmark']}_bs{r['batch_size']}", "runs_summary.csv")
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
    except OSError:
        return None
    return _maybe_int(rows[-1].get("num_iterations")) if rows else None


def _read_lines(path: str) -> list[str]:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.readlines()
    except OSError:
        return []


# diffusion_bench's own progress lines, which never name a failure's cause.
DIFFUSION_BENCH_OWN_LINE_RE = re.compile(r"^\[(?:in_container|diffusion_bench) ")


def _step_last_line(lines: list[str]) -> str | None:
    for line in reversed(lines):
        text = strip_ansi(line).strip()
        if text and not DIFFUSION_BENCH_OWN_LINE_RE.match(text):
            return failure.clean_detail(text)
    return None


def _hydra_error(lines: list[str]) -> str | None:
    """The first line of Hydra's message when it rejected launcher.py's
    overrides; Hydra ends it with a HYDRA_FULL_ERROR hint."""
    if not any("HYDRA_FULL_ERROR" in line for line in lines):
        return None
    start = 0
    for i, line in enumerate(lines):
        if "] Running: " in line:
            start = i + 1
    for line in lines[start:]:
        text = strip_ansi(line).strip()
        if text and not DIFFUSION_BENCH_OWN_LINE_RE.match(text):
            return failure.clean_detail(text)
    return None


def _diffusion_bench_outcome(
    step_status: str | None, step_log: str, exit_code: int | None, run: dict, blocked_by: str | None
) -> tuple[str, str | None, str | None]:
    """``(status, failure_reason, failure_detail)`` of one diffusion_bench step.

    ``blocked_by`` names a setup or download step that failed, which is why a
    later step may have no outcome.
    """
    if step_status == "success":
        return "ok", None, None
    if step_status in (None, "", "unknown"):
        # No outcome recorded: in flight when the run ended, or never started.
        if run["status"] == "interrupted":
            return run["status"], run["failure_reason"], run["failure_detail"]
        if run["status"] == "incomplete":
            # This step's own log only: an earlier step's error is not its cause.
            category, detail = failure.scan_failure_text(_read_lines(step_log))
            return "incomplete", category, detail
        if blocked_by:
            return "failed", "not_run", f"not run: diffusion_bench's {blocked_by} step failed"
        return "failed", "not_run", "diffusion_bench recorded no outcome for this step"
    if step_status == "timeout":
        return "failed", "timeout", "stopped by diffusion_bench's step_timeout"
    if step_status == "no-metrics":
        return "failed", "no_metrics", "the step succeeded but logged no throughput"
    # Everything else failed, including not_run: the runner never asks for a
    # dry run, so a launcher still at not_run crashed before training.
    lines = _read_lines(step_log)
    category, detail = failure.scan_failure_text(lines)
    if step_status in ("oom", "oom-skipped"):
        if category in ("oom", "gpu_contended"):
            return "failed", category, detail
        return "failed", "oom", f"diffusion_bench reported {step_status}"
    if category:
        return "failed", category, detail
    if step_status == "killed":
        return "failed", "killed", "SIGKILL before step_timeout: host out of memory, or killed from outside"
    hydra = _hydra_error(lines)
    if hydra:
        return "failed", "config_error", hydra
    return "failed", "exit", _step_last_line(lines) or f"step exited with code {exit_code}"


def _dlrm_image_fields(parser, run_dir: str, run: dict) -> dict:
    """Provenance for DLRM rows when the config gave DLRM its own image: the
    banner describes the main image only."""
    info = parser.read_kv(os.path.join(run_dir, "run_info.txt"))
    image, dlrm_image = info.get("image"), info.get("dlrm_image")
    if not dlrm_image or dlrm_image == image:
        return {}
    image_id = None
    for line in _read_lines(os.path.join(run_dir, "env", "image_id_dlrm.txt")):
        image_id = line.strip() or image_id
    fields = dict.fromkeys(
        ("image_digest", "container_rocm_version", "container_hip_version", "torch_version")
    )
    fields.update({"docker_image": dlrm_image, "image_id": image_id})
    return fields


def diffusion_dlrm_rows(run: dict, filepath: str, lines: list[str]) -> list[dict]:
    """Rows for the steps of a diffusion_dlrm run; the run's own row when
    diffusion_bench never got as far as creating its results folder.

    Every step diffusion_bench planned, recorded in status.tsv or left a
    folder for gets a row, so a step that failed before writing its folder
    (a DLRM step stopped by step_timeout, say) or never started still shows.
    So does a setup or download step that failed, as backend diffusion_dlrm.
    """
    log_dir = os.path.dirname(os.path.abspath(filepath))
    run_lines = run_output_lines(lines)
    run_dir = _diffusion_bench_run_dir(run_lines, log_dir)
    if run_dir is None:
        return [run]
    parser = _load_diffusion_bench_parser()
    steps = parser.read_status(run_dir)
    measured = {
        _diffusion_bench_step(r): r
        for r in parser.parse_diffusion(run_dir, steps) + parser.parse_dlrm(run_dir, steps)
    }
    planned = {_diffusion_bench_step(r): r for r in _diffusion_bench_plan(run_lines)}
    failed_other = [
        step
        for step, s in steps.items()
        if not step.startswith(DIFFUSION_BENCH_MODEL_STEPS) and s.get("status") != "success"
    ]
    blocked_by = failed_other[0] if failed_other else None
    order = failed_other + list(planned)
    for step in list(steps) + list(measured):
        if step.startswith(DIFFUSION_BENCH_MODEL_STEPS) and step not in order:
            order.append(step)
    dlrm_image = _dlrm_image_fields(parser, run_dir, run)

    rows = []
    for step in order:
        step_row = steps.get(step, {})
        r = measured.get(step) or planned.get(step) or _row_from_step_name(step)
        suite = r["suite"]
        step_log = os.path.join(run_dir, "logs", f"{step}.log")
        bs = _maybe_int(str(r["batch_size"])) if r.get("batch_size") is not None else None
        gpus = r.get("num_gpus") or run["gpus_per_node"]
        iterations = _runs_summary_iterations(run_dir, r) if suite == "diffusion" else None

        row = dict(run)
        row["version_warnings"] = list(run["version_warnings"])
        if suite == "dlrm":
            row.update(dlrm_image)
        row.update(
            {
                "backend": suite,
                "model_name": r["benchmark"],
                "precision": str(r.get("precision") or "").upper() or None,
                "seq_len": None,
                "micro_batch_size": bs,
                "global_batch_size": bs * gpus if bs and gpus else None,
                "nnodes": 1,
                "gpus_per_node": gpus,
                "world_size": gpus,
                "warmup_steps": None,
                # A banner step count (TRAIN_STEPS, when it reached diffusion_bench)
                # is the diffusion models' num_iterations only.
                "total_steps": iterations or (run["total_steps"] if suite == "diffusion" else None),
                "num_iterations": None,
                "num_post_warmup": None,
                "hmean_tflops": r.get("tflops_per_gpu"),
                "hmean_samples_per_gpu": r.get("samples_per_s_per_gpu"),
                # DLRMBenchmark's figure: iterations/s x the per-GPU BATCH_SIZE.
                "rec_per_s": r.get("rec_per_s"),
                "rec_per_s_cv": r.get("rec_per_s_cv"),
                "exit_code": _maybe_int(step_row.get("exit_code")),
                "elapsed_sec": _maybe_int(step_row.get("duration_s")),
                "step_log": os.path.relpath(step_log, log_dir) if os.path.isfile(step_log) else None,
            }
        )
        # A step missing from status.tsv was in flight when the run ended, even
        # though AMDiffusionBenchmark's runs_summary.csv already says not_run.
        # parse_results refines a recorded status from that file.
        if not step_row:
            step_status = None
        elif step in measured:
            step_status = r.get("status")
        else:
            step_status = step_row.get("status")
        row["status"], row["failure_reason"], row["failure_detail"] = _diffusion_bench_outcome(
            step_status, step_log, row["exit_code"], run, blocked_by
        )
        rows.append(row)
    return rows or [run]


def parse_log(filepath: str) -> list[dict]:
    """The result rows of one log: one for a Primus run, one per model for a
    diffusion_dlrm run, none for a file that is not a run log."""
    result = parse_log_file(filepath)
    if result is None:
        return []
    if result["backend"] == DIFFUSION_DLRM_BACKEND:
        return diffusion_dlrm_rows(result, filepath, _read_lines(filepath))
    return [result]


CSV_FIELDS = [
    "filename",
    "backend",
    "model_name",
    "precision",
    "seq_len",
    "micro_batch_size",
    "global_batch_size",
    "nnodes",
    "gpus_per_node",
    "world_size",
    "warmup_steps",
    "repeat",
    "total_steps",
    "num_iterations",
    "num_post_warmup",
    "hmean_tps_per_gpu",
    "hmean_tflops",
    "hmean_samples_per_gpu",
    "hmean_frames_per_gpu",
    "amean_memory_usage",
    "amean_memory_usage_pct",
    "exit_code",
    "elapsed_sec",
    # Provenance: which build, which code, which hardware produced the row.
    "docker_image",
    "image_digest",
    "primus_commit",
    "submodule_pins",
    "gpu_model",
    "rocm_version",
    "torch_version",
    "jax_version",
    "config_hash",
    "host",
    "slurm_job_id",
    "nodelist",
    "timestamp",
    # Added in parser version 2; kept at the end so positional readers of
    # older CSVs keep working.
    "status",
    "failure_reason",
    "failure_detail",
    "attempt",
    "failed_attempt",
    "config_path",
    "batch_stamp",
    "num_reps",
    "gpu_check",
    "tps_per_gpu_min",
    "tps_per_gpu_max",
    "tps_per_gpu_stdev",
    "tps_per_gpu_cv",
    "tflops_min",
    "tflops_max",
    "tflops_stdev",
    "tflops_cv",
    "version_warnings",
    "parser_version",
    # Added in parser version 3.
    "image_id",
    "container_rocm_version",
    "container_hip_version",
    "cpu_governor",
    "numa_balancing",
    "transparent_hugepages",
    "iommu",
    "amdgpu_version",
    # Added in parser version 4, for diffusion_dlrm rows.
    "rec_per_s",
    "rec_per_s_cv",
    "step_log",
    # Added in parser version 5: the platform.
    *PLATFORM_BANNER_KEYS,
    # Added in parser version 6.
    "hmean_nominal_tflops",
    "throughput_note",
    # Added in parser version 7.
    "failed_at",
    # Added in parser version 8.
    "failing_rank",
    "failing_host",
    # Added in parser version 10, for mlperf rows.
    *MLPERF_FIELDS,
]


CSV_NAME = "results.csv"
JSON_NAME = "results.json"


def tools_commit() -> str:
    """Commit of the checkout this parser runs from, for the JSON metadata."""
    try:
        out = subprocess.run(
            [
                "git",
                "-C",
                os.path.dirname(os.path.abspath(__file__)),
                "describe",
                "--always",
                "--dirty",
                "--abbrev=12",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


# Columns that predate parser version 2 keep their four-decimal format. A
# coefficient of variation is often 0.002, and a fractional batch size is a
# plain 0.5, so these use significant digits instead.
SIG_DIGIT_FIELDS = {"micro_batch_size", "global_batch_size", "tps_per_gpu_cv", "tflops_cv", "rec_per_s_cv"}


def _csv_cell(field: str, val):
    if isinstance(val, float):
        return f"{val:.6g}" if field in SIG_DIGIT_FIELDS else f"{val:.4f}"
    if val is None:
        return ""
    if isinstance(val, list):
        return " | ".join(val)
    return val


def write_outputs(results: list[dict], input_dir: str) -> tuple[str, str]:
    """Write results.csv and results.json into ``input_dir``; return their paths.

    Each file is written beside its final name and then renamed over it, so
    an interrupted run never leaves a truncated file in place of the
    previous one.
    """
    csv_path = os.path.join(input_dir, CSV_NAME)
    json_path = os.path.join(input_dir, JSON_NAME)

    with open(csv_path + ".tmp", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow({field: _csv_cell(field, r.get(field)) for field in CSV_FIELDS})

    with open(json_path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(
            {
                "parser_version": PARSER_VERSION,
                "tools_commit": tools_commit(),
                "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "result_dir": input_dir,
                "runs": [{field: r.get(field) for field in CSV_FIELDS} for r in results],
            },
            f,
            indent=2,
        )
        f.write("\n")

    os.replace(csv_path + ".tmp", csv_path)
    os.replace(json_path + ".tmp", json_path)
    return csv_path, json_path


def _describe(result: dict) -> str:
    text = (
        f"{result['backend']} | {result['model_name']} | precision={result['precision']} | "
        f"repeat={result['repeat']} | status={result['status']}"
    )
    if result["failure_reason"]:
        text += f" ({result['failure_reason']})"
    if result["backend"] == "dlrm":
        rec = result["rec_per_s"]
        return f"{text} | rec_per_s={f'{rec:.0f}' if rec else 'N/A'}"
    if result["backend"] == "diffusion":
        tflops = result["hmean_tflops"]
        samples = result["hmean_samples_per_gpu"]
        return (
            f"{text} | tflops={f'{tflops:.2f}' if tflops else 'N/A'} | "
            f"samples_per_gpu={f'{samples:.3f}' if samples else 'N/A'}"
        )
    if result["num_iterations"] == 0:
        return text + " | no iteration metrics found"
    if result["backend"] == "automodel":
        samples = result["hmean_samples_per_gpu"]
        return (
            f"{text} | warmup={result['warmup_steps']} | "
            f"hmean_samples_per_gpu={f'{samples:.3f}' if samples else 'N/A'}"
        )
    if result["throughput_note"]:
        samples = result["hmean_samples_per_gpu"]
        nominal = result["hmean_nominal_tflops"]
        return (
            f"{text} | warmup={result['warmup_steps']} | "
            f"hmean_nominal_tflops={f'{nominal:.2f}' if nominal else 'N/A'} | "
            f"hmean_samples_per_gpu={f'{samples:.3f}' if samples else 'N/A'}"
        )
    tflops = result["hmean_tflops"]
    tps = result["hmean_tps_per_gpu"]
    return (
        f"{text} | warmup={result['warmup_steps']} | "
        f"hmean_tflops={f'{tflops:.2f}' if tflops else 'N/A'} | "
        f"hmean_tps={f'{tps:.2f}' if tps else 'N/A'}"
    )


VERDICT_FIELDS = ("status", "failure_reason", "failed_at", "from_traceback", "failure_detail")
# Not a tab: bash's read merges consecutive tabs, so an empty field would vanish.
VERDICT_SEPARATOR = "\x1f"


def print_verdict(log_path: str) -> int:
    """One run log's VERDICT_FIELDS on one line, for the batch runners.
    ``from_traceback`` is "yes" when the detail is the exception that stopped
    the run, as a traceback shows it, rather than a line found elsewhere."""
    rows = parse_log(log_path)
    if not rows:
        return 3
    row = dict(rows[0])
    lines = _read_lines(log_path)
    rank_output = failure.failing_rank_output(lines)
    sources = [run_output_lines(lines)] + (
        [rank_output["lines"]] if rank_output and rank_output["lines"] else []
    )
    details = {failure.fatal_exception_detail(source) for source in sources} - {None}
    row["from_traceback"] = "yes" if row.get("failure_detail") in details else ""
    values = (str(row.get(field) or "") for field in VERDICT_FIELDS)
    print(VERDICT_SEPARATOR.join(" ".join(value.split()) for value in values))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract benchmarking results from Primus training log files."
    )
    parser.add_argument("input_dir", nargs="?", help="Directory containing .txt / .log log files")
    parser.add_argument("--quiet", action="store_true", help="Print only the totals and the output paths.")
    parser.add_argument(
        "--verdict",
        metavar="LOG",
        help="Print one run log's status, failure_reason, failed_at and failure_detail, "
        "separated by \\x1f, and write nothing.",
    )
    args = parser.parse_args()
    if args.verdict:
        return print_verdict(args.verdict)
    if not args.input_dir:
        parser.error("input_dir is required")

    input_dir = os.path.abspath(args.input_dir)
    if not os.path.isdir(input_dir):
        print(f"Error: {input_dir} is not a directory")
        return 1

    log_files = sorted(
        glob.glob(os.path.join(input_dir, "*.txt")) + glob.glob(os.path.join(input_dir, "*.log"))
    )
    # Exit codes: 0 written, 1 a log could not be parsed (results are still
    # written for the others), 3 no run logs here yet. 2 is left to Python
    # and argparse, so the batch runners can tell these apart.
    if not log_files:
        print(f"No .txt or .log files found in {input_dir}")
        return 3

    results = []
    errors = 0
    for fpath in log_files:
        fname = os.path.basename(fpath)
        try:
            rows = parse_log(fpath)
        except Exception as e:
            errors += 1
            print(f"Processing: {fname}\n  -> Error: {e}")
            continue
        if rows:
            results.extend(rows)
            if not args.quiet:
                print(f"Processing: {fname}")
                for row in rows:
                    print(f"  -> {_describe(row)}")
        elif not args.quiet:
            print(f"Processing: {fname}\n  -> Skipped (not a Primus run log)")

    if not results:
        print("No results extracted.")
        return 1 if errors else 3

    csv_path, json_path = write_outputs(results, input_dir)
    counts: dict[str, int] = {}
    for r in results:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    totals = ", ".join(f"{n} {status}" for status, n in sorted(counts.items()))
    print(f"Extracted {len(results)} runs ({totals}) from {len(log_files)} files.")
    print(f"Results written to: {csv_path}")
    print(f"                    {json_path}")
    if errors:
        print(f"{errors} log(s) could not be parsed and are missing from the results.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
