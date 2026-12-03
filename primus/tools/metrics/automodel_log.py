###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""The one parser for the AutoModel diffusion recipe's ``[TRAIN]`` lines.

Three consumers read these lines: the MLflow run summary
(``primus/backends/automodel/patches/mlflow_patches.py``), the release
benchmark suite (``tools/auto_benchmark/metrics.py``) and MAD's extractor,
which imports this module from an installed Primus. They previously had two
regexes between them that disagreed about non-finite values; this module is the
single implementation they now share.

The line is emitted by ``nemo_automodel/recipes/diffusion/train.py`` as one
``logging.info`` call::

    "[TRAIN] step=%s epoch=%s loss=%.6f avg_loss=%.6f lr=%.3e grad_norm=%.3f "
    "step_time=%.3fs samples_per_sec=%.2f samples_per_sec_per_gpu=%.2f mem=%.2fGB"

rendering, after the logger's own timestamp/level prefix, as::

    [TRAIN] step=10 epoch=0 loss=0.512345 avg_loss=0.523456 lr=1.000e-04
    grad_norm=0.523 step_time=1.234s samples_per_sec=25.93
    samples_per_sec_per_gpu=3.24 mem=42.15GB

Unlike Megatron this backend logs no TFLOP/s and no tokens/s, and only the main
process logs at all.

Each record is one logging *window*, not one step: the recipe logs every
``log_every`` steps and the throughput fields are averages over the window since
the previous line.

**Precision floor, and it is not small.** ``samples_per_sec_per_gpu`` is logged
at ``%.2f``, so the value carries an absolute quantisation of +/-0.005 and a
RELATIVE error of ``0.005 / value`` -- which grows without bound as throughput
falls. Work it out for the run in hand rather than assuming:

====================================  ==============  ================
Workload                              samples/s/GPU   relative error
====================================  ==============  ================
Wan 14B, 9,360-token clips                     0.375            ~1.3%
Wan 14B, 37,440-token clips                   0.0947            ~5.3%
====================================  ==============  ================

Measured on a real 8-GPU MI355X run at the 37,440 shape: the logged 0.09
against 0.0947 derived from ``step_time``, i.e. the reported TFLOP/s came out
**5.0% low** (556.57 against 585.9).

This is deliberately NOT corrected here. These functions report the recipe's
own number so that the MLflow summary, the release-benchmark table and the
training log cannot disagree about what a run did; deriving throughput from
``step_time`` instead would be more accurate but would print a figure that
appears nowhere in the log. The consequence is that a published TFLOP/s
UNDERSTATES a low-throughput run, which is the safe direction, and it bounds
how tight a regression threshold built on this number can be. State the floor
wherever the number is published.
"""

import math
import re
from statistics import mean

WARMUP_SKIP = 5

ANSI_ESCAPE_REGEX = re.compile(r"\x1b\[[0-9;]*m")

# Admits nan/inf: the loss and grad-norm fields render as "nan"/"inf" on a
# diverged run. A pattern that cannot match them makes a diverged run look like
# a run that simply logged nothing, which is how such a run gets reported as a
# valid result -- it exits 0 and still prints throughput.
NUM = r"[-+]?(?:nan|inf|[\d,]+(?:\.\d+)?(?:[eE][-+]?\d+)?)"

# Separated by `.*?` rather than fixed whitespace on purpose: an upstream
# reordering or an inserted field then costs one group rather than silently
# matching nothing at all. The [TRAIN] marker is required so the pattern cannot
# latch onto some other line that happens to carry a `loss=`.
STEP_LINE = re.compile(
    r"\[TRAIN\].*?step=(?P<step>\d+).*?"
    r"epoch=(?P<epoch>\d+).*?"
    rf"loss=(?P<loss>{NUM}).*?"
    rf"avg_loss=(?P<avg_loss>{NUM}).*?"
    rf"lr=(?P<lr>{NUM}).*?"
    rf"grad_norm=(?P<grad>{NUM}).*?"
    rf"step_time=(?P<step_time>{NUM})s.*?"
    rf"samples_per_sec=(?P<samples>{NUM}).*?"
    rf"samples_per_sec_per_gpu=(?P<samples_gpu>{NUM}).*?"
    rf"mem=(?P<mem>{NUM})GB",
    re.IGNORECASE,
)


# Provenance line emitted once at run start by the Primus MLflow patch, which
# is where the per-sample FLOPs count is computed -- it has the live model
# config and the resolved dataloader geometry, and the release suite has
# neither. Reading the answer back out of the log keeps the arithmetic to one
# implementation rather than two working from different inputs.
PERF_LINE = re.compile(r"\[PERF\].*?model_tflops_per_sample=(?P<tflops>[\d.]+)")


def strip_ansi(text):
    return ANSI_ESCAPE_REGEX.sub("", text)


def find_tflops_per_sample(path):
    """The run's per-sample model TFLOP, or None when the log carries no [PERF] line.

    None is the normal case for an architecture with no FLOPs formula and for
    any run predating the provenance line, so callers must degrade rather than
    fail.
    """
    try:
        with open(path, "rb") as handle:
            for raw in handle:
                text = raw.decode("utf-8", errors="replace")
                if "[PERF]" not in text:
                    continue
                match = PERF_LINE.search(strip_ansi(text))
                if match:
                    return float(match.group("tflops"))
    except OSError:
        return None
    return None


def to_float(num_str):
    """Parse one logged number, tolerating thousands separators and nan/inf."""
    return float(num_str.replace(",", ""))


def parse_line(text):
    """One ``[TRAIN]`` line as a record, or None when the line is not one.

    ``nonfinite`` lists the fields that came through as nan/inf, so a caller can
    reject the record (the MLflow summary) or flag the whole run as diverged
    (the release suite) without re-reading the raw strings.
    """
    plain = strip_ansi(text)
    if "[TRAIN]" not in plain:
        return None

    match = STEP_LINE.search(plain)
    if not match:
        return None

    loss = to_float(match.group("loss"))
    grad = to_float(match.group("grad"))
    nonfinite = [
        f"{field}={match.group(group)}"
        for field, group, value in (("loss", "loss", loss), ("grad", "grad", grad))
        if not math.isfinite(value)
    ]

    return {
        "step": int(match.group("step")),
        "epoch": int(match.group("epoch")),
        "loss": loss,
        # Carried for the live per-step series in the MLflow patch; the release
        # suite's averages do not use them.
        "avg_loss": to_float(match.group("avg_loss")),
        "lr": to_float(match.group("lr")),
        "grad_norm": grad,
        "step_time_s": to_float(match.group("step_time")),
        "samples": to_float(match.group("samples")),
        "samples_gpu": to_float(match.group("samples_gpu")),
        "mem_gb": to_float(match.group("mem")),
        # This recipe logs neither. Kept so an AutoModel record has the same
        # shape as every other backend's for downstream consumers.
        "tflops_gpu": None,
        "tokens_gpu": None,
        "nonfinite": nonfinite,
    }


def parse_log_file(path, offset=0):
    """Parse one log file. Returns ``(records, nonfinite)``.

    ``offset`` is a byte position to start from, so a caller can read only what
    the current run appended rather than what an earlier run left behind. The
    file is opened in binary for that reason: seeking a text stream to an
    arbitrary byte is undefined.

    Records are de-duplicated by step and returned in step order. ``nonfinite``
    is a flat list of human-readable notes, one per offending field.
    """
    records_by_step = {}
    nonfinite = []

    with open(path, "rb") as handle:
        handle.seek(offset)
        for raw in handle:
            record = parse_line(raw.decode("utf-8", errors="replace"))
            if record is None:
                continue

            step = record["step"]
            if step in records_by_step:
                continue

            for note in record["nonfinite"]:
                nonfinite.append(f"step {step} {note}")
            records_by_step[step] = record

    return [records_by_step[step] for step in sorted(records_by_step)], nonfinite


def compute_averages(records, warmup_skip=WARMUP_SKIP, tflops_per_sample=None):
    """Summary statistics over the records, or None when there are too few.

    ``tflops_per_sample`` turns the recipe's samples/s into TFLOP/s per GPU. It
    is optional and defaults to None: a run whose per-sample FLOPs count is
    unknown reports no TFLOP/s rather than a wrong one.
    """
    if len(records) <= warmup_skip:
        return None

    records = records[warmup_skip:]
    steps = [record["step"] for record in records]
    samples_gpu = harmonic_mean([record["samples_gpu"] for record in records])

    return {
        "count": len(records),
        # Step gap between consecutive log windows (the recipe's log_every).
        # Reported because warmup_skip drops five *windows*, i.e. 5 x stride steps.
        "stride": steps[1] - steps[0] if len(steps) > 1 else None,
        "step_time_ms": mean(record["step_time_s"] for record in records) * 1000.0,
        "samples_gpu": samples_gpu,
        "samples": harmonic_mean([record["samples"] for record in records]),
        "mem_gb": mean(record["mem_gb"] for record in records),
        "loss": mean(record["loss"] for record in records),
        "tflops_gpu": (
            samples_gpu * tflops_per_sample
            if tflops_per_sample is not None and samples_gpu is not None
            else None
        ),
        "tokens_gpu": None,
    }


def harmonic_mean(values):
    positive = [value for value in values if value is not None and value > 0]
    if not positive:
        return None
    return len(positive) / sum(1.0 / value for value in positive)
