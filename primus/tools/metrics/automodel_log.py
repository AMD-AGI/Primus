###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Parser for the AutoModel diffusion recipe's ``[TRAIN]`` lines and Primus's ``[PERF]`` line.

Meant as the one implementation for every reader of an AutoModel diffusion log:
the release benchmark suite (``tools/auto_benchmark``), the ``tools/perf``
catalog, MAD's extractor and Constellation's QA parser. Moving those over is
follow-up work; this module is standard-library only so each of them can load it
from a Primus checkout or install without importing torch or the ``primus``
package.

The ``[TRAIN]`` line is emitted by ``nemo_automodel/recipes/diffusion/train.py``
as one ``logging.info`` call::

    "[TRAIN] step=%s epoch=%s loss=%.6f avg_loss=%.6f lr=%.3e grad_norm=%.3f "
    "step_time=%.3fs samples_per_sec=%.2f samples_per_sec_per_gpu=%.2f mem=%.2fGB"

rendering, after the logger's own timestamp/level prefix, as::

    [TRAIN] step=10 epoch=0 loss=0.512345 avg_loss=0.523456 lr=1.000e-04
    grad_norm=0.523 step_time=1.234s samples_per_sec=25.93
    samples_per_sec_per_gpu=3.24 mem=42.15GB

Unlike Megatron this backend logs no TFLOP/s and no tokens/s, and only the main
process logs at all. Primus adds the missing FLOP figure on one ``[PERF]`` line at
train-loop entry (``AutoModelPretrainTrainer.train()``), formatted by
:func:`format_perf_line` and read back by :func:`find_tflops_per_sample`.

Each record is one logging *window*, not one step: the recipe logs every
``log_every`` steps and the throughput fields are averages over the window since
the previous line. ``WARMUP_SKIP`` therefore counts windows, not steps.

**Precision floor.** ``samples_per_sec_per_gpu`` is logged at ``%.2f``, so the
value carries an absolute quantisation of +/-0.005 and a relative error of
``0.005 / value``, which grows as throughput falls: at 0.40 samples/s/GPU it is
1.25%, at 0.10 it is 5%. Work it out for the run in hand rather than assuming.

This is deliberately NOT corrected here. These functions report the recipe's own
number, so the summary and the training log cannot disagree about what a run did;
deriving throughput from ``step_time`` instead would print a figure that appears
nowhere in the log. The consequence is that a published TFLOP/s can understate a
low-throughput run, and the floor bounds how tight a regression threshold built on
this number can be. State the floor wherever the number is published.
"""

import math
import re
from statistics import mean, median

WARMUP_SKIP = 5

# The run-start line carrying the per-sample model FLOP count. Defined here, in the
# module every log reader loads, so the writer (AutoModelPretrainTrainer.train(),
# through format_perf_line) and the reader (find_tflops_per_sample) share one
# spelling. primus.tools.metrics.schema re-exports these.
PERF_LINE_PREFIX = "[PERF]"
PERF_TFLOPS_PER_SAMPLE_KEY = "model_tflops_per_sample"
# A TFLOP/s figure is meaningless without its convention: model FLOPs (1 forward +
# 2 backward, no recompute term) and hardware FLOPs differ under activation
# checkpointing. Published as a tag beside the number.
TFLOPS_CONVENTION_TAG = "tflops_convention"
TFLOPS_CONVENTION_MODEL = "model_flops"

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

PERF_LINE = re.compile(
    rf"{re.escape(PERF_LINE_PREFIX)}.*?{re.escape(PERF_TFLOPS_PER_SAMPLE_KEY)}=(?P<tflops>{NUM})(?![\w.])",
    re.IGNORECASE,
)


def format_perf_line(tflops_per_sample):
    """The ``[PERF]`` line for a per-sample model TFLOP count.

    ``%.6g`` keeps six significant digits at any scale, so a small model's count is
    not rounded to zero and a large one is not truncated.
    """
    return (
        f"{PERF_LINE_PREFIX} {PERF_TFLOPS_PER_SAMPLE_KEY}={tflops_per_sample:.6g} "
        f"{TFLOPS_CONVENTION_TAG}={TFLOPS_CONVENTION_MODEL}"
    )


def strip_ansi(text):
    return ANSI_ESCAPE_REGEX.sub("", text)


def find_tflops_per_sample(path, offset=0):
    """The run's per-sample model TFLOP, or None when the log carries no usable [PERF] line.

    ``offset`` is a byte position to start from, as in :func:`parse_log_file`, so a
    log appended to by several runs is read only from the current run. The LAST
    ``[PERF]`` line after the offset wins. A value that is not a positive finite
    number reports None rather than a TFLOP/s of zero or infinity.

    None is the normal case for an architecture with no FLOPs formula, a non-synthetic
    dataloader, and any run predating the line, so callers must degrade rather than fail.
    """
    value = None
    try:
        with open(path, "rb") as handle:
            handle.seek(offset)
            for raw in handle:
                text = raw.decode("utf-8", errors="replace")
                if PERF_LINE_PREFIX not in text:
                    continue
                match = PERF_LINE.search(strip_ansi(text))
                if match:
                    value = to_float(match.group("tflops"))
    except OSError:
        return None
    if value is None or not math.isfinite(value) or value <= 0:
        return None
    return value


def to_float(num_str):
    """Parse one logged number, tolerating thousands separators and nan/inf."""
    return float(num_str.replace(",", ""))


def parse_line(text):
    """One ``[TRAIN]`` line as a record, or None when the line is not one.

    ``nonfinite`` lists the fields that came through as nan/inf, so a caller can
    reject the record or flag the whole run as diverged without re-reading the raw
    strings.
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
    step_time_s = to_float(match.group("step_time"))

    return {
        "step": int(match.group("step")),
        "epoch": int(match.group("epoch")),
        "loss": loss,
        "avg_loss": to_float(match.group("avg_loss")),
        "lr": to_float(match.group("lr")),
        "grad_norm": grad,
        "step_time_s": step_time_s,
        # Same quantity in the unit the canonical perf/iteration_time_ms metric uses,
        # so a single record maps through schema.canonical_metrics like a summary does.
        "step_time_ms": step_time_s * 1000.0,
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

    Records are de-duplicated by step, keeping the LAST occurrence (a resumed run
    that re-logs a step supersedes the earlier window), and returned in step order.
    ``nonfinite`` is a flat list of human-readable notes, one per offending field
    of the kept records.
    """
    records_by_step = {}

    with open(path, "rb") as handle:
        handle.seek(offset)
        for raw in handle:
            record = parse_line(raw.decode("utf-8", errors="replace"))
            if record is not None:
                records_by_step[record["step"]] = record

    records = [records_by_step[step] for step in sorted(records_by_step)]
    nonfinite = [f"step {record['step']} {note}" for record in records for note in record["nonfinite"]]
    return records, nonfinite


def compute_averages(records, warmup_skip=WARMUP_SKIP, tflops_per_sample=None):
    """Summary statistics over the records, or None when there are too few.

    ``warmup_skip`` counts logging windows, not steps (see ``stride``).
    Throughput is a harmonic mean over windows and is None -- and so is TFLOP/s --
    when any post-warmup window's value is non-finite or not positive: a stalled or
    broken window is not silently dropped from the mean. ``loss`` averages the
    finite windows and ``nonfinite`` says whether any window's loss or grad norm was
    nan/inf. ``mem_gb`` is the run's peak (max over the windows' peaks).

    ``tflops_per_sample`` turns samples/s into TFLOP/s per GPU. It is optional and
    defaults to None: a run whose per-sample FLOPs count is unknown reports no
    TFLOP/s rather than a wrong one.
    """
    if len(records) <= warmup_skip:
        return None

    records = records[warmup_skip:]
    steps = [record["step"] for record in records]
    gaps = [later - earlier for earlier, later in zip(steps, steps[1:])]
    samples_gpu = harmonic_mean([record["samples_gpu"] for record in records])
    finite_losses = [record["loss"] for record in records if math.isfinite(record["loss"])]

    return {
        "count": len(records),
        # Step gap between consecutive log windows (the recipe's log_every); the median,
        # so one irregular gap does not misreport it.
        "stride": int(median(gaps)) if gaps else None,
        "step_time_ms": mean(record["step_time_s"] for record in records) * 1000.0,
        "samples_gpu": samples_gpu,
        "samples": harmonic_mean([record["samples"] for record in records]),
        "mem_gb": max(record["mem_gb"] for record in records),
        "loss": mean(finite_losses) if finite_losses else None,
        "nonfinite": any(record["nonfinite"] for record in records),
        "tflops_gpu": (
            samples_gpu * tflops_per_sample
            if tflops_per_sample is not None and samples_gpu is not None
            else None
        ),
        "tokens_gpu": None,
    }


def harmonic_mean(values):
    """Harmonic mean, or None when there are no values or any is missing, non-finite or not positive."""
    if not values or any(value is None or not math.isfinite(value) or value <= 0 for value in values):
        return None
    return len(values) / sum(1.0 / value for value in values)
