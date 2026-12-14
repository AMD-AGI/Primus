###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Tests for the shared AutoModel [TRAIN]/[PERF] log parser.

The behaviour that matters most here is degradation: a run that emits no
samples/s, no [PERF] line, or non-finite values must produce a missing number
rather than a crash or a wrong one.

Every number in the fixtures below is an invented round placeholder, chosen so
it cannot be mistaken for a measurement. These tests exercise parsing and
arithmetic; no observed throughput, step time or memory figure belongs here.
"""

import pytest

from primus.tools.metrics import automodel_log as al

# Placeholder throughput: 10 samples/s/GPU across 8 GPUs at a flat 2s step.
# Round by construction -- no run produces these.
TRAIN_LINE = (
    "[TRAIN] step={step} epoch=0 loss=0.500000 avg_loss=0.500000 lr=1.000e-04 "
    "grad_norm=0.500 step_time=2.000s samples_per_sec=80.00 "
    "samples_per_sec_per_gpu=10.00 mem=11.11GB"
)


def _log(tmp_path, lines, name="rank-0.log"):
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def test_parses_a_train_line_into_the_shared_record_shape():
    record = al.parse_line(TRAIN_LINE.format(step=7))
    assert record["step"] == 7
    assert record["step_time_s"] == pytest.approx(2.0)
    assert record["samples_gpu"] == pytest.approx(10.0)
    assert record["mem_gb"] == pytest.approx(11.11)
    assert record["nonfinite"] == []
    # Kept None so an AutoModel record has the same shape as every other
    # backend's; TFLOP/s is derived later, from the [PERF] line.
    assert record["tflops_gpu"] is None
    assert record["tokens_gpu"] is None


def test_tolerates_the_ansi_colour_codes_real_logs_carry():
    record = al.parse_line("\x1b[32m" + TRAIN_LINE.format(step=3) + "\x1b[0m")
    assert record is not None and record["step"] == 3


def test_a_line_without_the_train_marker_is_not_a_record():
    assert al.parse_line("INFO some other line loss=0.5") is None


def test_flags_non_finite_values_rather_than_dropping_the_line():
    """A diverged run exits 0 and still prints throughput.

    The pattern this replaced could not match nan at all, which made a diverged
    run look like one that simply logged nothing.
    """
    line = TRAIN_LINE.format(step=4).replace("loss=0.500000", "loss=nan")
    record = al.parse_line(line)
    assert record is not None
    assert record["nonfinite"] == ["loss=nan"]


def test_deduplicates_repeated_steps_and_orders_by_step(tmp_path):
    path = _log(
        tmp_path,
        [TRAIN_LINE.format(step=2), TRAIN_LINE.format(step=1), TRAIN_LINE.format(step=2)],
    )
    records, nonfinite = al.parse_log_file(path)
    assert [record["step"] for record in records] == [1, 2]
    assert nonfinite == []


def test_offset_skips_what_an_earlier_run_left_behind(tmp_path):
    first = TRAIN_LINE.format(step=1) + "\n"
    path = _log(tmp_path, [TRAIN_LINE.format(step=1), TRAIN_LINE.format(step=2)])
    records, _ = al.parse_log_file(path, offset=len(first.encode()))
    assert [record["step"] for record in records] == [2]


def test_too_few_records_to_average_returns_none_rather_than_a_number():
    records = [al.parse_line(TRAIN_LINE.format(step=i)) for i in range(3)]
    assert al.compute_averages(records) is None


def test_averages_drop_the_warmup_windows():
    records = [al.parse_line(TRAIN_LINE.format(step=i)) for i in range(8)]
    stats = al.compute_averages(records)
    assert stats["count"] == 8 - al.WARMUP_SKIP
    assert stats["stride"] == 1
    assert stats["step_time_ms"] == pytest.approx(2000.0)
    assert stats["samples_gpu"] == pytest.approx(10.0)


def test_tflops_is_absent_unless_a_per_sample_count_is_supplied():
    records = [al.parse_line(TRAIN_LINE.format(step=i)) for i in range(8)]
    assert al.compute_averages(records)["tflops_gpu"] is None

    stats = al.compute_averages(records, tflops_per_sample=100.0)
    assert stats["tflops_gpu"] == pytest.approx(10.0 * 100.0)


def test_reads_the_per_sample_count_off_the_perf_line(tmp_path):
    path = _log(
        tmp_path,
        [
            "[PERF] model_tflops_per_sample=1234.56 tflops_convention=model_flops",
            TRAIN_LINE.format(step=1),
        ],
    )
    assert al.find_tflops_per_sample(path) == pytest.approx(1234.56)


def test_a_log_with_no_perf_line_degrades_to_none(tmp_path):
    path = _log(tmp_path, [TRAIN_LINE.format(step=1)])
    assert al.find_tflops_per_sample(path) is None


def test_a_missing_log_degrades_to_none_rather_than_raising(tmp_path):
    assert al.find_tflops_per_sample(str(tmp_path / "nope.log")) is None


def test_a_run_emitting_no_train_lines_at_all_degrades(tmp_path):
    path = _log(tmp_path, ["INFO starting", "INFO done"])
    records, nonfinite = al.parse_log_file(path)
    assert records == [] and nonfinite == []
    assert al.compute_averages(records) is None


# --- [PERF] line: one format, written and read through the same module ---------------


def _perf(value):
    return f"2026-01-01 00:00:00 rank-0 INFO {al.format_perf_line(value)}"


@pytest.mark.parametrize("value", [1234.56, 0.00123, 1.2e5])
def test_perf_line_round_trips_small_and_large_values(tmp_path, value):
    path = _log(tmp_path, [_perf(value), TRAIN_LINE.format(step=1)])
    assert al.find_tflops_per_sample(path) == pytest.approx(value, rel=1e-5)


def test_perf_line_carries_the_convention_tag():
    line = al.format_perf_line(12.5)
    assert line.startswith(al.PERF_LINE_PREFIX)
    assert f"{al.TFLOPS_CONVENTION_TAG}={al.TFLOPS_CONVENTION_MODEL}" in line


def test_perf_reader_honours_the_offset_and_takes_the_last_line(tmp_path):
    earlier = _perf(100.0)
    path = _log(tmp_path, [earlier, TRAIN_LINE.format(step=1), _perf(5.0), _perf(7.0)])
    assert al.find_tflops_per_sample(path) == pytest.approx(7.0)
    offset = len((earlier + "\n").encode())
    assert al.find_tflops_per_sample(path, offset=offset) == pytest.approx(7.0)
    only_first = _log(tmp_path, [earlier, TRAIN_LINE.format(step=1)], name="first.log")
    assert al.find_tflops_per_sample(only_first, offset=offset) is None


@pytest.mark.parametrize("raw", ["0", "0.00", "nan", "inf", "-3"])
def test_perf_reader_rejects_non_positive_and_non_finite_counts(tmp_path, raw):
    path = _log(tmp_path, [f"[PERF] model_tflops_per_sample={raw} tflops_convention=model_flops"])
    assert al.find_tflops_per_sample(path) is None


# --- records and summaries -------------------------------------------------------------


def test_a_relogged_step_keeps_the_latest_window(tmp_path):
    stale = TRAIN_LINE.format(step=2).replace("samples_per_sec_per_gpu=10.00", "samples_per_sec_per_gpu=1.00")
    path = _log(tmp_path, [stale, TRAIN_LINE.format(step=1), TRAIN_LINE.format(step=2)])
    records, _ = al.parse_log_file(path)
    assert [r["samples_gpu"] for r in records] == [pytest.approx(10.0), pytest.approx(10.0)]


def test_a_stalled_or_broken_window_withholds_throughput_and_tflops():
    records = [al.parse_line(TRAIN_LINE.format(step=i)) for i in range(8)]
    records[6]["samples_gpu"] = 0.0
    stats = al.compute_averages(records, tflops_per_sample=100.0)
    assert stats["samples_gpu"] is None and stats["tflops_gpu"] is None

    records[6]["samples_gpu"] = float("inf")
    assert al.compute_averages(records, tflops_per_sample=100.0)["samples_gpu"] is None


def test_summary_flags_non_finite_loss_and_averages_the_finite_ones():
    records = [al.parse_line(TRAIN_LINE.format(step=i)) for i in range(8)]
    records[7] = al.parse_line(TRAIN_LINE.format(step=7).replace("loss=0.500000", "loss=nan"))
    stats = al.compute_averages(records)
    assert stats["nonfinite"] is True
    assert stats["loss"] == pytest.approx(0.5)


def test_summary_memory_is_the_peak_and_stride_the_median_gap():
    steps = [0, 2, 4, 6, 8, 10, 12, 14, 20]
    records = [al.parse_line(TRAIN_LINE.format(step=s)) for s in steps]
    records[-2]["mem_gb"] = 22.22
    stats = al.compute_averages(records)
    assert stats["mem_gb"] == pytest.approx(22.22)
    assert stats["stride"] == 2


def test_canonical_metrics_maps_a_summary_and_omits_missing_values():
    from primus.tools.metrics import schema

    records = [al.parse_line(TRAIN_LINE.format(step=i)) for i in range(8)]
    assert schema.canonical_metrics("automodel", al.compute_averages(records)) == {
        schema.PERF_ITERATION_TIME_MS: pytest.approx(2000.0),
        schema.PERF_SAMPLES_PER_SEC_PER_GPU: pytest.approx(10.0),
        schema.PERF_MAX_MEMORY_ALLOCATED_GB: pytest.approx(11.11),
    }
    with_tflops = schema.canonical_metrics("automodel", al.compute_averages(records, tflops_per_sample=3.0))
    assert with_tflops[schema.PERF_THROUGHPUT_TFLOPS_PER_GPU] == pytest.approx(30.0)


def test_canonical_metrics_maps_a_single_record_including_step_time():
    from primus.tools.metrics import schema

    got = schema.canonical_metrics("automodel", al.parse_line(TRAIN_LINE.format(step=3)))
    assert got[schema.PERF_ITERATION_TIME_MS] == pytest.approx(2000.0)
    assert schema.PERF_THROUGHPUT_TFLOPS_PER_GPU not in got
    assert schema.canonical_metrics("unknown-backend", {"x": 1}) == {}
    assert schema.canonical_metrics("automodel", None) == {}


def test_series_name_derives_every_perf_metric():
    """Every canonical perf/* name has a train/* twin, and they never collide.

    Derived rather than listed twice, so a metric added to the schema gets its
    series name for free. Asserted over EVERY PERF_* constant, not just the ones
    a backend happens to publish today.
    """
    from primus.tools.metrics import schema

    perf_names = [
        getattr(schema, n) for n in dir(schema) if n.startswith("PERF_") and n not in ("PERF_PREFIX",)
    ]
    perf_names = [n for n in perf_names if isinstance(n, str) and n.startswith(schema.PERF_PREFIX)]
    assert perf_names, "no canonical perf/* names found"

    series = {schema.series_name(n) for n in perf_names}
    # Same leaf, different namespace, and no key is ever written by both paths.
    assert all(s.startswith(schema.SERIES_PREFIX) for s in series)
    assert series.isdisjoint(set(perf_names))
    assert len(series) == len(perf_names)  # the mapping is one-to-one
    for name in perf_names:
        assert schema.series_name(name).split("/", 1)[1] == name.split("/", 1)[1]


def test_series_name_rejects_a_non_canonical_name():
    """A silent passthrough would let a train/* key be minted from anything."""
    from primus.tools.metrics import schema

    for bad in ("iteration_time_ms", "train/iteration_time_ms", "mem/allocated_gb", ""):
        with pytest.raises(ValueError):
            schema.series_name(bad)
