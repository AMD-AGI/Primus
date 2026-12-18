###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The golden-value helper (``e2e/golden.py``) on temporary files: tolerance decision (exact / band / floor / cap),
the file format, the comparison, the failure text and the regeneration loop. CPU, no model, no GPU."""

import json
import math
from pathlib import Path

import pytest

from tests.integration_tests.backends.diffusion.diffusers.e2e import golden as g

HEADER = {"case": "x", "torch": "2.1", "primus_turbo_commit": "abc", "gcn_arch": "gfx950"}
CASE = "g1_flux_tiny"


def trace(loss=1.0, grad_norm=2.0, steps=3):
    """A run: loss and grad_norm vary with the step so the steps are distinguishable."""
    return {s: {"loss": loss + 0.1 * s, "grad_norm": grad_norm + 0.01 * s} for s in range(1, steps + 1)}


def scaled(base, factor, step=None, metric="loss"):
    """``base`` with ``metric`` of ``step`` (every step when None) multiplied by ``factor``."""
    out = {s: dict(m) for s, m in base.items()}
    for s in out if step is None else [step]:
        out[s][metric] *= factor
    return out


def spread_repeats(base, rel, step=1, metric="loss"):
    """Five repeats of ``base``: the metric of ``step`` is ``base`` x (1 + k x rel / 4) for k = -2..2, so max - min is
    ``rel`` x the median (which is ``base``)."""
    return [scaled(base, 1 + k * rel / 4, step, metric) for k in (-2, -1, 0, 1, 2)]


# ---------------------------------------------------------------------------------------- decide
def test_all_repeats_bit_equal_is_exact():
    base = trace()
    golden = g.decide(CASE, HEADER, [dict(base) for _ in range(5)])
    assert golden.mode == "exact"
    assert golden.steps == base and golden.rtol == {}
    assert golden.tolerance(1, "loss") == 0.0


def test_one_ulp_of_one_value_makes_a_band():
    base = trace()
    other = scaled(base, 1.0)
    other[2]["grad_norm"] = math.nextafter(other[2]["grad_norm"], math.inf)
    golden = g.decide(CASE, HEADER, [base, base, other, base, base])
    assert golden.mode == "band"


def test_band_value_is_the_median_and_the_tolerance_twice_the_relative_spread():
    base = trace()
    golden = g.decide(CASE, HEADER, spread_repeats(base, 4e-3))
    assert golden.mode == "band"
    assert golden.steps[1]["loss"] == pytest.approx(base[1]["loss"], rel=1e-12)
    assert golden.rtol[1]["loss"] == pytest.approx(2 * 4e-3, rel=1e-6)


def test_tolerance_floor_is_1e_6_for_bit_equal_steps_and_tiny_spreads():
    base = trace()
    golden = g.decide(CASE, HEADER, spread_repeats(base, 1e-9))
    assert golden.rtol[1]["loss"] == g.FLOOR_RTOL == 1e-6  # a spread of 1e-9 would give 2e-9
    assert (
        golden.rtol[2]["loss"] == 1e-6 and golden.rtol[3]["grad_norm"] == 1e-6
    )  # bit-equal steps get the floor


def test_a_spread_below_the_cap_is_golden_able_and_above_it_is_not():
    base = trace()
    assert g.decide(CASE, HEADER, spread_repeats(base, 0.9e-2)).rtol[1]["loss"] == pytest.approx(
        1.8e-2, rel=1e-6
    )
    with pytest.raises(g.NotGoldenable) as exc:
        g.decide(CASE, HEADER, spread_repeats(base, 1.5e-2))
    msg = str(exc.value)
    assert "not golden-able" in msg and "step 1 loss" in msg and f"{g.CAP_RTOL:g}" in msg


def test_not_goldenable_counts_the_values_that_are_too_wide():
    base = trace()
    wide = [
        scaled(base, 1 + 0.05 * (i - 2)) for i in range(5)
    ]  # every step's loss spreads over a range of 0.2 of its median
    with pytest.raises(g.NotGoldenable, match=r"3 step/metric values need a tolerance above the cap"):
        g.decide(CASE, HEADER, wide)


def test_decide_needs_two_repeats_with_the_same_steps():
    with pytest.raises(ValueError, match="at least 2"):
        g.decide(CASE, HEADER, [trace()])
    with pytest.raises(ValueError, match="repeat 1 has steps"):
        g.decide(CASE, HEADER, [trace(steps=3), trace(steps=2)])


# ---------------------------------------------------------------------------------------- compare
def test_exact_mode_accepts_equal_and_rejects_one_ulp_and_nan():
    base = trace()
    golden = g.decide(CASE, HEADER, [base, base])
    assert g.compare(base, golden) == []
    bumped = scaled(base, 1.0)
    bumped[2]["loss"] = math.nextafter(bumped[2]["loss"], math.inf)
    [m] = g.compare(bumped, golden)
    assert (m.step, m.metric) == (2, "loss") and m.rtol == 0.0 and "allowed exact" in m.line()
    nan = scaled(base, 1.0)
    nan[3]["grad_norm"] = math.nan
    [m] = g.compare(nan, golden)
    assert (m.step, m.metric) == (3, "grad_norm")


def test_band_mode_accepts_inside_and_rejects_outside_the_tolerance():
    base = trace()
    golden = g.decide(CASE, HEADER, spread_repeats(base, 4e-3))  # rtol 8e-3 at step 1 loss
    assert g.compare(scaled(base, 1 + 7e-3, 1), golden) == []
    assert g.compare(scaled(base, 1 - 7e-3, 1), golden) == []
    [m] = g.compare(scaled(base, 1 + 9e-3, 1), golden)
    assert (m.step, m.metric) == (1, "loss") and "rtol 0.008" in m.line()
    # the other steps are bit-equal in the repeats: only the 1e-6 floor
    assert [x.step for x in g.compare(scaled(base, 1 + 1e-5, 2), golden)] == [2]


def test_compare_reports_a_different_step_set():
    base = trace()
    golden = g.decide(CASE, HEADER, [base, base])
    [m] = g.compare({s: v for s, v in base.items() if s != 3}, golden)
    assert "missing [3]" in m.line()
    [m] = g.compare({**base, 4: base[3]}, golden)
    assert "unexpected [4]" in m.line()


# ---------------------------------------------------------------------------------------- files
def test_write_and_load_round_trip_keeps_floats_exact(tmp_path):
    base = {1: {"loss": 0.1 + 0.2, "grad_norm": 1 / 3}, 2: {"loss": 1e-17, "grad_norm": 123456789.123456789}}
    exact = g.decide(CASE, HEADER, [base, base])
    path = g.write_golden(exact, tmp_path)
    assert path == tmp_path / f"{CASE}_gfx950.json"
    back = g.load_golden(CASE, tmp_path)
    assert back.mode == "exact" and back.steps == base and back.header == HEADER
    assert "0.30000000000000004" in path.read_text()  # the repr: what a reviewer reads in a diff


def test_band_file_has_one_line_per_step_with_its_tolerances(tmp_path):
    golden = g.decide(CASE, HEADER, spread_repeats(trace(), 4e-3))
    text = g.write_golden(golden, tmp_path).read_text()
    assert len([ln for ln in text.splitlines() if ln.startswith('    "')]) == 3 + len(
        HEADER
    )  # steps + header
    doc = json.loads(text)
    assert doc["mode"] == "band" and set(doc["steps"]["1"]) == {
        "loss",
        "grad_norm",
        "loss_rtol",
        "grad_norm_rtol",
    }
    back = g.load_golden(CASE, tmp_path)
    assert back.rtol == golden.rtol and back.steps == golden.steps


def test_missing_golden_fails_clearly_and_says_how_to_make_it(tmp_path):
    with pytest.raises(g.GoldenMissing) as exc:
        g.load_golden(CASE, tmp_path)
    msg = str(exc.value)
    assert (
        CASE in msg
        and str(tmp_path) in msg
        and "--update-golden" in msg
        and "-m gpu" in msg
        and f"-k {CASE}" in msg
    )
    assert "in the CI image" in msg  # the values depend on the stack: not any gfx950 machine
    assert "HSA_NO_SCRATCH_RECLAIM=1 TORCH_DISABLE_NATIVE_JIT=1 pytest" in msg  # the CI step's exports


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(schema=99),
        lambda d: d.update(mode="loose"),
        lambda d: d["steps"]["1"].update(loss="1.0"),
        lambda d: d["steps"]["1"].pop("grad_norm"),
        lambda d: d.update(steps={}),
        lambda d: d.pop("header"),
    ],
)
def test_malformed_golden_is_a_golden_error_not_a_crash(tmp_path, mutate):
    path = g.write_golden(g.decide(CASE, HEADER, [trace(), trace()]), tmp_path)
    doc = json.loads(path.read_text())
    mutate(doc)
    path.write_text(json.dumps(doc))
    with pytest.raises(g.GoldenError):
        g.load_golden(CASE, tmp_path)
    path.write_text("{not json")
    with pytest.raises(g.GoldenError):
        g.load_golden(CASE, tmp_path)


def test_trace_round_trip_and_validation():
    t = trace()
    assert g.load_trace(g.dump_trace(t)) == t
    assert (
        g.trace_from_metrics({s: {**m, "lr": 1e-3} for s, m in t.items()}, 3) == t
    )  # other metrics are dropped
    loss_only = {s: {"loss": m["loss"]} for s, m in t.items()}  # a loop that reports no grad_norm
    assert g.trace_from_metrics(loss_only, 3) == loss_only
    assert g.load_trace(g.dump_trace(loss_only)) == loss_only
    with pytest.raises(ValueError, match="no \\['grad_norm'\\], which step 1 has"):
        g.trace_from_metrics({**t, 2: {"loss": 1.0}}, 3)
    with pytest.raises(ValueError, match="no loss"):
        g.trace_from_metrics({s: {"grad_norm": 1.0} for s in t}, 3)
    with pytest.raises(ValueError, match="non-finite"):
        g.trace_from_metrics({**t, 2: {"loss": math.inf, "grad_norm": 1.0}}, 3)
    with pytest.raises(ValueError, match="expected steps 1..4"):
        g.trace_from_metrics(t, 4)


# ---------------------------------------------------------------------------------------- loss-only golden
def loss_only(steps=3, loss=1.0):
    return {s: {"loss": loss + 0.1 * s} for s in range(1, steps + 1)}


def test_a_loss_only_trace_makes_a_loss_only_golden_that_round_trips(tmp_path):
    base = loss_only()
    golden = g.decide(CASE, HEADER, [base, base])
    assert golden.mode == "exact" and golden.metrics == ("loss",)
    path = g.write_golden(golden, tmp_path)
    assert "grad_norm" not in path.read_text()
    back = g.load_golden(CASE, tmp_path)
    assert back.steps == base and back.metrics == ("loss",)
    assert g.compare(base, back) == []
    assert [m.metric for m in g.compare({1: {"loss": 1.1}, 2: {"loss": 9.0}, 3: {"loss": 1.3}}, back)] == [
        "loss"
    ]
    band = g.decide(CASE, HEADER, spread_repeats(base, 1e-3))
    assert band.mode == "band" and list(band.rtol[1]) == ["loss"]
    assert g.load_golden(CASE, g.write_golden(band, tmp_path).parent).rtol == band.rtol


def test_a_loss_only_failure_message_counts_one_metric():
    base = loss_only()
    golden = g.decide(CASE, HEADER, [base, base])
    msg = g.failure_message(CASE, golden, g.compare(scaled(base, 2.0), golden), HEADER)
    assert "3 steps x 1 metrics" in msg and "per metric: loss 3/3 differ" in msg and "grad_norm" not in msg


def test_a_run_without_a_metric_the_golden_holds_is_a_mismatch_not_a_pass():
    golden = g.decide(CASE, HEADER, [trace(), trace()])
    mismatches = g.compare(loss_only(), golden)
    assert len(mismatches) == 3 and all("the run has no grad_norm" in m.line() for m in mismatches)


def test_repeats_with_different_metrics_cannot_make_a_golden():
    with pytest.raises(ValueError, match="repeat 1 has metrics"):
        g.decide(CASE, HEADER, [trace(), loss_only()])


# ---------------------------------------------------------------------------------------- failure text
def test_failure_message_prints_both_headers_marking_what_differs():
    base = trace()
    golden = g.decide(CASE, {**HEADER, "repeats": 5}, [base, base])
    now = {**HEADER, "torch": "2.2", "primus_turbo_commit": "def"}
    msg = g.failure_message(CASE, golden, g.compare(scaled(base, 1.1, 2), golden), now)
    assert "outside the golden (exact mode, 3 steps x 2 metrics)" in msg
    assert "step 2 loss: got" in msg and "golden" in msg
    assert "!= torch: now '2.2', golden '2.1'" in msg
    assert "!= primus_turbo_commit: now 'def', golden 'abc'" in msg
    assert "   gcn_arch: now 'gfx950', golden 'gfx950'" in msg  # equal keys carry no mark
    assert "repeats" not in msg  # how the golden was made is not part of the stack comparison
    assert "values decide, not the header" in msg and "--update-golden" in msg and f"-k {CASE}" in msg
    assert "regenerate in the CI image" in msg


def test_failure_message_summarizes_each_metric_so_a_scaling_bug_reads_differently_from_drift():
    base = trace()
    golden = g.decide(CASE, HEADER, [base, base])
    msg = g.failure_message(CASE, golden, g.compare(scaled(base, 2.0, None, "grad_norm"), golden), HEADER)
    assert "per metric: loss 0/3 differ; grad_norm 3/3 differ (got/golden 2)" in msg
    drift = scaled(scaled(base, 1.1, 1), 1.3, 2)
    msg = g.failure_message(CASE, golden, g.compare(drift, golden), HEADER)
    assert "loss 2/3 differ (got/golden 1.1 .. 1.3); grad_norm 0/3 differ" in msg
    steps_only = g.compare({s: v for s, v in base.items() if s != 3}, golden)
    assert "per metric: loss 0/3 differ; grad_norm 0/3 differ" in g.failure_message(
        CASE, golden, steps_only, HEADER
    )


def test_failure_message_caps_the_listing():
    base = trace(steps=20)
    golden = g.decide(CASE, HEADER, [base, base])
    msg = g.failure_message(CASE, golden, g.compare(scaled(base, 2.0), golden), HEADER, shown=4)
    assert "20 value(s) outside" in msg and "and 16 more" in msg
    assert msg.count("got ") == 4


# ---------------------------------------------------------------------------------------- regenerate
def test_regenerate_runs_every_repeat_and_writes_an_exact_golden(tmp_path):
    seen = []

    def run_once(i):
        seen.append(i)
        return trace()

    path, made = g.regenerate(CASE, HEADER, run_once, directory=tmp_path)
    assert seen == list(range(g.REPEATS)) == [0, 1, 2, 3, 4]
    assert made.mode == "exact" and made.header["repeats"] == 5
    assert g.load_golden(CASE, tmp_path).header == made.header and path.is_file()


def test_regenerate_writes_a_band_and_a_not_goldenable_case_writes_nothing(tmp_path):
    base = trace()
    runs = iter(spread_repeats(base, 4e-3))
    _, made = g.regenerate(CASE, HEADER, lambda i: next(runs), directory=tmp_path)
    assert made.mode == "band"
    other = tmp_path / "wide"
    runs = iter(spread_repeats(base, 0.5))
    with pytest.raises(g.NotGoldenable):
        g.regenerate(CASE, HEADER, lambda i: next(runs), directory=other)
    assert not other.exists()


def test_a_regenerated_golden_accepts_a_new_run_within_its_band(tmp_path):
    base = trace()
    runs = iter(spread_repeats(base, 4e-3))
    g.regenerate(CASE, HEADER, lambda i: next(runs), directory=tmp_path)
    golden = g.load_golden(CASE, tmp_path)
    assert g.compare(scaled(base, 1 + 4e-3, 1), golden) == []  # the widest repeat itself
    assert g.compare(scaled(base, 1 + 5e-2, 1), golden) != []


# ---------------------------------------------------------------------------------------- tables, option, committed files
def test_the_case_table_holds_the_golden_cases_each_with_its_config():
    assert [c.label for c in g.CASES.values()] == ["G1", "G2", "G3", "G4", "G5", "G6"]
    assert [c.gpus for c in g.CASES.values()] == [1, 1, 1, 1, 2, 1]
    assert all(k == c.id for k, c in g.CASES.items())
    root = Path(g.__file__).resolve().parents[6]
    for c in g.CASES.values():
        assert (root / c.config).is_file(), c.config


def test_the_header_records_the_attention_backend_the_config_pins():
    case = g.CASES[CASE]
    assert g.attention_backend({"primus_diffusion_attention": {"backend": "sdpa"}}) == "sdpa"
    assert (
        g.attention_backend({"training": {}}) == "unset"
    )  # a config that pins nothing is named, not guessed
    assert g.case_header(case, 7, attention="sdpa")["attention_backend"] == "sdpa"
    assert g.case_header(case, 7)["attention_backend"] == "unset"


def test_pin_device_rotates_over_the_devices_the_caller_sees():
    assert g.pin_device({}, 3, 8) == {"HIP_VISIBLE_DEVICES": "3"}
    assert g.pin_device({}, 9, 8) == {"HIP_VISIBLE_DEVICES": "1"}  # the repeats wrap around
    assert g.pin_device({}, 2, 0) == {"HIP_VISIBLE_DEVICES": "0"}  # no device count: the first
    # a visibility list the caller sets is narrowed, not replaced by indices outside it
    assert g.pin_device({"HIP_VISIBLE_DEVICES": "4,5,6"}, 1, 3) == {"HIP_VISIBLE_DEVICES": "5"}
    assert g.pin_device({"CUDA_VISIBLE_DEVICES": "2,3"}, 3, 2) == {"CUDA_VISIBLE_DEVICES": "3"}
    both = {"HIP_VISIBLE_DEVICES": "2,3", "CUDA_VISIBLE_DEVICES": "2,3"}
    assert g.pin_device(both, 0, 2) == {"HIP_VISIBLE_DEVICES": "2", "CUDA_VISIBLE_DEVICES": "2"}


def test_environment_header_names_the_model_code_and_kernel_packages(monkeypatch):
    from importlib import metadata

    installed = {"diffusers": "0.99.0", "transformers": "4.99.1", "amd-aiter": "0.1.29"}

    def version(name):
        if name not in installed:
            raise metadata.PackageNotFoundError(name)
        return installed[name]

    monkeypatch.setattr(metadata, "version", version)
    header = g.environment_header()
    assert (header["diffusers"], header["transformers"], header["aiter"]) == ("0.99.0", "4.99.1", "0.1.29")
    for key in ("torch", "rocm", "gcn_arch", "primus_turbo", "primus_turbo_commit", "triton"):
        assert key in header
    installed.clear()
    header = g.environment_header()
    assert header["diffusers"] == header["transformers"] == header["aiter"] == "unavailable"


def test_update_golden_is_a_pytest_option_not_an_environment_variable():
    from tests.integration_tests.backends.diffusion.diffusers import conftest as guards

    class Recorder:
        def __init__(self):
            self.options = {}

        def addoption(self, name, **kw):
            self.options[name] = kw

    rec = Recorder()
    guards.pytest_addoption(rec)
    assert rec.options["--update-golden"]["action"] == "store_true"
    assert rec.options["--update-golden"]["default"] is False
    assert "--require-gpu" in rec.options  # the existing option is still there


def test_committed_golden_files_are_well_formed_and_named_for_a_known_case():
    for path in sorted(g.GOLDEN_DIR.glob("*.json")):
        assert path.name.endswith(f"_{g.ARCH}.json"), path.name
        case = path.name[: -len(f"_{g.ARCH}.json")]
        assert case in g.CASES, f"{path.name}: no such case"
        golden = g.load_golden(case)
        assert golden.case == case and sorted(golden.steps) == list(range(1, g.STEPS + 1))
        assert not g.compare(golden.steps, golden)  # a golden matches itself
        if golden.mode == "band":
            assert all(g.FLOOR_RTOL <= t <= g.CAP_RTOL for r in golden.rtol.values() for t in r.values())
