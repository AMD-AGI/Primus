###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The EP run-to-run-band gate on synthetic curves: noise-level deviations pass, a systematic error fails, a log is parsed.
Pure Python; no GPU."""

import random

import pytest
from diffusion_parity import ep_band_gate as g


def curve(n=200, seed=0, noise=0.01, scale=1.0, loss_shift=0.0, base=None):
    rng = random.Random(seed)
    base = base or {s: (2.4 - 0.003 * s, 2.0) for s in range(1, n + 1)}
    return {
        s: {"loss": l * (1 + loss_shift), "grad_norm": gnv * scale * (1 + rng.gauss(0, noise))}
        for s, (l, gnv) in base.items()
    }


def test_noise_level_candidate_passes_and_systematic_grad_norm_error_fails():
    a, b = curve(seed=1), curve(seed=2)
    assert g.judge(a, a, b, curve(seed=3))["status"] == "PASS"
    bad = g.judge(a, a, b, curve(seed=3, scale=1.1))
    assert bad["status"] == "FAIL" and not bad["criteria"]["gn_first"]


def test_a_first_step_miss_inside_the_band_passes_where_the_strict_gate_failed():
    a, b = curve(seed=1), curve(seed=2)
    c = curve(seed=3)
    for s in range(
        1, 6
    ):  # the ref pair differs by 3e-3 at these steps; the candidate by 2e-3 (> the strict 1e-3)
        b[s]["grad_norm"] = a[s]["grad_norm"] * 1.003
        c[s]["grad_norm"] = a[s]["grad_norm"] * 1.002
    assert g.judge(a, a, b, c)["criteria"]["gn_first"]
    for s in range(1, 6):  # a candidate 3x outside the band fails
        c[s]["grad_norm"] = a[s]["grad_norm"] * 1.02
    assert not g.judge(a, a, b, c)["criteria"]["gn_first"]


def test_loss_drift_and_missing_steps():
    a, b = curve(seed=1), curve(seed=2)
    assert not g.judge(a, a, b, curve(seed=3, loss_shift=0.01))["criteria"]["loss_win"]
    assert g.judge(a, a, b, {1: a[1]})["status"] == "NO RESULT"


def test_parse_log_strips_ansi(tmp_path):
    p = tmp_path / "log.txt"
    p.write_text("x\n\x1b[32m[diffusers] step 3 loss=1.5 grad_norm=2.5e0 step_time_s=0.1\x1b[0m\n")
    assert g.parse_log(str(tmp_path)) == {3: {"loss": 1.5, "grad_norm": 2.5, "step_time_s": 0.1}}


def test_a_run_shorter_than_one_window_is_no_result_not_fail():
    a, b = curve(n=30, seed=1), curve(n=30, seed=2)
    assert g.judge(a, a, b, curve(n=30, seed=3))["status"] == "NO RESULT"


def test_the_grad_norm_band_has_a_floor_when_the_band_runs_are_identical():
    a = curve(seed=1)
    near = {
        s: {"loss": v["loss"], "grad_norm": v["grad_norm"] * 1.0004} for s, v in a.items()
    }  # 4e-4 off, inside the floor
    r = g.judge(a, a, dict(a), near)
    assert r["criteria"]["gn_band"] and r["status"] == "PASS"
    far = {s: {"loss": v["loss"], "grad_norm": v["grad_norm"] * 1.05} for s, v in a.items()}
    assert not g.judge(a, a, dict(a), far)["criteria"]["gn_band"]


def test_a_nan_grad_norm_in_the_candidate_is_a_fail():
    a, b = curve(seed=1), curve(seed=2)
    c = curve(seed=3)
    c[37]["grad_norm"] = float("nan")  # a skipped step logs grad_norm=nan; max() and median would skip it
    r = g.judge(a, a, b, c)
    assert r["status"] == "FAIL" and r["criteria"] == {"finite": False}
    c = curve(seed=3)
    c[5]["loss"] = float("inf")
    assert g.judge(a, a, b, c)["status"] == "FAIL"
    ref_bad = curve(seed=1)
    ref_bad[10]["grad_norm"] = float("nan")  # a non-finite reference or band run cannot judge anything
    assert g.judge(ref_bad, ref_bad, b, curve(seed=3))["status"] == "NO RESULT"


def test_a_truncated_candidate_has_no_result_not_a_pass():
    a, b = curve(seed=1), curve(seed=2)
    full = curve(seed=3)
    assert g.judge(a, a, b, full)["status"] == "PASS"
    cut = {s: v for s, v in full.items() if s <= 120}  # 120 of 200 steps: the run died early
    r = g.judge(a, a, b, cut)
    assert r["status"] == "NO RESULT" and "step set" in r["numbers"]["reason"]


def test_negative_infinity_parses_and_bad_options_are_refused(tmp_path):
    p = tmp_path / "log.txt"
    p.write_text("[diffusers] step 1 loss=-inf grad_norm=NaN\n")
    assert g.parse_log(str(tmp_path))[1]["loss"] == float("-inf")
    for bad in (["--first-k", "0"], ["--band-factor", "0"]):
        with pytest.raises(SystemExit) as e:
            g.main(["--band-a", "x", "--band-b", "y", "--cand", "c=z", *bad])
        assert e.value.code == 2


def _write_run(path, c):
    path.mkdir()
    (path / "log.txt").write_text(
        "".join(
            f"[diffusers] step {k} loss={v['loss']} grad_norm={v['grad_norm']}\n"
            for k, v in sorted(c.items())
        )
    )
    return str(path)


def test_exit_codes_separate_pass_fail_and_no_result(tmp_path):
    a = _write_run(tmp_path / "a", curve(seed=1))
    b = _write_run(tmp_path / "b", curve(seed=2))
    ok = _write_run(tmp_path / "ok", curve(seed=3))
    cut = _write_run(tmp_path / "cut", {s: v for s, v in curve(seed=3).items() if s <= 120})
    bad = _write_run(tmp_path / "bad", curve(seed=3, scale=3.0))
    base = ["--band-a", a, "--band-b", b]
    assert g.main([*base, "--cand", f"x={ok}"]) == 0
    assert g.main([*base, "--cand", f"x={bad}"]) == 1
    assert g.main([*base, "--cand", f"x={cut}"]) == 2
    assert g.main([*base, "--cand", f"x={ok}", "--cand", f"y={cut}"]) == 2
    assert g.main([*base, "--cand", f"x={bad}", "--cand", f"y={cut}"]) == 1  # a FAIL wins over NO RESULT
    assert g.main([*base, "--cand", f"x={tmp_path / 'missing'}"]) == 3
