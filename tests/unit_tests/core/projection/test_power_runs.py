###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Clock knee of the power model, and ``power-fit --runs``: logs plus the rates the workloads achieved."""

from __future__ import annotations

import argparse
import csv
import json
import sys

import pytest

from primus.core.projection.power import (
    MemoryThrottle,
    ParametricPowerModel,
    Phase,
    TelemetrySample,
    fit_power_profile,
)
from primus.core.projection.power.cli import (
    add_power_fit_args,
    add_power_sample_args,
    run_power_fit,
    run_power_sample,
)
from primus.core.projection.power.runs import (
    load_runs,
    memory_speed_from_runs,
    run_samples,
)
from primus.core.projection.power.specs import (
    GPUPowerProfile,
    PowerCoefficients,
    load_profile_file,
    profile_from_mapping,
)
from primus.core.projection.power.telemetry import (
    TelemetrySampler,
    _nn_solve,
    _normal_equations,
    off_memory_path,
    write_profile_yaml,
)

PEAK_TFLOPS = 1000.0
HBM_GBPS = 5000.0
MEMORY = MemoryThrottle(
    speed_min=0.7,
    idle_drop_w=30.0,
    busy_drop_w=0.0,
    hbm_drop=0.4,
    hbm_activity_ref=0.6,
    cap_low_fraction=0.5,
)


def _profile(knee: float = 0.4, memory=MEMORY) -> GPUPowerProfile:
    return GPUPowerProfile(
        name="synthetic",
        tbp_w=1000.0,
        peak_clock_mhz=2000.0,
        idle_w=150.0,
        alpha=2.0,
        coefficients=PowerCoefficients(busy_w=250.0, matrix_w=900.0, hbm_w=700.0, link_w=40.0),
        min_clock_mhz=500.0,
        hbm_bandwidth_gbps=HBM_GBPS,
        memory=memory,
        clock_knee=knee,
    )


def _base() -> GPUPowerProfile:
    """What a fit starts from: the published limits, nothing fitted."""
    return _profile(knee=0.0, memory=None).with_overrides(
        idle_w=100.0,
        alpha=1.5,
        coefficients=PowerCoefficients(busy_w=100.0, matrix_w=500.0, hbm_w=300.0, link_w=40.0),
    )


# --------------------------------------------------------------------------- clock knee


def test_clock_knee_is_continuous_and_linear_below():
    p = _profile(knee=0.5)
    assert p.clocked_scale(1.0) == pytest.approx(1.0)
    assert p.clocked_scale(0.8) == pytest.approx(0.8**2)
    assert p.clocked_scale(0.5) == pytest.approx(0.25)
    assert p.clocked_scale(0.25) == pytest.approx(0.125)  # half the clock, half the power
    assert p.clocked_scale(0.5 - 1e-9) == pytest.approx(p.clocked_scale(0.5 + 1e-9), abs=1e-6)
    grid = [0.2 + 0.01 * i for i in range(81)]
    scales = [p.clocked_scale(s) for s in grid]
    assert all(b > a for a, b in zip(scales, scales[1:]))
    plain = _profile(knee=0.0)
    assert plain.clocked_scale(0.25) == pytest.approx(0.0625)


def test_clock_knee_raises_the_floor_and_slows_deep_caps():
    gemm = Phase("gemm", 100.0, busy=1.0, matrix=0.9, hbm=0.05, clock_sensitivity=1.0)
    with_knee, plain = ParametricPowerModel(_profile(0.5, None)), ParametricPowerModel(_profile(0.0, None))
    assert with_knee.phase_power_w(gemm, 0.8) == pytest.approx(plain.phase_power_w(gemm, 0.8))
    assert with_knee.phase_power_w(gemm, 0.3) > plain.phase_power_w(gemm, 0.3)
    mild_k, mild_p = (m.solve([gemm], cap_w=900.0) for m in (with_knee, plain))
    assert mild_k.slowdown == pytest.approx(mild_p.slowdown)  # above the knee nothing changes
    deep_k, deep_p = (m.solve([gemm], cap_w=330.0) for m in (with_knee, plain))
    assert deep_k.avg_power_w <= 330.0 + 1e-6 and deep_p.avg_power_w <= 330.0 + 1e-6
    assert deep_k.slowdown > deep_p.slowdown
    caps = [1000.0 - 50.0 * i for i in range(14)]
    slow = [with_knee.solve([gemm], cap_w=c).slowdown for c in caps]
    assert all(b >= a - 1e-9 for a, b in zip(slow, slow[1:]))


def test_clock_knee_yaml_round_trip(tmp_path):
    path = tmp_path / "p.yaml"
    write_profile_yaml(_profile(0.4), str(path), arch="synthetic")
    data = load_profile_file(str(path))["synthetic"]
    assert data["clock_knee"] == pytest.approx(0.4)
    assert profile_from_mapping("synthetic", data).clock_knee == pytest.approx(0.4)
    write_profile_yaml(_profile(0.0), str(path), arch="synthetic")
    data = load_profile_file(str(path))["synthetic"]
    assert "clock_knee" not in data and profile_from_mapping("synthetic", data).clock_knee == 0.0
    assert profile_from_mapping("synthetic", {**data, "clock_knee": 7}).clock_knee == 1.0


# --------------------------------------------------------------------------- least squares


def test_non_negative_least_squares_matches_the_constrained_optimum():
    # y = 3*a + 0*b with b nearly collinear to a and noise that an unconstrained fit soaks up with b < 0.
    a = [1.0, 2.0, 3.0, 4.0, 5.0]
    b = [1.1, 1.9, 3.2, 3.9, 5.1]
    y = [3.0 * u - 0.3 * (v - u) for u, v in zip(a, b)]
    ata, aty, yty = _normal_equations([a, b], y, [1.0] * 5)
    coefs, sse = _nn_solve(ata, aty, yty, ["a", "b"])
    assert coefs["b"] == 0.0 and coefs["a"] == pytest.approx(sum(u * t for u, t in zip(a, y)) / 55.0)
    assert sse == pytest.approx(sum((coefs["a"] * u - t) ** 2 for u, t in zip(a, y)), rel=1e-6)
    # Weights: a zero-weight outlier does not move the solution.
    ata, aty, yty = _normal_equations([a + [6.0], b + [6.0]], y + [500.0], [1.0] * 5 + [0.0])
    again, _ = _nn_solve(ata, aty, yty, ["a", "b"])
    assert again["a"] == pytest.approx(coefs["a"]) and again["b"] == 0.0


# --------------------------------------------------------------------------- fit on samples


def _sample(model, phase, s, level=None, device=None, weight=None):
    profile, mt = model.profile, model.profile.memory
    lv = 1.0 if level is None else level
    speed = mt.speed(lv) if mt is not None else 1.0
    stretch = phase.stretched_time_ms(s, 1.0, speed) / phase.time_ms
    return TelemetrySample(
        power_w=model.phase_power_w(phase, s, 1.0, lv),
        sclk_mhz=s * profile.peak_clock_mhz,
        busy=phase.busy,
        matrix=phase.matrix * phase.busy,
        hbm=phase.hbm / stretch,
        memory_level=level,
        device=device,
        weight=weight,
    )


WORKLOADS = {
    "gemm": Phase("gemm", 10.0, busy=1.0, matrix=0.9, hbm=0.05, clock_sensitivity=1.0),
    "thin": Phase("thin", 10.0, busy=1.0, matrix=0.3, hbm=0.2, clock_sensitivity=1.0),
    "copy": Phase("copy", 10.0, busy=1.0, matrix=0.0, hbm=1.0, clock_sensitivity=0.0),
    "idle": Phase("idle", 10.0, busy=0.0, matrix=0.0, hbm=0.0, clock_sensitivity=0.0),
}


def test_fit_recovers_clock_knee():
    truth = _profile(0.4, None)
    model = ParametricPowerModel(truth)
    samples = [_sample(model, ph, 0.25 + 0.05 * k) for ph in WORKLOADS.values() for k in range(16)]
    report = fit_power_profile(samples, _base())
    p = report.profile
    assert p.clock_knee == pytest.approx(0.4) and p.alpha == pytest.approx(2.0)
    assert p.idle_w == pytest.approx(150.0, rel=1e-3)
    assert p.coefficients.busy_w == pytest.approx(250.0, rel=1e-3)
    assert p.coefficients.matrix_w == pytest.approx(900.0, rel=1e-3)
    assert "clock_knee" in report.fitted and report.rmse_w < 0.5
    # The same data forced to one exponent fits worse.
    plain = fit_power_profile(samples, _base(), fit_knee=False)
    assert plain.profile.clock_knee == 0.0 and plain.rmse_w > 5.0 * max(report.rmse_w, 0.1)


def test_fit_keeps_one_exponent_without_low_clocks():
    truth = _profile(0.4, None)
    model = ParametricPowerModel(truth)
    samples = [_sample(model, ph, 0.6 + 0.05 * k) for ph in WORKLOADS.values() for k in range(9)]
    report = fit_power_profile(samples, _base())
    assert report.profile.clock_knee == 0.0 and "clock_knee" in report.kept
    assert report.profile.alpha == pytest.approx(2.0)
    kept = fit_power_profile(samples, _base().with_overrides(clock_knee=0.4), fit_alpha=False)
    assert kept.profile.clock_knee == pytest.approx(0.4)


def test_fit_lowers_the_minimum_clock_a_limiter_reaches():
    from dataclasses import replace

    truth = _profile(0.4, None)
    model = ParametricPowerModel(truth)
    gemm = WORKLOADS["gemm"]
    free = [_sample(model, ph, 0.3 + 0.05 * k) for ph in WORKLOADS.values() for k in range(15)]

    def held(s, n=30):
        one = _sample(model, gemm, s)
        return [replace(one, limit_w=one.power_w) for _ in range(n)]

    # A limiter that takes busy GPUs to a tenth of the peak clock: the base's minimum (a quarter) moves there.
    report = fit_power_profile(free + held(0.2) + held(0.1), _base())
    assert report.profile.min_clock_mhz == pytest.approx(0.1 * truth.peak_clock_mhz)
    assert "min_clock_mhz" in report.fitted
    # A limiter that stops near the base's minimum, and logs without a lowered limit, leave it alone.
    for samples in (free + held(0.23), free):
        report = fit_power_profile(samples, _base())
        assert report.profile.min_clock_mhz == pytest.approx(500.0) and "min_clock_mhz" in report.kept
    # With the minimum from the log, a cap below the old floor is reachable.
    cap = model.phase_power_w(gemm, 0.15)
    fitted = fit_power_profile(free + held(0.2) + held(0.1), _base()).profile
    assert ParametricPowerModel(fitted).solve([gemm], cap_w=cap).avg_power_w == pytest.approx(cap, rel=0.02)
    assert ParametricPowerModel(truth).solve([gemm], cap_w=cap).avg_power_w > 1.05 * cap


def test_fit_honours_sample_weights():
    truth = _profile(0.0, None)
    model = ParametricPowerModel(truth)
    good = [_sample(model, ph, 0.5 + 0.05 * k) for ph in WORKLOADS.values() for k in range(11)]
    bad = [TelemetrySample(power_w=2000.0, sclk_mhz=1000.0, busy=1.0, matrix=0.0, hbm=0.0, weight=0.0)] * 40
    report = fit_power_profile(good + bad, _base())
    assert report.profile.idle_w == pytest.approx(150.0, rel=1e-3)
    assert report.profile.coefficients.matrix_w == pytest.approx(900.0, rel=1e-3)


def test_states_off_the_memory_path_are_left_out():
    truth = _profile(0.0)
    model = ParametricPowerModel(truth)
    samples = []
    for name, ph in WORKLOADS.items():
        for k in range(12):
            level = (0.0, 1.0)[k % 2]
            s = _sample(model, ph, 0.5 + 0.04 * k, level=level, device=f"{name}-{k}")
            s.memory_level = None  # the log has the two clocks, the level comes from them
            s.uclk_mhz, s.fclk_mhz = 900.0 + 600.0 * level, 1300.0 + 500.0 * level
            samples.append(s)
    ranges = {"uclk_mhz": (900.0, 1500.0), "fclk_mhz": (1300.0, 1800.0)}
    odd = [
        TelemetrySample(
            power_w=5000.0, sclk_mhz=1500.0, busy=1.0, matrix=0.5, hbm=0.5, uclk_mhz=900.0, fclk_mhz=1800.0
        )
        for _ in range(30)
    ]
    assert off_memory_path(odd[0], ranges) and not off_memory_path(samples[0], ranges)
    report = fit_power_profile(samples + odd, _base(), memory_speed_min=0.7)
    assert report.num_samples == len(samples)
    assert any("different" in w and "30 of" in w for w in report.warnings)
    assert report.profile.memory.idle_drop_w == pytest.approx(30.0, rel=2e-2)


def test_limited_runs_without_memory_clocks_get_the_policy_level():
    """A log without the memory clocks still calibrates correctly once other runs fix the limiter's policy."""
    truth = _profile(0.0)
    model, mt = ParametricPowerModel(truth), truth.memory
    samples = []
    # Clock-limited runs with the memory clocks logged, both ends of the range.
    for name, ph in WORKLOADS.items():
        for k in range(12):
            samples.append(
                _sample(model, ph, 0.4 + 0.05 * (k % 6), level=float(k % 2), device=f"{name}-clk{k % 2}")
            )
    # Runs held at the default limit, levels logged: they fix the policy.
    held = {
        "copy": Phase("copy", 10.0, busy=1.0, matrix=0.0, hbm=1.0, clock_sensitivity=0.0),
        "mixed": Phase("mixed", 10.0, busy=1.0, matrix=0.6, hbm=0.3, clock_sensitivity=1.0),
        "gemm": WORKLOADS["gemm"],
    }

    def at_limit(ph, cap):
        level = mt.level(cap / truth.tbp_w, ph.hbm)
        s = 1.0
        while model.phase_power_w(ph, s, 1.0, level) > cap and s > 0.26:
            s -= 0.002
        return s, level

    for name, ph in held.items():
        s, level = at_limit(ph, 1000.0)
        samples += [_sample(model, ph, s, level=level, device=f"{name}-tbp") for _ in range(6)]
    # Capped runs from a host that does not log the memory clocks.
    blind = []
    for name, ph in held.items():
        for cap in (850.0, 700.0):
            s, level = at_limit(ph, cap)
            for _ in range(6):
                x = _sample(model, ph, s, level=level, device=f"{name}-cap{cap:.0f}")
                x.memory_level, x.limit_w = None, cap
                blind.append(x)
    report = fit_power_profile(samples + blind, _base(), memory_speed_min=0.7)
    p = report.profile
    assert "memory_throttle (level)" in report.fitted
    assert p.memory.hbm_activity_ref == pytest.approx(0.6, abs=0.08)
    assert p.coefficients.hbm_w == pytest.approx(700.0, rel=0.03)
    assert p.coefficients.matrix_w == pytest.approx(900.0, rel=0.03)
    assert all(s.memory_level is None for s in blind)  # the caller's samples are not rewritten


# --------------------------------------------------------------------------- run manifests


def _campaign(tmp_path, truth):
    """Logs of a small campaign as files: a firmware CSV with the memory clocks, and one JSONL log per capped run.

    Returns the manifest paths.  Rates are what a benchmark would print: FLOP/s scale with the core clock for
    matrix work, bytes/s with the memory level for a copy.
    """
    model, mt = ParametricPowerModel(truth), truth.memory
    u_lo, u_hi, f_lo, f_hi = 900.0, 1500.0, 1300.0, 1800.0

    def rates(ph, s, level):
        stretch = ph.stretched_time_ms(s, 1.0, mt.speed(level)) / ph.time_ms
        tflops = ph.matrix * PEAK_TFLOPS * s if ph.matrix else 0.0
        return tflops, ph.hbm * HBM_GBPS / stretch

    # Clock study: one firmware log, two GPUs per run with different memory levels, idle gaps between runs.
    rows, runs, t = [], [], 1000.0
    for name, ph in WORKLOADS.items():
        for k, s in enumerate((0.3, 0.4, 0.5, 0.65, 0.8, 1.0)):
            start, per_gpu = t + 2.0, {}
            for i in range(20):
                ts = t + 0.5 * i
                loaded = 2.0 <= 0.5 * i <= 8.0
                for gpu, level in (("0a", float(k % 2)), ("0b", float((k + 1) % 2))):
                    live = ph if loaded else WORKLOADS["idle"]
                    rows.append(
                        {
                            "t": ts,
                            "bdf": gpu,
                            "power_w": model.phase_power_w(live, s if loaded else 0.07, 1.0, level),
                            "sclk_mhz": (s if loaded else 0.07) * truth.peak_clock_mhz,
                            "gfx_busy": 100.0 * live.busy,
                            "uclk_mhz": u_lo + (u_hi - u_lo) * level,
                            "fclk_mhz": f_lo + (f_hi - f_lo) * level,
                            "plimit_w": 1000.0,
                        }
                    )
                    tf, gb = rates(ph, s, level)
                    per_gpu[gpu] = {"tflops": tf, "gbps": gb}
            run = {"label": f"{name}-s{k}", "window": [start, t + 8.0], "precision": "bf16"}
            run.update({"idle": True} if name == "idle" else {"per_gpu": per_gpu})
            runs.append(run)
            t += 12.0
    with open(tmp_path / "firmware.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    clock = tmp_path / "clock.yaml"
    clock.write_text(
        json.dumps(
            {
                "telemetry": "firmware.csv",
                "peak_tflops": {"bf16": PEAK_TFLOPS},
                "hbm_gbps": HBM_GBPS,
                "runs": runs,
            }
        )
    )

    # Runs at the default limit and under caps on a host whose log has no memory clocks: record + JSONL each.
    capped = []
    for name in ("gemm", "thin", "copy"):
        ph = WORKLOADS[name]
        for cap in (1000.0, 800.0, 650.0):
            level = mt.level(cap / truth.tbp_w, ph.hbm)
            s = 1.0
            while model.phase_power_w(ph, s, 1.0, level) > cap and s > 0.26:
                s -= 0.002
            if model.phase_power_w(ph, s, 1.0, level) < 0.98 * cap:
                continue  # the limiter does not bind; such a run adds nothing here
            stem = f"{name}_cap{cap:.0f}"
            with open(tmp_path / f"{stem}.jsonl", "w") as f:
                for i in range(30):
                    loaded = 5 <= i < 25
                    live = ph if loaded else WORKLOADS["idle"]
                    f.write(
                        json.dumps(
                            {
                                "timestamp": 5000.0 + i,
                                "device": "0",
                                "power_w": model.phase_power_w(
                                    live, s if loaded else 0.07, 1.0, level if loaded else 1.0
                                ),
                                "sclk_mhz": (s if loaded else 0.07) * truth.peak_clock_mhz,
                                "busy": live.busy,
                                "hbm": 0.5,  # the firmware's own counter: replaced by the achieved traffic
                            }
                        )
                        + "\n"
                    )
            tf, gb = rates(ph, s, level)
            record = {
                "start_unix": 5005.0,
                "end_unix": 5024.0,
                "returncode": 0,
                "tflops": tf,
                "gbps": gb,
                "precision": "bf16",
                "limit_w": cap,
            }
            (tmp_path / f"{stem}.window.json").write_text(json.dumps(record))
            capped.append({"record": f"{stem}.window.json"})
    # A failed run and one without a log are skipped with a warning.
    (tmp_path / "broken.window.json").write_text(
        json.dumps({"start_unix": 1, "end_unix": 2, "returncode": 1})
    )
    capped += [{"record": "broken.window.json"}, {"label": "nolog", "window": [1, 2], "tflops": 1.0}]
    caps = tmp_path / "capped.json"
    caps.write_text(json.dumps({"peak_tflops": {"bf16": PEAK_TFLOPS}, "runs": capped}))
    return [str(clock), str(caps)]


def test_load_runs_builds_activities_from_rates(tmp_path):
    truth = _profile(0.4)
    manifests = _campaign(tmp_path, truth)
    runs, warnings = load_runs(manifests, _base())
    labels = {r.label for r in runs}
    assert (
        "gemm-s0" in labels and "copy_cap1000" in labels and "broken" not in labels and "nolog" not in labels
    )
    assert any("exited with 1" in w for w in warnings) and any("nolog" in w for w in warnings)
    assert {r.group for r in runs} == {"clock", "capped"}  # one group per manifest

    gemm = next(r for r in runs if r.label == "gemm-s2")
    assert set(gemm.by_gpu()) == {"0a", "0b"} and all(s.device.startswith("gemm-s2:") for s in gemm.samples)
    assert all(
        s.busy == 1.0 for s in gemm.samples
    )  # the idle head and tail of the log are outside the window
    # s2 runs at half the peak clock: the matrix units are as busy as at full clock, the traffic is halved.
    assert all(s.matrix == pytest.approx(0.9) and s.hbm == pytest.approx(0.025) for s in gemm.samples)
    assert {round(s.memory_level, 6) for s in gemm.samples} == {0.0, 1.0}

    copy = next(r for r in runs if r.label == "copy_cap1000")
    assert copy.limit_w == 1000.0 and all(
        s.limit_w == 1000.0 and s.memory_level is None for s in copy.samples
    )
    assert all(s.matrix == 0.0 and s.hbm == pytest.approx(copy.gbps / HBM_GBPS) for s in copy.samples)

    idle = next(r for r in runs if r.label == "idle-s0")
    assert all(s.matrix == 0.0 and s.hbm == 0.0 for s in idle.samples)

    weighted = run_samples(runs)
    weights = {}
    offset = 0
    for r in runs:
        weights.setdefault(r.group, 0.0)
        weights[r.group] += sum(s.weight for s in weighted[offset : offset + len(r.samples)])
        offset += len(r.samples)
    assert weights["clock"] == pytest.approx(weights["capped"])
    assert sum(weights.values()) == pytest.approx(len(weighted))

    assert memory_speed_from_runs(runs, truth.tbp_w) == pytest.approx(0.7, rel=1e-3)
    half = load_runs(manifests, _base(), stride=2)[0]
    assert sum(len(r.samples) for r in half) < 0.6 * sum(len(r.samples) for r in runs)


def test_load_runs_needs_the_peak_rates(tmp_path):
    (tmp_path / "a.jsonl").write_text(
        "".join(json.dumps({"timestamp": i, "power_w": 500.0, "busy": 1.0}) + "\n" for i in range(5))
    )
    (tmp_path / "a.window.json").write_text(json.dumps({"start_unix": 0, "end_unix": 4, "tflops": 400.0}))
    with pytest.raises(ValueError, match="peak"):
        load_runs([str(tmp_path / "a.window.json")], _base())
    runs, _ = load_runs([str(tmp_path / "a.window.json")], _base(), peak_tflops={"bf16": 800.0})
    assert runs[0].label == "a" and runs[0].group == "a"
    assert all(s.matrix == pytest.approx(0.5) and s.hbm == 0.0 for s in runs[0].samples)


def test_fit_from_runs_recovers_the_profile(tmp_path):
    truth = _profile(0.4)
    runs, _ = load_runs(_campaign(tmp_path, truth), _base())
    speed = memory_speed_from_runs(runs, truth.tbp_w)
    report = fit_power_profile(run_samples(runs), _base(), memory_speed_min=speed)
    p = report.profile
    assert p.clock_knee == pytest.approx(0.4) and p.alpha == pytest.approx(2.0)
    assert p.idle_w == pytest.approx(150.0, rel=0.02)
    # The capped runs have no memory clocks; their level comes from the fitted policy and the activity measured
    # under the limit, which leaves a few percent on the terms they inform.
    assert p.coefficients.busy_w == pytest.approx(250.0, rel=0.06)
    assert p.coefficients.matrix_w == pytest.approx(900.0, rel=0.03)
    assert p.coefficients.hbm_w == pytest.approx(700.0, rel=0.05)
    assert p.memory.speed_min == pytest.approx(0.7, rel=1e-3)
    assert p.memory.idle_drop_w == pytest.approx(30.0, rel=0.1)
    assert p.memory.hbm_drop == pytest.approx(0.4, abs=0.04)
    assert report.devices and all(abs(fit - meas) < 0.03 * meas for meas, fit in report.devices.values())


def test_power_fit_cli_with_runs(tmp_path, capsys, monkeypatch):
    truth = _profile(0.4)
    manifests = _campaign(tmp_path, truth)
    out = tmp_path / "fitted.yaml"
    parser = argparse.ArgumentParser()
    add_power_fit_args(parser)
    args = parser.parse_args(
        ["--runs", *manifests, "--gpu-arch", "synthetic", "--tbp-w", "1000", "--peak-clock-mhz", "2000"]
        + ["--hbm-gbps", str(HBM_GBPS), "--out", str(out), "--json"]
    )
    assert run_power_fit(args) == 0
    printed = capsys.readouterr().out
    doc = json.loads(printed[printed.index("{") :])
    assert doc["profile"]["clock_knee"] == pytest.approx(0.4)
    assert len(doc["runs"]) == len(load_runs(manifests, _base())[0])
    assert all(abs(r["fitted_w"] - r["measured_w"]) < 0.03 * r["measured_w"] for r in doc["runs"])
    fitted = profile_from_mapping("synthetic", load_profile_file(str(out))["synthetic"])
    assert fitted.clock_knee == pytest.approx(0.4) and fitted.memory.speed_min == pytest.approx(0.7, rel=1e-3)
    # The fitted profile predicts a capped workload like the truth does.
    gemm = Phase("gemm", 100.0, busy=1.0, matrix=0.9, hbm=0.05, clock_sensitivity=1.0)
    for cap in (800.0, 500.0, 350.0):
        want = ParametricPowerModel(truth).solve([gemm], cap_w=cap).slowdown
        assert ParametricPowerModel(fitted).solve([gemm], cap_w=cap).slowdown == pytest.approx(want, rel=0.03)

    both = parser.parse_args(["--runs", manifests[0], "--telemetry", "x.csv", "--out", str(out)])
    with pytest.raises(SystemExit):
        run_power_fit(both)
    neither = parser.parse_args(["--out", str(out)])
    with pytest.raises(SystemExit):
        run_power_fit(neither)


class _Reader:
    """A GPU that draws 420 W at 60% of the peak clock, fully busy."""

    def __init__(self, device):
        self.device = str(device)

    def read(self):
        import time

        return TelemetrySample(
            power_w=420.0, sclk_mhz=1200.0, timestamp=time.time(), device=self.device, busy=1.0
        )


def test_power_sample_record_feeds_power_fit_runs(tmp_path, monkeypatch):
    """power-sample writes a run record with the achieved rates; power-fit --runs reads it back."""
    monkeypatch.setattr(
        "primus.core.projection.power.telemetry.make_telemetry_sampler",
        lambda d, interval_s: TelemetrySampler(_Reader(d), interval_s=interval_s),
    )
    rates = tmp_path / "rates.json"
    out = tmp_path / "gemm.jsonl"
    write = f"import json, time; time.sleep(0.3); json.dump({{'tflops': 300.0, 'gbps': 500.0}}, open(r'{rates}', 'w'))"
    parser = argparse.ArgumentParser()
    add_power_sample_args(parser)
    args = parser.parse_args(
        ["--device", "0", "1", "--interval-ms", "10", "--pre-roll-s", "0.05", "--out", str(out)]
        + ["--command", f'"{sys.executable}" -c "{write}"', "--rates-file", str(rates)]
        + ["--precision", "bf16", "--limit-w", "450", "--group", "capped", "--label", "gemm-450"]
    )
    assert run_power_sample(args) == 0
    record = json.loads((tmp_path / "gemm.window.json").read_text())
    assert record["tflops"] == 300.0 and record["gbps"] == 500.0 and record["precision"] == "bf16"
    assert record["limit_w"] == 450.0 and record["group"] == "capped" and record["telemetry"] == "gemm.jsonl"

    runs, warnings = load_runs(
        [str(tmp_path / "gemm.window.json")], _base(), peak_tflops={"bf16": PEAK_TFLOPS}
    )
    assert not warnings and [r.label for r in runs] == ["gemm-450"] and runs[0].group == "capped"
    assert set(runs[0].by_gpu()) == {"0", "1"} and len(runs[0].samples) > 10
    # 300 TFLOP/s at 60% of the clock is half of what the matrix units can do there.
    assert all(s.matrix == pytest.approx(0.5) and s.hbm == pytest.approx(0.1) for s in runs[0].samples)
    assert all(s.limit_w == 450.0 for s in runs[0].samples)
