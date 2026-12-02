###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Memory-side clocks under the power limiter (the profile's ``memory_throttle`` section)."""

from __future__ import annotations

import pytest

from primus.core.projection.power import (
    MemoryThrottle,
    ParametricPowerModel,
    Phase,
    TelemetrySample,
    fit_memory_policy,
    fit_power_profile,
)
from primus.core.projection.power.specs import (
    GPUPowerProfile,
    PowerCoefficients,
    load_profile_file,
    profile_from_mapping,
    resolve_power_profile,
)
from primus.core.projection.power.telemetry import (
    fill_memory_levels,
    memory_observation,
    parse_csv_rows,
    write_profile_yaml,
)

MEMORY = MemoryThrottle(
    speed_min=0.7,
    idle_drop_w=30.0,
    busy_drop_w=10.0,
    hbm_drop=0.4,
    hbm_activity_ref=0.6,
    cap_low_fraction=0.5,
)


def _profile(memory=MEMORY) -> GPUPowerProfile:
    return GPUPowerProfile(
        name="synthetic",
        tbp_w=1000.0,
        peak_clock_mhz=2000.0,
        idle_w=150.0,
        alpha=2.0,
        coefficients=PowerCoefficients(busy_w=200.0, matrix_w=700.0, hbm_w=600.0, link_w=40.0),
        min_clock_mhz=500.0,
        memory=memory,
    )


COPY = Phase("copy", 100.0, busy=1.0, hbm=1.0, clock_sensitivity=0.0)
GEMM = Phase("gemm", 100.0, busy=1.0, matrix=0.9, hbm=0.05, clock_sensitivity=1.0)


def test_level_policy():
    mt = MEMORY
    assert mt.level(1.0, 1.0) == pytest.approx(1.0)  # memory kept busy: top level at the default limit
    assert mt.level(1.0, 0.3) == pytest.approx(0.5)  # half the reference activity: half way down
    assert mt.level(0.75, 1.0) == pytest.approx(0.5)  # half way between the default limit and the floor
    assert mt.level(0.5, 1.0) == 0.0
    assert mt.level(0.3, 1.0) == 0.0
    assert mt.speed(1.0) == pytest.approx(1.0)
    assert mt.speed(0.0) == pytest.approx(0.7)
    assert mt.speed(0.5) == pytest.approx(0.85)


def test_memory_share_follows_hbm_activity():
    assert COPY.memory_share() == pytest.approx(1.0)
    assert GEMM.memory_share() == 0.0
    half = Phase("decode", 10.0, busy=1.0, hbm=0.5, clock_sensitivity=0.4)
    assert half.memory_share() == pytest.approx(0.3)
    assert Phase(
        "x", 10.0, hbm=0.5, clock_sensitivity=0.4, memory_sensitivity=0.9
    ).memory_share() == pytest.approx(0.6)
    # Only the memory-bound share stretches with the memory speed.
    assert half.stretched_time_ms(1.0, 1.0, memory_speed=0.5) == pytest.approx(10.0 * (0.4 + 0.3 / 0.5 + 0.3))
    assert COPY.stretched_time_ms(0.5, 1.0) == pytest.approx(100.0)


def test_profile_without_memory_section_is_unchanged():
    plain, mem = ParametricPowerModel(_profile(None)), ParametricPowerModel(_profile())
    for phases in ([COPY], [GEMM], [GEMM, COPY]):
        # Not limited: the memory section does nothing.
        a, b = plain.solve(phases, cap_w=5000.0), mem.solve(phases, cap_w=5000.0)
        assert b.memory_level == 1.0
        assert b.avg_power_w == pytest.approx(a.avg_power_w)
        assert b.iteration_ms == pytest.approx(a.iteration_ms)
    sol = plain.solve([COPY], cap_w=600.0)
    assert sol.memory_level == 1.0 and all(p.memory_level == 1.0 for p in sol.phases)


def test_copy_under_a_cap_slows_with_the_memory_level():
    plain, mem = ParametricPowerModel(_profile(None)), ParametricPowerModel(_profile())
    top = mem.phase_power_w(COPY)  # 150 + 200 + 600
    assert top == pytest.approx(950.0)
    # Without a memory clock the core clock is the only handle: the copy keeps its rate and cannot go below a floor.
    floor = plain.phase_power_w(COPY, plain.profile.min_clock_fraction)
    low_cap = plain.solve([COPY], cap_w=700.0)
    assert low_cap.slowdown == pytest.approx(1.0)
    assert not low_cap.feasible and low_cap.avg_power_w == pytest.approx(floor)
    # With it the copy slows by the memory speed and reaches the cap.
    sol = mem.solve([COPY], cap_w=700.0)
    assert sol.feasible
    assert sol.avg_power_w <= 700.0 + 1e-6
    assert sol.memory_level == pytest.approx(MEMORY.level(0.7, 1.0))
    assert sol.slowdown == pytest.approx(1.0 / MEMORY.speed(sol.memory_level))
    # At and below the policy's floor the level is 0 and the rate is the lowest one.
    deep = mem.solve([COPY], cap_w=450.0)
    assert deep.memory_level == 0.0
    assert deep.slowdown == pytest.approx(1.0 / 0.7)


def test_level_drops_further_when_the_core_clock_cannot_hold_the_cap():
    # Policy that would keep the top level down to a very low cap.
    lazy = ParametricPowerModel(
        _profile(MemoryThrottle(0.7, 30.0, 10.0, 0.4, hbm_activity_ref=0.6, cap_low_fraction=0.1))
    )
    assert lazy.solve([COPY], cap_w=700.0).memory_level == pytest.approx(lazy.profile.memory.level(0.7, 1.0))
    sol = lazy.solve([COPY], cap_w=520.0)
    assert sol.memory_level < lazy.profile.memory.level(0.52, 1.0)
    assert sol.feasible and sol.avg_power_w == pytest.approx(520.0, abs=1.0)
    assert sol.phases[0].clock_fraction == pytest.approx(lazy.profile.min_clock_fraction)


def test_compute_bound_phase_keeps_its_rate_and_gains_clock():
    plain, mem = ParametricPowerModel(_profile(None)), ParametricPowerModel(_profile())
    a, b = plain.solve([GEMM], cap_w=800.0), mem.solve([GEMM], cap_w=800.0)
    assert b.memory_level < 0.1  # the GEMM hardly uses the memory: lowest level
    # The watts saved on the memory side go to the core clock.
    assert b.phases[0].clock_fraction > a.phases[0].clock_fraction
    assert b.slowdown < a.slowdown
    assert b.avg_power_w == pytest.approx(800.0, abs=1.0)


def test_one_level_per_workload():
    mem = ParametricPowerModel(_profile())
    sol = mem.solve([GEMM, COPY], cap_w=800.0)
    assert len({p.memory_level for p in sol.phases}) == 1
    assert sol.memory_level == pytest.approx(MEMORY.level(0.8, 0.525))
    assert sol.as_dict()["memory_level"] == sol.memory_level


def test_memory_section_yaml_round_trip(tmp_path):
    path = tmp_path / "p.yaml"
    write_profile_yaml(_profile(), str(path), arch="synthetic")
    doc = load_profile_file(str(path))["synthetic"]
    assert doc["memory_throttle"]["speed_min"] == pytest.approx(0.7)
    back = profile_from_mapping("synthetic", doc)
    assert back.memory == MEMORY
    assert "memory_throttle" not in _profile(None).to_yaml_dict()
    assert resolve_power_profile("mi325x").memory is None
    assert resolve_power_profile("synthetic", profile_files=[str(path)]).memory == MEMORY


def test_memory_clock_columns_and_levels():
    headers = [
        "timestamp",
        "gpu",
        "power_w",
        "plimit_w",
        "sclk_mhz",
        "uclk_mhz",
        "fclk_mhz",
        "gfx_busy",
        "mem_util",
    ]
    rows = [
        dict(zip(headers, [1.0, 0, 900.0, 1000.0, 2000.0, 1500.0, 1800.0, 100, 60])),
        dict(zip(headers, [2.0, 0, 600.0, 600.0, 1200.0, 900.0, 1300.0, 100, 40])),
        dict(zip(headers, [3.0, 0, 750.0, 750.0, 1500.0, 1200.0, 1800.0, 100, 50])),
    ]
    samples = parse_csv_rows(rows, headers)
    assert [s.uclk_mhz for s in samples] == [1500.0, 900.0, 1200.0]
    assert [s.limit_w for s in samples] == [1000.0, 600.0, 750.0]
    assert samples[0].sclk_mhz == 2000.0 and samples[0].hbm == pytest.approx(0.6)
    ranges = fill_memory_levels(samples)
    assert ranges == {"uclk_mhz": (900.0, 1500.0), "fclk_mhz": (1300.0, 1800.0)}
    assert [s.memory_level for s in samples] == pytest.approx([1.0, 0.0, 0.75])
    fixed = [TelemetrySample(power_w=500.0, uclk_mhz=1500.0, fclk_mhz=1800.0) for _ in range(3)]
    assert fill_memory_levels(fixed) == {} and fixed[0].memory_level is None


def test_fit_memory_policy_recovers_reference_and_floor():
    truth = MemoryThrottle(hbm_activity_ref=0.7, cap_low_fraction=0.45)
    default_only = [(1.0, h, truth.level(1.0, h)) for h in (0.05, 0.3, 0.5, 1.0)]
    mt = fit_memory_policy(default_only, MemoryThrottle(speed_min=0.8))
    assert mt.hbm_activity_ref == pytest.approx(0.7)
    assert (
        mt.cap_low_fraction == 0.5 and mt.speed_min == 0.8
    )  # runs at the default limit do not move the floor
    capped = default_only + [(c, h, truth.level(c, h)) for c in (0.9, 0.7, 0.5) for h in (0.3, 1.0)]
    mt = fit_memory_policy(capped)
    assert mt.hbm_activity_ref == pytest.approx(0.7)
    assert mt.cap_low_fraction == pytest.approx(0.45)
    assert fit_memory_policy([], truth) == truth


def _synthetic_log(profile: GPUPowerProfile):
    """Limited and clock-limited runs of four workloads, as a firmware log would show them."""
    model, mt = ParametricPowerModel(profile), profile.memory
    samples = []
    workloads = {
        "copy": (1.0, 0.0, 1.0),
        "mix": (1.0, 0.4, 0.5),
        "gemm": (1.0, 0.9, 0.05),
        "idle": (0.0, 0.0, 0.0),
    }
    for name, (busy, matrix, hbm) in workloads.items():
        ph = Phase(name, 10.0, busy=busy, matrix=matrix, hbm=hbm, clock_sensitivity=1.0 if matrix else 0.0)
        for limited in (True, False):
            for k in range(12):
                if limited:  # at the default limit: the level the policy gives, clock from the limiter
                    level = mt.level(1.0, hbm) if busy else 1.0
                    s = 1.0
                    while model.phase_power_w(ph, s, 1.0, level) > profile.tbp_w and s > 0.3:
                        s -= 0.01
                    dev = f"{name}-limited"
                else:  # clock limits: levels and clocks set by hand
                    level, s = (0.0, 0.5, 1.0)[k % 3], 0.4 + 0.05 * (k % 5)
                    dev = f"{name}-clock-{k}"
                stretch = ph.stretched_time_ms(s, 1.0, mt.speed(level)) / ph.time_ms
                samples.append(
                    TelemetrySample(
                        power_w=model.phase_power_w(ph, s, 1.0, level),
                        sclk_mhz=s * profile.peak_clock_mhz,
                        busy=busy,
                        matrix=matrix,
                        hbm=hbm / stretch,
                        memory_level=level,
                        device=dev,
                    )
                )
    return samples


def test_fit_recovers_memory_section():
    truth = _profile(MemoryThrottle(0.7, 30.0, 10.0, 0.4, hbm_activity_ref=0.6, cap_low_fraction=0.5))
    # Let the copy exceed the board power at the top level so that it is held at the limit.
    truth = truth.with_overrides(
        coefficients=PowerCoefficients(busy_w=250.0, matrix_w=900.0, hbm_w=700.0, link_w=40.0)
    )
    samples = _synthetic_log(truth)
    obs = memory_observation([s for s in samples if s.device == "copy-limited"], truth.tbp_w)
    assert obs is not None and obs[0] == pytest.approx(1.0) and obs[2] == pytest.approx(1.0)
    assert memory_observation([s for s in samples if s.device == "idle-limited"], truth.tbp_w) is None

    base = resolve_power_profile("synthetic", overrides={"tbp_w": 1000, "peak_clock_mhz": 2000})
    report = fit_power_profile(samples, base, memory_speed_min=0.7)
    p = report.profile
    assert p.memory is not None
    assert p.alpha == pytest.approx(2.0)
    assert p.idle_w == pytest.approx(150.0, rel=1e-3)
    assert p.coefficients.hbm_w == pytest.approx(700.0, rel=1e-3)
    assert p.memory.idle_drop_w == pytest.approx(30.0, rel=1e-2)
    assert p.memory.busy_drop_w == pytest.approx(10.0, rel=5e-2)
    assert p.memory.hbm_drop == pytest.approx(0.4, rel=1e-2)
    assert p.memory.speed_min == pytest.approx(0.7)
    # The level is fitted against the activity measured under the limit, a little below the unlimited one.
    assert p.memory.hbm_activity_ref == pytest.approx(0.6, abs=0.06)
    assert "memory_throttle (power)" in report.fitted and "memory_throttle (level)" in report.fitted
    assert report.rmse_w < 1.0


def test_fit_without_memory_clock_keeps_base_section():
    base = _profile()
    samples = [TelemetrySample(power_w=300.0 + 400.0 * b, busy=b) for b in (0.2, 0.4, 0.6, 0.8, 1.0)]
    assert fit_power_profile(samples, base).profile.memory == MEMORY
    plain = fit_power_profile(samples, _profile(None), memory_speed_min=0.7)
    assert plain.profile.memory is None
    assert any("memory_speed_min" in w for w in plain.warnings)
