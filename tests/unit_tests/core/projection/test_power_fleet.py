###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""GPU-to-GPU variation, thermal limits and throttle telemetry of the power model."""

from __future__ import annotations

import json
import math
import struct
from types import SimpleNamespace

import pytest

from primus.core.projection.power import PowerConfig, project_power
from primus.core.projection.power.fleet import (
    FleetConfig,
    GPUUnit,
    ThermalPath,
    calibration_clocks_mhz,
    clocked_factors,
    expected_slowest_clock,
    fit_thermal_path,
    fit_thermal_transient,
    rebase_units,
    solve_group,
    spread_of,
    units_from_clocks,
    units_from_spread,
)
from primus.core.projection.power.footprint import IterationBreakdown, WorkloadFootprint
from primus.core.projection.power.model import ParametricPowerModel, Phase
from primus.core.projection.power.specs import GPUPowerProfile, PowerCoefficients
from primus.core.projection.power.throttle import (
    POWER_LIMIT,
    REASONS,
    ThrottleCounters,
    ThrottleWindow,
    counters_from_gpu_metrics,
    parse_firmware_table,
    summarize_shares,
    throttle_shares,
)


def _profile(alpha=2.0):
    return GPUPowerProfile(
        name="test",
        tbp_w=1000.0,
        peak_clock_mhz=2000.0,
        idle_w=200.0,
        alpha=alpha,
        coefficients=PowerCoefficients(busy_w=200.0, matrix_w=800.0, hbm_w=100.0, link_w=50.0),
        min_clock_mhz=400.0,
    )


def _phases():
    return [
        Phase("matrix", 80.0, busy=1.0, matrix=0.9, hbm=0.1, clock_sensitivity=1.0),
        Phase("memory", 20.0, busy=1.0, matrix=0.0, hbm=0.8, clock_sensitivity=0.2),
    ]


# ---------------------------------------------------------------------------
# Average (thermal) limit in the solver
# ---------------------------------------------------------------------------


def test_average_limit_above_the_capped_average_changes_nothing():
    model = ParametricPowerModel(_profile())
    plain = model.solve(_phases(), cap_w=900.0)
    limited = model.solve(_phases(), cap_w=900.0, average_limit_w=plain.avg_power_w + 50.0)
    assert not limited.average_limited
    assert limited.iteration_ms == pytest.approx(plain.iteration_ms)


def test_average_limit_lowers_the_clock_until_the_average_fits():
    model = ParametricPowerModel(_profile())
    plain = model.solve(_phases(), cap_w=1000.0)
    limited = model.solve(_phases(), cap_w=1000.0, average_limit_w=600.0)
    assert limited.average_limited and limited.feasible
    assert limited.avg_power_w == pytest.approx(600.0, rel=2e-3)
    assert limited.iteration_ms > plain.iteration_ms
    # The instantaneous cap still holds for every phase.
    assert all(p.power_w <= 1000.0 * 1.001 for p in limited.phases)


def test_average_limit_below_the_minimum_clock_power_is_infeasible():
    model = ParametricPowerModel(_profile())
    sol = model.solve(_phases(), cap_w=1000.0, average_limit_w=150.0)
    assert not sol.feasible
    assert any("average limit" in w for w in sol.warnings)


# ---------------------------------------------------------------------------
# Units and groups
# ---------------------------------------------------------------------------


def test_units_from_spread_are_ordered_and_centred():
    units = units_from_spread(0.03, 8)
    factors = [u.clocked_factor for u in units]
    assert factors == sorted(factors)
    assert factors[0] < 1.0 < factors[-1]
    assert math.prod(factors) == pytest.approx(1.0, rel=1e-9)  # symmetric in the log
    assert [u.clocked_factor for u in units_from_spread(0.0, 4)] == [1.0] * 4


def test_expected_slowest_clock_matches_the_group_solve_for_a_clocked_phase():
    # One fully clocked phase and no static power: the closed form is exact.
    profile = GPUPowerProfile(
        name="t",
        tbp_w=1000.0,
        peak_clock_mhz=2000.0,
        idle_w=0.0,
        alpha=2.0,
        coefficients=PowerCoefficients(busy_w=0.0, matrix_w=2000.0, hbm_w=0.0, link_w=0.0),
        min_clock_mhz=200.0,
    )
    phases = [Phase("matrix", 100.0, busy=1.0, matrix=1.0)]
    units = units_from_spread(0.04, 8)
    group = solve_group(profile, phases, units, cap_w=1000.0, coupling="synchronous")
    assert group.rate_factor == pytest.approx(expected_slowest_clock(0.04, 8, 2.0), rel=1e-6)
    assert group.rate_factor < 1.0


def test_no_loss_when_the_cap_does_not_bind():
    profile = _profile()
    phases = [Phase("light", 100.0, busy=0.5, matrix=0.1)]
    group = solve_group(profile, phases, units_from_spread(0.05, 8), cap_w=1000.0)
    assert group.rate_factor == pytest.approx(1.0)
    assert all(u.wait_ms == 0.0 for u in group.units)


def test_synchronous_group_runs_at_its_slowest_gpu_and_the_others_wait():
    profile = _profile()
    units = units_from_spread(0.04, 4)
    sync = solve_group(profile, _phases(), units, cap_w=700.0, coupling="synchronous")
    indep = solve_group(profile, _phases(), units, cap_w=700.0, coupling="independent")
    slowest = max(u.solution.iteration_ms for u in sync.units)
    assert sync.iteration_ms == pytest.approx(slowest)
    assert sync.units[0].wait_ms > 0 and sync.units[-1].wait_ms == pytest.approx(0.0)
    # Independent replicas lose less than a synchronous group.
    assert sync.iteration_ms > indep.iteration_ms
    assert indep.rate_factor == pytest.approx(
        sync.nominal.iteration_ms * sum(1 / u.solution.iteration_ms for u in indep.units) / 4
    )
    # A waiting GPU draws less than it does while computing under the cap.
    first = sync.units[0]
    assert first.avg_power_w < first.solution.avg_power_w


def test_thermal_path_caps_only_the_hot_gpu():
    profile = _profile()
    cool = GPUUnit("cool", thermal=ThermalPath(inlet_c=30.0, resistance_c_per_w=0.06, limit_c=100.0))
    hot = GPUUnit("hot", thermal=ThermalPath(inlet_c=55.0, resistance_c_per_w=0.06, limit_c=100.0))
    assert cool.thermal.sustainable_power_w == pytest.approx(1166.67, rel=1e-4)
    assert hot.thermal.sustainable_power_w == pytest.approx(750.0)
    group = solve_group(profile, _phases(), [cool, hot], cap_w=1000.0, coupling="independent")
    by = {u.unit.name: u for u in group.units}
    assert not by["cool"].thermally_limited and by["hot"].thermally_limited
    assert by["hot"].solution.avg_power_w == pytest.approx(750.0, rel=2e-3)
    assert group.thermally_limited_units == 1 and group.warnings
    # A cap below the sustainable power removes the thermal limit.
    capped = solve_group(profile, _phases(), [cool, hot], cap_w=700.0, coupling="independent")
    assert capped.thermally_limited_units == 0


def test_group_rejects_bad_input():
    with pytest.raises(ValueError):
        solve_group(_profile(), _phases(), [GPUUnit()], coupling="ring")
    with pytest.raises(ValueError):
        solve_group(_profile(), _phases(), [])


def _breakdown():
    return IterationBreakdown(
        iteration_ms=1000.0,
        compute_span_ms=900.0,
        bubble_ms=50.0,
        exposed_comm_ms=60.0,
        optimizer_ms=40.0,
        overlapped_comm_ms=200.0,
    )


def test_project_power_with_fleet_spread(capsys):
    fp = WorkloadFootprint(matrix_utilization=0.75, matrix_hbm_utilization=0.5, source="simulation")
    args = (_breakdown(), 8 * 4096 * 4, 16, 2, 8)
    plain = project_power(*args, gpu_arch="mi355x", footprint=fp, cap_w=900)
    cfg = PowerConfig.from_dict(
        {"power": {"fleet": {"clocked_power_spread": 0.04, "group_size": 8}, "cap_sweep_w": [1100, 900]}}
    )
    rep = project_power(*args, gpu_arch="mi355x", footprint=fp, cap_w=900, config=cfg)
    assert plain.group is None
    assert rep.group is not None and len(rep.group.units) == 8
    # The nominal solution is unchanged; the reported rate is the group's.
    assert rep.solution.iteration_ms == pytest.approx(plain.solution.iteration_ms)
    assert rep.capped_tokens_per_s_per_gpu < plain.capped_tokens_per_s_per_gpu
    assert rep.capped_tokens_per_s_per_gpu == pytest.approx(
        plain.capped_tokens_per_s_per_gpu * rep.group.rate_factor
    )
    # The sweep sees the group as well.
    at900 = next(r for r in rep.cap_sweep if r["cap_w"] == 900)
    assert at900["tokens_per_s_per_gpu"] == pytest.approx(rep.capped_tokens_per_s_per_gpu)
    d = rep.as_dict()
    assert d["group"]["coupling"] == "synchronous"
    json.dumps(d)
    rep.print()
    out = capsys.readouterr().out
    assert "GPU Group (synchronous, 8 GPUs):" in out and "Power Feasible: yes" in out


def test_project_power_with_measured_units_and_thermal_limit(capsys):
    cfg = PowerConfig.from_dict(
        {
            "power": {
                "fleet": {
                    "coupling": "independent",
                    "thermal": {"inlet_c": 30, "resistance_c_per_w": 0.05, "limit_c": 100},
                    "units": [
                        {"name": "front", "clocked_factor": 0.98},
                        {
                            "name": "rear",
                            "clocked_factor": 1.03,
                            "thermal": {"inlet_c": 60, "resistance_c_per_w": 0.05, "limit_c": 100},
                        },
                    ],
                }
            }
        }
    )
    rep = project_power(_breakdown(), 1000, 2, 1, 2, gpu_arch="mi355x", config=cfg, cap_w=1400)
    by = {u.unit.name: u for u in rep.group.units}
    assert by["front"].unit.thermal.sustainable_power_w == pytest.approx(1400.0)
    assert by["rear"].thermally_limited and not by["front"].thermally_limited
    assert by["rear"].solution.avg_power_w <= 800.0 * 1.003
    rep.print()
    out = capsys.readouterr().out
    assert "thermally limited GPUs: 1" in out
    assert "limited by temperature" in out


def test_units_from_clocks_and_reference():
    units = units_from_clocks({"a": 2000.0, "b": 1920.0, "c": 2080.0}, alpha=2.0)
    by = {u.name: u.clocked_factor for u in units}
    assert by["a"] == pytest.approx(1.0)
    assert by["b"] == pytest.approx((1920 / 2000) ** -2.0) and by["b"] > 1.0 > by["c"]
    slow = {u.name: u.clocked_factor for u in rebase_units(units, "slowest")}
    assert slow["b"] == pytest.approx(1.0) and max(slow.values()) == pytest.approx(1.0)
    named = {u.name: u.clocked_factor for u in rebase_units(units, "c")}
    assert named["c"] == pytest.approx(1.0) and named["b"] > named["a"] > 1.0
    with pytest.raises(ValueError):
        rebase_units(units, "z")
    assert units_from_clocks({}, 2.0) == []


def test_units_from_clocks_with_idle_power():
    # Two GPUs with the same clocked factor; one idles 30 W higher, so under a binding limit it has less to spend
    # on the clock.  With the idle power known, the clock difference is attributed to the static offset.
    alpha, budget = 2.0, 600.0
    clocks = {"cool": 2000.0, "warm": 2000.0 * ((budget - 30.0) / budget) ** (1 / alpha), "mid": 2000.0}
    idle = {"cool": 150.0, "warm": 180.0, "mid": 150.0}
    plain = {u.name: u for u in units_from_clocks(clocks, alpha)}
    assert plain["warm"].clocked_factor > 1.04 and plain["warm"].idle_offset_w == 0.0
    units = {u.name: u for u in units_from_clocks(clocks, alpha, idle_w=idle, clocked_budget_w=budget)}
    assert units["warm"].idle_offset_w == pytest.approx(30.0)
    assert units["warm"].clocked_factor == pytest.approx(1.0, rel=1e-9)
    assert units["cool"].clocked_factor == pytest.approx(1.0) and units["cool"].idle_offset_w == 0.0
    # The profile a unit is solved with carries the offset.
    assert units["warm"].profile(_profile()).idle_w == pytest.approx(_profile().idle_w + 30.0)
    # Rebased on the warm GPU, the others are 30 W below it.
    rebased = {u.name: u for u in rebase_units(list(units.values()), "warm")}
    assert rebased["cool"].idle_offset_w == pytest.approx(-30.0)
    cfg = FleetConfig.from_dict({"unit_clocks_mhz": clocks, "unit_idle_w": idle})
    assert cfg.configured
    got = {u.name: u for u in cfg.group_units(3, alpha, budget)}
    assert got["warm"].idle_offset_w == pytest.approx(30.0)


def test_reference_slowest_keeps_the_projected_rate():
    # Times measured on a synchronous group already run at the slowest GPU: the spread must not slow them again.
    profile = _profile()
    cfg = FleetConfig.from_dict({"clocked_power_spread": 0.05, "group_size": 8, "reference": "slowest"})
    group = cfg.solve(profile, _phases(), 8, cap_w=700.0)
    assert group.rate_factor == pytest.approx(1.0, rel=1e-6)
    assert group.avg_power_w < group.nominal.avg_power_w  # the other GPUs wait below the cap


def test_fleet_from_hardware_calibration(capsys):
    calib = {
        "per_rank": [
            {"rank": 0, "observed_sclk_median_mhz": 2000.0, "effective_clock_mhz": 2010.0},
            {"rank": 1, "observed_sclk_median_mhz": 1900.0, "effective_clock_mhz": 1905.0},
            {"rank": 2, "error": "boom"},
            {"rank": 3, "observed_sclk_median_mhz": 2040.0, "effective_clock_mhz": 1525.0},
        ]
    }
    assert calibration_clocks_mhz(calib) == {"rank0": 2000.0, "rank1": 1900.0, "rank3": 2040.0}
    # Falls back to the back-calculated clock when a GPU has no live clock.
    calib2 = {
        "per_rank": [{"rank": 0, "effective_clock_mhz": 2010.0}, {"rank": 1, "effective_clock_mhz": 1905.0}]
    }
    assert calibration_clocks_mhz(calib2) == {"rank0": 2010.0, "rank1": 1905.0}
    assert calibration_clocks_mhz(None) == {}

    cfg = PowerConfig.from_dict({"power": {"fleet": {"from_calibration": True}}})
    args = (_breakdown(), 1000, 4, 1, 4)
    plain = project_power(*args, gpu_arch="mi355x", cap_w=900)
    rep = project_power(*args, gpu_arch="mi355x", cap_w=900, config=cfg, hardware_calibration=calib)
    names = [u.unit.name for u in rep.group.units]
    assert names == ["rank0", "rank1", "rank3"]
    by = {u.unit.name: u for u in rep.group.units}
    assert by["rank0"].unit.clocked_factor == pytest.approx(1.0)  # the benchmark's times are rank 0's
    # Rank 1 is slower than rank 0, and the step waits for it.
    assert rep.group.iteration_ms == pytest.approx(by["rank1"].solution.iteration_ms)
    assert rep.capped_tokens_per_s_per_gpu < plain.capped_tokens_per_s_per_gpu
    # Without calibration data the option is reported and ignored.
    none = project_power(*args, gpu_arch="mi355x", cap_w=900, config=cfg)
    assert none.group is None
    assert "no per-GPU clocks" in capsys.readouterr().out


def test_fleet_config_rejects_unknown_coupling():
    with pytest.raises(ValueError):
        FleetConfig.from_dict({"coupling": "ring"})
    assert not FleetConfig.from_dict({}).configured


def test_power_sample_records_throttle(tmp_path, monkeypatch):
    from primus.core.projection.power import cli as power_cli
    from primus.core.projection.power import telemetry, throttle
    from primus.core.projection.power.telemetry import TelemetrySample

    class FakeSampler:
        def __init__(self, device):
            self.device, self.samples = device, []

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            import time as _t

            now = _t.time()
            self.samples = [
                TelemetrySample(timestamp=now - 0.5 + 0.01 * i, power_w=700.0, device=str(self.device))
                for i in range(60)
            ]

    seq = iter([_counters(0.0, 0, 0, 0), _counters(1.0, 1000, 900, 0, temperature_c=70.0)])
    monkeypatch.setattr(telemetry, "make_telemetry_sampler", lambda d, interval_s=0.02: FakeSampler(d))
    monkeypatch.setattr(throttle, "make_throttle_readers", lambda devices: {"0": lambda: next(seq)})
    out = tmp_path / "t.jsonl"
    args = SimpleNamespace(
        device=[0], command=None, duration_s=0.05, interval_ms=10.0, pre_roll_s=0.02, out=str(out)
    )
    power_cli.run_power_sample(args)
    doc = json.loads((tmp_path / "t.window.json").read_text())
    assert doc["throttle"]["summary"]["states"] == {"power": 1}
    assert doc["throttle"]["devices"][0]["shares"][POWER_LIMIT] == pytest.approx(0.9)


# ---------------------------------------------------------------------------
# Fitting per-GPU parameters
# ---------------------------------------------------------------------------


def test_clocked_factors_recover_the_factors_used_to_generate_the_points():
    profile = _profile(alpha=2.0)
    true = {"a": 0.96, "b": 1.0, "c": 1.05}
    points = {}
    for name, k in true.items():
        pts = []
        for limit in (1000.0, 800.0, 600.0):
            # Clock a GPU with factor k reaches at this limit for a load of 900 W clocked power at peak clock.
            clock = math.sqrt((limit - profile.idle_w) / (900.0 * k))
            pts.append((limit, clock))
        points[name] = pts
    got = clocked_factors(points, profile)
    for name, k in true.items():
        assert got[name] == pytest.approx(k, rel=1e-6)
    assert spread_of(list(got.values())) == pytest.approx(spread_of(list(true.values())))
    assert spread_of([1.0]) == 0.0


def test_fit_thermal_path_steady_state():
    path = fit_thermal_path([400.0, 700.0, 1000.0], [54.0, 72.0, 90.0], limit_c=100.0)
    assert path.resistance_c_per_w == pytest.approx(0.06)
    assert path.inlet_c == pytest.approx(30.0)
    assert path.sustainable_power_w == pytest.approx(1166.67, rel=1e-4)
    assert fit_thermal_path([500.0], [60.0], limit_c=100.0) is None


def test_fit_thermal_transient_recovers_the_path():
    inlet, r, tau = 35.0, 0.065, 40.0
    t, temp, times, power, temps = 0.0, 45.0, [], [], []
    for i in range(600):
        p = 150.0 if i < 50 else 950.0 if i < 400 else 500.0
        times.append(t)
        power.append(p)
        temps.append(round(temp * 4) / 4)  # coarse sensor
        temp += (inlet + r * p - temp) / tau * 0.5
        t += 0.5
    path = fit_thermal_transient(times, power, temps, limit_c=100.0)
    assert path.resistance_c_per_w == pytest.approx(r, rel=0.05)
    assert path.inlet_c == pytest.approx(inlet, abs=2.0)
    assert path.time_constant_s == pytest.approx(tau, rel=0.1)
    assert fit_thermal_transient(times[:4], power[:4], temps[:4], limit_c=100.0) is None


# ---------------------------------------------------------------------------
# Throttle telemetry
# ---------------------------------------------------------------------------


def _counters(t, ticks, ppt, thm, **kw):
    res = {r: 0 for r in REASONS}
    res[POWER_LIMIT] = ppt
    res["socket_temperature"] = thm
    return ThrottleCounters(timestamp=t, ticks=ticks, residency=res, **kw)


def test_throttle_shares_and_state():
    a = _counters(0.0, 1000, 100, 10, energy_j={"socket": 0.0, "memory": 5.0})
    b = _counters(10.0, 11000, 8100, 10, energy_j={"socket": 9000.0, "memory": 305.0}, temperature_c=71.0)
    s = throttle_shares(a, b)
    assert s.power_limited == pytest.approx(0.8) and s.thermal == 0.0
    assert s.state() == "power"
    assert s.domain_power_w == {"socket": pytest.approx(900.0), "memory": pytest.approx(30.0)}
    assert "power limit 80%" in s.describe()
    hot = throttle_shares(a, _counters(10.0, 11000, 8100, 5010))
    assert hot.thermal == pytest.approx(0.5) and hot.state() == "thermal"
    # A regulator-temperature throttle holds the clock at its floor: reported apart from the regulated kind.
    first, last = _counters(0.0, 0, 0, 0), _counters(10.0, 10000, 0, 0)
    last.residency["regulator_temperature"] = 9000
    vr = throttle_shares(first, last)
    assert vr.clamped == pytest.approx(0.9) and vr.state() == "clamped"
    assert "clamped to the clock floor 90%" in vr.describe()
    assert throttle_shares(a, a) is None


def test_throttle_shares_handle_counter_wrap():
    top = (1 << 32) - 500
    s = throttle_shares(_counters(0.0, top, top, 0), _counters(1.0, 500, 250, 0))
    assert s.ticks == 1000
    assert s.power_limited == pytest.approx(0.75)


def test_counters_from_gpu_metrics():
    m = {
        "accumulation_counter": 5000,
        "ppt_residency_acc": 1200,
        "socket_thm_residency_acc": 7,
        "vr_thm_residency_acc": 0,
        "hbm_thm_residency_acc": "N/A",
        "prochot_residency_acc": 0,
        "temperature_hotspot": 66,
        "temperature_mem": "N/A",
    }
    c = counters_from_gpu_metrics(m, device="3", timestamp=1.0)
    assert c.ticks == 5000 and c.residency[POWER_LIMIT] == 1200
    assert "memory_temperature" not in c.residency
    assert c.temperature_c == 66.0 and c.memory_temperature_c is None
    # A driver that does not export the residencies.
    assert counters_from_gpu_metrics({"accumulation_counter": "N/A"}) is None
    assert counters_from_gpu_metrics({"accumulation_counter": 5, "ppt_residency_acc": "N/A"}) is None


def _table(version=17, limit_w=1000.0, size=1920):
    blob = bytearray(size)
    struct.pack_into("<HHIII", blob, 0, size, 0, 1, 2, version)
    struct.pack_into("<I", blob, 16, 123456)
    struct.pack_into("<I", blob, 20, int(71.5 * 1024))
    struct.pack_into("<I", blob, 56, int(limit_w * 1024))
    struct.pack_into("<I", blob, 64, int(998.0 * 1024))
    struct.pack_into("<Q", blob, 76, 65536 * 50)
    struct.pack_into("<Q", blob, 108, 65536 * 3)
    struct.pack_into("<I", blob, 120, int(1690.0 * 1024))
    struct.pack_into("<I", blob, 1368, 6000)
    struct.pack_into("<I", blob, 1372, 42)
    return bytes(blob)


def test_parse_firmware_table():
    c = parse_firmware_table(_table(), device="89", timestamp=2.0)
    assert c.ticks == 123456
    assert c.residency[POWER_LIMIT] == 6000 and c.residency["socket_temperature"] == 42
    assert c.temperature_c == pytest.approx(71.5)
    assert c.power_limit_w == pytest.approx(1000.0) and c.power_w == pytest.approx(998.0)
    assert c.clock_limit_mhz == pytest.approx(1690.0)
    assert c.energy_j["socket"] == pytest.approx(50.0) and c.energy_j["memory"] == pytest.approx(3.0)
    # Unknown layouts are refused, not guessed.
    assert parse_firmware_table(_table(version=12)) is None
    assert parse_firmware_table(_table(limit_w=0.0)) is None
    assert parse_firmware_table(b"\x00" * 100) is None


def test_throttle_window_and_summary():
    seq = {
        "0": iter([_counters(0.0, 0, 0, 0), _counters(5.0, 5000, 5000, 0)]),
        "1": iter([_counters(0.0, 0, 0, 0), _counters(5.0, 5000, 1000, 2500)]),
        "2": iter([None, None]),
    }
    w = ThrottleWindow({k: (lambda it=it: next(it)) for k, it in seq.items()}).start()
    shares = w.stop()
    assert sorted(s.device for s in shares) == ["0", "1"]
    summ = summarize_shares(shares)
    assert summ["num_devices"] == 2 and summ["states"] == {"power": 1, "thermal": 1}
    assert summ[POWER_LIMIT]["mean"] == pytest.approx(0.6) and summ[POWER_LIMIT]["max"] == pytest.approx(1.0)
    assert summarize_shares([]) == {}
