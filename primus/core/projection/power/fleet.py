###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""GPU-to-GPU variation and thermal limits on top of the per-GPU power model.

The power model describes one nominal GPU.  Real GPUs differ in two ways that
matter once a power limit binds:

* **Clocked power.**  At the same clock and the same work, GPU *g* draws
  ``kappa_g`` times the nominal clocked power.  Under a limit it therefore
  reaches a different clock: ``s_g = s_nominal * kappa_g ** (-1 / alpha)`` for a
  phase that is limited.
* **Cooling.**  The firmware holds each GPU below a temperature limit.  With a
  thermal path ``T = T_in + R * P`` the GPU sustains at most
  ``(T_limit - T_in) / R`` watts on average, which acts as a per-GPU cap on the
  average power below whatever cap the operator set.

How the variation shows up depends on how the GPUs are coupled:

``synchronous``  a training step or a tensor-parallel server advances at the
                 pace of its slowest GPU; the others wait.
``independent``  replicas each run at their own pace; the group rate is the
                 mean of the per-GPU rates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from statistics import NormalDist
from typing import Any, Dict, List, Optional, Sequence, Tuple

from primus.core.projection.power.model import (
    ParametricPowerModel,
    Phase,
    PowerSolution,
)
from primus.core.projection.power.specs import GPUPowerProfile, PowerCoefficients

COUPLINGS = ("synchronous", "independent")


@dataclass(frozen=True)
class ThermalPath:
    """Steady-state junction temperature of one GPU as a function of its power."""

    inlet_c: float
    resistance_c_per_w: float
    limit_c: float
    time_constant_s: Optional[float] = None

    def temperature_c(self, power_w: float) -> float:
        return self.inlet_c + self.resistance_c_per_w * power_w

    @property
    def sustainable_power_w(self) -> float:
        if self.resistance_c_per_w <= 0:
            return math.inf
        return max(0.0, (self.limit_c - self.inlet_c) / self.resistance_c_per_w)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "inlet_c": self.inlet_c,
            "resistance_c_per_w": self.resistance_c_per_w,
            "limit_c": self.limit_c,
            "time_constant_s": self.time_constant_s,
            "sustainable_power_w": self.sustainable_power_w,
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> Optional["ThermalPath"]:
        if not data:
            return None
        return cls(
            inlet_c=float(data["inlet_c"]),
            resistance_c_per_w=float(data["resistance_c_per_w"]),
            limit_c=float(data["limit_c"]),
            time_constant_s=float(data["time_constant_s"]) if data.get("time_constant_s") else None,
        )


@dataclass(frozen=True)
class GPUUnit:
    """One GPU's deviation from the nominal profile."""

    name: str = "nominal"
    clocked_factor: float = 1.0  # clocked power at equal clock and work, relative to the profile
    idle_offset_w: float = 0.0
    thermal: Optional[ThermalPath] = None

    def profile(self, base: GPUPowerProfile) -> GPUPowerProfile:
        if self.clocked_factor == 1.0 and self.idle_offset_w == 0.0:
            return base
        c = base.coefficients
        return replace(
            base,
            idle_w=base.idle_w + self.idle_offset_w,
            coefficients=PowerCoefficients(
                busy_w=c.busy_w * self.clocked_factor,
                matrix_w=c.matrix_w * self.clocked_factor,
                hbm_w=c.hbm_w,
                link_w=c.link_w,
            ),
        )


def units_from_spread(spread: float, count: int, thermal: Optional[ThermalPath] = None) -> List[GPUUnit]:
    """*count* representative GPUs for a log-normal clocked-power factor with relative spread *spread*.

    The factors are the expected order statistics (Blom's approximation), so a group built from them shows the
    expected slowest and fastest GPU of a group of that size, not one random draw.
    """
    if count <= 0:
        return []
    if spread <= 0 or count == 1:
        return [GPUUnit(name=f"gpu{i}", thermal=thermal) for i in range(count)]
    nd = NormalDist()
    return [
        GPUUnit(
            name=f"gpu{i}",
            clocked_factor=math.exp(spread * nd.inv_cdf((i + 1 - 0.375) / (count + 0.25))),
            thermal=thermal,
        )
        for i in range(count)
    ]


def _median(values: Sequence[float]) -> float:
    vals = sorted(values)
    n = len(vals)
    return vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])


def units_from_clocks(
    clocks: Dict[str, float],
    alpha: float,
    thermal: Optional[ThermalPath] = None,
    idle_w: Optional[Dict[str, float]] = None,
    clocked_budget_w: Optional[float] = None,
) -> List[GPUUnit]:
    """GPUs from the clocks they reach under the same binding power limit and the same load.

    Under a limit that binds, the clocked power ``clocked_factor * clock ** alpha`` is what the limit leaves after
    the power that does not scale with the clock, so the factor relative to the median GPU is
    ``(clock / median clock) ** -alpha``.  If the limit did not bind the clocks are equal and so are the factors.

    *idle_w* is each GPU's measured idle power.  A GPU that idles higher (a warmer slot, more leakage) has that
    much less to spend on the clock; the difference from the median becomes its ``idle_offset_w``, and with
    *clocked_budget_w* (the limit minus the median GPU's unclocked power under this load) the clock difference it
    explains is taken out of the clocked factor.  Both are measured without changing any limit.
    """
    names = [n for n, v in clocks.items() if v and v > 0]
    if not names or alpha <= 0:
        return []
    mid = _median([clocks[n] for n in names])
    idle = {n: float(idle_w[n]) for n in names if idle_w and idle_w.get(n)}
    idle_mid = _median(list(idle.values())) if idle else 0.0
    units = []
    for n in names:
        offset = idle[n] - idle_mid if n in idle else 0.0
        factor = (clocks[n] / mid) ** (-alpha)
        if offset and clocked_budget_w and clocked_budget_w > abs(offset):
            factor *= (clocked_budget_w - offset) / clocked_budget_w
        units.append(GPUUnit(name=str(n), clocked_factor=factor, idle_offset_w=offset, thermal=thermal))
    return units


def rebase_units(units: Sequence[GPUUnit], reference: str = "median") -> List[GPUUnit]:
    """Rescale the factors so that the *reference* GPU is the one the profile and the projected times describe.

    ``median`` leaves them as they are; ``slowest`` makes the GPU with the largest factor the nominal one (times
    measured on a synchronous group already run at its pace); any other value names a GPU (times measured on that
    GPU, e.g. rank 0 of a benchmark).
    """
    units = list(units)
    if not units or reference in (None, "", "median"):
        return units
    if reference == "slowest":
        # The GPU that needs the most power for the same clock: largest static offset, then largest factor.
        ref = max(units, key=lambda u: (u.clocked_factor, u.idle_offset_w))
    else:
        named = [u for u in units if u.name == str(reference)]
        if not named:
            raise ValueError(f"power.fleet.reference '{reference}' is not 'median', 'slowest' or a GPU name")
        ref = named[0]
    return [
        replace(
            u,
            clocked_factor=u.clocked_factor / ref.clocked_factor,
            idle_offset_w=u.idle_offset_w - ref.idle_offset_w,
        )
        for u in units
    ]


def expected_slowest_clock(spread: float, count: int, alpha: float) -> float:
    """Clock of the slowest of *count* GPUs at a binding power limit, relative to the nominal GPU.

    Exact when clocked power dominates the headroom under the limit; otherwise use :func:`solve_group`.
    """
    if spread <= 0 or count <= 1 or alpha <= 0:
        return 1.0
    worst = units_from_spread(spread, count)[-1].clocked_factor
    return worst ** (-1.0 / alpha)


@dataclass
class UnitResult:
    unit: GPUUnit
    cap_w: float
    solution: PowerSolution
    wait_ms: float = 0.0
    avg_power_w: float = 0.0  # including the wait

    @property
    def thermally_limited(self) -> bool:
        return self.solution.average_limited

    def as_dict(self) -> Dict[str, Any]:
        return {
            "name": self.unit.name,
            "clocked_factor": self.unit.clocked_factor,
            "cap_w": self.cap_w,
            "sustainable_power_w": self.unit.thermal.sustainable_power_w if self.unit.thermal else None,
            "thermally_limited": self.thermally_limited,
            "iteration_ms": self.solution.iteration_ms,
            "effective_clock_fraction": self.solution.effective_clock_fraction,
            "wait_ms": self.wait_ms,
            "avg_power_w": self.avg_power_w,
            "feasible": self.solution.feasible,
        }


@dataclass
class GroupSolution:
    """A group of GPUs running the same phases under the same cap."""

    coupling: str
    cap_w: float
    units: List[UnitResult]
    nominal: PowerSolution
    iteration_ms: float
    avg_power_w: float
    warnings: List[str] = field(default_factory=list)

    @property
    def rate_factor(self) -> float:
        """Group rate over the rate of the same number of nominal GPUs with no thermal limit."""
        return self.nominal.iteration_ms / self.iteration_ms if self.iteration_ms > 0 else 0.0

    @property
    def slowdown(self) -> float:
        """Group iteration time over the uncapped nominal iteration time."""
        b = self.nominal.base_iteration_ms
        return self.iteration_ms / b if b > 0 else 1.0

    @property
    def feasible(self) -> bool:
        return all(u.solution.feasible for u in self.units)

    @property
    def thermally_limited_units(self) -> int:
        return sum(1 for u in self.units if u.thermally_limited)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "coupling": self.coupling,
            "cap_w": self.cap_w,
            "iteration_ms": self.iteration_ms,
            "nominal_iteration_ms": self.nominal.iteration_ms,
            "rate_factor": self.rate_factor,
            "slowdown": self.slowdown,
            "avg_power_w": self.avg_power_w,
            "nominal_avg_power_w": self.nominal.avg_power_w,
            "thermally_limited_units": self.thermally_limited_units,
            "feasible": self.feasible,
            "warnings": list(self.warnings),
            "units": [u.as_dict() for u in self.units],
        }


def solve_group(
    profile: GPUPowerProfile,
    phases: List[Phase],
    units: Sequence[GPUUnit],
    cap_w: Optional[float] = None,
    coupling: str = "synchronous",
    cap_mode: str = "instantaneous",
    base_clock_fraction: float = 1.0,
    wait_busy: float = 1.0,
) -> GroupSolution:
    """Solve every GPU of a group and couple them.

    Each GPU is solved with its own profile and, if it has a thermal path, with its sustainable power as a limit on
    the average.  In a synchronous group a GPU that finishes its iteration early waits for the slowest one; while
    it waits it draws the power of a phase with ``busy = wait_busy`` and no matrix or memory activity (a GPU
    spinning in a collective is busy without doing work).
    """
    if coupling not in COUPLINGS:
        raise ValueError(f"unknown coupling '{coupling}'")
    if not units:
        raise ValueError("a group needs at least one GPU")
    cap = float(cap_w) if cap_w else profile.tbp_w
    nominal = ParametricPowerModel(profile).solve(phases, cap, cap_mode, base_clock_fraction)
    results: List[UnitResult] = []
    for u in units:
        model = ParametricPowerModel(u.profile(profile))
        limit = u.thermal.sustainable_power_w if u.thermal else None
        sol = model.solve(
            phases,
            cap,
            cap_mode,
            base_clock_fraction,
            average_limit_w=limit if limit is not None and math.isfinite(limit) else None,
        )
        results.append(UnitResult(unit=u, cap_w=cap, solution=sol, avg_power_w=sol.avg_power_w))

    warnings: List[str] = []
    if coupling == "synchronous":
        t = max(r.solution.iteration_ms for r in results)
        wait = Phase("wait", 1.0, busy=wait_busy, matrix=0.0, hbm=0.0, link=0.0, clock_sensitivity=0.0)
        for r in results:
            r.wait_ms = t - r.solution.iteration_ms
            if r.wait_ms > 0 and t > 0:
                s = r.solution.effective_clock_fraction
                p_wait = ParametricPowerModel(r.unit.profile(profile)).phase_power_w(wait, s, s)
                r.avg_power_w = (r.solution.avg_power_w * r.solution.iteration_ms + p_wait * r.wait_ms) / t
    else:
        rates = [1.0 / r.solution.iteration_ms for r in results if r.solution.iteration_ms > 0]
        t = len(rates) / sum(rates) if rates else 0.0
    n_thermal = sum(1 for r in results if r.thermally_limited)
    if n_thermal:
        warnings.append(f"{n_thermal} of {len(results)} GPUs are limited by temperature, not by the cap")
    return GroupSolution(
        coupling=coupling,
        cap_w=cap,
        units=results,
        nominal=nominal,
        iteration_ms=t,
        avg_power_w=sum(r.avg_power_w for r in results) / len(results),
        warnings=warnings,
    )


@dataclass
class FleetConfig:
    """The ``power.fleet`` section of a power config.

    Either list the GPUs that were measured (``units``), or give the spread of the clocked-power factor and let
    the group be built from its expected order statistics::

        power:
          fleet:
            coupling: synchronous        # training step, tensor-parallel server; "independent" for replicas
            group_size: 8                # GPUs that advance together (default: all GPUs of the job)
            clocked_power_spread: 0.03   # standard deviation of log(clocked-power factor) over GPUs
            thermal: {inlet_c: 35, resistance_c_per_w: 0.06, limit_c: 100}
            units:                       # measured GPUs; overrides the spread
              - {name: gpu0, clocked_factor: 0.97}
              - {name: gpu1, clocked_factor: 1.04, thermal: {inlet_c: 48, resistance_c_per_w: 0.06, limit_c: 100}}
            unit_clocks_mhz: {gpu0: 2000, gpu1: 1920}   # or: clocks under the same binding limit and load
            unit_idle_w: {gpu0: 100, gpu1: 115}         # with the clocks: each GPU's idle power
            from_calibration: true       # or: the per-GPU clocks the benchmark's hardware calibration measured
            reference: median            # GPU the projected times describe: median, slowest, or a GPU name
    """

    coupling: str = "synchronous"
    group_size: Optional[int] = None
    clocked_power_spread: float = 0.0
    thermal: Optional[ThermalPath] = None
    units: List[GPUUnit] = field(default_factory=list)
    wait_busy: float = 1.0
    unit_clocks_mhz: Dict[str, float] = field(default_factory=dict)
    unit_idle_w: Dict[str, float] = field(default_factory=dict)
    from_calibration: bool = False
    reference: str = "median"

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "FleetConfig":
        data = data or {}
        thermal = ThermalPath.from_dict(data.get("thermal"))
        units = [
            GPUUnit(
                name=str(u.get("name", f"gpu{i}")),
                clocked_factor=float(u.get("clocked_factor", 1.0)),
                idle_offset_w=float(u.get("idle_offset_w", 0.0)),
                thermal=ThermalPath.from_dict(u.get("thermal")) or thermal,
            )
            for i, u in enumerate(data.get("units", []) or [])
        ]
        coupling = str(data.get("coupling", "synchronous"))
        if coupling not in COUPLINGS:
            raise ValueError(f"power.fleet.coupling must be one of {', '.join(COUPLINGS)}")
        return cls(
            coupling=coupling,
            group_size=int(data["group_size"]) if data.get("group_size") else None,
            clocked_power_spread=float(data.get("clocked_power_spread", 0.0) or 0.0),
            thermal=thermal,
            units=units,
            wait_busy=float(data.get("wait_busy", 1.0)),
            unit_clocks_mhz={str(k): float(v) for k, v in (data.get("unit_clocks_mhz") or {}).items()},
            unit_idle_w={str(k): float(v) for k, v in (data.get("unit_idle_w") or {}).items()},
            from_calibration=bool(data.get("from_calibration", False)),
            reference=str(data.get("reference", "median")),
        )

    @property
    def configured(self) -> bool:
        return bool(
            self.units or self.unit_clocks_mhz or self.clocked_power_spread > 0 or self.thermal is not None
        )

    def use_calibration(self, calibration: Optional[Dict[str, Any]]) -> bool:
        """Take the per-GPU clocks from a benchmark's hardware calibration (``from_calibration``).

        The benchmark's times are rank 0's, so rank 0 becomes the reference GPU.  Returns whether clocks from at
        least two GPUs were found.
        """
        if not self.from_calibration or self.units or self.unit_clocks_mhz:
            return False
        clocks = calibration_clocks_mhz(calibration)
        if len(clocks) < 2:
            return False
        self.unit_clocks_mhz = clocks
        if self.reference == "median" and "rank0" in clocks:
            self.reference = "rank0"
        return True

    def group_units(
        self, num_gpus: int, alpha: float = 0.0, clocked_budget_w: Optional[float] = None
    ) -> List[GPUUnit]:
        if self.units:
            units = list(self.units)
        elif self.unit_clocks_mhz:
            units = units_from_clocks(
                self.unit_clocks_mhz, alpha, self.thermal, self.unit_idle_w or None, clocked_budget_w
            )
        else:
            n = max(1, min(self.group_size or num_gpus, 4096))
            units = units_from_spread(self.clocked_power_spread, n, self.thermal)
        return rebase_units(units, self.reference)

    def solve(
        self,
        profile: GPUPowerProfile,
        phases: List[Phase],
        num_gpus: int,
        cap_w: Optional[float] = None,
        cap_mode: str = "instantaneous",
        base_clock_fraction: float = 1.0,
    ) -> GroupSolution:
        return solve_group(
            profile,
            phases,
            # The clocks were measured at the default limit; what it leaves for the clock is roughly the limit
            # minus idle power for the compute-bound load they were measured under.
            self.group_units(num_gpus, profile.alpha, profile.tbp_w - profile.idle_w),
            cap_w=cap_w,
            coupling=self.coupling,
            cap_mode=cap_mode,
            base_clock_fraction=base_clock_fraction,
            wait_busy=self.wait_busy,
        )


def calibration_clocks_mhz(calibration: Optional[Dict[str, Any]]) -> Dict[str, float]:
    """``{rank<N>: MHz}`` from a hardware-calibration payload: the clock each bench GPU held under the GEMM load.

    The live clock sampled during the timed GEMMs when the driver reports it, else the clock back-calculated from
    the GEMM times.  One source is used for all GPUs so that the ratios are consistent.
    """
    rows = [r for r in (calibration or {}).get("per_rank") or [] if isinstance(r, dict) and "error" not in r]
    for key in ("observed_sclk_median_mhz", "effective_clock_mhz"):
        if rows and all(r.get(key) for r in rows):
            return {f"rank{r['rank']}": float(r[key]) for r in rows}
    return {}


# ---------------------------------------------------------------------------
# Fitting the per-GPU parameters from telemetry
# ---------------------------------------------------------------------------


def clocked_factors(
    points: Dict[str, Sequence[Tuple[float, float]]],
    profile: GPUPowerProfile,
    static_w: Optional[float] = None,
) -> Dict[str, float]:
    """Clocked-power factor per GPU from operating points under the same workload.

    *points* maps a GPU to ``(power_w, clock_fraction)`` pairs, one per run; every GPU must have run the same
    workloads.  For each run the clocked power per unit of the clock term is compared with the median GPU's;
    a GPU's factor is its mean ratio over the runs.  *static_w* is the power that does not scale with the clock
    (idle plus memory and link terms); the profile's idle power when omitted.
    """
    static = profile.idle_w if static_w is None else static_w
    names = sorted(points)
    if not names:
        return {}
    runs = min(len(points[n]) for n in names)
    ratios: Dict[str, List[float]] = {n: [] for n in names}
    for i in range(runs):
        per = {}
        for n in names:
            power, clock = points[n][i]
            if power > static and clock > 0:
                per[n] = (power - static) / profile.clocked_scale(clock)
        if len(per) < 2:
            continue
        vals = sorted(per.values())
        mid = (
            vals[len(vals) // 2] if len(vals) % 2 else 0.5 * (vals[len(vals) // 2 - 1] + vals[len(vals) // 2])
        )
        for n, v in per.items():
            ratios[n].append(v / mid)
    return {n: sum(r) / len(r) for n, r in ratios.items() if r}


def spread_of(factors: Sequence[float]) -> float:
    """Relative spread (standard deviation of the log) of a set of clocked-power factors."""
    logs = [math.log(f) for f in factors if f > 0]
    if len(logs) < 2:
        return 0.0
    m = sum(logs) / len(logs)
    return math.sqrt(sum((x - m) ** 2 for x in logs) / (len(logs) - 1))


def _solve3(a: List[List[float]], b: List[float]) -> Optional[List[float]]:
    n = len(b)
    m = [row[:] + [bi] for row, bi in zip(a, b)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            return None
        m[col], m[piv] = m[piv], m[col]
        for r in range(n):
            if r != col:
                f = m[r][col] / m[col][col]
                for c in range(col, n + 1):
                    m[r][c] -= f * m[col][c]
    return [m[i][n] / m[i][i] for i in range(n)]


def _least_squares(rows: List[List[float]], y: List[float]) -> Optional[List[float]]:
    n = len(rows[0])
    ata = [[sum(r[i] * r[j] for r in rows) for j in range(n)] for i in range(n)]
    aty = [sum(r[i] * yi for r, yi in zip(rows, y)) for i in range(n)]
    return _solve3(ata, aty)


def fit_thermal_path(
    power_w: Sequence[float], temperature_c: Sequence[float], limit_c: float
) -> Optional[ThermalPath]:
    """Thermal path from steady-state points (one mean power and settled temperature per run)."""
    if len(power_w) < 2 or len(power_w) != len(temperature_c) or max(power_w) - min(power_w) < 1.0:
        return None
    sol = _least_squares([[1.0, p] for p in power_w], list(temperature_c))
    if sol is None or sol[1] <= 0:
        return None
    return ThermalPath(inlet_c=sol[0], resistance_c_per_w=sol[1], limit_c=limit_c)


def fit_thermal_transient(
    times_s: Sequence[float], power_w: Sequence[float], temperature_c: Sequence[float], limit_c: float
) -> Optional[ThermalPath]:
    """Thermal path from a trace that has not settled: ``dT/dt = (T_in + R * P - T) / tau``.

    Fitted in integrated form, which tolerates coarse temperature readings: over each step,
    ``T[i+1] - T[i] = a * dt + b * P * dt - c * T * dt`` with ``tau = 1 / c``, ``R = b / c`` and ``T_in = a / c``.
    Use samples from one continuous run that includes a change in power.
    """
    n = len(times_s)
    if n < 8 or n != len(power_w) or n != len(temperature_c):
        return None
    rows, y = [], []
    # Regress on cumulative integrals, anchored at the first sample, so that sensor quantisation averages out.
    ci = cp = ct = 0.0
    for i in range(n - 1):
        dt = times_s[i + 1] - times_s[i]
        if dt <= 0:
            continue
        ci += dt
        cp += 0.5 * (power_w[i] + power_w[i + 1]) * dt
        ct += 0.5 * (temperature_c[i] + temperature_c[i + 1]) * dt
        rows.append([ci, cp, -ct])
        y.append(temperature_c[i + 1] - temperature_c[0])
    if len(rows) < 6:
        return None
    sol = _least_squares(rows, y)
    if sol is None:
        return None
    a, b, c = sol
    if c <= 0 or b <= 0:
        return None
    return ThermalPath(inlet_c=a / c, resistance_c_per_w=b / c, limit_c=limit_c, time_constant_s=1.0 / c)
