###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Phase-based GPU power model and power-cap solver.

An iteration is a list of :class:`Phase` objects (matrix compute, vector /
memory-bound compute, exposed communication, optimizer, pipeline bubble).  Each
phase carries its projected duration and four activities in [0, 1]:

``busy``    fraction of the phase the compute units are executing kernels
``matrix``  achieved matrix FLOP/s over peak matrix FLOP/s *at the running clock*
``hbm``     achieved HBM bandwidth over peak HBM bandwidth
``link``    fraction of the phase a scale-up / scale-out link is moving data

and ``clock_sensitivity`` -- the fraction of the phase whose duration scales
with ``1 / f`` (compute-bound work); the rest (memory, network) does not.

Board power for a phase at relative clock ``s = f / f_peak`` is::

    P(s) = P_idle + s**alpha * (C_busy*busy + C_matrix*matrix) + C_hbm*hbm' + C_link*link'

where ``hbm'`` and ``link'`` are the memory and link activities after the phase
has been stretched by the lower clock (same bytes over a longer time).  Below
the profile's ``clock_knee`` (when it sets one) the clocked factor falls
linearly with the clock instead of as ``s**alpha``: the supply voltage has
stopped falling, so only the frequency is left
(:meth:`GPUPowerProfile.clocked_scale`).

A profile may also describe the memory-side clocks (memory and fabric), which
a limiter lowers along with the core clock.  Their position is one ``level``
per workload, from 1 (top) to 0 (lowest).  Below the top level the memory-bound
share of a phase runs slower and the board draws less::

    t(s, level) = t0 * (b*s0/s + m/speed(level) + 1 - b - m)
    P(s, level) = P(s) - (1 - level) * (D_idle + D_busy*busy + drop*C_hbm*hbm')

with ``b`` the clock sensitivity and ``m`` the memory-bound share.  A limited
workload holds the level its average HBM activity and the depth of the cap
give (see :class:`~primus.core.projection.power.specs.MemoryThrottle`); a
profile without that section keeps the level at 1 and the model is unchanged.

Phase durations are taken to be at the relative clock ``s0`` the performance
projection ran at (1.0 = peak clock); the cap can only lower the clock from
there.  Under a power cap the firmware lowers the clock until board power fits.
Two control assumptions are supported:

``instantaneous`` (default) each phase is capped on its own -- power limits act
                  on millisecond windows, shorter than most training phases, so
                  a GEMM-heavy phase throttles even if the iteration average is
                  under the cap.
``average``       one clock for the whole iteration, chosen so the
                  time-averaged power fits (long averaging window).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from primus.core.projection.power.specs import GPUPowerProfile


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


@dataclass
class Phase:
    name: str
    time_ms: float
    busy: float = 1.0
    matrix: float = 0.0
    hbm: float = 0.0
    link: float = 0.0
    clock_sensitivity: float = 1.0
    # Clocked dynamic power relative to what the activities imply: below 1 for kernels that do the same work with
    # less switching energy (see kernel_factors.py).
    power_factor: float = 1.0
    # Share of the phase whose duration follows the memory-side clocks.  None: the share that does not follow the
    # core clock, times the HBM activity (the part of that time the memory runs at its full rate).
    memory_sensitivity: Optional[float] = None

    def memory_share(self) -> float:
        rest = 1.0 - _clamp01(self.clock_sensitivity)
        if self.memory_sensitivity is not None:
            return min(rest, _clamp01(self.memory_sensitivity))
        return rest * _clamp01(self.hbm)

    def stretched_time_ms(self, s: float, s0: float = 1.0, memory_speed: float = 1.0) -> float:
        """Duration at relative clock *s* of a phase timed at relative clock *s0* and the top memory level.

        *memory_speed* is the rate of memory-bound work relative to the top memory level.
        """
        b = _clamp01(self.clock_sensitivity)
        m = self.memory_share() if memory_speed < 1.0 else 0.0
        return self.time_ms * (b * s0 / s + m / max(memory_speed, 1e-6) + (1.0 - b - m))


@dataclass
class PhaseResult:
    name: str
    base_time_ms: float
    time_ms: float
    clock_fraction: float
    power_w: float
    energy_j: float
    capped: bool
    memory_level: float = 1.0

    def as_dict(self) -> Dict[str, float]:
        return {
            "name": self.name,
            "base_time_ms": self.base_time_ms,
            "time_ms": self.time_ms,
            "clock_fraction": self.clock_fraction,
            "power_w": self.power_w,
            "energy_j": self.energy_j,
            "capped": self.capped,
            "memory_level": self.memory_level,
        }


@dataclass
class PowerSolution:
    """Per-GPU power over one iteration, with and without the cap."""

    cap_w: float
    cap_mode: str
    phases: List[PhaseResult]
    base_iteration_ms: float
    iteration_ms: float
    avg_power_w: float
    peak_phase_power_w: float
    uncapped_avg_power_w: float
    uncapped_peak_phase_power_w: float
    base_clock_fraction: float = 1.0
    feasible: bool = True
    warnings: List[str] = field(default_factory=list)
    # Limit on the iteration-average power (thermal), and whether it lowered the clock below what the cap needs.
    average_limit_w: Optional[float] = None
    average_limited: bool = False
    # Position of the memory-side clocks under the limit (1: top), for profiles that describe them.
    memory_level: float = 1.0

    @property
    def slowdown(self) -> float:
        return self.iteration_ms / self.base_iteration_ms if self.base_iteration_ms > 0 else 1.0

    @property
    def energy_per_iteration_j(self) -> float:
        return sum(p.energy_j for p in self.phases)

    @property
    def effective_clock_fraction(self) -> float:
        """Time-weighted clock over the phases that execute kernels."""
        num = sum(p.clock_fraction * p.time_ms for p in self.phases if p.name != "bubble")
        den = sum(p.time_ms for p in self.phases if p.name != "bubble")
        return num / den if den > 0 else self.base_clock_fraction

    def as_dict(self) -> Dict[str, object]:
        return {
            "cap_w": self.cap_w,
            "cap_mode": self.cap_mode,
            "base_clock_fraction": self.base_clock_fraction,
            "base_iteration_ms": self.base_iteration_ms,
            "iteration_ms": self.iteration_ms,
            "slowdown": self.slowdown,
            "avg_power_w": self.avg_power_w,
            "peak_phase_power_w": self.peak_phase_power_w,
            "uncapped_avg_power_w": self.uncapped_avg_power_w,
            "uncapped_peak_phase_power_w": self.uncapped_peak_phase_power_w,
            "energy_per_iteration_j": self.energy_per_iteration_j,
            "effective_clock_fraction": self.effective_clock_fraction,
            "feasible": self.feasible,
            "average_limit_w": self.average_limit_w,
            "average_limited": self.average_limited,
            "memory_level": self.memory_level,
            "warnings": list(self.warnings),
            "phases": [p.as_dict() for p in self.phases],
        }


def _bisect_clock(fits: Callable[[float], bool], s_min: float, s_max: float) -> float:
    """Highest clock in [s_min, s_max] for which *fits* holds (monotone)."""
    if fits(s_max):
        return s_max
    if not fits(s_min):
        return s_min
    lo, hi = s_min, s_max
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if fits(mid):
            lo = mid
        else:
            hi = mid
    return lo


class ParametricPowerModel:
    """Board-power surrogate for one GPU; see the module docstring."""

    name = "parametric"

    def __init__(self, profile: GPUPowerProfile):
        self.profile = profile

    def _memory_speed(self, level: float) -> float:
        mt = self.profile.memory
        return mt.speed(level) if mt is not None and level < 1.0 else 1.0

    def phase_power_w(self, phase: Phase, s: float = 1.0, s0: float = 1.0, level: float = 1.0) -> float:
        """Board power of *phase* at relative clock *s* and memory level *level* (1: top)."""
        c = self.profile.coefficients
        mt = self.profile.memory
        s = max(s, 1e-6)
        if mt is None or level >= 1.0:
            level, low = 1.0, 0.0
        else:
            low = 1.0 - max(0.0, level)
        t = phase.stretched_time_ms(s, s0, self._memory_speed(level))
        stretch = t / phase.time_ms if phase.time_ms > 0 else 1.0
        clocked = (c.busy_w * _clamp01(phase.busy) + c.matrix_w * _clamp01(phase.matrix)) * max(
            phase.power_factor, 0.0
        )
        hbm_w = c.hbm_w * _clamp01(phase.hbm)
        unclocked = (hbm_w + c.link_w * _clamp01(phase.link)) / stretch
        power = self.profile.idle_w + self.profile.clocked_scale(s) * clocked + unclocked
        if low > 0.0:
            saved = (
                mt.idle_drop_w
                + mt.busy_drop_w * _clamp01(phase.busy)
                + _clamp01(mt.hbm_drop) * hbm_w / stretch
            )
            power -= low * saved
        return power

    def memory_level(self, phases: List[Phase], cap_w: float) -> float:
        """Memory level a workload limited at *cap_w* holds (1 without a memory section in the profile)."""
        mt = self.profile.memory
        total = sum(p.time_ms for p in phases)
        if mt is None or total <= 0:
            return 1.0
        activity = sum(_clamp01(p.hbm) * p.time_ms for p in phases) / total
        return mt.level(cap_w / self.profile.tbp_w, activity)

    def _evaluate(
        self, phases: List[Phase], clocks: List[float], s0: float, level: float = 1.0
    ) -> List[PhaseResult]:
        out = []
        speed = self._memory_speed(level)
        for ph, s in zip(phases, clocks):
            t = ph.stretched_time_ms(s, s0, speed)
            p = self.phase_power_w(ph, s, s0, level)
            out.append(
                PhaseResult(
                    name=ph.name,
                    base_time_ms=ph.time_ms,
                    time_ms=t,
                    clock_fraction=s,
                    power_w=p,
                    energy_j=p * t / 1000.0,
                    capped=s < s0 - 1e-9,
                    memory_level=level,
                )
            )
        return out

    def _average_power(self, phases: List[Phase], s: float, s0: float, level: float = 1.0) -> float:
        rs = self._evaluate(phases, [s] * len(phases), s0, level)
        t = sum(r.time_ms for r in rs)
        return sum(r.energy_j for r in rs) * 1000.0 / t if t > 0 else self.profile.idle_w

    def solve(
        self,
        phases: List[Phase],
        cap_w: Optional[float] = None,
        cap_mode: str = "instantaneous",
        base_clock_fraction: float = 1.0,
        average_limit_w: Optional[float] = None,
    ) -> PowerSolution:
        """Clock per phase that keeps board power under *cap_w* (default: TBP).

        *base_clock_fraction* is the relative clock the phase durations were
        projected at; it is also the highest clock the solve will pick.

        *average_limit_w* is a second limit on the iteration-average power, for
        limits that act on a long window whatever *cap_mode* says: the power a
        GPU can sustain thermally.  When the capped average exceeds it, one
        clock ceiling is lowered over all phases until the average fits.
        """
        if cap_mode not in ("instantaneous", "average"):
            raise ValueError(f"unknown cap_mode '{cap_mode}'")
        phases = [p for p in phases if p.time_ms > 0]
        cap = float(cap_w) if cap_w else self.profile.tbp_w
        s_min = self.profile.min_clock_fraction
        s0 = min(1.0, max(base_clock_fraction or 1.0, s_min))

        base = self._evaluate(phases, [s0] * len(phases), s0)
        base_t = sum(r.time_ms for r in base)
        base_avg = sum(r.energy_j for r in base) * 1000.0 / base_t if base_t > 0 else self.profile.idle_w
        base_peak = max((r.power_w for r in base), default=self.profile.idle_w)

        # The limiter moves the memory-side clocks only while it binds: a workload under the cap at the base clock
        # keeps the top level.  The level is one per workload, because these clocks move slower than phases change.
        level = 1.0
        if self.profile.memory is not None and (base_peak if cap_mode == "instantaneous" else base_avg) > cap:
            level = self.memory_level(phases, cap)
            if level > 0.0:
                # Where the core clock alone cannot hold the cap at that level, the limiter keeps lowering the
                # memory-side clocks: take the highest level at which the cap holds at the minimum clock.
                def holds(lv: float) -> bool:
                    if cap_mode == "instantaneous":
                        return all(self.phase_power_w(ph, s_min, s0, lv) <= cap for ph in phases)
                    return self._average_power(phases, s_min, s0, lv) <= cap

                if not holds(level):
                    level = _bisect_clock(holds, 0.0, level)

        if cap_mode == "instantaneous":
            clocks = [
                _bisect_clock(lambda s, ph=ph: self.phase_power_w(ph, s, s0, level) <= cap, s_min, s0)
                for ph in phases
            ]
        else:
            s = _bisect_clock(lambda s: self._average_power(phases, s, s0, level) <= cap, s_min, s0)
            clocks = [s] * len(phases)
        warnings: List[str] = []
        feasible = True
        average_limited = False
        if average_limit_w is not None and phases:

            def average_at(ceiling: float) -> float:
                rs = self._evaluate(phases, [min(c, ceiling) for c in clocks], s0, level)
                tt = sum(r.time_ms for r in rs)
                return sum(r.energy_j for r in rs) * 1000.0 / tt if tt > 0 else self.profile.idle_w

            if average_at(s0) > average_limit_w * 1.001:
                average_limited = True
                ceiling = _bisect_clock(lambda s: average_at(s) <= average_limit_w, s_min, s0)
                clocks = [min(c, ceiling) for c in clocks]
                if average_at(ceiling) > average_limit_w * 1.001:
                    feasible = False
                    warnings.append(
                        f"average power exceeds the {average_limit_w:.0f} W average limit even at the minimum clock"
                    )
        capped = self._evaluate(phases, clocks, s0, level)
        t = sum(r.time_ms for r in capped)
        avg = sum(r.energy_j for r in capped) * 1000.0 / t if t > 0 else self.profile.idle_w

        if cap < self.profile.idle_w:
            feasible = False
            warnings.append(f"cap {cap:.0f} W is below idle power {self.profile.idle_w:.0f} W")
        if cap_mode == "instantaneous":
            for r in capped:
                if r.power_w > cap * 1.001:
                    feasible = False
                    warnings.append(
                        f"phase '{r.name}' exceeds the cap even at the minimum clock ({s_min:.2f})"
                    )
        elif avg > cap * 1.001:
            feasible = False
            warnings.append("iteration-average power exceeds the cap even at the minimum clock")
        return PowerSolution(
            cap_w=cap,
            cap_mode=cap_mode,
            phases=capped,
            base_iteration_ms=base_t,
            iteration_ms=t,
            avg_power_w=avg,
            peak_phase_power_w=max((r.power_w for r in capped), default=self.profile.idle_w),
            uncapped_avg_power_w=base_avg,
            uncapped_peak_phase_power_w=base_peak,
            base_clock_fraction=s0,
            feasible=feasible,
            warnings=warnings,
            average_limit_w=average_limit_w,
            average_limited=average_limited,
            memory_level=level,
        )
