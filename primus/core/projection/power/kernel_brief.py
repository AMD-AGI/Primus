"""Per-case ceilings and power characteristics a kernel campaign can start from.

The projection already knows each kernel task's work (FLOPs and bytes per call), the GPU's public peaks and its
board power limit. From those it gives a campaign two things before its first round:

* a **ceiling** per case in the units the campaign's bench reports, so attainment is known from the start and no
  analyst session has to derive it;
* a **power brief**: whether each case would draw more than the limit at full clock (``power-capped``) or runs
  under it (``compute`` / ``memory``), the sustained clock the power model expects, and the bench objective that
  follows. Under the cap time and energy move together and the sustained time is the cost to minimise; under it,
  variants of equal speed can differ in energy and the energy-delay product separates them.

The roofline uses peak clock and public peaks; the power model is whatever profile ``resolve_power_profile`` finds
(public-spec defaults unless a fitted profile is supplied), solved at the cap exactly as for a projected step.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from primus.core.projection.power.model import ParametricPowerModel, Phase
from primus.core.projection.power.specs import GPUPowerProfile

OBJECTIVES = ("burst", "sustained", "energy", "edp")
UNITS = {"burst": "ms", "sustained": "ms", "energy": "mJ", "edp": "mJ*ms"}
POWER_CAPPED = "power-capped"
# A case whose clock the cap lowers by less than this is not treated as capped: the solve's bisection tolerance.
_CAPPED_BELOW = 0.995
# A case the model puts within this fraction of the limit at full clock is treated as capped. Public-spec profiles
# use generic coefficients that cannot tell 0.95 of the limit from 1.05; a sustained objective is right either way,
# while an energy-delay objective is right only when the cap does not bind.
NEAR_LIMIT = 0.9


@dataclass(frozen=True)
class KernelCase:
    case_id: str
    flops: float
    bytes: float
    dtype: str = "bf16"
    matrix: bool = True  # whether the FLOPs run on the matrix cores
    weight: float = 1.0  # the case's share of deployed time, for choosing one objective per campaign


@dataclass(frozen=True)
class CaseCharacteristics:
    case_id: str
    bound: str
    regime: str
    roofline_ms: float  # at peak clock
    sustained_ms: float  # at the clock the cap allows
    clock_fraction: float
    power_ratio: float  # model power at full clock over the cap
    energy_mj: float
    weight: float = 1.0

    def cost(self, objective: str) -> float:
        return {
            "burst": self.roofline_ms,
            "sustained": self.sustained_ms,
            "energy": self.energy_mj,
            "edp": self.energy_mj * self.sustained_ms,
        }[objective]


def characterize(
    cases: Iterable[KernelCase],
    profile: GPUPowerProfile,
    peak_tflops: Callable[[str], float],
    hbm_gbps: float,
    cap_w: float | None = None,
    fixed_us: float = 0.0,
) -> list[CaseCharacteristics]:
    """``fixed_us`` is a per-call cost no bandwidth or rate removes (launch, first-load latency), supplied by the
    caller from its own measurement; zero keeps the pure peak roofline."""
    model = ParametricPowerModel(profile)
    cap = float(cap_w or profile.tbp_w)
    fixed_ms = max(float(fixed_us), 0.0) / 1000.0
    out = []
    for case in cases:
        t_compute = case.flops / (peak_tflops(case.dtype) * 1e9) if case.matrix and case.flops > 0 else 0.0
        t_memory = case.bytes / (hbm_gbps * 1e6) if case.bytes > 0 else 0.0
        core = max(t_compute, t_memory, 1e-6)
        t = core + fixed_ms
        bound = "compute" if t_compute >= t_memory else "memory"
        core_sensitivity = 1.0 if bound == "compute" else (t_compute / t_memory if t_memory > 0 else 1.0)
        phase = Phase(
            name=case.case_id,
            time_ms=t,
            busy=1.0,
            matrix=t_compute / t,
            hbm=t_memory / t,
            clock_sensitivity=core_sensitivity * core / t,
        )
        full_clock_w = model.phase_power_w(phase, 1.0)
        sol = model.solve([phase], cap_w=cap)
        result = sol.phases[0]
        # Capped by what it would draw, not by how far the clock falls: a kernel at the limit already runs with the
        # limiter engaged, and its clock then follows its energy per call.
        capped = full_clock_w >= NEAR_LIMIT * cap or result.clock_fraction < _CAPPED_BELOW
        out.append(
            CaseCharacteristics(
                case_id=case.case_id,
                bound=bound,
                regime=POWER_CAPPED if capped else bound,
                roofline_ms=t,
                sustained_ms=result.time_ms,
                clock_fraction=result.clock_fraction,
                power_ratio=full_clock_w / cap,
                energy_mj=result.power_w * result.time_ms,
                weight=case.weight,
            )
        )
    return out


def choose_objective(chars: Iterable[CaseCharacteristics]) -> str:
    """``sustained`` when most of the deployed time is power-capped, else ``edp``."""
    chars = list(chars)
    total = sum(c.weight for c in chars) or 1.0
    capped = sum(c.weight for c in chars if c.regime == POWER_CAPPED)
    return "sustained" if capped / total >= 0.5 else "edp"


def ceiling_document(chars: Iterable[CaseCharacteristics], objective: str, source: str) -> dict:
    """KernelForge's ``performance_ceiling.json``, in the objective's units."""
    if objective not in OBJECTIVES:
        raise ValueError(f"objective {objective!r} is not one of {', '.join(OBJECTIVES)}")
    chars = list(chars)
    costs = {c.case_id: c.cost(objective) for c in chars}
    return {
        "objective": objective,
        "units": UNITS[objective],
        "source": source,
        "cases": costs,
        "mean_ideal_ms": sum(costs.values()) / len(costs) if costs else None,
    }


def power_brief_document(
    chars: Iterable[CaseCharacteristics],
    objective: str,
    *,
    cap_w: float,
    gpu: str,
    source: str,
    notes: Iterable[str] = (),
) -> dict:
    """KernelForge's ``power_brief.json``."""
    return {
        "objective": objective,
        "cap_w": cap_w,
        "gpu": gpu,
        "source": source,
        "cases": {
            c.case_id: {
                "regime": c.regime,
                "bound": c.bound,
                "clock_fraction": round(c.clock_fraction, 4),
                "power_ratio": round(c.power_ratio, 4),
            }
            for c in chars
        },
        "notes": list(notes),
    }


def ceiling_derivation(
    chars: Iterable[CaseCharacteristics],
    objective: str,
    profile: GPUPowerProfile,
    cap_w: float,
    fixed_us: float = 0.0,
) -> str:
    """The ``performance_ceiling_analysis.md`` a reader checks the ceiling by."""
    fixed = (
        f" plus a fixed {fixed_us:g} µs per call that no bandwidth or rate removes (launch and first-load latency)"
        if fixed_us > 0
        else ""
    )
    lines = [
        "# Ceiling from the projection's work model and power model",
        "",
        "Per case: the roofline time at peak clock is max(FLOPs / peak matrix rate, bytes / peak HBM bandwidth), "
        f"from public peaks{fixed}. The power model then solves the clock the board power limit allows for that "
        f"activity (limit {cap_w:g} W, profile source: {profile.source}); the sustained time stretches the "
        "clock-sensitive share of the call by that clock, and the energy is the model's power times that time.",
        "",
        f"The ceiling is reported for the `{objective}` objective, in {UNITS[objective]}.",
        "",
        "| Case | Bound | Regime | Roofline (ms) | Sustained (ms) | Clock | Ceiling |",
        "|:--|:--|:--|--:|--:|--:|--:|",
    ]
    for c in chars:
        lines.append(
            f"| `{c.case_id}` | {c.bound} | {c.regime} | {c.roofline_ms:.6g} | {c.sustained_ms:.6g} "
            f"| {c.clock_fraction * 100:.0f}% | {c.cost(objective):.6g} |"
        )
    lines += [
        "",
        "The bytes are each input read and each output written once, so a kernel that re-reads an operand, or whose "
        "operands are cache-resident in a way deployment does not allow, is measured against a floor it cannot meet "
        "or can beat. A measured cost below the ceiling is the work model being wrong, not the kernel being done.",
    ]
    return "\n".join(lines) + "\n"


def cases_from_mapping(raw: Mapping[str, Mapping]) -> list[KernelCase]:
    return [
        KernelCase(
            case_id=str(case_id),
            flops=float(d.get("flops", 0.0)),
            bytes=float(d.get("bytes", 0.0)),
            dtype=str(d.get("dtype", "bf16")),
            matrix=bool(d.get("matrix", True)),
            weight=float(d.get("weight", 1.0)),
        )
        for case_id, d in raw.items()
    ]


__all__ = [
    "OBJECTIVES",
    "POWER_CAPPED",
    "UNITS",
    "CaseCharacteristics",
    "KernelCase",
    "cases_from_mapping",
    "ceiling_derivation",
    "ceiling_document",
    "characterize",
    "choose_objective",
    "power_brief_document",
]
