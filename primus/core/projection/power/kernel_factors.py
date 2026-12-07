###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Kernel replacements as time and power factors on the projected iteration's phases.

A generated kernel that replaces the one a phase was projected with changes two things: how long its share of the
phase takes at the projection's clock (``time_ratio``) and how much clocked dynamic power it draws while it runs
(``power_ratio``). Their product is the ratio of dynamic energy per call. Under a cap the solver turns a lower power
ratio into clock for the whole phase, so a kernel that is no faster can still shorten the iteration.

Factors are measured, not guessed: :func:`factor_from_capped_runs` inverts a sustained run of the new kernel and of
the one it replaces, both at the same cap, using the profile's clock exponent and idle power.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping

from primus.core.projection.power.model import Phase


@dataclass(frozen=True)
class KernelFactor:
    phase: str
    share: float  # fraction of the phase's time the replaced kernel accounts for, at the projection's clock
    time_ratio: float = 1.0
    power_ratio: float = 1.0
    name: str = ""

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "KernelFactor":
        return cls(
            phase=str(d["phase"]),
            share=float(d["share"]),
            time_ratio=float(d.get("time_ratio", 1.0)),
            power_ratio=float(d.get("power_ratio", 1.0)),
            name=str(d.get("name", "")),
        )


def apply_kernel_factors(phases: List[Phase], factors: Iterable[KernelFactor]) -> List[Phase]:
    """Phases with each factor's share retimed and the phase's power factor time-weighted over old and new work."""
    by_phase: Dict[str, List[KernelFactor]] = {}
    for f in factors:
        by_phase.setdefault(f.phase, []).append(f)
    out = []
    for ph in phases:
        fs = by_phase.get(ph.name)
        if not fs or ph.time_ms <= 0:
            out.append(ph)
            continue
        rest = max(0.0, 1.0 - sum(min(max(f.share, 0.0), 1.0) for f in fs))
        time_units = rest + sum(f.share * f.time_ratio for f in fs)
        power_units = rest * ph.power_factor + sum(
            f.share * f.time_ratio * f.power_ratio * ph.power_factor for f in fs
        )
        out.append(
            Phase(
                name=ph.name,
                time_ms=ph.time_ms * time_units,
                busy=ph.busy,
                matrix=ph.matrix,
                hbm=ph.hbm,
                link=ph.link,
                clock_sensitivity=ph.clock_sensitivity,
                power_factor=power_units / time_units if time_units > 0 else ph.power_factor,
            )
        )
    return out


def factor_from_capped_runs(
    *,
    new: Mapping[str, float],
    old: Mapping[str, float],
    idle_w: float,
    alpha: float,
    clock_sensitivity: float = 1.0,
) -> Dict[str, float]:
    """Time and power ratios at a common clock from two sustained runs at the same cap.

    ``new`` and ``old`` hold ``time_ms``, ``power_w`` and ``clock_mhz`` measured once the run settled. Times are
    brought to the old kernel's clock through the clock-sensitive share; clocked power is divided by the clock term
    so that a kernel which ran at a lower clock because it drew more power is charged for it.
    """
    b = min(max(clock_sensitivity, 0.0), 1.0)
    rel = new["clock_mhz"] / old["clock_mhz"]
    time_at_old_clock = new["time_ms"] * (b * rel + (1.0 - b))
    dyn_new = max(new["power_w"] - idle_w, 1e-9) / rel**alpha
    dyn_old = max(old["power_w"] - idle_w, 1e-9)
    return {"time_ratio": time_at_old_clock / old["time_ms"], "power_ratio": dyn_new / dyn_old}
