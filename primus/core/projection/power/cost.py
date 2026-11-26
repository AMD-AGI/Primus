###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Cost of a GPU-hour, for perf-per-dollar objectives.

A GPU-hour costs its share of the hardware (``gpu_hour_usd``, or
``gpu_capex_usd`` amortized over ``amortization_years`` at ``utilization``,
plus ``capex_overhead`` for the node, network and facility build-out) and the
energy it draws (average board power x PUE x ``electricity_usd_per_kwh``).
Every price is the user's: there are no built-in GPU prices.

The efficiency metrics, per GPU:

* ``tokens_per_joule``       -- perf/W (tokens/s per W).
* ``tokens_per_dollar``      -- tokens per dollar of GPU-hour cost.
* ``perf_per_watt_per_dollar`` -- perf/W per $/GPU-hour; rewards configs that
  are both power-efficient and cheap to run.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

HOURS_PER_YEAR = 8760.0

COST_OBJECTIVES = ("tokens_per_dollar", "perf_per_watt_per_dollar")


@dataclass
class CostModel:
    gpu_hour_usd: Optional[float] = None
    gpu_capex_usd: Optional[float] = None
    amortization_years: float = 4.0
    utilization: float = 1.0
    capex_overhead: float = 0.0
    electricity_usd_per_kwh: float = 0.10
    pue: float = 1.3

    @classmethod
    def from_dict(cls, doc: Optional[Dict[str, Any]], pue: Optional[float] = None) -> "CostModel":
        doc = dict(doc or {})
        known = {k: doc[k] for k in cls.__dataclass_fields__ if doc.get(k) is not None}
        unknown = sorted(set(doc) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f"unknown cost field(s): {', '.join(unknown)}")
        if pue is not None and "pue" not in known:
            known["pue"] = pue
        model = cls(**{k: float(v) for k, v in known.items()})
        if model.amortization_years <= 0 or model.utilization <= 0:
            raise ValueError("cost.amortization_years and cost.utilization must be > 0")
        return model

    @property
    def configured(self) -> bool:
        return bool(self.gpu_hour_usd or self.gpu_capex_usd)

    @property
    def hardware_per_gpu_hour_usd(self) -> float:
        if self.gpu_hour_usd:
            return float(self.gpu_hour_usd)
        if self.gpu_capex_usd:
            hours = self.amortization_years * HOURS_PER_YEAR * self.utilization
            return float(self.gpu_capex_usd) * (1.0 + self.capex_overhead) / hours
        return 0.0

    def energy_per_gpu_hour_usd(self, avg_power_w: float) -> float:
        return max(0.0, avg_power_w) / 1000.0 * self.pue * self.electricity_usd_per_kwh

    def per_gpu_hour_usd(self, avg_power_w: float) -> float:
        return self.hardware_per_gpu_hour_usd + self.energy_per_gpu_hour_usd(avg_power_w)

    def metrics(self, tokens_per_s_per_gpu: float, avg_power_w: float) -> Dict[str, Optional[float]]:
        """Efficiency of one GPU delivering *tokens_per_s_per_gpu* at *avg_power_w*."""
        tpj = tokens_per_s_per_gpu / avg_power_w if avg_power_w > 0 else 0.0
        out: Dict[str, Optional[float]] = {
            "tokens_per_joule": tpj,
            "gpu_hour_usd": None,
            "energy_share": None,
            "tokens_per_dollar": None,
            "perf_per_watt_per_dollar": None,
        }
        if not self.configured:
            return out
        hourly = self.per_gpu_hour_usd(avg_power_w)
        out["gpu_hour_usd"] = hourly
        out["energy_share"] = self.energy_per_gpu_hour_usd(avg_power_w) / hourly if hourly > 0 else 0.0
        out["tokens_per_dollar"] = tokens_per_s_per_gpu * 3600.0 / hourly if hourly > 0 else 0.0
        out["perf_per_watt_per_dollar"] = tpj / hourly if hourly > 0 else 0.0
        return out

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def cap_sweep(
    caps_w,
    throughput_at_cap,
    cost: Optional[CostModel] = None,
) -> list:
    """Throughput, power and efficiency at each candidate per-GPU cap.

    *throughput_at_cap(cap)* returns ``tokens_per_s_per_gpu``, ``avg_power_w``
    and ``feasible`` for one cap, and for serving ``first_token_ms`` and
    ``step_ms`` (the capped TTFT and inter-token latency).
    """
    cost = cost or CostModel()
    rows = []
    for c in sorted({float(c) for c in caps_w}):
        r = throughput_at_cap(c)
        tps = float(r["tokens_per_s_per_gpu"])
        avg = float(r["avg_power_w"])
        row = {
            "cap_w": c,
            "tokens_per_s_per_gpu": tps,
            "avg_power_w": avg,
            "feasible": bool(r.get("feasible", True)),
            **cost.metrics(tps, avg),
        }
        for k in ("first_token_ms", "step_ms"):
            if r.get(k) is not None:
                row[k] = float(r[k])
        rows.append(row)
    return rows


def format_sweep_row(row: Dict[str, Any], prefix: str = "   ") -> str:
    """One stable, parseable line per cap (read by the tuning agents)."""
    line = (
        f"{prefix}Cap Sweep: cap {row['cap_w']:.0f} W | tok/s/GPU {row['tokens_per_s_per_gpu']:.2f} | "
        f"avg {row['avg_power_w']:.1f} W | tok/J {row['tokens_per_joule']:.4f}"
    )
    if row.get("gpu_hour_usd") is not None:
        line += (
            f" | $/GPU-h {row['gpu_hour_usd']:.4f} | tok/$ {row['tokens_per_dollar']:.1f}"
            f" | perf/W/$ {row['perf_per_watt_per_dollar']:.5f}"
        )
    if row.get("first_token_ms") is not None:
        line += f" | first-token {row['first_token_ms']:.2f} ms | step {row['step_ms']:.3f} ms"
    if not row.get("feasible", True):
        line += " | infeasible"
    return line
