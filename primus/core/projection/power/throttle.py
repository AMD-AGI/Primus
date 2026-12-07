###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Throttle telemetry: why a GPU ran below its peak clock.

The firmware keeps one accumulator per throttle reason (power limit, socket,
regulator and memory temperature, PROCHOT), all in ticks of one accumulation
counter.  Over a window, the share of time a GPU was throttled for a reason is
the growth of that accumulator over the growth of the counter.  A power model
needs this to tell a GPU that is slow because it sits at its power limit (the
case the cap solver models) from one that is slow because it is hot (which
acts like a lower, per-GPU cap; see :mod:`primus.core.projection.power.fleet`).

Two read-only sources, neither needs root:

* amdsmi GPU metrics, on drivers that export the residencies;
* the firmware metrics table in sysfs (``pm_metrics``), which also carries the
  power limit in force, the clock limit the firmware is applying, temperatures
  and per-domain energy accumulators.
"""

from __future__ import annotations

import glob
import os
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

POWER_LIMIT = "power_limit"
THERMAL_REASONS = ("socket_temperature", "regulator_temperature", "memory_temperature", "prochot")
REASONS = (POWER_LIMIT,) + THERMAL_REASONS
# Socket temperature is regulated: the clock gives way just enough to hold the limit, which acts like a lower cap
# on average power.  The regulator and PROCHOT throttles are protective: the clock drops to its floor and stays
# there well after the temperature has recovered.
CLAMP_REASONS = ("regulator_temperature", "prochot")

_U32 = 1 << 32

# amdsmi GPU-metrics key for each reason.
_GPU_METRICS_KEYS = {
    POWER_LIMIT: "ppt_residency_acc",
    "socket_temperature": "socket_thm_residency_acc",
    "regulator_temperature": "vr_thm_residency_acc",
    "memory_temperature": "hbm_thm_residency_acc",
    "prochot": "prochot_residency_acc",
}

# Firmware metrics table, version 17: (offset, struct format, scale).  Fixed-point fields are Q10; energies are in
# 2**-16 J.  The offsets were checked on two firmware builds against values known from other interfaces (power
# limit, socket power, clock range, the amdsmi residencies).  The layout is the metrics table of the Linux amdgpu
# driver (smu_v13_0_6_pmfw.h), after the 16-byte header of the sysfs file.
_TABLE_VERSION = 17
_Q10 = 1.0 / 1024.0
_EJ = 1.0 / 65536.0
_TABLE_FIELDS = {
    "ticks": (16, "<I", 1),
    "socket_temperature_c": (20, "<I", _Q10),
    "regulator_temperature_c": (24, "<I", _Q10),
    "memory_temperature_c": (28, "<I", _Q10),
    "power_limit_w": (56, "<I", _Q10),
    "power_w": (64, "<I", _Q10),
    "energy_socket": (76, "<Q", _EJ),
    "energy_compute": (92, "<Q", _EJ),
    "energy_interposer": (100, "<Q", _EJ),
    "energy_memory": (108, "<Q", _EJ),
    "clock_limit_mhz": (120, "<I", _Q10),
    "prochot": (1364, "<I", 1),
    POWER_LIMIT: (1368, "<I", 1),
    "socket_temperature": (1372, "<I", 1),
    "regulator_temperature": (1376, "<I", 1),
    "memory_temperature": (1380, "<I", 1),
}
_TABLE_MIN_BYTES = 1384


@dataclass
class ThrottleCounters:
    """One reading of the throttle accumulators of one GPU."""

    timestamp: float
    ticks: int
    residency: Dict[str, int]
    device: Optional[str] = None
    temperature_c: Optional[float] = None
    memory_temperature_c: Optional[float] = None
    power_w: Optional[float] = None
    power_limit_w: Optional[float] = None
    clock_limit_mhz: Optional[float] = None
    energy_j: Dict[str, float] = field(default_factory=dict)


def _count(value: Any) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value) if value >= 0 else None


def counters_from_gpu_metrics(
    metrics: Dict[str, Any], device: Optional[str] = None, timestamp: Optional[float] = None
) -> Optional[ThrottleCounters]:
    """Counters from an ``amdsmi_get_gpu_metrics_info`` mapping; *None* when the driver does not export them."""
    ticks = _count(metrics.get("accumulation_counter"))
    if ticks is None:
        return None
    residency = {}
    for reason, key in _GPU_METRICS_KEYS.items():
        v = _count(metrics.get(key))
        if v is not None:
            residency[reason] = v
    if POWER_LIMIT not in residency:
        return None

    def temp(key: str) -> Optional[float]:
        v = metrics.get(key)
        return float(v) if isinstance(v, (int, float)) and 0 < v < 200 else None

    return ThrottleCounters(
        timestamp=time.time() if timestamp is None else timestamp,
        ticks=ticks,
        residency=residency,
        device=device,
        temperature_c=temp("temperature_hotspot"),
        memory_temperature_c=temp("temperature_mem"),
    )


def parse_firmware_table(
    blob: bytes, device: Optional[str] = None, timestamp: Optional[float] = None
) -> Optional[ThrottleCounters]:
    """Counters from the raw ``pm_metrics`` bytes; *None* for a table version whose layout is not known."""
    if len(blob) < _TABLE_MIN_BYTES:
        return None
    version = struct.unpack_from("<I", blob, 12)[0]
    if version != _TABLE_VERSION:
        return None
    v = {k: struct.unpack_from(fmt, blob, off)[0] * scale for k, (off, fmt, scale) in _TABLE_FIELDS.items()}
    # A reading that is not a plausible power limit means the layout does not match after all.
    if not 1.0 <= v["power_limit_w"] <= 5000.0:
        return None
    return ThrottleCounters(
        timestamp=time.time() if timestamp is None else timestamp,
        ticks=int(v["ticks"]),
        residency={r: int(v[r]) for r in REASONS},
        device=device,
        temperature_c=v["socket_temperature_c"],
        memory_temperature_c=v["memory_temperature_c"],
        power_w=v["power_w"],
        power_limit_w=v["power_limit_w"],
        clock_limit_mhz=v["clock_limit_mhz"],
        energy_j={
            "socket": v["energy_socket"],
            "compute": v["energy_compute"],
            "interposer": v["energy_interposer"],
            "memory": v["energy_memory"],
        },
    )


def firmware_table_paths() -> Dict[str, str]:
    """``{PCI address: pm_metrics path}`` for every GPU that exposes the table."""
    out: Dict[str, str] = {}
    for d in glob.glob("/sys/class/drm/card*/device"):
        path = os.path.join(d, "pm_metrics")
        if os.path.exists(path):
            out[os.path.basename(os.path.realpath(d))] = path
    return dict(sorted(out.items()))


def read_firmware_table(path: str, device: Optional[str] = None) -> Optional[ThrottleCounters]:
    try:
        with open(path, "rb") as f:
            blob = f.read()
    except OSError:
        return None
    return parse_firmware_table(blob, device=device)


@dataclass
class ThrottleShares:
    """Share of a window one GPU spent throttled, per reason."""

    duration_s: float
    ticks: int
    shares: Dict[str, float]
    device: Optional[str] = None
    domain_power_w: Dict[str, float] = field(default_factory=dict)
    temperature_c: Optional[float] = None
    power_limit_w: Optional[float] = None

    @property
    def power_limited(self) -> float:
        return self.shares.get(POWER_LIMIT, 0.0)

    @property
    def thermal(self) -> float:
        """Largest thermal share.  Reasons can overlap, so this is a lower bound on the time in any of them."""
        return max((self.shares.get(r, 0.0) for r in THERMAL_REASONS), default=0.0)

    @property
    def clamped(self) -> float:
        """Largest share of a protective throttle (regulator temperature, PROCHOT): clock held at its floor."""
        return max((self.shares.get(r, 0.0) for r in CLAMP_REASONS), default=0.0)

    def state(self, threshold: float = 0.02) -> str:
        """``clamped`` if a protective throttle passes *threshold*, else ``thermal``, ``power`` or ``none``."""
        if self.clamped >= threshold:
            return "clamped"
        if self.thermal >= threshold:
            return "thermal"
        if self.power_limited >= threshold:
            return "power"
        return "none"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "device": self.device,
            "duration_s": self.duration_s,
            "ticks": self.ticks,
            "shares": dict(self.shares),
            "state": self.state(),
            "domain_power_w": dict(self.domain_power_w),
            "temperature_c": self.temperature_c,
            "power_limit_w": self.power_limit_w,
        }

    def describe(self) -> str:
        parts = [f"power limit {self.power_limited * 100:.0f}%", f"thermal {self.thermal * 100:.0f}%"]
        if self.clamped > 0:
            parts.append(f"clamped to the clock floor {self.clamped * 100:.0f}%")
        if self.temperature_c is not None:
            parts.append(f"{self.temperature_c:.0f} C")
        return "Throttled: " + " | ".join(parts)


def _delta(last: int, first: int) -> int:
    return last - first if last >= first else last - first + _U32  # 32-bit accumulators wrap


def throttle_shares(first: ThrottleCounters, last: ThrottleCounters) -> Optional[ThrottleShares]:
    """Throttle shares between two readings of the same GPU; *None* if the counter did not advance."""
    ticks = _delta(last.ticks, first.ticks)
    if ticks <= 0:
        return None
    shares = {
        r: min(1.0, _delta(last.residency[r], first.residency[r]) / ticks)
        for r in REASONS
        if r in first.residency and r in last.residency
    }
    dt = last.timestamp - first.timestamp
    power = {}
    if dt > 0:
        for k, e1 in last.energy_j.items():
            e0 = first.energy_j.get(k)
            if e0 is not None and e1 >= e0:
                power[k] = (e1 - e0) / dt
    return ThrottleShares(
        duration_s=dt,
        ticks=ticks,
        shares=shares,
        device=last.device,
        domain_power_w=power,
        temperature_c=last.temperature_c,
        power_limit_w=last.power_limit_w,
    )


def summarize_shares(per_device: Sequence[ThrottleShares]) -> Dict[str, Any]:
    """Mean and worst share per reason over GPUs, and how many GPUs were in each state."""
    if not per_device:
        return {}
    out: Dict[str, Any] = {"num_devices": len(per_device), "states": {}}
    for s in per_device:
        out["states"][s.state()] = out["states"].get(s.state(), 0) + 1
    for r in REASONS:
        vals = [s.shares[r] for s in per_device if r in s.shares]
        if vals:
            out[r] = {"mean": sum(vals) / len(vals), "max": max(vals)}
    return out


class ThrottleWindow:
    """Read the counters of several GPUs at the start and end of a load window.

    *readers* maps a device name to a callable that returns :class:`ThrottleCounters` or *None*.
    """

    def __init__(self, readers: Dict[str, Callable[[], Optional[ThrottleCounters]]]):
        self._readers = readers
        self._first: Dict[str, ThrottleCounters] = {}
        self._lock = threading.Lock()

    def _read_all(self) -> Dict[str, ThrottleCounters]:
        out = {}
        for name, read in self._readers.items():
            try:
                c = read()
            except Exception:
                c = None
            if c is not None:
                out[name] = c
        return out

    def start(self) -> "ThrottleWindow":
        with self._lock:
            self._first = self._read_all()
        return self

    def stop(self) -> List[ThrottleShares]:
        with self._lock:
            last = self._read_all()
            out = []
            for name, c0 in self._first.items():
                c1 = last.get(name)
                s = throttle_shares(c0, c1) if c1 is not None else None
                if s is not None:
                    s.device = s.device or name
                    out.append(s)
            return out


def make_throttle_readers(
    device_indices: Sequence[int],
) -> Dict[str, Callable[[], Optional[ThrottleCounters]]]:
    """Counter readers for local GPUs: amdsmi where it exports the residencies, else the firmware table."""
    from primus.core.projection.hardware_calibration.device_info import _import_amdsmi

    readers: Dict[str, Callable[[], Optional[ThrottleCounters]]] = {}
    amdsmi = _import_amdsmi()
    if amdsmi is None:
        return readers
    try:
        amdsmi.amdsmi_init()
        handles = amdsmi.amdsmi_get_processor_handles()
    except Exception:
        return readers
    tables = firmware_table_paths()
    for idx in device_indices:
        if idx >= len(handles):
            continue
        handle, name = handles[idx], str(idx)

        def from_amdsmi(handle=handle, name=name):
            return counters_from_gpu_metrics(amdsmi.amdsmi_get_gpu_metrics_info(handle), device=name)

        reader: Optional[Callable[[], Optional[ThrottleCounters]]] = None
        try:
            if from_amdsmi() is not None:
                reader = from_amdsmi
        except Exception:
            reader = None
        if reader is None:
            try:
                bdf = str(amdsmi.amdsmi_get_gpu_device_bdf(handle))
            except Exception:
                bdf = ""
            path = tables.get(bdf)
            if path and read_firmware_table(path) is not None:
                reader = lambda path=path, name=name: read_firmware_table(path, device=name)  # noqa: E731
        if reader is not None:
            readers[name] = reader
    return readers
