###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Power telemetry: read, sample and fit.

* :func:`load_telemetry` reads CSV logs from ``amd-smi metric/monitor --csv``,
  ``rocm-smi --csv`` or JSON-lines written by :class:`TelemetrySampler`, and
  normalizes them into :class:`TelemetrySample` rows (power, clock, activities).
* :class:`TelemetrySampler` polls amdsmi on a background thread while a
  workload runs on the local GPU.
* :func:`fit_power_profile` least-squares fits the parametric surrogate (idle
  power, activity coefficients and the frequency exponent ``alpha``) to the
  samples, starting from a base profile for anything the data cannot identify.
* :func:`load_runs` reads a run manifest: one entry per measured workload with
  its telemetry log, its load window and the rates the workload achieved.  A
  raw log has no matrix signal, so the manifest is what lets a fit tell the
  matrix term from the busy term.

The fitted profile is written as a ``gpu_power_profiles`` YAML that is meant to
stay with whoever owns the measurements (``PRIMUS_POWER_PROFILE_DIR``).
"""

from __future__ import annotations

import contextlib
import csv
import json
import math
import os
import re
import threading
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from primus.core.projection.power.specs import (
    REFERENCE_ACTIVITY,
    GPUPowerProfile,
    MemoryThrottle,
    PowerCoefficients,
)

try:  # the fit runs without numpy, slowly; logs of more than a few thousand samples want it
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None


@dataclass
class TelemetrySample:
    power_w: float
    sclk_mhz: Optional[float] = None
    busy: Optional[float] = None
    hbm: Optional[float] = None
    matrix: Optional[float] = None
    link: Optional[float] = None
    timestamp: Optional[float] = None
    device: Optional[str] = None
    # Memory-side clocks, their position between the lowest (0) and the top setting (1), and the power limit in
    # force.  All optional: they calibrate the memory section of a profile (see fit_power_profile).
    uclk_mhz: Optional[float] = None
    fclk_mhz: Optional[float] = None
    memory_level: Optional[float] = None
    limit_w: Optional[float] = None
    # Weight of the sample in a fit (None: 1).  :func:`load_runs` gives every run the same total weight.
    weight: Optional[float] = None

    def as_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


# Header aliases, matched against headers lower-cased with non-alphanumerics
# collapsed to "_".  First match wins, so more specific names come first.
_COLUMN_ALIASES: Dict[str, Sequence[str]] = {
    "power_w": (
        "power_w",
        "current_socket_power",
        "socket_power",
        "average_socket_power",
        "power_usage",
        "current_socket_graphics_package_power",
        "average_graphics_package_power",
        "graphics_package_power",
        "power",
    ),
    "sclk_mhz": ("sclk_mhz", "current_gfxclk", "gfx_clk", "gfxclk", "gfx_clock", "sclk", "gfx_0_clk"),
    "busy": ("busy", "gfx_activity", "gfx_busy", "gfx_util", "gpu_use", "gpu_util", "gpu_busy", "gfx"),
    "hbm": (
        "hbm",
        "umc_activity",
        "mem_activity",
        "memory_activity",
        "mem_util",
        "dram_util",
        "gpu_memory_use",
        "memory_use",
        "mem_busy",
        "mem",
    ),
    "matrix": ("matrix", "matrix_util", "mfma_util", "matrix_utilization", "mfu"),
    "link": ("link", "xgmi_util", "xgmi_activity", "link_util"),
    "timestamp": ("timestamp", "time", "ts", "t", "unix", "epoch"),
    "device": ("device", "gpu", "gpu_id", "card", "bdf"),
    "uclk_mhz": ("uclk_mhz", "current_uclk", "uclk", "mem_clk", "memclk", "mem_clock"),
    "fclk_mhz": ("fclk_mhz", "current_fclk", "fclk", "fabric_clk"),
    "memory_level": ("memory_level", "mem_level"),
    "limit_w": ("limit_w", "plimit_w", "power_limit", "power_cap", "cap_w", "socket_power_limit"),
}
# Fields whose headers legitimately contain an excluded token.
_UNFILTERED_FIELDS = ("device", "timestamp", "limit_w")
_EXCLUDE_TOKENS = ("vram", "allocated", "cap", "limit", "max", "min", "voltage", "temp")
_NUM_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def _norm_header(h: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", h.lower()).strip("_")


def _match_columns(headers: Sequence[str]) -> Dict[str, str]:
    normed = {h: _norm_header(h) for h in headers}
    mapping: Dict[str, str] = {}
    used = set()
    for field_name, aliases in _COLUMN_ALIASES.items():
        for alias in aliases:
            hit = None
            for raw, n in normed.items():
                if raw in used:
                    continue
                if field_name not in _UNFILTERED_FIELDS and any(t in n for t in _EXCLUDE_TOKENS):
                    continue
                if n == alias or (len(alias) > 3 and alias in n):
                    hit = raw
                    break
            if hit is not None:
                mapping[field_name] = hit
                used.add(hit)
                break
    return mapping


def _to_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(float(value)) else None
    m = _NUM_RE.search(str(value))
    return float(m.group()) if m else None


def _to_unix_seconds(value: Any) -> Optional[float]:
    """Epoch seconds / ms / us / ns, or an ISO-8601 string, as Unix seconds."""
    if value is None or value == "":
        return None
    try:
        t = float(value)
    except (TypeError, ValueError):
        text = str(value).strip().replace("Z", "+00:00")
        try:
            return datetime.fromisoformat(text).timestamp()
        except ValueError:
            return None
    if not math.isfinite(t):
        return None
    for scale in (1e9, 1e6, 1e3):  # ns, us, ms since the epoch
        if t > 1e11 * scale / 1e3:
            return t / scale
    return t


def _normalize_fractions(samples: List[TelemetrySample]) -> None:
    """Activities given in percent (0-100) are rescaled to [0, 1]."""
    for name in ("busy", "hbm", "matrix", "link"):
        vals = [getattr(s, name) for s in samples if getattr(s, name) is not None]
        if vals and max(vals) > 1.5:
            for s in samples:
                v = getattr(s, name)
                if v is not None:
                    setattr(s, name, v / 100.0)


def parse_csv_rows(rows: Iterable[Dict[str, Any]], headers: Sequence[str]) -> List[TelemetrySample]:
    mapping = _match_columns(headers)
    if "power_w" not in mapping:
        raise ValueError(f"no power column among {list(headers)}")
    samples: List[TelemetrySample] = []
    for row in rows:
        power = _to_float(row.get(mapping["power_w"]))
        if power is None or power <= 0:
            continue
        kw: Dict[str, Any] = {"power_w": power}
        for name in (
            "sclk_mhz",
            "busy",
            "hbm",
            "matrix",
            "link",
            "uclk_mhz",
            "fclk_mhz",
            "memory_level",
            "limit_w",
        ):
            if name in mapping:
                kw[name] = _to_float(row.get(mapping[name]))
        if "timestamp" in mapping:
            kw["timestamp"] = _to_unix_seconds(row.get(mapping["timestamp"]))
        if "device" in mapping:
            kw["device"] = str(row.get(mapping["device"]))
        samples.append(TelemetrySample(**kw))
    _normalize_fractions(samples)
    return samples


def load_telemetry(path: str) -> List[TelemetrySample]:
    """Read one telemetry log (CSV from amd-smi / rocm-smi, or JSON lines)."""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    stripped = text.lstrip()
    if stripped.startswith("{") or stripped.startswith("["):
        if stripped.startswith("["):
            records = json.loads(stripped)
        else:
            records = [json.loads(line) for line in text.splitlines() if line.strip()]
        headers = sorted({k for r in records for k in r})
        return parse_csv_rows(records, headers)
    lines = [ln for ln in text.splitlines() if ln.strip()]
    # amd-smi may print banner lines before the CSV header; start at the first
    # line that looks like a header with a power column.
    start = 0
    for i, ln in enumerate(lines):
        if "power" in ln.lower() and "," in ln:
            start = i
            break
    reader = csv.DictReader(lines[start:])
    return parse_csv_rows(list(reader), reader.fieldnames or [])


def load_telemetry_files(paths: Sequence[str]) -> List[TelemetrySample]:
    """Load several logs; with more than one, GPU ids are prefixed by the file name.

    Each host numbers its GPUs from 0, so logs from different hosts would
    otherwise merge into the same device.
    """
    samples: List[TelemetrySample] = []
    for path in paths:
        rows = load_telemetry(path)
        if len(paths) > 1:
            stem = os.path.splitext(os.path.basename(path))[0]
            rows = [replace(s, device=f"{stem}:{s.device if s.device is not None else '0'}") for s in rows]
        samples.extend(rows)
    return samples


# ---------------------------------------------------------------------------
# Live sampling
# ---------------------------------------------------------------------------


class AmdSmiTelemetryReader:
    """Socket power, clock and activities from amdsmi GPU metrics."""

    def __init__(self, device_index: int = 0):
        from primus.core.projection.hardware_calibration.device_info import (
            _import_amdsmi,
        )

        amdsmi = _import_amdsmi()
        if amdsmi is None:
            raise RuntimeError("amdsmi is not importable")
        amdsmi.amdsmi_init()
        handles = amdsmi.amdsmi_get_processor_handles()
        if device_index >= len(handles):
            amdsmi.amdsmi_shut_down()
            raise RuntimeError(f"amdsmi has no device {device_index}")
        self._amdsmi = amdsmi
        self._handle = handles[device_index]
        self._device = str(device_index)
        self._lock = threading.Lock()

    def read(self) -> Optional[TelemetrySample]:
        with self._lock:
            m = self._amdsmi.amdsmi_get_gpu_metrics_info(self._handle)
        power = None
        for key in ("current_socket_power", "average_socket_power"):
            v = _to_float(m.get(key))
            if v is not None and 0 < v < 0xFFFF:
                power = v
                break
        if power is None:
            return None
        clocks = [
            c for c in (m.get("current_gfxclks") or []) if isinstance(c, (int, float)) and 0 < c < 10000
        ]
        sclk = sum(clocks) / len(clocks) if clocks else _to_float(m.get("current_gfxclk"))

        def pct(key: str) -> Optional[float]:
            v = _to_float(m.get(key))
            return v / 100.0 if v is not None and 0 <= v <= 100 else None

        return TelemetrySample(
            power_w=power,
            sclk_mhz=sclk if sclk and sclk < 10000 else None,
            busy=pct("average_gfx_activity"),
            hbm=pct("average_umc_activity"),
            timestamp=time.time(),
            device=self._device,
        )

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._amdsmi.amdsmi_shut_down()


class TelemetrySampler:
    """Poll a reader on a background thread; use as a context manager."""

    def __init__(self, reader, interval_s: float = 0.02):
        self._reader = reader
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.samples: List[TelemetrySample] = []

    def _poll(self) -> None:
        while not self._stop.is_set():
            try:
                s = self._reader.read()
            except Exception:
                s = None
            if s is not None:
                self.samples.append(s)
            self._stop.wait(self._interval_s)

    def __enter__(self) -> "TelemetrySampler":
        if self._reader is not None:
            self._thread = threading.Thread(target=self._poll, name="primus-power-sampler", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def write_jsonl(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for s in self.samples:
                f.write(json.dumps(s.as_dict()) + "\n")

    def summary(self, busy_threshold: float = 0.5) -> Dict[str, Any]:
        return summarize_samples(self.samples, busy_threshold)


def make_telemetry_sampler(device_index: int = 0, interval_s: float = 0.02) -> Optional[TelemetrySampler]:
    try:
        return TelemetrySampler(AmdSmiTelemetryReader(device_index), interval_s=interval_s)
    except Exception:
        return None


def summarize_samples(samples: List[TelemetrySample], busy_threshold: float = 0.5) -> Dict[str, Any]:
    """Mean power / clock / activity over all samples and over busy samples."""

    def mean(vals: List[float]) -> Optional[float]:
        return sum(vals) / len(vals) if vals else None

    busy = [s for s in samples if s.busy is None or s.busy >= busy_threshold]
    return {
        "num_samples": len(samples),
        "avg_power_w": mean([s.power_w for s in samples]),
        "max_power_w": max((s.power_w for s in samples), default=None),
        "busy_avg_power_w": mean([s.power_w for s in busy]),
        "busy_avg_sclk_mhz": mean([s.sclk_mhz for s in busy if s.sclk_mhz]),
        "busy_avg_activity": mean([s.busy for s in busy if s.busy is not None]),
        "busy_avg_hbm": mean([s.hbm for s in busy if s.hbm is not None]),
    }


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------


@dataclass
class FitReport:
    profile: GPUPowerProfile
    rmse_w: float
    mape: float
    num_samples: int
    fitted: List[str] = field(default_factory=list)
    kept: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    # Mean measured and fitted power per GPU id of the samples (per run and GPU with a run manifest).
    devices: Dict[str, Tuple[float, float]] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "rmse_w": self.rmse_w,
            "mape": self.mape,
            "num_samples": self.num_samples,
            "fitted": self.fitted,
            "kept": self.kept,
            "warnings": self.warnings,
            "profile": self.profile.to_yaml_dict(),
        }


def _solve_square(ata: List[List[float]], aty: List[float]) -> Optional[List[float]]:
    """Solve the normal equations ``ata x = aty`` (small, dense)."""
    n = len(aty)
    if n == 0:
        return None
    ata = [row[:] for row in ata]
    for i in range(n):  # tiny ridge keeps nearly collinear features solvable
        ata[i][i] += 1e-9 * (ata[i][i] or 1.0)
    # Gaussian elimination with partial pivoting.
    m = [row[:] + [b] for row, b in zip(ata, aty)]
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


def _normal_equations(
    columns: Sequence[Sequence[float]], y: Sequence[float], w: Sequence[float]
) -> Tuple[List[List[float]], List[float], float]:
    """Weighted normal equations ``(X'WX, X'Wy, y'Wy)`` of a design given by its columns."""
    if _np is not None:
        x = _np.column_stack([_np.asarray(c, dtype=float) for c in columns])
        yy = _np.asarray(y, dtype=float)
        ww = _np.asarray(w, dtype=float)
        xw = x * ww[:, None]
        return (xw.T @ x).tolist(), (xw.T @ yy).tolist(), float(ww @ (yy * yy))
    n = len(columns)
    ata = [[0.0] * n for _ in range(n)]
    aty = [0.0] * n
    for i in range(n):
        ci = columns[i]
        aty[i] = sum(wk * a * t for wk, a, t in zip(w, ci, y))
        for j in range(i, n):
            ata[i][j] = ata[j][i] = sum(wk * a * b for wk, a, b in zip(w, ci, columns[j]))
    return ata, aty, sum(wk * t * t for wk, t in zip(w, y))


def _nn_solve(
    ata: List[List[float]], aty: List[float], yty: float, names: List[str]
) -> Tuple[Dict[str, float], float]:
    """Non-negative least squares on normal equations (Lawson-Hanson active set); coefficients and SSE."""
    n = len(names)
    x = [0.0] * n
    scale = [math.sqrt(ata[i][i]) if ata[i][i] > 0 else 1.0 for i in range(n)]
    tol = 1e-9 * math.sqrt(max(yty, 1e-30))
    passive: List[int] = []
    for _ in range(4 * n + 8):
        grad = [aty[j] - sum(ata[j][k] * x[k] for k in passive) for j in range(n)]
        free = [(grad[j] / scale[j], j) for j in range(n) if j not in passive and grad[j] > tol * scale[j]]
        if not free:
            break
        passive.append(max(free)[1])
        while passive:
            sol = _solve_square([[ata[i][j] for j in passive] for i in passive], [aty[i] for i in passive])
            if sol is None:
                x[passive.pop()] = 0.0
                break
            if all(v > 0 for v in sol):
                for k, i in enumerate(passive):
                    x[i] = sol[k]
                break
            step = min(x[i] / (x[i] - v) for i, v in zip(passive, sol) if v <= 0)
            for i, v in zip(passive, sol):
                x[i] += step * (v - x[i])
            floor = 1e-12 * max((abs(v) for v in x), default=0.0)
            for i in passive:
                if x[i] <= floor:
                    x[i] = 0.0
            passive = [i for i in passive if x[i] > 0.0]
    quad = sum(x[i] * ata[i][j] * x[j] for i in passive for j in passive)
    sse = yty - 2.0 * sum(x[i] * aty[i] for i in passive) + quad
    return dict(zip(names, x)), max(sse, 0.0)


def _clocked_scale(rel: Any, alpha: float, knee: float) -> Any:
    """``rel ** alpha``, linear in *rel* below *knee*; *rel* is a list or a numpy array."""
    if _np is not None and not isinstance(rel, list):
        if knee <= 0.0:
            return rel**alpha
        return _np.where(rel >= knee, rel**alpha, knee**alpha * rel / knee)
    if knee <= 0.0:
        return [r**alpha for r in rel]
    top = knee**alpha / knee
    return [r**alpha if r >= knee else top * r for r in rel]


def _vector(values: Sequence[float]) -> Any:
    return _np.asarray(values, dtype=float) if _np is not None else list(values)


def _product(a: Any, b: Any) -> Any:
    return a * b if _np is not None and not isinstance(a, list) else [u * v for u, v in zip(a, b)]


# A memory-side clock that moves by less than this share of its top reading is taken as fixed.
MEMORY_CLOCK_MIN_SPAN = 0.02
# A run is at its power limit when its average power is at least this share of the limit.
LIMITED_POWER_FRACTION = 0.97
# The memory and the fabric clock move together under a limiter.  A sample whose two clocks sit further apart
# than this (as positions between their lowest and top readings) is a state set by hand, which one level
# cannot describe; the fit leaves it out.
MEMORY_CLOCK_PATH_TOLERANCE = 0.45


def fill_memory_levels(samples: List[TelemetrySample]) -> Dict[str, Tuple[float, float]]:
    """Set ``memory_level`` from the memory-side clocks on samples that lack it.

    The level of a sample is the mean position of its memory and fabric clocks
    between the lowest and the highest reading of each clock over *samples*, so
    the log has to include both ends (the clocks at their lowest setting and at
    the top).  A clock that does not move is left out.  Returns the range used
    per clock; empty when no clock moves, and then no level is set.
    """
    ranges: Dict[str, Tuple[float, float]] = {}
    for name in ("uclk_mhz", "fclk_mhz"):
        vals = [getattr(s, name) for s in samples if getattr(s, name)]
        if vals and max(vals) - min(vals) > MEMORY_CLOCK_MIN_SPAN * max(vals):
            ranges[name] = (min(vals), max(vals))
    if not ranges:
        return ranges
    for s in samples:
        if s.memory_level is not None:
            continue
        pos = [(getattr(s, n) - lo) / (hi - lo) for n, (lo, hi) in ranges.items() if getattr(s, n)]
        if pos:
            s.memory_level = min(1.0, max(0.0, sum(pos) / len(pos)))
    return ranges


def off_memory_path(sample: TelemetrySample, ranges: Dict[str, Tuple[float, float]]) -> bool:
    """Whether the sample's memory and fabric clocks sit at clearly different positions of their *ranges*."""
    if len(ranges) < 2 or not sample.uclk_mhz or not sample.fclk_mhz:
        return False
    pos = [(getattr(sample, n) - lo) / (hi - lo) for n, (lo, hi) in ranges.items()]
    return abs(pos[0] - pos[1]) > MEMORY_CLOCK_PATH_TOLERANCE


# Clock knees tried by the fit, as fractions of the peak clock (0: one exponent over the whole range).
KNEE_GRID = (0.0,) + tuple(round(0.30 + 0.025 * i, 3) for i in range(17))
# The knee is fitted only when busy samples reach below this fraction of the peak clock.
KNEE_MIN_CLOCK_FRACTION = 0.4
# The minimum clock is lowered to what the log shows when a limiter took busy GPUs this far below the base's.
MIN_CLOCK_MARGIN = 0.8
MIN_CLOCK_SAMPLES = 20


def limit_point(
    samples: Sequence[TelemetrySample], tbp_w: float, busy_threshold: float = 0.5
) -> Optional[Tuple[float, float]]:
    """``(cap fraction, average HBM activity)`` of one run when it was held at its power limit, else ``None``.

    *samples* are one workload on one GPU.  The limit is the log's limit column
    when it has one, the board power *tbp_w* otherwise.
    """
    rows = [
        s for s in samples if s.power_w and s.hbm is not None and (s.busy is None or s.busy >= busy_threshold)
    ]
    if len(rows) < 3:
        return None
    limits = sorted(s.limit_w for s in rows if s.limit_w)
    limit = limits[len(limits) // 2] if limits else tbp_w
    power = sum(s.power_w for s in rows) / len(rows)
    if limit <= 0 or power < LIMITED_POWER_FRACTION * limit:
        return None
    return (limit / tbp_w, sum(s.hbm for s in rows) / float(len(rows)))


def memory_observation(
    samples: Sequence[TelemetrySample], tbp_w: float, busy_threshold: float = 0.5
) -> Optional[Tuple[float, float, float]]:
    """``(cap fraction, average HBM activity, memory level)`` of one run at its power limit.

    *samples* are one workload on one GPU.  The limit is the log's limit column
    when it has one, the board power *tbp_w* otherwise.  Returns ``None`` when
    the run was not held at the limit or the log lacks the HBM activity or the
    memory level.
    """
    rows = [
        s
        for s in samples
        if s.power_w
        and s.hbm is not None
        and s.memory_level is not None
        and (s.busy is None or s.busy >= busy_threshold)
    ]
    if len(rows) < 3:
        return None
    limits = sorted(s.limit_w for s in rows if s.limit_w)
    limit = limits[len(limits) // 2] if limits else tbp_w
    power = sum(s.power_w for s in rows) / len(rows)
    if limit <= 0 or power < LIMITED_POWER_FRACTION * limit:
        return None
    n = float(len(rows))
    return (limit / tbp_w, sum(s.hbm for s in rows) / n, sum(s.memory_level for s in rows) / n)


def fit_memory_policy(
    observations: Sequence[Tuple[float, float, float]],
    base: Optional[MemoryThrottle] = None,
    fit_floor: Optional[bool] = None,
) -> MemoryThrottle:
    """Fit the level a limiter holds (see :meth:`MemoryThrottle.level`) to limited runs.

    Args:
        observations: one ``(cap fraction, average HBM activity, memory level)``
            per run held at its power limit (:func:`memory_observation`).
        base: section whose other fields are kept.
        fit_floor: also fit the cap at which the level reaches 0.  Default:
            only when some runs were limited below 90% of the board power;
            runs at the default limit alone identify the activity reference.
    """
    base = base or MemoryThrottle()
    obs = [(float(c), float(h), float(lv)) for c, h, lv in observations]
    if not obs:
        return base
    if fit_floor is None:
        fit_floor = any(c < 0.9 for c, _, _ in obs)
    refs = [round(0.05 + 0.01 * i, 2) for i in range(146)]
    floors = [round(0.2 + 0.01 * i, 2) for i in range(61)] if fit_floor else [base.cap_low_fraction]
    best = None
    for floor in floors:
        for ref in refs:
            mt = replace(base, hbm_activity_ref=ref, cap_low_fraction=floor)
            sse = sum((mt.level(c, h) - lv) ** 2 for c, h, lv in obs)
            if best is None or sse < best[0] - 1e-12:
                best = (sse, mt)
    return best[1]


def fit_power_profile(
    samples: List[TelemetrySample],
    base: GPUPowerProfile,
    matrix_utilization: Optional[float] = None,
    fit_alpha: Optional[bool] = None,
    alpha_grid: Optional[Sequence[float]] = None,
    memory_speed_min: Optional[float] = None,
    fit_knee: Optional[bool] = None,
    knee_grid: Optional[Sequence[float]] = None,
) -> FitReport:
    """Fit idle power, activity coefficients, ``alpha`` and the clock knee to *samples*.

    Args:
        samples: telemetry rows; rows without a power reading are ignored.  A
            sample's ``weight`` scales its squared error (default 1).
        base: profile to start from; anything the data cannot identify is kept.
        matrix_utilization: matrix utilization to assume when the samples have
            no ``matrix`` value (e.g. the MFU the training log reported).  When
            given, the matrix term is ``busy * matrix_utilization``.  Samples
            from a run manifest (:mod:`.runs`) carry their own.
        fit_alpha: fit the frequency exponent (default: only when the clock
            varies by more than 5% across the samples).
        memory_speed_min: rate of memory-bound work with the memory-side clocks
            at their lowest setting over the rate at the top (a copy timed at
            both).  Power telemetry cannot give it.
        fit_knee: fit the clock below which the clocked terms are linear in the
            clock (default: when the exponent is fitted and busy samples reach
            low enough clocks to tell).

    The minimum clock is lowered to the lowest clock of busy samples held at a
    power limit below the board power, when that is clearly below the base's.

    When the log has the memory-side clocks (or a ``memory_level`` column) and
    they move, the profile also gets a memory section: the power saved at the
    lowest level is fitted with the other terms, and the level a limiter holds
    is fitted to the GPUs that sat at their power limit (one workload per GPU
    id).  GPU ids whose samples have no memory clock then get the level that
    policy gives: the policy's level when they sat at their limit, the top
    otherwise.  Samples with the two clocks at clearly different positions
    (states set by hand rather than by a limiter) are left out.
    """
    pts = [s for s in samples if s.power_w and s.power_w > 0]
    warnings: List[str] = []
    if len(pts) < 3:
        raise ValueError(f"need at least 3 telemetry samples with power, got {len(pts)}")
    ranges = fill_memory_levels(pts)
    on_path = [s for s in pts if not off_memory_path(s, ranges)]
    if len(on_path) < len(pts):
        warnings.append(
            f"{len(pts) - len(on_path)} of {len(pts)} samples have the memory and the fabric clock at different "
            "positions (set by hand); left out, the model has one memory level"
        )
        if len(on_path) < 3:
            raise ValueError("fewer than 3 samples with the memory and fabric clocks on a common level")
        pts = on_path
    measured = [s.memory_level for s in pts if s.memory_level is not None]
    has_level = bool(measured) and min(measured) < 0.9

    def col(name: str) -> List[Optional[float]]:
        return [getattr(s, name) for s in pts]

    has = {
        n: any(v is not None and v > 0 for v in col(n)) for n in ("busy", "hbm", "matrix", "link", "sclk_mhz")
    }
    clocks = [s.sclk_mhz for s in pts if s.sclk_mhz]
    clock_varies = bool(clocks) and (max(clocks) - min(clocks)) > 0.05 * max(clocks)
    if fit_alpha is None:
        fit_alpha = clock_varies
    if fit_alpha and not clock_varies:
        warnings.append("clock is nearly constant in the log; alpha is poorly identified")
    if not has["busy"]:
        warnings.append("no GFX activity column; assuming the GPU is busy in every sample")

    c0 = base.coefficients
    matrix_from_util = not has["matrix"] and matrix_utilization is not None
    if not has["matrix"] and matrix_utilization is None:
        warnings.append(
            "no matrix-utilization data; busy and matrix terms are fitted as one, split like the base"
        )
    peak = base.peak_clock_mhz

    groups: Dict[Optional[str], List[int]] = {}
    for i, s in enumerate(pts):
        groups.setdefault(s.device, []).append(i)

    # Memory level of every sample: measured where the log has the clocks, from the limiter's policy elsewhere.
    policy = base.memory or MemoryThrottle()
    level_fitted = False
    levels = [1.0 if s.memory_level is None else s.memory_level for s in pts]
    if has_level:
        obs = [
            o
            for o in (memory_observation([pts[i] for i in g], base.tbp_w) for g in groups.values())
            if o is not None
        ]
        if len(obs) >= 2 and max(o[1] for o in obs) - min(o[1] for o in obs) > 0.2:
            policy = fit_memory_policy(obs, policy)
            level_fitted = True
        else:
            warnings.append(
                "the level a limiter holds needs GPUs at their power limit under workloads with different HBM "
                f"activity ({len(obs)} found); kept from the base"
            )
        for g in groups.values():
            if any(pts[i].memory_level is not None for i in g):
                continue
            point = limit_point([pts[i] for i in g], base.tbp_w)
            if point is not None:
                level = policy.level(*point)
                for i in g:
                    levels[i] = level

    rel = [(s.sclk_mhz / peak) if s.sclk_mhz else 1.0 for s in pts]
    busy = [s.busy if s.busy is not None else 1.0 for s in pts]
    weights = [1.0 if s.weight is None else max(float(s.weight), 0.0) for s in pts]
    low = [1.0 - lv for lv in levels]
    y = [s.power_w for s in pts]
    # Columns that do not depend on the exponent, and the activity each clocked column scales.
    fixed: Dict[str, List[float]] = {"idle": [1.0] * len(pts)}
    clocked: Dict[str, List[float]] = {}
    if has["matrix"]:
        clocked["busy"] = busy
        clocked["matrix"] = [s.matrix or 0.0 for s in pts]
    elif matrix_from_util:
        clocked["busy"] = busy
        clocked["matrix"] = [b * float(matrix_utilization) for b in busy]
    else:
        # One clocked term: watts at busy=1 and the reference matrix utilization.
        clocked["clocked"] = busy
    if has["hbm"]:
        fixed["hbm"] = [s.hbm or 0.0 for s in pts]
    if has["link"]:
        fixed["link"] = [s.link or 0.0 for s in pts]
    if has_level:
        # Power saved below the top memory level: columns are negative so the fitted drops are non-negative.
        fixed["memory_idle"] = [-v for v in low]
        fixed["memory_busy"] = [-v * b for v, b in zip(low, busy)]
        if has["hbm"]:
            fixed["memory_hbm"] = [-v * (s.hbm or 0.0) for v, s in zip(low, pts)]
    names = ["idle"] + list(clocked) + [n for n in fixed if n != "idle"]

    grid = list(alpha_grid) if alpha_grid else [round(1.0 + 0.05 * i, 2) for i in range(61)]
    alphas = grid if fit_alpha else [base.alpha]
    # A knee is tried only when busy samples sit clearly below it.
    busy_rel = sorted(r for r, b in zip(rel, busy) if b >= 0.5)
    low_clock = busy_rel[min(2, len(busy_rel) - 1)] if busy_rel else 1.0
    if fit_knee is None:
        fit_knee = bool(fit_alpha) and low_clock < KNEE_MIN_CLOCK_FRACTION
    if fit_knee:
        knees = [k for k in (knee_grid or KNEE_GRID) if k <= 0.0 or low_clock < 0.9 * k]
        if len(knees) < 2:
            warnings.append("no busy samples at low clocks; the clock knee is poorly identified")
    else:
        knees = [base.clock_knee]

    rel_v, y_v, w_v = _vector(rel), _vector(y), _vector(weights)
    fixed_v = {n: _vector(v) for n, v in fixed.items()}
    clocked_v = {n: _vector(v) for n, v in clocked.items()}

    def columns(alpha: float, knee: float) -> List[Any]:
        sa = _clocked_scale(rel_v, alpha, knee)
        return [fixed_v[n] if n in fixed_v else _product(sa, clocked_v[n]) for n in names]

    best = None
    for knee in knees:
        for a in alphas:
            ata, aty, yty = _normal_equations(columns(a, knee), y_v, w_v)
            coefs, sse = _nn_solve(ata, aty, yty, names)
            if best is None or sse < best[1]:
                best = (a, sse, coefs, knee)
    alpha, sse, coefs, knee = best

    fitted, kept = ["idle_w"], []
    busy_w, matrix_w = c0.busy_w, c0.matrix_w
    if "clocked" in coefs:
        ref_w = c0.busy_w + c0.matrix_w * REFERENCE_ACTIVITY["matrix"]
        ratio = coefs["clocked"] / ref_w if ref_w > 0 else 1.0
        busy_w, matrix_w = c0.busy_w * ratio, c0.matrix_w * ratio
        fitted.append("busy_w+matrix_w (joint)")
    else:
        busy_w, matrix_w = coefs.get("busy", c0.busy_w), coefs.get("matrix", c0.matrix_w)
        fitted += ["busy_w", "matrix_w"]
    hbm_w = coefs["hbm"] if "hbm" in coefs else c0.hbm_w
    link_w = coefs["link"] if "link" in coefs else c0.link_w
    (fitted if "hbm" in coefs else kept).append("hbm_w")
    (fitted if "link" in coefs else kept).append("link_w")
    (fitted if fit_alpha else kept).append("alpha")
    (fitted if fit_knee else kept).append("clock_knee")

    # How far down a limiter takes the clock: busy samples held at a limit below the board power.
    limited = sorted(
        r
        for r, b, smp in zip(rel, busy, pts)
        if b >= 0.5
        and smp.sclk_mhz
        and smp.limit_w
        and smp.limit_w < 0.99 * base.tbp_w
        and smp.power_w >= LIMITED_POWER_FRACTION * smp.limit_w
    )
    min_clock_mhz = base.min_clock_mhz
    if (
        len(limited) >= MIN_CLOCK_SAMPLES
        and limited[len(limited) // 50] < MIN_CLOCK_MARGIN * base.min_clock_fraction
    ):
        min_clock_mhz = limited[len(limited) // 50] * peak
        fitted.append("min_clock_mhz")
    else:
        kept.append("min_clock_mhz")

    memory = base.memory
    if has_level:
        mt = policy
        speed = memory_speed_min if memory_speed_min is not None else mt.speed_min
        if memory_speed_min is None and base.memory is None:
            warnings.append(
                "the log gives the power saved at low memory clocks, not the rate of memory-bound work there; "
                "pass memory_speed_min (a copy timed at both levels) or the memory section only lowers power"
            )
        memory = replace(
            mt,
            speed_min=min(1.0, max(1e-3, speed)),
            idle_drop_w=coefs.get("memory_idle", 0.0),
            busy_drop_w=coefs.get("memory_busy", 0.0),
            hbm_drop=min(1.0, coefs.get("memory_hbm", 0.0) / hbm_w) if hbm_w > 0 else 0.0,
        )
        fitted.append("memory_throttle (power)")
        (fitted if level_fitted else kept).append("memory_throttle (level)")
    elif memory_speed_min is not None:
        warnings.append("no memory-side clock that moves in the log; memory_speed_min is ignored")

    profile = base.with_overrides(
        idle_w=coefs.get("idle", base.idle_w),
        alpha=alpha,
        clock_knee=knee,
        min_clock_mhz=min_clock_mhz,
        coefficients=PowerCoefficients(busy_w=busy_w, matrix_w=matrix_w, hbm_w=hbm_w, link_w=link_w),
        source="telemetry-fit",
        notes=[f"fitted to {len(pts)} telemetry samples"],
        memory=memory,
    )
    cols = columns(alpha, knee)
    pred = [0.0] * len(pts)
    for n, c in zip(names, cols):
        if coefs[n]:
            pred = [p + coefs[n] * float(v) for p, v in zip(pred, c)]
    total_w = sum(weights) or 1.0
    rmse = math.sqrt(sum(w * (p - t) ** 2 for w, p, t in zip(weights, pred, y)) / total_w)
    mape = sum(w * abs(p - t) / t for w, p, t in zip(weights, pred, y)) / total_w
    devices = {
        str(d): (sum(y[i] for i in g) / len(g), sum(pred[i] for i in g) / len(g))
        for d, g in groups.items()
        if d is not None
    }
    return FitReport(
        profile=profile,
        rmse_w=rmse,
        mape=mape,
        num_samples=len(pts),
        fitted=fitted,
        kept=kept,
        warnings=warnings,
        devices=devices,
    )


def write_profile_yaml(profile: GPUPowerProfile, path: str, arch: Optional[str] = None) -> None:
    import yaml

    doc = {"gpu_power_profiles": {arch or profile.name: profile.to_yaml_dict()}}
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(doc, f, sort_keys=False)
