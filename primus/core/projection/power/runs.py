###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Measured runs for ``power-fit``: a telemetry log plus what the workload achieved.

A firmware log gives power, clocks and how busy the GPU was.  It does not say
how much of that time went to matrix arithmetic or how much memory traffic the
workload moved, and those two activities are what separate the terms of the
power model.  A *run* adds them: the FLOP/s and the bytes/s the workload
reported for itself, over a known load window.  Dividing by the published peak
rates gives the matrix and HBM activity of every sample in the window.

A run record is a JSON or YAML mapping (``power-sample`` writes one next to its
log)::

    telemetry: gemm.jsonl          # log(s); default: the file next to the record
    start_unix: 1796178903.8       # load window (also window: {...} or [start, end])
    end_unix: 1796178913.8
    tflops: 600.0                  # achieved per GPU; also workload.tflops_per_gpu
    gbps: 0.0                      # achieved HBM traffic per GPU; also workload.gbps_per_gpu
    precision: bf16                # selects the peak FLOP rate; or peak_tflops: 1000.0
    limit_w: 700                   # power limit in force, if not in the log
    group: capped                  # campaign the run belongs to; every group weighs the same
    per_gpu: {"0": {tflops: 605.0}}  # optional per-GPU rates, keyed by the log's GPU id

A manifest lists several runs and their shared defaults::

    peak_tflops: {bf16: 1000.0, fp8: 2000.0}
    hbm_gbps: 5000
    telemetry: firmware.csv        # one log covering every run below
    runs:
      - {label: gemm-700, window: [1796178903.8, 1796178913.8], tflops: 600.0, precision: bf16, limit_w: 700}
      - {record: copy_2048.json, group: default-limit}   # a record file, with overrides

Paths are relative to the file that names them.  Runs of a manifest form one
group unless they name their own, so one manifest per campaign (the kernel
sweep at the default limit, the runs under clock limits, the runs under lower
caps) gives each campaign the same say in the fit however many runs it has.
A record given on its own is its own group.
"""

from __future__ import annotations

import bisect
import json
import os
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

from primus.core.projection.power.specs import GPUPowerProfile
from primus.core.projection.power.telemetry import (
    LIMITED_POWER_FRACTION,
    TelemetrySample,
    fill_memory_levels,
    load_telemetry,
    off_memory_path,
)
from primus.core.projection.power.window import window_from_mapping

# Keys a manifest passes down to each of its runs.
_DEFAULT_KEYS = ("telemetry", "peak_tflops", "hbm_gbps", "precision", "group", "trim_s", "limit_w", "stride")
_SIBLING_SUFFIXES = (".jsonl", ".samples.jsonl", ".csv")


@dataclass
class TelemetryRun:
    """Samples of one workload inside its load window, with activities from its achieved rates."""

    label: str
    group: str
    samples: List[TelemetrySample] = field(default_factory=list)
    tflops: float = 0.0  # achieved per GPU (mean over the GPUs)
    gbps: float = 0.0
    limit_w: Optional[float] = None
    has_rates: bool = False
    # Achieved (tflops, gbps) per GPU id of the log.
    rates: Dict[str, Tuple[float, float]] = field(default_factory=dict)

    def by_gpu(self) -> Dict[str, List[TelemetrySample]]:
        out: Dict[str, List[TelemetrySample]] = {}
        for s in self.samples:
            # The device of a run sample is "<label>:<gpu>".
            out.setdefault((s.device or "")[len(self.label) + 1 :], []).append(s)
        return out


def _load_doc(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    if path.lower().endswith((".yaml", ".yml")):
        import yaml

        return yaml.safe_load(text)
    try:
        return json.loads(text)
    except ValueError:
        import yaml

        return yaml.safe_load(text)


def _sibling_log(record_path: str) -> Optional[str]:
    stem = os.path.splitext(record_path)[0]
    if stem.endswith(".window"):
        stem = stem[: -len(".window")]
    for suffix in _SIBLING_SUFFIXES:
        if os.path.exists(stem + suffix):
            return stem + suffix
    return None


def _first(entry: Dict[str, Any], *keys: str) -> Any:
    workload = entry.get("workload") if isinstance(entry.get("workload"), dict) else {}
    for k in keys:
        for src in (entry, workload):
            if src.get(k) is not None:
                return src[k]
    return None


class _Logs:
    """Telemetry logs loaded once, split per GPU and sorted by time."""

    def __init__(self) -> None:
        self._cache: Dict[str, Dict[str, Tuple[List[float], List[TelemetrySample]]]] = {}

    def by_gpu(self, path: str) -> Dict[str, Tuple[List[float], List[TelemetrySample]]]:
        if path not in self._cache:
            per: Dict[str, List[TelemetrySample]] = {}
            for s in load_telemetry(path):
                per.setdefault(s.device if s.device is not None else "0", []).append(s)
            out = {}
            for gpu, rows in per.items():
                timed = all(s.timestamp is not None for s in rows)
                if timed:
                    rows.sort(key=lambda s: s.timestamp)
                out[gpu] = ([s.timestamp for s in rows] if timed else [], rows)
            self._cache[path] = out
        return self._cache[path]


def _entries(path: str, warnings: List[str]) -> List[Tuple[Dict[str, Any], str, Optional[str]]]:
    """Run mappings of one record or manifest file: (entry, base directory, record path)."""
    doc = _load_doc(path)
    here = os.path.dirname(os.path.abspath(path))
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: expected a mapping (a run record or a manifest with 'runs')")
    if "runs" not in doc:
        return [(doc, here, path)]
    defaults = {k: doc[k] for k in _DEFAULT_KEYS if doc.get(k) is not None}
    defaults.setdefault("group", os.path.splitext(os.path.basename(path))[0])
    out = []
    for i, item in enumerate(doc["runs"] or []):
        if isinstance(item, str):
            item = {"record": item}
        entry, base_dir, record_path = dict(defaults), here, None
        if item.get("record"):
            record_path = os.path.join(here, str(item["record"]))
            try:
                record = _load_doc(record_path)
            except OSError as e:
                warnings.append(f"run {i} of {path}: cannot read record ({e}); skipped")
                continue
            entry.update(record)
            if "telemetry" not in record and "telemetry" not in item:
                # A record brings its own log; a manifest-wide log is the fallback.
                sibling = _sibling_log(record_path)
                if sibling:
                    entry["telemetry"] = sibling
            elif "telemetry" in record:
                entry["telemetry"] = [
                    os.path.join(os.path.dirname(record_path), p) for p in _as_list(record["telemetry"])
                ]
        entry.update({k: v for k, v in item.items() if k != "record"})
        out.append((entry, base_dir, record_path))
    return out


def _as_list(value: Any) -> List[Any]:
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _peak_tflops(entry: Dict[str, Any], table: Optional[Dict[str, float]]) -> Optional[float]:
    peak = entry.get("peak_tflops")
    precision = entry.get("precision")
    if isinstance(peak, (int, float)):
        return float(peak)
    merged = dict(table or {})
    if isinstance(peak, dict):
        merged.update(peak)
    if precision is not None and str(precision).lower() in merged:
        return float(merged[str(precision).lower()])
    if precision is None and len(merged) == 1:
        return float(next(iter(merged.values())))
    return None


def load_runs(
    paths: Sequence[str],
    base: GPUPowerProfile,
    peak_tflops: Optional[Dict[str, float]] = None,
    hbm_gbps: Optional[float] = None,
    stride: int = 1,
) -> Tuple[List[TelemetryRun], List[str]]:
    """Read run records and manifests; returns the usable runs and warnings about the rest.

    Args:
        paths: run records or manifests (JSON or YAML).
        base: profile of the GPU (peak clock, HBM bandwidth).
        peak_tflops: published peak FLOP rate per precision, e.g. ``{"bf16": 1307.4}``;
            a run or manifest may give its own.
        hbm_gbps: published HBM bandwidth (default: the profile's).
        stride: keep every *stride*-th sample of each GPU.

    Every sample inside a run's window gets ``matrix`` and ``hbm`` from the
    run's rates: ``matrix = busy * tflops / (peak_tflops * clock / peak clock)``
    and ``hbm = busy * gbps / hbm_gbps``, each rate first divided by the run's
    mean busy fraction so that idle gaps do not dilute it.  The device of a
    sample becomes ``<label>:<gpu>``, one workload per id.
    """
    warnings: List[str] = []
    logs = _Logs()
    runs: List[TelemetryRun] = []
    seen: Dict[str, int] = {}
    for path in paths:
        for entry, here, record_path in _entries(path, warnings):
            label = str(entry.get("label") or entry.get("name") or "")
            if not label:
                label = os.path.splitext(os.path.basename(record_path or path))[0]
                if label.endswith(".window"):
                    label = label[: -len(".window")]
            seen[label] = seen.get(label, 0) + 1
            if seen[label] > 1:
                label = f"{label}#{seen[label]}"
            if entry.get("returncode") not in (None, 0):
                warnings.append(f"{label}: the workload exited with {entry['returncode']}; skipped")
                continue
            measurement = entry.get("measurement") if isinstance(entry.get("measurement"), dict) else {}
            if measurement.get("power_valid") in (0, False) or measurement.get("valid") is False:
                warnings.append(f"{label}: the record marks its power measurement invalid; skipped")
                continue
            telemetry = entry.get("telemetry")
            if telemetry is None and record_path:
                telemetry = _sibling_log(record_path)
            if telemetry is None:
                warnings.append(f"{label}: no telemetry log; skipped")
                continue
            log_paths = [
                p if os.path.isabs(str(p)) else os.path.join(here, str(p)) for p in _as_list(telemetry)
            ]

            window = None
            if isinstance(entry.get("window"), (list, tuple)) and len(entry["window"]) == 2:
                window = (float(entry["window"][0]), float(entry["window"][1]))
            else:
                try:
                    w = window_from_mapping(entry)
                    window = (w.start_unix, w.end_unix)
                except ValueError:
                    window = None
            if window is not None and entry.get("trim_s"):
                head, tail = entry["trim_s"]
                window = (window[0] + float(head), window[1] - float(tail))

            tflops = _first(entry, "tflops", "tflops_per_gpu")
            gbps = _first(entry, "gbps", "gbps_per_gpu")
            per_gpu = entry.get("per_gpu") if isinstance(entry.get("per_gpu"), dict) else {}
            has_rates = tflops is not None or gbps is not None or bool(per_gpu) or bool(entry.get("idle"))
            tflops, gbps = float(tflops or 0.0), float(gbps or 0.0)
            peak = _peak_tflops(entry, peak_tflops)
            bandwidth = float(entry.get("hbm_gbps") or hbm_gbps or base.hbm_bandwidth_gbps or 0.0)
            any_tflops = tflops > 0 or any((v or {}).get("tflops") for v in per_gpu.values())
            any_gbps = gbps > 0 or any((v or {}).get("gbps") for v in per_gpu.values())
            if any_tflops and not peak:
                raise ValueError(
                    f"{label}: a FLOP rate needs the peak rate it is measured against: give 'peak_tflops', or "
                    f"'precision' with a peak_tflops table"
                )
            if any_gbps and bandwidth <= 0:
                raise ValueError(f"{label}: a memory rate needs 'hbm_gbps', the published HBM bandwidth")

            keep = {str(d) for d in _as_list(entry["devices"])} if entry.get("devices") is not None else None
            step = max(1, int(entry.get("stride") or stride))
            limit = float(entry["limit_w"]) if entry.get("limit_w") else None
            run = TelemetryRun(
                label=label,
                group=str(entry.get("group") or label),
                tflops=tflops,
                gbps=gbps,
                limit_w=limit,
                has_rates=has_rates,
            )
            for log_path in log_paths:
                prefix = f"{os.path.splitext(os.path.basename(log_path))[0]}/" if len(log_paths) > 1 else ""
                try:
                    per = logs.by_gpu(log_path)
                except (OSError, ValueError) as e:
                    warnings.append(f"{label}: cannot read {log_path} ({e})")
                    continue
                for gpu, (times, rows) in per.items():
                    if keep is not None and gpu not in keep:
                        continue
                    if window is not None:
                        if not times:
                            warnings.append(f"{label}: {log_path} has no timestamps for the window")
                            continue
                        rows = rows[
                            bisect.bisect_left(times, window[0]) : bisect.bisect_right(times, window[1])
                        ]
                    rows = rows[::step]
                    if not rows:
                        continue
                    own = per_gpu.get(gpu) or per_gpu.get(str(gpu)) or {}
                    tf = float(own.get("tflops", tflops) or 0.0)
                    gb = float(own.get("gbps", gbps) or 0.0)
                    run.rates[prefix + gpu] = (tf, gb)
                    busy_vals = [s.busy for s in rows if s.busy is not None]
                    busy_run = max(sum(busy_vals) / len(busy_vals), 1e-3) if busy_vals else 1.0
                    for s in rows:
                        kw: Dict[str, Any] = {"device": f"{label}:{prefix}{gpu}"}
                        if limit is not None:
                            kw["limit_w"] = limit
                        if has_rates:
                            b = s.busy if s.busy is not None else 1.0
                            clock = (s.sclk_mhz / base.peak_clock_mhz) if s.sclk_mhz else 1.0
                            m = min(1.0, tf / (peak * max(clock, 1e-3)) / busy_run) if tf > 0 else 0.0
                            h = min(1.0, gb / bandwidth / busy_run) if gb > 0 else 0.0
                            kw["matrix"], kw["hbm"] = m * b, h * b
                        run.samples.append(replace(s, **kw))
            if len(run.samples) < 3:
                warnings.append(f"{label}: fewer than 3 samples inside the load window; skipped")
                continue
            runs.append(run)
    with_rates = sum(1 for r in runs if r.has_rates)
    if 0 < with_rates < len(runs):
        warnings.append(
            f"{len(runs) - with_rates} of {len(runs)} runs give no rates; their HBM activity is the firmware's "
            "counter while the others use achieved traffic. Give every run its rates (0 for an idle one)."
        )
    # Memory level from the clocks, with the range taken over every run: one log rarely has both ends.
    ranges = fill_memory_levels([s for r in runs for s in r.samples])
    # States with the two memory-side clocks apart are left out here, before the runs are weighted.
    total = sum(len(r.samples) for r in runs)
    for r in runs:
        r.samples = [s for s in r.samples if not off_memory_path(s, ranges)]
    left = sum(len(r.samples) for r in runs)
    if left < total:
        warnings.append(
            f"{total - left} of {total} samples have the memory and the fabric clock at different positions "
            "(set by hand); left out, the model has one memory level"
        )
        runs = [r for r in runs if len(r.samples) >= 3]
    return runs, warnings


def run_samples(runs: Sequence[TelemetryRun]) -> List[TelemetrySample]:
    """All samples of *runs*, weighted so that every group has the same total weight.

    A group is a campaign (the default-limit sweep, the capped runs, ...): the
    runs of one manifest unless they name a group, and a lone record is its
    own.  Without the weights the campaign with the most runs or the densest
    sampling would dominate the fit.
    """
    counts: Dict[str, int] = {}
    for r in runs:
        counts[r.group] = counts.get(r.group, 0) + len(r.samples)
    total = sum(counts.values())
    out: List[TelemetrySample] = []
    for r in runs:
        w = total / (len(counts) * counts[r.group])
        out.extend(replace(s, weight=w) for s in r.samples)
    return out


def memory_speed_from_runs(
    runs: Sequence[TelemetryRun], tbp_w: float, clock_tolerance: float = 0.05
) -> Optional[float]:
    """Rate of memory-bound work at the lowest memory level over the rate at the top, from *runs*.

    Uses runs that only move memory (a copy: no FLOP rate), on GPUs below
    their power limit, with the memory-side clocks logged: each one at the
    lowest level is compared with those at the top level at about the same
    core clock.  Returns the median ratio, or ``None`` without such a pair.
    """
    low: List[Tuple[float, float]] = []
    top: List[Tuple[float, float]] = []
    for r in runs:
        for gpu, rows in r.by_gpu().items():
            tf, gb = r.rates.get(gpu, (r.tflops, r.gbps))
            levels = [s.memory_level for s in rows if s.memory_level is not None]
            clocks = [s.sclk_mhz for s in rows if s.sclk_mhz]
            if tf > 0 or gb <= 0 or not levels or not clocks:
                continue
            limits = sorted(s.limit_w for s in rows if s.limit_w)
            limit = limits[len(limits) // 2] if limits else tbp_w
            if sum(s.power_w for s in rows) / len(rows) >= LIMITED_POWER_FRACTION * limit:
                continue
            level = sum(levels) / len(levels)
            point = (sum(clocks) / len(clocks), gb)
            if level < 0.05:
                low.append(point)
            elif level > 0.95:
                top.append(point)
    ratios = []
    for clock, gb in low:
        peers = [g for c, g in top if abs(c - clock) <= clock_tolerance * clock]
        if peers:
            ratios.append(gb / (sum(peers) / len(peers)))
    if not ratios:
        return None
    ratios.sort()
    mid = len(ratios) // 2
    median = ratios[mid] if len(ratios) % 2 else 0.5 * (ratios[mid - 1] + ratios[mid])
    return min(1.0, max(1e-3, median))


def describe_runs(runs: Sequence[TelemetryRun]) -> str:
    groups = sorted({r.group for r in runs})
    samples = sum(len(r.samples) for r in runs)
    return f"{len(runs)} run(s) in {len(groups)} group(s), {samples} samples"
