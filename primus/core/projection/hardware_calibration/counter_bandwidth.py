###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Workload memory bandwidth from hardware counters (rocprofv3 FETCH_SIZE / WRITE_SIZE).

STREAM measures the bandwidth a pure streaming kernel reaches.  The memory-bound kernels of a training layer
(norms, RoPE, SwiGLU, residual adds, layout copies) reach less, and how much less depends on the part, the
driver and the kernels.  The fixed ``STREAM_WORKLOAD_DERATE`` is one measurement of that ratio; this module
takes it from the counters of the run at hand instead.

``rocprofv3 --pmc FETCH_SIZE --kernel-trace --output-format csv -d DIR/read -- <workload>`` records, for every
kernel dispatch, the kilobytes it read from memory behind the L2 and its start and end time; a second run with
``--pmc WRITE_SIZE -d DIR/write`` records the kilobytes written.  (MI300-class parts cannot collect both in one
run: each needs most of the counter slots of the cache block.  Where they can, one run with both is enough.)
The runs are joined per kernel and launch size: bytes read and written per dispatch over the time of a
dispatch is the bandwidth the kernel sustained.  The kernels that are bound by memory are the ones that move a
lot of data and sustain a bandwidth near the best any kernel reaches; their aggregate (total bytes over total
time) is the workload bandwidth the projection prices memory traffic with.

Kernels are also grouped by what they do (``kernel_class``): elementwise layer kernels, the loss, the fused
optimizer, matrix and attention kernels, and parameter initialisation.  Matrix kernels re-read their operands
and initialisation is not part of a step, so neither counts as memory-bound however much it moves.  The classes
differ: on MI325X a layer's elementwise kernels run near the STREAM bandwidth and a fused optimizer step at
about half of it, so the report gives the bandwidth of each class next to the aggregate.

Collecting counters serialises the kernels, so the profiled run is slower than a normal one, but each
kernel's own bytes and time stay close to what they are in a normal run.  Bound the profiler with a hard
timeout (``timeout -s KILL``): if the profiled process aborts, the profiler's signal handler may not return.
``layer_kernels`` and ``step_kernels`` in this package are workloads made for profiling.

Use
---
* ``PRIMUS_HBM_COUNTER_PROFILE=DIR`` (or a counter CSV file): benchmark mode uses the counter bandwidth in
  place of ``STREAM x derate``.
* ``python -m primus.core.projection.hardware_calibration.counter_bandwidth DIR [--stream-gbps X]`` prints the
  per-kernel table, the workload bandwidth and the derate it implies.
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

COUNTER_PROFILE_ENV = "PRIMUS_HBM_COUNTER_PROFILE"

READ_COUNTER = "FETCH_SIZE"
WRITE_COUNTER = "WRITE_SIZE"
# The counters are in kilobytes of 1024 bytes.
_COUNTER_UNIT_BYTES = 1024.0

# A dispatch counts as memory traffic when it moves more than the last-level cache can hold, so that the bytes
# come from and go to HBM rather than the cache.
DEFAULT_MIN_DISPATCH_MIB = 256.0
# ... and as memory-bound when it sustains at least this share of the best bandwidth any kernel reaches.
DEFAULT_MEMORY_BOUND_SHARE = 0.4

# Kernel classes, by name.  The first pattern that matches decides; everything else is an elementwise kernel.
KERNEL_CLASSES: Tuple[Tuple[str, "re.Pattern[str]"], ...] = (
    ("init", re.compile(r"FillFunctor|distribution_elementwise|normal_and_transform|uniform_and_transform")),
    ("optimizer", re.compile(r"FusedOptimizer|fused_adam|fused_sgd|fused_adagrad", re.I)),
    ("loss", re.compile(r"SoftMax|nll_loss|cross_entropy", re.I)),
    (
        "matrix",
        re.compile(r"^Cijk_|gemm|attn_fwd|attn_bwd|bwd_kernel|flash_attn|scaled_dot|miopen|conv", re.I),
    ),
)
ELEMENTWISE_CLASS = "elementwise"
# Classes whose kernels are never taken as memory-bound.
NOT_MEMORY_BOUND_CLASSES = frozenset({"init", "matrix"})


def kernel_class(name: str) -> str:
    """What a kernel does, from its name: init, optimizer, loss, matrix or elementwise."""
    for cls, pattern in KERNEL_CLASSES:
        if pattern.search(name):
            return cls
    return ELEMENTWISE_CLASS


@dataclass
class Dispatch:
    """One kernel dispatch: what it moved and how long it ran."""

    kernel: str
    start_ns: int = 0
    end_ns: int = 0
    counters: Dict[str, float] = field(default_factory=dict)
    # Launch size: with the kernel name it tells dispatches on small and large tensors apart.
    grid: int = 0

    @property
    def time_s(self) -> float:
        return max(0, self.end_ns - self.start_ns) / 1e9

    @property
    def read_bytes(self) -> float:
        return self.counters.get(READ_COUNTER, 0.0) * _COUNTER_UNIT_BYTES

    @property
    def write_bytes(self) -> float:
        return self.counters.get(WRITE_COUNTER, 0.0) * _COUNTER_UNIT_BYTES

    @property
    def bytes(self) -> float:
        return self.read_bytes + self.write_bytes


@dataclass
class KernelTraffic:
    """One kernel at one launch size, over all its dispatches in all runs of the profile."""

    kernel: str
    grid: int = 0
    dispatches: int = 0
    time_s: float = 0.0
    read_bytes: float = 0.0
    read_dispatches: int = 0
    write_bytes: float = 0.0
    write_dispatches: int = 0

    @property
    def time_per_dispatch_s(self) -> float:
        return self.time_s / self.dispatches if self.dispatches else 0.0

    @property
    def read_per_dispatch(self) -> float:
        return self.read_bytes / self.read_dispatches if self.read_dispatches else 0.0

    @property
    def write_per_dispatch(self) -> float:
        return self.write_bytes / self.write_dispatches if self.write_dispatches else 0.0

    @property
    def bytes_per_dispatch(self) -> float:
        return self.read_per_dispatch + self.write_per_dispatch

    @property
    def gbps(self) -> float:
        t = self.time_per_dispatch_s
        return self.bytes_per_dispatch / t / 1e9 if t > 0 else 0.0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "kernel": self.kernel,
            "grid": self.grid,
            "dispatches": self.dispatches,
            "read_mib": self.read_per_dispatch / 1024**2,
            "write_mib": self.write_per_dispatch / 1024**2,
            "time_ms": self.time_per_dispatch_s * 1e3,
            "gbps": self.gbps,
        }


# ---------------------------------------------------------------------------
# Reading the profiler output
# ---------------------------------------------------------------------------


def _column(fieldnames: Sequence[str], *candidates: str) -> Optional[str]:
    """The column whose name matches one of *candidates*, ignoring case and separators."""
    norm = {re.sub(r"[^a-z0-9]", "", f.lower()): f for f in fieldnames if f}
    for c in candidates:
        hit = norm.get(re.sub(r"[^a-z0-9]", "", c.lower()))
        if hit:
            return hit
    return None


def _int(value: Any) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def _float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _read_times(path: str) -> Dict[str, tuple]:
    """``dispatch id -> (start_ns, end_ns)`` from a kernel-trace CSV."""
    out: Dict[str, tuple] = {}
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        did = _column(cols, "Dispatch_Id")
        start = _column(cols, "Start_Timestamp", "Start_Timestamp_Ns", "Start")
        end = _column(cols, "End_Timestamp", "End_Timestamp_Ns", "End")
        if not (did and start and end):
            return out
        for row in reader:
            out[row[did]] = (_int(row[start]), _int(row[end]))
    return out


def read_counter_csv(path: str, times: Optional[Dict[str, tuple]] = None) -> List[Dispatch]:
    """Dispatches of one counter-collection CSV: one row per dispatch and counter.

    The kernel times come from the same rows when the file has them, else from *times* (a kernel trace of the
    same run, keyed by dispatch id).
    """
    dispatches: Dict[str, Dispatch] = {}
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        name = _column(cols, "Kernel_Name", "Name")
        counter = _column(cols, "Counter_Name")
        value = _column(cols, "Counter_Value", "Value")
        if not (name and counter and value):
            raise ValueError(f"{path}: not a counter-collection CSV (columns: {', '.join(cols)})")
        did = _column(cols, "Dispatch_Id", "Correlation_Id")
        start = _column(cols, "Start_Timestamp", "Start_Timestamp_Ns")
        end = _column(cols, "End_Timestamp", "End_Timestamp_Ns")
        grid = _column(cols, "Grid_Size")
        for n, row in enumerate(reader):
            key = row[did] if did else str(n)
            d = dispatches.get(key)
            if d is None:
                d = dispatches[key] = Dispatch(kernel=row[name], grid=_int(row[grid]) if grid else 0)
                if start and end:
                    d.start_ns, d.end_ns = _int(row[start]), _int(row[end])
                if d.end_ns <= d.start_ns and times and key in times:
                    d.start_ns, d.end_ns = times[key]
            cname = (row[counter] or "").strip().upper()
            d.counters[cname] = d.counters.get(cname, 0.0) + _float(row[value])
    return list(dispatches.values())


def read_counter_profile(path: str) -> List[Dispatch]:
    """Dispatches of a rocprofv3 output directory (searched recursively) or of one counter CSV."""
    if os.path.isfile(path):
        files = [path]
    else:
        files = sorted(glob.glob(os.path.join(path, "**", "*counter_collection.csv"), recursive=True))
    if not files:
        raise FileNotFoundError(f"no *counter_collection.csv under {path}")
    out: List[Dispatch] = []
    for f in files:
        trace = f.replace("counter_collection.csv", "kernel_trace.csv")
        times = _read_times(trace) if trace != f and os.path.isfile(trace) else None
        out += read_counter_csv(f, times)
    return out


# ---------------------------------------------------------------------------
# From dispatches to the workload bandwidth
# ---------------------------------------------------------------------------


def kernel_traffic(
    dispatches: Iterable[Dispatch], min_dispatch_mib: float = DEFAULT_MIN_DISPATCH_MIB
) -> List[KernelTraffic]:
    """Per kernel and launch size, those that move at least *min_dispatch_mib* a dispatch; highest bandwidth first.

    Dispatches may come from several runs that each collected one counter: the bytes per dispatch of a counter
    are averaged over the dispatches that carry it, the time over all of them.
    """
    by_kernel: Dict[Tuple[str, int], KernelTraffic] = {}
    for d in dispatches:
        if d.time_s <= 0:
            continue
        k = by_kernel.setdefault((d.kernel, d.grid), KernelTraffic(d.kernel, d.grid))
        k.dispatches += 1
        k.time_s += d.time_s
        if READ_COUNTER in d.counters:
            k.read_bytes += d.read_bytes
            k.read_dispatches += 1
        if WRITE_COUNTER in d.counters:
            k.write_bytes += d.write_bytes
            k.write_dispatches += 1
    floor = min_dispatch_mib * 1024**2
    return sorted((k for k in by_kernel.values() if k.bytes_per_dispatch >= floor), key=lambda k: -k.gbps)


def workload_bandwidth(
    dispatches: Sequence[Dispatch],
    min_dispatch_mib: float = DEFAULT_MIN_DISPATCH_MIB,
    memory_bound_share: float = DEFAULT_MEMORY_BOUND_SHARE,
) -> Dict[str, Any]:
    """The bandwidth the memory-bound kernels of a profiled run sustain in aggregate.

    Memory-bound kernels are those whose large dispatches reach at least *memory_bound_share* of the best
    kernel's bandwidth; kernels below it (matrix kernels, mostly) are limited by something else and do not
    say what memory can deliver.
    """
    kernels = kernel_traffic(dispatches, min_dispatch_mib)
    total_time = sum(d.time_s for d in dispatches)
    out: Dict[str, Any] = {
        "source": "rocprofv3 counters",
        "dispatches": len(dispatches),
        "kernel_time_s": total_time,
        "counters": sorted({c for d in dispatches for c in d.counters}),
        "min_dispatch_mib": min_dispatch_mib,
        "memory_bound_share": memory_bound_share,
        "workload_bandwidth_gbps": None,
        "best_kernel_gbps": None,
        "memory_bound_time_share": 0.0,
        "classes": {},
        "kernels": [],
    }
    if not kernels:
        return out
    eligible = [k for k in kernels if kernel_class(k.kernel) not in NOT_MEMORY_BOUND_CLASSES]
    best = eligible[0].gbps if eligible else kernels[0].gbps
    bound = [k for k in eligible if k.gbps >= memory_bound_share * best]
    classes: Dict[str, Dict[str, Any]] = {}
    for k in kernels:
        c = classes.setdefault(
            kernel_class(k.kernel), {"kernels": 0, "dispatches": 0, "bytes": 0.0, "time_s": 0.0}
        )
        c["kernels"] += 1
        c["dispatches"] += k.dispatches
        c["bytes"] += k.dispatches * k.bytes_per_dispatch
        c["time_s"] += k.time_s
    for c in classes.values():
        c["gbps"] = c["bytes"] / c["time_s"] / 1e9 if c["time_s"] > 0 else 0.0
        c["time_share"] = c["time_s"] / total_time if total_time > 0 else 0.0
        del c["bytes"]
    # Every dispatch of a bound kernel counts with the kernel's bytes per dispatch.
    moved = sum(k.dispatches * k.bytes_per_dispatch for k in bound)
    time_s = sum(k.time_s for k in bound)
    out.update(
        workload_bandwidth_gbps=moved / time_s / 1e9 if time_s > 0 else None,
        best_kernel_gbps=best,
        memory_bound_time_share=time_s / total_time if total_time > 0 else 0.0,
        classes=classes,
        kernels=[
            {**k.as_dict(), "class": kernel_class(k.kernel), "memory_bound": k in bound} for k in kernels
        ],
    )
    return out


def counter_workload_bandwidth_gbps(path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """The counter result for *path* or ``PRIMUS_HBM_COUNTER_PROFILE``; *None* when neither is given.

    A profile that is given but unusable is an error: silently falling back to the fixed derate would hide it.
    """
    path = path or os.getenv(COUNTER_PROFILE_ENV)
    if not path:
        return None
    result = workload_bandwidth(read_counter_profile(path))
    missing = [c for c in (READ_COUNTER, WRITE_COUNTER) if c not in result["counters"]]
    if missing:
        raise ValueError(
            f"{path}: no {' or '.join(missing)} counter; the bandwidth needs bytes read and written "
            f"(one rocprofv3 run per counter where the part cannot collect both at once)"
        )
    if not result["workload_bandwidth_gbps"]:
        raise ValueError(
            f"{path}: no kernel dispatch moves {DEFAULT_MIN_DISPATCH_MIB:.0f} MiB or more; "
            f"profile with --pmc {READ_COUNTER} {WRITE_COUNTER} on a memory-bound workload"
        )
    result["profile"] = path
    return result


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _short(name: str, width: int = 64) -> str:
    """A kernel name cut to *width*; template arguments go first, they are the long part."""
    name = re.sub(r"\s+", " ", name).strip()
    name = re.sub(r"^void ", "", name)
    name = name.replace("at::native::", "").replace("(anonymous namespace)::", "")
    return name if len(name) <= width else name[: width - 3] + "..."


def format_counter_report(result: Dict[str, Any], stream_gbps: Optional[float] = None) -> str:
    lines = [
        f"Kernel dispatches: {result['dispatches']}, kernel time {result['kernel_time_s']:.2f} s",
        f"  {'kernel':<64} {'calls':>6} {'read_MiB':>9} {'write_MiB':>9} {'time_ms':>8} {'GB/s':>7}  bound",
    ]
    for k in result["kernels"]:
        lines.append(
            f"  {_short(k['kernel']):<64} {k['dispatches']:>6} {k['read_mib']:>9.0f} {k['write_mib']:>9.0f} "
            f"{k['time_ms']:>8.3f} {k['gbps']:>7.0f}  {'yes' if k['memory_bound'] else 'no'}"
        )
    bw = result["workload_bandwidth_gbps"]
    if not bw:
        lines.append("No memory-bound kernel found.")
        return "\n".join(lines)
    lines.append(
        f"Workload HBM bandwidth: {bw:.0f} GB/s over the memory-bound kernels "
        f"({result['memory_bound_time_share']:.0%} of kernel time; best kernel {result['best_kernel_gbps']:.0f} GB/s)"
    )
    if stream_gbps:
        lines.append(f"  = {bw / stream_gbps:.2f} of the {stream_gbps:.0f} GB/s STREAM result")
    for name, c in sorted(result.get("classes", {}).items(), key=lambda item: -item[1]["gbps"]):
        ratio = f", {c['gbps'] / stream_gbps:.2f} of STREAM" if stream_gbps else ""
        lines.append(
            f"  {name:<12} {c['gbps']:>6.0f} GB/s{ratio} ({c['kernels']} kernels, {c['time_share']:.0%} of kernel time)"
        )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("profile", help="rocprofv3 output directory, or one *counter_collection.csv")
    p.add_argument("--stream-gbps", type=float, default=None, help="STREAM bandwidth of the same GPU")
    p.add_argument("--min-dispatch-mib", type=float, default=DEFAULT_MIN_DISPATCH_MIB)
    p.add_argument("--memory-bound-share", type=float, default=DEFAULT_MEMORY_BOUND_SHARE)
    p.add_argument("--json", default=None, help="write the result to this file")
    args = p.parse_args(argv)
    result = workload_bandwidth(
        read_counter_profile(args.profile), args.min_dispatch_mib, args.memory_bound_share
    )
    print(format_counter_report(result, args.stream_gbps))
    if args.json:
        import json

        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    return 0 if result["workload_bandwidth_gbps"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
