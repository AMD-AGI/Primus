###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
"""Passive per-step log of GPU queue evictions (FLUX_EVICT_LOG=1, ROCm only; read-only, no control-flow
change).

The amdgpu KFD driver accounts, per process and GPU, the time the process's GPU queues were evicted
(/sys/class/kfd/kfd/proc/<pid>/stats_<gpu_id>/evicted_ms; world-readable). The directory is named by the host
pid, which is not visible inside a container, so the own entry is identified once (after the first step) as
the KFD process holding the most VRAM on this rank's GPU (one training process per GPU).

Every step the sum of evicted_ms over the entry's stats_* files is read (a few small sysfs reads); a line goes
to $FLUX_EVICT_LOG_DIR (default $NUMBUG_OUT)/evict_rank<r>.jsonl whenever it changed, and every
FLUX_EVICT_LOG_EVERY (default 100) steps together with host memory counters (MemFree, Cached,
pgmigrate_success, compact_stall).
"""

from __future__ import annotations

import glob
import json
import os
import time

KFD = "/sys/class/kfd/kfd"


def _read_int(path: str) -> int | None:
    try:
        with open(path) as f:
            return int(f.read().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def _host_mem() -> dict:
    out = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                if k in ("MemFree", "MemAvailable", "Cached"):
                    out[k + "_gb"] = round(int(v.split()[0]) / 2**20, 2)
        with open("/proc/vmstat") as f:
            for line in f:
                k, v = line.split()
                if k in ("pgmigrate_success", "compact_stall"):
                    out[k] = int(v)
    except (OSError, ValueError):
        pass
    return out


def _own_gpu_id(device_index: int) -> int | None:
    """KFD gpu_id of the torch device, matched on PCI domain + bus (else the device's physical ordinal)."""
    import torch

    nodes = []
    for n in sorted(glob.glob(f"{KFD}/topology/nodes/*"), key=lambda p: int(p.rsplit("/", 1)[1])):
        gid = _read_int(f"{n}/gpu_id")
        if not gid:
            continue
        props = {}
        try:
            with open(f"{n}/properties") as f:
                for line in f:
                    k, _, v = line.partition(" ")
                    props[k] = v.strip()
        except OSError:
            pass
        nodes.append((gid, int(props.get("domain", -1)), int(props.get("location_id", -1))))
    p = torch.cuda.get_device_properties(device_index)
    dom, bus = getattr(p, "pci_domain_id", None), getattr(p, "pci_bus_id", None)
    if dom is not None and bus is not None:
        hits = [g for g, d, loc in nodes if d == dom and (loc >> 8) == bus]
        if len(hits) == 1:
            return hits[0]
    vis = os.environ.get("HIP_VISIBLE_DEVICES") or os.environ.get("ROCR_VISIBLE_DEVICES") or ""
    phys = [int(x) for x in vis.split(",") if x.strip().isdigit()]
    k = phys[device_index] if device_index < len(phys) else device_index
    return nodes[k][0] if k < len(nodes) else None


class EvictLog:
    def __init__(self, out_dir: str, rank: int, device_index: int):
        self.path = os.path.join(out_dir, f"evict_rank{rank}.jsonl")
        self.rank = rank
        self.device_index = device_index
        self.every = int(os.environ.get("FLUX_EVICT_LOG_EVERY", "100"))
        self.proc_dir = None
        self.last = None
        self.failed = False

    def _identify(self) -> None:
        gid = _own_gpu_id(self.device_index)
        best = (-1, None)
        for d in glob.glob(f"{KFD}/proc/*"):
            v = _read_int(f"{d}/vram_{gid}")
            if v is not None and v > best[0]:
                best = (v, d)
        self.proc_dir = best[1]
        self._write(
            {
                "event": "identify",
                "gpu_id": gid,
                "kfd_pid": os.path.basename(best[1]) if best[1] else None,
                "vram_gb": round(best[0] / 2**30, 2),
                "local_pid": os.getpid(),
            }
        )
        if self.proc_dir is None:
            self.failed = True

    def _read(self) -> int | None:
        tot, ok = 0, False
        for s in glob.glob(f"{self.proc_dir}/stats_*/evicted_ms"):
            v = _read_int(s)
            if v is not None:
                tot += v
                ok = True
        return tot if ok else None

    def _write(self, rec: dict) -> None:
        rec = {"t": round(time.time(), 3), "rank": self.rank, **rec}
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def step(self, step: int) -> None:
        if self.failed:
            return
        try:
            if self.proc_dir is None:
                self._identify()
                if self.failed:
                    return
            ms = self._read()
            if ms is None:
                self.failed = True
                self._write({"event": "lost", "step": step})
                return
            changed = self.last is not None and ms != self.last
            if self.last is None or changed or step % self.every == 0:
                rec = {"event": "evict" if changed else "tick", "step": step, "evicted_ms": ms}
                if changed:
                    rec["delta_ms"] = ms - self.last
                rec.update(_host_mem())
                self._write(rec)
            self.last = ms
        except Exception as e:  # passive log: never fail training
            self.failed = True
            try:
                self._write({"event": "error", "step": step, "error": f"{type(e).__name__}: {e}"})
            except OSError:
                pass


def build(trainer) -> EvictLog | None:
    if os.environ.get("FLUX_EVICT_LOG", "0") != "1" or not os.path.isdir(f"{KFD}/proc"):
        return None
    out = os.environ.get("FLUX_EVICT_LOG_DIR") or os.environ.get("NUMBUG_OUT") or ""
    if not out:
        return None
    os.makedirs(out, exist_ok=True)
    dev = trainer.device.index if getattr(trainer.device, "index", None) is not None else 0
    return EvictLog(out, int(getattr(trainer, "rank", 0)), dev)
