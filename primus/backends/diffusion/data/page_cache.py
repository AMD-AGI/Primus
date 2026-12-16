###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
"""Keep a memory-mapped Arrow dataset out of the host page cache (FLUX_DATA_FADVISE=1).

`datasets.load_from_disk` memory-maps every Arrow shard. A run that streams a large dataset once (e.g. the
full precomputed cc12m set, ~1.4 TB) leaves every sample it has read in the page cache, so host free memory
drops to a few GB and the kernel keeps reclaiming and compacting memory. Page migration / reclaim can in turn
make the GPU driver evict the process's GPU queues (userptr / HMM invalidation), which stalls and preempts
running kernels.

After a sample has been copied out of the mapping, `drop()` releases that shard from the page cache:
  1. madvise(MADV_DONTNEED) on this process's mapping of the shard (the mapping is read-only and file-backed,
     so this only drops page-table entries; a later access faults the data back in from the file), then
  2. posix_fadvise(POSIX_FADV_DONTNEED) on the whole shard file (drops its clean, unmapped page-cache pages,
     including read-ahead beyond the sample).
The returned sample tensors are copies (np.load of the serialized bytes), so the data and the results are
unchanged. Failures disable the dropper with one warning; they never fail the data path.
"""

from __future__ import annotations

import bisect
import ctypes
import os
import warnings
from typing import Any

MADV_DONTNEED = 4


def enabled() -> bool:
    return os.environ.get("FLUX_DATA_FADVISE", "0") == "1"


class ArrowPageCacheDropper:
    """Per-row page-cache release for a memory-mapped `datasets.Dataset` (fork- and pickle-safe: all state
    that depends on the process is rebuilt lazily per pid)."""

    def __init__(self, dataset: Any, column: str):
        self._dataset = dataset
        self._column = column
        self._pid = None
        self._disabled = False
        self.drops = 0

    def __getstate__(self):
        # spawn-started workers: keep the dataset reference, rebuild the per-process state there
        return {
            "_dataset": self._dataset,
            "_column": self._column,
            "_pid": None,
            "_disabled": self._disabled,
            "drops": 0,
        }

    def _setup(self) -> None:
        self._pid = os.getpid()
        tbl = self._dataset.data.table
        chunks = tbl.column(self._column).chunks
        starts, addrs, n = [], [], 0
        for c in chunks:
            starts.append(n)
            n += len(c)
            data = c.buffers()[-1]
            addrs.append(int(data.address) if data is not None else 0)
        self._starts, self._addrs, self._total = starts, addrs, n
        idx = getattr(self._dataset, "_indices", None)
        self._indices = idx.column(0) if idx is not None else None
        self._load_maps()
        self._libc = ctypes.CDLL(None, use_errno=True)
        self._libc.madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
        self._libc.madvise.restype = ctypes.c_int

    def _load_maps(self) -> None:
        maps = []
        with open("/proc/self/maps") as f:
            for line in f:
                parts = line.split(None, 5)
                if len(parts) == 6 and parts[5].rstrip("\n").endswith(".arrow"):
                    lo, hi = (int(x, 16) for x in parts[0].split("-"))
                    maps.append((lo, hi, parts[5].rstrip("\n")))
        maps.sort()
        self._maps = maps
        self._map_lo = [m[0] for m in maps]

    def _find(self, addr: int):
        i = bisect.bisect_right(self._map_lo, addr) - 1
        if i >= 0 and self._maps[i][0] <= addr < self._maps[i][1]:
            return self._maps[i]
        return None

    def _disable(self, why: str) -> None:
        self._disabled = True
        warnings.warn(f"FLUX_DATA_FADVISE: page-cache release disabled ({why})")

    def drop(self, idx: int) -> None:
        if self._disabled:
            return
        try:
            if self._pid != os.getpid():
                self._setup()
            row = int(self._indices[idx].as_py()) if self._indices is not None else int(idx)
            if row < 0:
                row += self._total
            ci = bisect.bisect_right(self._starts, row) - 1
            addr = self._addrs[ci]
            m = self._find(addr)
            if m is None:
                self._load_maps()
                m = self._find(addr)
                if m is None:
                    self._disable("the dataset is not memory-mapped from .arrow files")
                    return
            lo, hi, path = m
            if self._libc.madvise(ctypes.c_void_p(lo), ctypes.c_size_t(hi - lo), MADV_DONTNEED) != 0:
                self._disable(f"madvise errno {ctypes.get_errno()}")
                return
            fd = os.open(path, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
            self.drops += 1
        except Exception as e:  # never fail the data path
            self._disable(f"{type(e).__name__}: {e}")


def dropper_for(dataset: Any, column: str) -> ArrowPageCacheDropper | None:
    """An ArrowPageCacheDropper for `dataset` when FLUX_DATA_FADVISE=1, else None."""
    if not enabled():
        return None
    if not hasattr(dataset, "data") or not hasattr(dataset.data, "table"):
        warnings.warn("FLUX_DATA_FADVISE: dataset has no Arrow table; page-cache release off")
        return None
    return ArrowPageCacheDropper(dataset, column)
