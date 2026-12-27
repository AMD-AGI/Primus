###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""A host-sync census: how many blocking device reads a step makes.

``SyncCensus`` patches the tensor methods that read a value to the host (``item``, ``tolist``, ``__float__``, ``__int__``,
``__bool__``, ``__index__``, ``numpy``, ``cpu``, ``to(cpu)``) and ``torch.cuda.synchronize`` / ``Stream.synchronize`` / ``Event.synchronize``, counts the
calls per step and, on a GPU, switches ``torch.cuda.set_sync_debug_mode`` (``warn`` or ``error``) so a sync PyTorch itself
makes inside an op (a ``nonzero``, a masked index, a pageable host-to-device copy) is reported too. In ``warn`` mode every
such warning is **counted** (``violations["cuda_sync_debug"]``): the census runs under ``simplefilter("always")`` and a
``showwarning`` hook, since Python's default filter prints each call site once and nothing would be counted. With ``count_cpu=True`` every tensor counts, so the same
test runs on a CPU-only machine: the loop's code path is identical, only the device differs (a CPU ``.item()`` is not a
sync, but the call site is the one that would be on a GPU).

A read the design allows is wrapped in :func:`boundary` (the lagged metrics read, the counters read at a save): it is
counted under ``allowed`` and the GPU debug mode is lifted inside it. Everything else is a violation. Only the thread that
entered the census is counted (the patches are global, the data prefetch thread has its own, allowed, synchronizations).
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
import warnings
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import torch

_ACTIVE: Optional["SyncCensus"] = None

#: schema of ``sync_census_rank<r>.json`` (see :meth:`SyncCensus.to_dict`)
SCHEMA_VERSION = 1
FILE_PATTERN = "sync_census_rank{rank}.json"
#: the tags a step bucket can carry: the buckets whose reads (and violations) are part of a boundary, not of a steady step
TAGS = ("flush", "save", "eval", "rollback", "train_end")
#: the tags whose buckets the gate number leaves out (steady steps exclude buckets tagged save, eval,
#: rollback, and the train_end bucket). ``flush`` is NOT excluded: a lagged read happens in an ordinary step, and a violation
#: there is a violation
GATE_EXCLUDED_TAGS = ("save", "eval", "rollback")
#: the bucket of everything after the last step (``_finish_lagged``, the final save, the export)
TRAIN_END = "train_end"
#: a boundary label that tags the bucket it is entered in (a lagged-metrics read is a flush; the others are tagged by the
#: loop: ``save`` in ``TrainLoop.save``, ``eval`` / ``flush`` in ``flush_lagged_metrics``, ``rollback`` in ``_rollback``)
LABEL_TAGS = {"lagged_metrics": "flush"}

_TENSOR_METHODS = ("item", "tolist", "__float__", "__int__", "__bool__", "__index__", "numpy")
#: device-to-host copies: counted only for a tensor that is on a device (a CPU ``.cpu()`` is a no-op everywhere)
_COPY_METHODS = ("cpu",)

#: the text of PyTorch's sync-debug warning (``torch.cuda.set_sync_debug_mode("warn")``)
SYNC_WARNING = "synchronizing CUDA operation"


@contextlib.contextmanager
def boundary(label: str):
    """A host read the sync-free design allows (a flush, a save, the train end). No-op without a census."""
    census = _ACTIVE
    if census is None:
        yield
        return
    census._enter_boundary(label)
    try:
        yield
    finally:
        census._leave_boundary()


def rank_world() -> Tuple[int, int]:
    """``(rank, world)`` of the default process group, ``(0, 1)`` without one."""
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank(), torch.distributed.get_world_size()
    return 0, 1


def _targets_cpu(args, kwargs) -> bool:
    """``Tensor.to`` call whose target is the CPU (a device argument or ``device=``; a dtype or tensor argument is not)."""
    target = kwargs.get("device", args[0] if args else None)
    if isinstance(target, str):
        target = torch.device(target)
    return isinstance(target, torch.device) and target.type == "cpu"


class SyncCensus:
    def __init__(self, mode: str = "count", count_cpu: bool = False):
        if mode not in ("count", "warn", "error"):
            raise ValueError(f"sync census mode must be count, warn or error, got {mode!r}")
        self.mode, self.count_cpu = mode, count_cpu
        self.violations: Counter = Counter()  #: call name -> count outside a boundary
        self.allowed: Counter = Counter()  #: boundary label -> count of reads inside it
        self.per_step: Dict[Any, Dict[str, int]] = {}  #: step (or ``"train_end"``) -> violations by name
        self.per_step_allowed: Dict[Any, Dict[str, int]] = (
            {}
        )  #: step (or ``"train_end"``) -> allowed reads by label
        self.tags: Dict[Any, List[str]] = {}  #: step (or ``"train_end"``) -> tags of the bucket
        self._step_start: Counter = Counter()
        self._allowed_start: Counter = Counter()
        self._pending_tags: List[str] = []
        self._depth = 0
        self._saved: List[Any] = []
        self._cuda_mode = None
        self._thread = threading.get_ident()  #: the training thread: the one that entered the census
        self._warnings_ctx: Any = None
        self._prev_showwarning: Any = None

    # ------------------------------------------------------------------ counting
    def _count(self, name: str, tensor: Any = None, device_only: bool = False) -> None:
        if threading.get_ident() != self._thread:
            return
        if tensor is not None and not (
            getattr(tensor, "is_cuda", False) or (self.count_cpu and not device_only)
        ):
            return
        if self._depth > 0:
            self.allowed[self._label] += 1
        else:
            self.violations[name] += 1

    def tag(self, name: str) -> None:
        """Tag the bucket that closes next (``flush``, ``save``, ``eval``, ``rollback``). Training thread only."""
        if name not in TAGS:
            raise ValueError(f"unknown census tag {name!r}, expected one of {TAGS}")
        if threading.get_ident() == self._thread and name not in self._pending_tags:
            self._pending_tags.append(name)

    def _close(self, key: Any, extra_tags: Tuple[str, ...] = ()) -> None:
        """Close the bucket ``key``: the violations and the allowed reads since the previous close, plus the pending tags.
        A key closed again (a step replayed after a rollback) accumulates."""
        now, allowed = self.violations.copy(), self.allowed.copy()
        for store, cur, start in (
            (self.per_step, now, self._step_start),
            (self.per_step_allowed, allowed, self._allowed_start),
        ):
            delta = {k: v - start.get(k, 0) for k, v in cur.items() if v != start.get(k, 0)}
            bucket = store.setdefault(key, {})
            for k, v in delta.items():
                bucket[k] = bucket.get(k, 0) + v
        self._step_start, self._allowed_start = now, allowed
        tags = self.tags.setdefault(key, [])
        for t in (*self._pending_tags, *extra_tags):
            if t not in tags:
                tags.append(t)
        self._pending_tags = []

    def mark_step(self, step: int) -> None:
        """Close the step bucket: the violations and allowed reads since the previous mark belong to ``step``, and so do
        the tags set since. Call it after everything the step does (the periodic save included), so a save's reads are
        in the save step's bucket."""
        self._close(int(step))

    def mark_train_end(self) -> None:
        """Close the ``"train_end"`` bucket: everything after the last step (the lagged flush, the final save, the
        export). Not part of the last step."""
        self._close(TRAIN_END, (TRAIN_END,))

    def _steps(self, skip: int) -> List[int]:
        return sorted(k for k in self.per_step if isinstance(k, int))[skip:]

    def total(self) -> int:
        return sum(self.violations.values())

    def steady_state(self, skip: int = 1, exclude_tags: Tuple[str, ...] = ()) -> int:
        """Violations in the steps after the first ``skip`` (warm-up steps legitimately initialise things). The
        ``"train_end"`` bucket is never a step. A step carrying one of ``exclude_tags`` is left out."""
        return sum(
            sum(self.per_step[s].values())
            for s in self._steps(skip)
            if not set(self.tags.get(s, ())) & set(exclude_tags)
        )

    def to_dict(self, rank: int = 0, world: int = 1) -> Dict[str, Any]:
        """The per-rank record written to ``sync_census_rank<r>.json`` (no collective is needed to build it).
        ``steady_state_skip2`` / ``steady_state_skip2_excl_tags`` are the gate numbers (step 3 on; the second leaves out the buckets
        tagged ``GATE_EXCLUDED_TAGS``)."""
        return {
            "schema": SCHEMA_VERSION,
            "rank": int(rank),
            "world": int(world),
            "mode": self.mode,
            "per_step": {str(k): dict(v) for k, v in self.per_step.items()},
            "per_step_allowed": {str(k): dict(v) for k, v in self.per_step_allowed.items()},
            "tags": {str(k): list(v) for k, v in self.tags.items()},
            "violations": dict(self.violations),
            "allowed": dict(self.allowed),
            "steady_state_skip2": self.steady_state(skip=2),
            "steady_state_skip2_excl_tags": self.steady_state(skip=2, exclude_tags=GATE_EXCLUDED_TAGS),
        }

    def write(self, output_dir: str, rank: int = 0, world: int = 1) -> str:
        """Write this rank's record atomically; returns the path."""
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, FILE_PATTERN.format(rank=rank))
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.to_dict(rank, world), f, indent=1, sort_keys=True)
        os.replace(tmp, path)
        return path

    def summary(self) -> str:
        sd = self.violations.get("cuda_sync_debug", 0)
        return (
            f"sync census: violations={dict(self.violations)} allowed={dict(self.allowed)} "
            f"sync_debug_warnings={sd} (mode={self.mode})"
        )

    # ------------------------------------------------------------------ in-op syncs (PyTorch's own warnings)
    def _showwarning(self, message, category, filename, lineno, file=None, line=None) -> None:
        if SYNC_WARNING in str(message):
            if threading.get_ident() != self._thread:
                return
            if self._depth > 0:
                self.allowed[self._label] += 1
            else:
                self.violations["cuda_sync_debug"] += 1
            return
        self._prev_showwarning(message, category, filename, lineno, file, line)

    # ------------------------------------------------------------------ boundaries
    _label = ""

    def _enter_boundary(self, label: str) -> None:
        if self._depth == 0 and self._cuda_mode is not None:
            torch.cuda.set_sync_debug_mode(0)
        self._label = label
        self._depth += 1
        if label in LABEL_TAGS and threading.get_ident() == self._thread:
            self.tag(LABEL_TAGS[label])

    def _leave_boundary(self) -> None:
        self._depth -= 1
        if self._depth == 0 and self._cuda_mode is not None:
            torch.cuda.set_sync_debug_mode(self._cuda_mode)

    # ------------------------------------------------------------------ patching
    def __enter__(self) -> "SyncCensus":
        global _ACTIVE
        if _ACTIVE is not None:
            raise RuntimeError("a sync census is already active")
        census = self
        self._thread = threading.get_ident()
        for name in _COPY_METHODS:
            original = getattr(torch.Tensor, name)
            self._saved.append((torch.Tensor, name, original))

            def make_copy(orig, label):
                def patched(t, *args, **kwargs):
                    census._count(label, t, device_only=True)
                    return orig(t, *args, **kwargs)

                return patched

            setattr(torch.Tensor, name, make_copy(original, name))
        original_to = torch.Tensor.to
        self._saved.append((torch.Tensor, "to", original_to))

        def patched_to(t, *args, **kwargs):
            if _targets_cpu(args, kwargs):
                census._count("to_cpu", t, device_only=True)
            return original_to(t, *args, **kwargs)

        setattr(torch.Tensor, "to", patched_to)
        for name in _TENSOR_METHODS:
            original = getattr(torch.Tensor, name)
            self._saved.append((torch.Tensor, name, original))

            def make(orig, label):
                def patched(t, *args, **kwargs):
                    census._count(label, t)
                    return orig(t, *args, **kwargs)

                return patched

            setattr(torch.Tensor, name, make(original, name))
        for owner, name in (
            (torch.cuda, "synchronize"),
            (torch.cuda.Stream, "synchronize"),
            (torch.cuda.Event, "synchronize"),
        ):
            original = getattr(owner, name)
            self._saved.append((owner, name, original))

            def make_fn(orig, label):
                def patched(*args, **kwargs):
                    census._count(label)
                    return orig(*args, **kwargs)

                return patched

            setattr(owner, name, make_fn(original, f"cuda.{name}"))
        if self.mode == "warn":  # count each sync-debug warning, not once per call site
            self._warnings_ctx = warnings.catch_warnings()
            self._warnings_ctx.__enter__()
            warnings.simplefilter("always")
            self._prev_showwarning = warnings.showwarning
            warnings.showwarning = self._showwarning
        if torch.cuda.is_available() and self.mode != "count":
            self._cuda_mode = self.mode
            torch.cuda.set_sync_debug_mode(self.mode)
        _ACTIVE = self
        return self

    def __exit__(self, *exc) -> None:
        global _ACTIVE
        for owner, name, original in reversed(self._saved):
            setattr(owner, name, original)
        self._saved.clear()
        if self._cuda_mode is not None:
            torch.cuda.set_sync_debug_mode(0)
            self._cuda_mode = None
        if self._warnings_ctx is not None:
            self._warnings_ctx.__exit__(None, None, None)  # restores the filters and ``showwarning``
            self._warnings_ctx = None
        _ACTIVE = None
