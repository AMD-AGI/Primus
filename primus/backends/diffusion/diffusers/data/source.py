###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Resumable, bucketed, prefetching batch source (the base of the latents and online sources).

Resume contract
---------------
``state_dict()`` is ``{epoch, position, ...}``: the epoch and the number of batches of this data-parallel rank's
slice that the training loop has **received** (a batch counts when ``next()`` returns it, not when the prefetch
thread loaded it, and not when ``stage_next`` copied it to the device ahead of its step). The data order is a pure
function of ``(seed, epoch)`` (see :mod:`.sampler`), so no other RNG state exists. ``iter(source)`` always starts
from the current state: after ``load_state_dict`` it continues mid-epoch exactly, and calling it again after consuming
N batches continues at batch N (the earlier iterator is closed; its prefetched and staged batches are dropped).
``skip(n)`` moves the position forward in O(epochs crossed), without reading; rollback is "load, skip, iter".

``load_state_dict`` refuses a state saved with a different seed, batch size, dataset (fingerprint), size or plan
option: such a resume could not reproduce the order, so it fails instead of silently diverging. A different
data-parallel size is refused too, except without ``sync_shapes`` and ``carry_leftovers``, where the global batch order
does not depend on it and the position is remapped by the global offset ``position * dp_size_old`` (exact when that is
a multiple of the new ``dp_size``).
"""

from __future__ import annotations

import hashlib
import logging
import queue
import threading
import time
import zipfile
from concurrent.futures import Future
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
)

import numpy as np
import torch

from primus.backends.diffusion.diffusers.data.config import DataConfig
from primus.backends.diffusion.diffusers.data.sampler import BucketPlan, Shape
from primus.backends.diffusion.diffusers.objectives.h2d import to_device_async

_LOG = logging.getLogger(__name__)
T = TypeVar("T")

#: seconds ``close()`` waits for the prefetch and read threads of an iterator to end
JOIN_TIMEOUT_S = 5.0

#: errors of a slow, flaky or half-written file on a shared filesystem (worth a retry). A deterministic failure
#: (a weights_only refusal, a shape mismatch) is not here: retrying cannot fix it.
TRANSIENT = (OSError, EOFError, zipfile.BadZipFile)
_STATE_KEYS = (
    "seed", "batch_size", "dp_rank", "dp_size", "num_samples", "bucketing", "shuffle", "drop_last",
    "sync_shapes", "carry_leftovers", "fingerprint",
)  # fmt: skip


class DataReadError(RuntimeError):
    """A sample could not be read within the retry budget."""


class _ReadPool:
    """Daemon reader threads: a read hung on a dead mount never blocks interpreter exit or ``close()``."""

    def __init__(self, n: int):
        self._q: "queue.SimpleQueue" = queue.SimpleQueue()
        self._closed = False
        self._lock = threading.Lock()  # orders map()'s check-and-enqueue against close()'s flag-and-drain
        self._threads = [
            threading.Thread(target=self._work, name=f"diffusers-data-read-{i}", daemon=True)
            for i in range(n)
        ]
        for t in self._threads:
            t.start()

    def _work(self) -> None:
        while True:
            job = self._q.get()
            if job is None:
                return
            fut, fn, arg = job
            if not fut.set_running_or_notify_cancel():
                continue
            try:
                fut.set_result(fn(arg))
            except BaseException as exc:  # noqa: BLE001 - re-raised in map()
                fut.set_exception(exc)

    def map(self, fn: Callable[[Any], T], args: Sequence[Any]) -> List[T]:
        futs = [Future() for _ in args]
        with self._lock:  # close() cannot land between the check and the enqueue: no job sits behind the sentinels
            if self._closed:
                raise RuntimeError("read pool closed")
            for f, a in zip(futs, args):
                self._q.put((f, fn, a))
        return [f.result() for f in futs]

    def close(self) -> None:
        with self._lock:
            self._closed = True
            while True:  # cancel what has not started
                try:
                    job = self._q.get_nowait()
                except queue.Empty:
                    break
                if job is not None:
                    job[0].cancel()
            for _ in self._threads:
                self._q.put(None)

    @property
    def threads(self) -> List[threading.Thread]:
        return list(self._threads)


def fingerprint_of(*arrays: Any, extra: str = "") -> str:
    h = hashlib.sha256(extra.encode())
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:32]


class BatchSource:
    """Subclasses implement ``_build(indices) -> batch`` (read the samples, collate, encode, adapt)."""

    def __init__(
        self,
        shape_ids: Any,
        table: Sequence[Shape],
        cfg: DataConfig,
        dp_rank: int = 0,
        dp_size: int = 1,
        fingerprint: Optional[str] = None,
    ):
        if not 0 <= dp_rank < dp_size:
            raise ValueError(f"dp_rank {dp_rank} is outside 0..{dp_size - 1}")
        self.cfg, self.dp_rank, self.dp_size = cfg, dp_rank, dp_size
        self.plan = BucketPlan(
            shape_ids, table, cfg.batch_size, cfg.seed, cfg.shuffle, cfg.bucketing, cfg.drop_last,
            cfg.sync_shapes, cfg.carry_leftovers,
        )  # fmt: skip
        self.fingerprint = fingerprint or fingerprint_of(np.asarray(shape_ids), extra=repr(list(table)))
        # a carry plan can have empty epochs while leftovers build up; any plan must reach a batch soon
        for e in range(64 if cfg.carry_leftovers else 1):
            if self._rank_len(e):
                break
        else:
            raise ValueError(
                f"{self.plan.num_samples} samples give no batch of {cfg.batch_size} for {dp_size} data-parallel "
                f"rank(s) with this bucketing: lower batch_size or add data (a bucket needs batch_size * dp_size "
                f"samples per epoch with sync_shapes)"
            )
        self.epoch = 0
        self.position = 0  #: batches of this rank's slice of ``epoch`` already received by the consumer
        self._gen = 0
        self._stream: Optional[_Stream] = None
        self._tls = threading.local()
        self._logged_epoch = -1

    # ------------------------------------------------------------------ to implement / override
    def _build(self, indices: List[int]) -> Mapping[str, Any]:
        raise NotImplementedError

    def _thread_init(self) -> None:
        """Runs at the start of the prefetch thread (the online source binds its CUDA device there)."""

    def _received(self, batch: Mapping[str, Any]) -> None:
        """Runs in the consuming thread for every batch handed out (the online source fences its CUDA stream)."""

    @property
    def device_batches(self) -> bool:
        """True when ``_build`` already returns device tensors (nothing for ``_Stream.stage_next`` to copy)."""
        return False

    # ------------------------------------------------------------------ plan / state
    def _rank_len(self, epoch: int) -> int:
        return len(self.plan.epoch(epoch, self.dp_size)) // self.dp_size

    def __len__(self) -> int:
        """Batches of this rank in the current epoch."""
        return self._rank_len(self.epoch)

    def stats(self, epoch: Optional[int] = None) -> Dict[str, Any]:
        """Per-bucket counts of the epoch plan: samples, used, dropped, carried (for logs and metrics)."""
        plan = self.plan.epoch(self.epoch if epoch is None else epoch, self.dp_size)
        return {
            "buckets": plan.stats, "dropped": plan.dropped, "excluded": plan.excluded,
            "batches_per_rank": len(plan) // self.dp_size,
        }  # fmt: skip

    def state_dict(self) -> Dict[str, Any]:
        p = self.plan
        s = {k: getattr(p, k) for k in ("seed", "num_samples", "shuffle", "drop_last", "sync_shapes")}
        s.update(
            version=2, epoch=self.epoch, position=self.position, batch_size=self.cfg.batch_size,
            dp_rank=self.dp_rank, dp_size=self.dp_size, bucketing=self.cfg.bucketing,
            carry_leftovers=self.cfg.carry_leftovers, fingerprint=self.fingerprint,
        )  # fmt: skip
        st = self.stats()  # informational (not compared on load): what the current epoch drops
        s["dropped_samples"], s["excluded_shapes"] = st["dropped"], [list(x) for x in st["excluded"]]
        return s

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        mine = self.state_dict()
        saved_dp = int(state.get("dp_size", -1))
        remap = saved_dp != self.dp_size and not (
            state.get("sync_shapes")
            or mine["sync_shapes"]
            or state.get("carry_leftovers")
            or mine["carry_leftovers"]
        )
        keys = [k for k in _STATE_KEYS if not (remap and k in ("dp_rank", "dp_size"))]
        bad = [f"{k}: saved {state.get(k)!r}, now {mine[k]!r}" for k in keys if state.get(k) != mine[k]]
        if bad:
            raise ValueError("data state does not match this run (the order would differ): " + "; ".join(bad))
        epoch, position = int(state["epoch"]), int(state["position"])
        if remap:
            offset = position * saved_dp  # batches of the global plan already consumed
            if offset % self.dp_size or offset // self.dp_size > self._rank_len(epoch):
                raise ValueError(
                    f"cannot remap the data position from dp_size {saved_dp} to {self.dp_size}: {offset} consumed "
                    f"batches do not divide evenly or exceed the epoch"
                )
            position = offset // self.dp_size
        self.close()  # an iterator made before the load must not keep feeding old positions
        self.epoch, self.position = epoch, position

    def skip(self, n: int) -> int:
        """Advance ``n`` batches without reading them (as if received); returns how many it could (less than ``n``
        only when ``epochs`` is reached). The current iterator is closed: call ``iter`` again."""
        self.close()
        epoch, pos, skipped, empty = self.epoch, self.position, 0, 0
        while n > 0:
            if self.cfg.epochs and epoch >= self.cfg.epochs:
                break
            length = self._rank_len(epoch)
            if pos >= length:
                epoch, pos, empty = epoch + 1, 0, empty + (length == 0)
                if empty > 64:
                    raise ValueError("the data plan has no batches")
                continue
            step = min(n, length - pos)
            pos, n, skipped, empty = pos + step, n - step, skipped + step, 0
        self.epoch, self.position = epoch, pos
        return skipped

    # ------------------------------------------------------------------ iteration
    def __iter__(self) -> "_Stream":
        self.close()
        self._gen += 1
        self._stream = _Stream(self, self._gen)
        return self._stream

    def close(self) -> None:
        """Stop the prefetch thread and read threads of the current iterator and join them (bounded by
        ``JOIN_TIMEOUT_S``); the state is kept."""
        self._gen += 1
        if self._stream is not None:
            self._stream.stop()
            self._stream = None

    def _log_epoch(self, epoch: int, plan) -> None:
        if self.dp_rank != 0 or epoch == self._logged_epoch:
            return
        self._logged_epoch = epoch
        if plan.dropped or plan.excluded:
            _LOG.warning(
                "data epoch %d: %d sample(s) not used%s; per bucket (h,w,frames: samples/used/carried): %s",
                epoch, plan.dropped,
                f", buckets excluded entirely: {plan.excluded}" if plan.excluded else "",
                "; ".join(f"{b['shape']}: {b['samples']}/{b['used']}/{b['carried']}" for b in plan.stats),
            )  # fmt: skip

    def _produce(self) -> Iterator[Tuple[Mapping[str, Any], int, int]]:
        """Batches from the current state with the cursor *after* each (runs in the prefetch thread)."""
        epoch, pos, empty = self.epoch, self.position, 0
        while True:
            if self.cfg.epochs and epoch >= self.cfg.epochs:
                return
            plan = self.plan.epoch(epoch, self.dp_size)
            length = len(plan) // self.dp_size
            if pos >= length:
                epoch, pos, empty = epoch + 1, 0, empty + (length == 0)
                if empty > 64:
                    raise ValueError("the data plan has no batches")
                continue
            empty = 0
            self._log_epoch(epoch, plan)
            batch = self._build(plan.batch(pos * self.dp_size + self.dp_rank))  # O(batch), no slice copies
            pos += 1
            yield (batch, epoch, pos) if pos < length else (batch, epoch + 1, 0)
            if pos >= length:
                epoch, pos = epoch + 1, 0

    # ------------------------------------------------------------------ reads
    def _read_all(self, fn: Callable[[int], T], indices: Sequence[int]) -> List[T]:
        """``fn(i)`` for each index, in order, on the stream's reader threads, each with bounded retries."""
        pool = getattr(self._tls, "pool", None)
        if pool is not None and len(indices) > 1:
            return pool.map(lambda i: self.retrying(fn, i), indices)
        return [self.retrying(fn, i) for i in indices]

    def retrying(self, fn: Callable[[int], T], i: int) -> T:
        delay = self.cfg.retry_backoff_s
        for attempt in range(self.cfg.read_retries + 1):
            try:
                return fn(i)
            except TRANSIENT as exc:
                if attempt == self.cfg.read_retries:
                    raise DataReadError(
                        f"sample {i} unreadable after {attempt + 1} attempts: {type(exc).__name__}: {exc}"
                    ) from exc
                _LOG.warning("read of sample %d failed (%s); retry %d in %.2fs", i, exc, attempt + 1, delay)
                time.sleep(delay)
                delay = min(delay * 2, self.cfg.retry_backoff_max_s)
        raise AssertionError("unreachable")


def lookahead_refusal(source: Any) -> Optional[str]:
    """Why ``source`` cannot serve a device look-ahead (``primus_diffusion_data.device_lookahead``); ``None`` when it can."""
    if not isinstance(source, BatchSource):
        return (
            f"{type(source).__name__} is not a BatchSource stream (it has no stage_next): only a source that reads its "
            f"batches on the host can stage one ahead"
        )
    if source.device_batches:
        return f"{type(source).__name__} already builds its batches on the device: there is no host copy to move ahead"
    return None


def to_device_tree(obj: Any, device: Any) -> Any:
    """``obj`` with every CPU tensor in it copied to ``device`` asynchronously (pinned source, ``non_blocking``; dtype
    kept), in the order of the batch's keys. Mappings and lists of tensors are rebuilt the way the engine's own
    ``_to_device`` rebuilds them; everything else (flags, strings, tensors already on a device) is returned as it is.
    """
    if torch.is_tensor(obj):
        return to_device_async(obj, torch.device(device), None) if obj.device.type == "cpu" else obj
    if isinstance(obj, Mapping):
        return {k: to_device_tree(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)) and obj and torch.is_tensor(obj[0]):
        return type(obj)(to_device_tree(x, device) for x in obj)
    return obj


class _Stream:
    """One iterator over the source: optionally fed by a bounded-queue prefetch thread. The source's cursor moves
    when a batch is handed out here, so prefetched batches never count as consumed. An error (a read that failed
    for good) is latched: every later ``next()`` raises it again instead of waiting for a thread that is gone.
    """

    _END = object()

    def __init__(self, src: BatchSource, gen: int):
        self.src, self.gen = src, gen
        self._it = src._produce()
        self._stop = threading.Event()
        self._err: Optional[BaseException] = None
        #: the batch ``stage_next`` took ahead of its step: ``(batch, epoch, position)``, ``_END`` or an exception, handed
        #: out by the next ``next()``. The source's cursor has not moved for it.
        self._staged: Any = None
        self.pool = _ReadPool(src.cfg.read_threads) if src.cfg.read_threads > 1 else None
        self._q: Optional[queue.Queue] = None
        self._thread: Optional[threading.Thread] = None
        if src.cfg.prefetch > 0:
            self._q = queue.Queue(maxsize=src.cfg.prefetch)
            self._thread = threading.Thread(target=self._run, name="diffusers-data-prefetch", daemon=True)
            self._thread.start()

    def _put(self, item) -> bool:
        while not self._stop.is_set():
            try:
                self._q.put(item, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def _run(self) -> None:
        self.src._tls.pool = self.pool
        try:
            self.src._thread_init()
            for item in self._it:
                if not self._put(item):
                    return
            self._put(self._END)
        except BaseException as exc:  # noqa: BLE001 - re-raised in the consumer
            self._put(exc)

    def stop(self, timeout: float = JOIN_TIMEOUT_S) -> bool:
        """Stop the prefetch and read threads and wait for them up to ``timeout`` seconds in total, so that no thread
        is mid-batch (possibly in a device or file operation) when the process exits. A thread stuck in a hung read
        is a daemon: it is left behind with a warning. Returns whether every thread ended."""
        self._stop.set()
        # a staged batch dies with its stream (its device memory is free now, not at the next gc)
        self._staged = None
        if self.pool is not None:
            self.pool.close()
        deadline = time.monotonic() + timeout
        threads = [self._thread] + (self.pool.threads if self.pool is not None else [])
        me = threading.current_thread()
        alive = []
        for t in threads:
            if t is None or t is me:
                continue
            t.join(max(0.0, deadline - time.monotonic()))
            if t.is_alive():
                alive.append(t.name)
        if alive:
            _LOG.warning(
                "data threads still running %.1fs after close (a read may be hung): %s", timeout, alive
            )
        return not alive

    def __iter__(self):
        return self

    def _stale(self) -> bool:
        return self.gen != self.src._gen or self._stop.is_set()

    def _fetch(self):
        """The next raw item from the iterator (no prefetch thread) or the queue: a ``(batch, epoch, position)`` tuple,
        ``_END`` or an exception. ``StopIteration`` when the stream is superseded while it waits."""
        if self._q is None:
            self.src._tls.pool = self.pool
            try:
                return next(self._it, self._END)
            except BaseException as exc:  # noqa: BLE001 - latched and re-raised by the hand-out
                return exc
        while True:
            try:
                return self._q.get(timeout=0.1)
            except queue.Empty:
                if self._stale():
                    raise StopIteration from None

    def _hand_out(self, item):
        if item is self._END:
            raise StopIteration
        if isinstance(item, BaseException):
            self._err = item
            raise item
        batch, self.src.epoch, self.src.position = item
        self.src._received(batch)
        return batch

    def __next__(self):
        if self._err is not None:
            raise self._err
        if self._stale():
            raise StopIteration  # superseded by a newer iter(), a load_state_dict or skip()
        if self._staged is not None:
            item, self._staged = self._staged, None
        else:
            item = self._fetch()
        return self._hand_out(item)

    def stage_next(self, device: Any) -> bool:
        """Take the next batch off the loader now and copy its host tensors to ``device`` on the current stream (the
        training thread's), so that the next ``next()`` hands out a batch that is already on the device
        (``primus_diffusion_data.device_lookahead``). Returns whether a batch is held.

        The cursor does not move: the source's ``epoch`` / ``position`` (what ``state_dict`` saves) change when the batch
        is handed out, exactly as without staging, so a checkpoint, a resume and a rollback see the same positions. The
        end of the data and a failed read are held as they are and raised by the ``next()`` that would have met them. A
        staged batch dies with its stream: ``iter``, ``close``, ``load_state_dict`` and ``skip`` drop it. Staging an
        already staged stream does nothing. Tensors already on a device are left where they are; the dtype is kept (the
        engine casts at use, so the values are the unstaged run's)."""
        why = lookahead_refusal(self.src)
        if why:
            raise ValueError(f"stage_next: {why}")
        if self._err is not None or self._stale():
            return False
        if self._staged is not None:
            return True
        try:
            item = self._fetch()
        except StopIteration:
            return False
        if isinstance(item, BaseException) and not isinstance(item, Exception):
            self._err = item  # an interrupt or an exit is raised now, not held
            raise item
        # held on the host first: an error while copying leaves a batch ``next()`` can still hand out
        self._staged = item
        if isinstance(item, tuple):
            batch, epoch, position = item
            self._staged = (to_device_tree(batch, device), epoch, position)
        return True

    def __del__(self):
        self._stop.set()
