###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Deterministic shape-bucketed batch plan, in numpy (no per-sample Python objects, no per-batch list copies).

The plan of an epoch is a pure function of ``(seed, epoch, shapes, batch_size, dp_size, options)``. Every shuffle is a
``numpy.random.default_rng(SeedSequence([seed, epoch-or-pass, tag, *bucket shape]))`` permutation, so a resumed or
restarted run reproduces it exactly and the "RNG state" of the data order is just ``(seed, epoch)``. (NumPy's
``Generator`` streams are stable in practice; ``test_golden_order`` pins one so a change is noticed.)

* Samples are grouped by shape ``(height, width, frames)``; each group is shuffled and cut into batches of
  ``batch_size``. Which samples share a batch does not depend on the number of data-parallel ranks.
* ``sync_shapes`` (default): batches of one shape are taken in rounds of ``dp_size``, so every rank sees the same
  shape at the same step. A bucket needs ``batch_size * dp_size`` samples per epoch to be used at all; the rest of
  its samples (fewer than that) are *dropped* for the epoch, reported per bucket, unless ``carry_leftovers`` is on.
  Without ``sync_shapes`` the batches are shuffled globally and a tail shorter than ``dp_size`` batches is cut.
* ``carry_leftovers`` (needs ``drop_last``): each bucket is an endless stream of per-pass permutations; epoch ``e``
  takes the stream window ``[floor(e*n/u)*u, floor((e+1)*n/u)*u)`` (``u`` = samples per round), so the samples a bucket
  could not use in one epoch lead the next one. Closed form, so a resume needs no replay of earlier epochs.
* Rank ``r`` takes batches ``r, r+dp, r+2*dp, ...`` of the plan: slices are disjoint, cover the plan and have equal
  length (collectives stay in step). Context-parallel ranks share a ``dp_rank``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

Shape = Tuple[int, int, int]  # (height, width, frames)
_MASK = (1 << 63) - 1


def compact_shapes(shapes: Sequence[Shape]) -> Tuple[np.ndarray, List[Shape]]:
    """``(ids int32 [N], table)`` for a list of shape tuples (one table entry per distinct shape)."""
    arr = np.asarray(shapes, dtype=np.int64).reshape(len(shapes), -1)
    uniq, inverse = np.unique(arr, axis=0, return_inverse=True)
    return inverse.reshape(-1).astype(np.int32), [tuple(int(x) for x in row) for row in uniq]


class EpochPlan:
    """All batches of an epoch in step-major order: batch ``g`` is ``samples[starts[g] : starts[g] + lens[g]]``;
    entries ``k*dp_size .. (k+1)*dp_size-1`` are step ``k``."""

    def __init__(self, samples, starts, lens, stats: List[Dict[str, Any]]):
        self.samples, self.starts, self.lens, self.stats = samples, starts, lens, stats

    def __len__(self) -> int:
        return len(self.starts)

    def batch(self, g: int) -> List[int]:
        s = int(self.starts[g])
        return self.samples[s : s + int(self.lens[g])].tolist()

    @property
    def dropped(self) -> int:
        return sum(b["dropped"] for b in self.stats)

    @property
    def excluded(self) -> List[Shape]:
        return [b["shape"] for b in self.stats if b["samples"] and not b["used"]]


class BucketPlan:
    def __init__(
        self,
        shape_ids: Any,
        table: Sequence[Shape],
        batch_size: int,
        seed: int = 0,
        shuffle: bool = True,
        bucketing: str = "shape",
        drop_last: bool = True,
        sync_shapes: bool = True,
        carry_leftovers: bool = False,
    ):
        if carry_leftovers and not drop_last:
            raise ValueError(
                "carry_leftovers needs drop_last (a carried sample cannot also sit in a short batch)"
            )
        ids = np.asarray(shape_ids)
        if bucketing != "shape":
            ids, table = np.zeros(len(ids), dtype=np.int32), [(0, 0, 0)]
        self.batch_size, self.seed, self.shuffle = batch_size, int(seed) & _MASK, shuffle
        self.drop_last, self.sync_shapes, self.carry = drop_last, sync_shapes, carry_leftovers
        self.num_samples = len(ids)
        order = np.argsort(ids, kind="stable").astype(np.int64)
        bounds = np.concatenate([[0], np.cumsum(np.bincount(ids, minlength=len(table)))])
        keys = sorted((tuple(table[k]), k) for k in range(len(table)) if bounds[k + 1] > bounds[k])
        self.shapes: List[Shape] = [k for k, _ in keys]
        self.members = [order[bounds[k] : bounds[k + 1]] for _, k in keys]  # views into one array
        self._cache: Dict[Tuple[int, int], EpochPlan] = {}

    def _perm(self, b: int, j: int) -> np.ndarray:
        m = self.members[b]
        if not self.shuffle:
            return m
        return np.random.default_rng(np.random.SeedSequence([self.seed, j, 1, *self.shapes[b]])).permutation(
            m
        )

    def _bucket_samples(self, b: int, epoch: int, dp_size: int) -> np.ndarray:
        n, bs = len(self.members[b]), self.batch_size
        unit = bs * dp_size if self.sync_shapes else bs
        if self.carry:
            lo, hi = (epoch * n) // unit * unit, ((epoch + 1) * n) // unit * unit
            if hi == lo:
                return self.members[b][:0]
            j0, j1 = lo // n, (hi - 1) // n
            cat = np.concatenate([self._perm(b, j) for j in range(j0, j1 + 1)])
            return cat[lo - j0 * n : hi - j0 * n]
        p = self._perm(b, epoch)
        return p[: n // unit * unit] if self.drop_last else p

    def epoch(self, epoch: int, dp_size: int = 1) -> EpochPlan:
        key = (epoch, dp_size)
        plan = self._cache.get(key)
        if plan is None:
            plan = self._build(epoch, dp_size)
            self._cache = {key: plan}  # only the latest epoch is kept (a dict swap: safe across threads)
        return plan

    def _build(self, epoch: int, dp_size: int) -> EpochPlan:
        bs = self.batch_size
        parts, starts, lens, owner, first = [], [], [], [], []
        base = nb_total = 0
        for b in range(len(self.members)):
            s = self._bucket_samples(b, epoch, dp_size)
            u = len(s)
            nb = -(-u // bs)
            at = np.arange(nb, dtype=np.int64) * bs
            parts.append(s)
            starts.append(base + at)
            lens.append(np.minimum(bs, u - at))
            owner.append(np.full(nb, b, dtype=np.int32))
            first.append(nb_total)
            base, nb_total = base + u, nb_total + nb
        starts = np.concatenate(starts) if starts else np.empty(0, np.int64)
        lens, owner = (np.concatenate(x) if x else np.empty(0, np.int64) for x in (lens, owner))
        samples = np.concatenate(parts) if parts else np.empty(0, np.int64)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, epoch, 2]))
        if self.sync_shapes:
            rounds = []
            for b, nb0 in enumerate(first):
                nb = int((owner == b).sum())
                r = nb // dp_size
                rounds.append((nb0 + np.arange(r * dp_size, dtype=np.int64)).reshape(r, dp_size))
            rounds = np.concatenate(rounds) if rounds else np.empty((0, dp_size), np.int64)
            if self.shuffle:
                rounds = rounds[rng.permutation(len(rounds))]
            flat = rounds.reshape(-1)
        else:
            flat = np.arange(len(starts), dtype=np.int64)
            if self.shuffle:
                flat = rng.permutation(flat)
            flat = flat[: len(flat) - len(flat) % dp_size]
        used = np.bincount(owner[flat], weights=lens[flat], minlength=len(self.members)).astype(np.int64)
        stats = []
        for b, m in enumerate(self.members):
            n, window = len(m), int((owner == b).astype(np.int64) @ lens)
            consumed = window if self.carry else n
            carried = (
                ((epoch + 1) * n) % (self.batch_size * (dp_size if self.sync_shapes else 1))
                if self.carry
                else 0
            )
            stats.append(
                {"shape": self.shapes[b], "samples": n, "used": int(used[b]), "carried": int(carried),
                 "dropped": max(0, consumed - int(used[b]))}
            )  # fmt: skip
        return EpochPlan(samples, starts[flat], lens[flat], stats)
