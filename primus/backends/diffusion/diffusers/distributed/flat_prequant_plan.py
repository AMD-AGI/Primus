###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Bucket layout of the pre-quantized weight gather on ``sharding: zero1_flat`` (pure Python, no torch).

``mxfp6_prequant_gather`` on the flat buckets gathers each linear weight as its GEMM operands ("planes": MXFP6 codes,
scale slabs, the MXFP4 dgrad copy) and not as bf16. Every plane is *range-closed* at 256 rows: any 256-row range of a
weight is one contiguous byte range of each plane. A rank therefore packs the rows it owns straight into its slice of every
plane, the planes are all-gathered, and the gathered bytes are the operands of the whole weight, in place. For that, every
shard boundary of a flat bucket that falls inside a weight must lie on a 256-row edge of it. This module lays the buckets
out that way, on the flat buckets of ``flat_buckets.py``.

* A **group** is what the cap-packing of ``plan_buckets`` makes of the runs (wrap units, top-level modules), or up to
  :data:`MAX_RUNS` consecutive such groups that carry weights, merged where that lowers the padding (a search, below).
* A group becomes up to ``len(KINDS) + 1`` **sub-buckets**, each an ordinary bucket of ``plan_buckets``' result: one per
  weight kind (``W6`` now; ``A6W4`` is laid out the same way, its runtime is not built) and ``None``, the
  rest (every parameter that is gathered as bf16), laid out as before. Each has its own shard, so each has its own
  reduce-scatter and its own master shard; the group's weight sub-buckets come before its rest sub-bucket in the index
  order (index 0 holds the last forward parameters, ready first in backward: a group's weights finish before its
  modulation linears).
* In a weight sub-bucket the shard ``S`` is a multiple of every weight's row-group unit (``256 x K``) and of 128, and a
  weight that a boundary cuts is shifted forward by the least padding that puts its first inside boundary on a 256-row edge:
  then all of its boundaries are on edges.
* **Padding at DP 8 on the in-tree Flux units**: a double block needs none, one single block pads most (K = 15360 of
  ``proj_out`` drives the lcm), three single blocks pad little. The grouping search therefore merges single blocks into
  threes. For DP 16 and above a per-weight cut search would be needed (not built), and this planner then pads what the grouping cannot remove.

Import-light: no torch, no package import (``flat_buckets.plan_buckets`` calls into it).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

#: the range-closed unit: rows of a weight per cut (the GEMM operands are tiled at 256 rows)
ALIGN_ROWS = 256
#: a weight starts at a multiple of this many elements (``flat_buckets.PARAM_ALIGN``: 128 bytes in bf16)
START_ALIGN = 64
#: most consecutive groups merged into one (the search never merges more; three single blocks pad little at DP 8)
MAX_RUNS = 3
#: weight kinds, in the order their sub-buckets follow each other inside a group
KINDS = ("W6", "A6W4")


def _pad(x: int, d: int) -> int:
    return -(-x // d) * d


def plan_weight_bucket(
    shapes: Sequence[Tuple[int, int]], dp: int, align_rows: int = ALIGN_ROWS, start_align: int = START_ALIGN
) -> Tuple[int, List[int], int]:
    """Shard size ``S`` and each weight's start offset (relative to the sub-bucket) for 2-D ``shapes`` ``(rows, K)`` in
    order: every boundary ``j * S`` that falls inside a weight is a multiple of ``align_rows`` rows of it.

    ``S`` is a multiple of every weight's row-group unit (``align_rows x K``) and of 128 (so a bucket keeps the 256-byte
    alignment of its bf16 shards): then once a weight's first inside boundary is on an edge, all of them are, and that one is
    reached by shifting the weight's start forward. Returns ``(S, starts, padding)``; ``padding`` is the elements of
    ``dp * S`` that hold no weight."""
    if dp < 1:
        raise ValueError(f"data-parallel size must be >= 1, got {dp}")
    for rows, k in shapes:
        if rows % align_rows or k % 256:
            raise ValueError(
                f"a weight of shape [{rows}, {k}] cannot be range-closed: rows must be a multiple of {align_rows} and K "
                "a multiple of 256"
            )
    total = sum(r * k for r, k in shapes)
    unit = math.lcm(128, *(align_rows * k for _r, k in shapes))
    shard = _pad(-(-total // dp), unit)
    while True:
        starts: List[int] = []
        off = 0
        for r, k in shapes:
            off = _pad(off, start_align)
            first = (off // shard + 1) * shard  # the first boundary after the start
            if first < off + r * k:
                off += (first - off) % (align_rows * k)
            starts.append(off)
            off += r * k
        if off <= dp * shard:
            return shard, starts, dp * shard - total
        shard += unit


# ------------------------------------------------------------------------------------------------- the group search
def _seg_plan(
    runs: Sequence[Tuple[str, Sequence[Any]]], dp: int, align: int, align_rows: int
) -> List[Dict[str, Any]]:
    """The sub-buckets of the group made of ``runs`` (reverse forward order, as ``plan_buckets`` holds them): a dict per
    sub-bucket with ``kind``, ``members`` ``(name, offset, numel)``, ``used``, ``padded``, ``shard``, ``pad`` (elements of
    ``padded`` that hold no member; weight sub-buckets only)."""
    ordered = [spec for _g, run_specs in reversed(runs) for spec in run_specs]  # forward order
    subs: List[Dict[str, Any]] = []
    for kind in KINDS:
        specs = [s for s in ordered if s.kind == kind]
        if not specs:
            continue
        shapes = [tuple(s.shape) for s in specs]
        shard, starts, pad = plan_weight_bucket(shapes, dp, align_rows, align)
        members = [(s.name, o, s.numel) for s, o in zip(specs, starts)]
        used = starts[-1] + specs[-1].numel
        subs.append(dict(kind=kind, members=members, used=used, padded=dp * shard, shard=shard, pad=pad))
    rest = [s for s in ordered if s.kind is None]
    if rest:
        members, off = [], 0
        for s in rest:
            members.append((s.name, off, s.numel))
            off += _pad(s.numel, align)
        padded = _pad(off, dp * align)
        subs.append(dict(kind=None, members=members, used=off, padded=padded, shard=padded // dp, pad=0))
    return subs


def plan_prequant_buckets(
    specs: Sequence[Any],
    dp: int,
    cap_elems: int,
    align: int = START_ALIGN,
    max_runs: Optional[int] = None,
    align_rows: int = ALIGN_ROWS,
) -> List[Dict[str, Any]]:
    """The sub-buckets of ``specs`` (forward order; each has ``name``, ``numel``, ``group``, ``kind`` and, for a weight,
    ``shape``), as dicts in bucket-index order (see :func:`_seg_plan` for the keys, plus ``group``: the index of the group).

    1. The runs (consecutive parameters of one ``group``) are packed in reverse forward order into groups of at most
       ``cap_elems`` elements, a run never split, exactly as ``flat_buckets.plan_buckets`` does without weights.
    2. Consecutive groups that carry weights are merged, at most ``max_runs`` of them, where that lowers the number of
       padding elements of the weight sub-buckets. The partition is the optimum of a dynamic programme over the groups (cost:
       padding elements, then more groups, i.e. the finer gather, on a tie). A group without weights is never merged.
    3. Each group is split into its weight sub-buckets (:func:`plan_weight_bucket`) and its rest sub-bucket.
    """
    if dp < 1:
        raise ValueError(f"data-parallel size must be >= 1, got {dp}")
    if cap_elems < 1:
        raise ValueError(f"bucket cap must be >= 1 element, got {cap_elems}")
    max_runs = MAX_RUNS if max_runs is None else max_runs
    if max_runs < 1:
        raise ValueError(f"max_runs must be >= 1, got {max_runs}")
    for s in specs:
        if s.kind is not None:
            if s.kind not in KINDS:
                raise ValueError(f"{s.name}: unknown weight kind {s.kind!r} (known: {', '.join(KINDS)})")
            if s.shape is None or len(s.shape) != 2 or s.shape[0] * s.shape[1] != s.numel:
                raise ValueError(
                    f"{s.name}: a {s.kind} weight needs its 2-D shape (got {s.shape!r}, numel {s.numel})"
                )

    runs: List[Tuple[str, List[Any]]] = []
    for spec in specs:
        if runs and runs[-1][0] == spec.group:
            runs[-1][1].append(spec)
        else:
            runs.append((spec.group, [spec]))

    def elems(run) -> int:
        return sum(_pad(s.numel, align) for s in run[1])

    base: List[List[Tuple[str, List[Any]]]] = []
    current: List[Tuple[str, List[Any]]] = []
    current_elems = 0
    for run in reversed(runs):
        size = elems(run)
        if current and current_elems + size > cap_elems:
            base.append(current)
            current, current_elems = [], 0
        current.append(run)
        current_elems += size
    if current:
        base.append(current)

    carries = [any(s.kind is not None for _g, rs in g for s in rs) for g in base]
    cost_cache: Dict[Tuple[int, int], int] = {}

    def cost(j: int, i: int) -> int:
        """padding elements of the weight sub-buckets of the merged groups ``base[j:i]``"""
        if (j, i) not in cost_cache:
            merged = [run for g in base[j:i] for run in g]
            cost_cache[(j, i)] = sum(sub["pad"] for sub in _seg_plan(merged, dp, align, align_rows))
        return cost_cache[(j, i)]

    n = len(base)
    # best[i] = (padding elements, -groups, cut) of the best partition of base[:i]
    best: List[Optional[Tuple[int, int, int]]] = [None] * (n + 1)
    best[0] = (0, 0, 0)
    for i in range(1, n + 1):
        for j in range(max(0, i - max_runs), i):
            if i - j > 1 and not all(carries[j:i]):
                continue  # only groups that carry weights merge
            pad_j, neg_j, _ = best[j]  # type: ignore[misc]
            cand = (pad_j + (cost(j, i) if any(carries[j:i]) else 0), neg_j - 1, j)
            if best[i] is None or cand[:2] < best[i][:2]:  # type: ignore[index]
                best[i] = cand
    cuts: List[Tuple[int, int]] = []
    i = n
    while i > 0:
        j = best[i][2]  # type: ignore[index]
        cuts.append((j, i))
        i = j
    cuts.reverse()

    out: List[Dict[str, Any]] = []
    for gi, (j, i) in enumerate(cuts):
        merged = [run for g in base[j:i] for run in g]
        for sub in _seg_plan(merged, dp, align, align_rows):
            sub["group"] = gi
            out.append(sub)
    return out


# ---------------------------------------------------------------------------------------------------- the layout check
def check_layout(
    plans: Sequence[Any],
    shapes: Dict[str, Tuple[int, int]],
    dp: int,
    align_rows: int = ALIGN_ROWS,
    start_align: int = START_ALIGN,
) -> bool:
    """The layout check for the sub-buckets ``plans`` (each with ``kind``, ``members``, ``padded``,
    ``shard``): a sub-bucket is ``dp`` equal shards; its members do not overlap, start aligned and end inside it; and in a
    weight sub-bucket every shard boundary that falls inside a weight lies on an ``align_rows``-row edge of it. Raises
    ``RuntimeError`` naming the sub-bucket and the member. ``shapes``: weight name -> ``(rows, K)``."""
    for bid, pl in enumerate(plans):
        if pl.padded != dp * pl.shard:
            raise RuntimeError(f"sub-bucket {bid}: {pl.padded} elements are not {dp} shards of {pl.shard}")
        if pl.shard % 128 != 0:
            raise RuntimeError(f"sub-bucket {bid}: the shard of {pl.shard} elements is not a multiple of 128")
        prev_end = 0
        for name, offset, numel in pl.members:
            if offset % start_align != 0:
                raise RuntimeError(
                    f"sub-bucket {bid}, member {name}: starts at element {offset}, not a multiple of {start_align}"
                )
            if offset < prev_end:
                raise RuntimeError(
                    f"sub-bucket {bid}, member {name}: starts at element {offset}, inside the previous member "
                    f"(which ends at {prev_end})"
                )
            prev_end = offset + numel
            if prev_end > pl.padded:
                raise RuntimeError(
                    f"sub-bucket {bid}, member {name}: ends at element {prev_end}, past the sub-bucket's {pl.padded}"
                )
        if pl.kind is None:
            continue
        for name, offset, numel in pl.members:
            rows, k = shapes[name]
            if rows * k != numel:
                raise RuntimeError(
                    f"sub-bucket {bid}, member {name}: shape {rows}x{k} is not its {numel} elements"
                )
            if rows % align_rows != 0 or k % 256 != 0:
                raise RuntimeError(
                    f"sub-bucket {bid}, member {name}: shape {rows}x{k} needs rows a multiple of {align_rows} "
                    "and K a multiple of 256"
                )
            for j in range(1, dp):
                cut = j * pl.shard
                if offset < cut < offset + numel and (cut - offset) % (align_rows * k) != 0:
                    raise RuntimeError(
                        f"sub-bucket {bid}, member {name}: shard boundary {j} falls {cut - offset} elements into the "
                        f"weight, not on a {align_rows}-row edge ({k} elements per row)"
                    )
    return True


def owned_pieces(offset: int, rows: int, k: int, shard: int, rank: int) -> Optional[Tuple[int, int]]:
    """The rows ``[ra, rb)`` of the weight at ``offset`` (``rows x k``) that the shard of ``rank`` covers, or ``None``. A
    piece of a layout that passed :func:`check_layout` starts and ends on 256-row edges or at the weight's own ends.
    """
    lo, hi = max(offset, rank * shard), min(offset + rows * k, (rank + 1) * shard)
    if lo >= hi:
        return None
    if (lo - offset) % k != 0 or (hi - offset) % k != 0:
        raise RuntimeError(
            f"the weight at element {offset} ({rows}x{k}): the shard of rank {rank} ({shard} elements) covers its elements "
            f"{lo - offset} to {hi - offset}, not whole rows; the layout did not pass check_layout"
        )
    return (lo - offset) // k, (hi - offset) // k


def weight_cuts(offset: int, rows: int, k: int, shard: int, dp: int) -> List[int]:
    """The rows where the pieces of the weight at ``offset`` (``rows x k``) start and end: ``0``, every row at which a shard
    boundary falls inside the weight, and ``rows``. A piece is what one owner packs in one call (its dgrad pack has the piece's
    rows as its contraction), so these are the ``cuts`` Turbo's pre-quantized weight re-lays its dgrad operand from.
    """
    cuts = {0, rows}
    for j in range(1, dp):
        cut = j * shard
        if offset < cut < offset + rows * k:
            if (cut - offset) % k != 0:
                raise RuntimeError(
                    f"the weight at element {offset} ({rows}x{k}): shard boundary {j} falls {cut - offset} elements into "
                    "it, not on a row; the layout did not pass check_layout"
                )
            cuts.add((cut - offset) // k)
    return sorted(cuts)
