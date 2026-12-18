###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The pre-quantized weight gather on ``sharding: zero1_flat`` (``primus_diffusion_precision.mxfp6_prequant_gather``).

Without the key every linear weight travels as bf16 through the flat bucket's all-gather and ``gemm_fp6`` / ``mlp_fp6`` /
``mlp_proj_fp6`` pack the whole ``[N, K]`` weight on every rank before each GEMM. With it (the flat counterpart of the FSDP2
gather of ``mx6_prequant_gather.py``, built on the range-closed layout of ``flat_prequant_plan.py``):

* each eligible ``Float6Linear`` weight sits in a **weight sub-bucket** whose rank shards end on 256-row edges of it, next
  to the usual bf16 sub-bucket of the group's other parameters;
* the weight sub-bucket has **no resident bf16 copy**: it owns one byte **plane** per GEMM operand (MXFP6 codes, scale slabs,
  the MXFP4 dgrad copy; Primus-Turbo defines them, :func:`turbo_ops`), and the module's ``weight`` becomes a persistent
  pre-quantized weight (``MXFP6PrequantizedWeight.from_planes``; the A6W4 kind: ``from_format_planes("a6w4h16", ...)``) over
  views of the planes, which the GEMMs read in place of a bf16 weight. Its gradient still goes to the sub-bucket's bf16
  ``grad_buf`` view (the same hook and ``main_grad`` contract as a bf16 weight);
* after a bucket's optimizer step (``FlatDataParallel.post_bucket``) the rank packs **the 256-row ranges it owns** from its fp32
  master shard straight into its slice of every plane (Turbo's owner-pack op: round to nearest, so every rank's pack of a
  range is the same bytes), and one all-gather per plane (coalesced on RCCL, or on the copy engines from the symmetric pool)
  lands every weight's operands complete and in place. The forward planes are read as they arrive. Nothing else is assembled
  after the gather except the *interim* dgrad re-layout of a weight that a shard boundary cuts (its dgrad codes are packed
  piece by piece, one piece per owner: ``refill_ranges`` of Turbo's weight, a no-op for a weight in one piece), which a
  K256-outer dgrad GEMM removes;
* every forward pre-hook of the flat manager that waits for a bucket's gather also runs that bucket's ``refill_ranges``;
  :meth:`FlatDataParallel.wait_param_sync` does both for every bucket (the build, a resume, an export). There is
  no path, the first iteration and warm-up included, that reads a weight without one of those two waits;
* an export reads the weights from the masters: :meth:`FlatPrequant.prepare_export` (a collective, called by
  ``wait_param_sync``'s export callers) gathers a bf16 copy of every weight sub-bucket and the modules' ``state_dict`` returns
  views of it; it is dropped at the next optimizer step.

Two kinds are built. ``W6`` is the A6W6 forward: five planes (the MXFP6 codes and scales in the tilescale layout, the MXFP4
dgrad copy), read by the ``FLYDSL_HYBRID`` GEMMs. ``A6W4`` is the A6W4 forward (``mxfp6_fprop_weight: mxfp4``, a ``Float6Linear``
whose config has ``fprop_weight_format = E2M1_X2``): four planes (the forward weight in the shuffled MXFP4 layout of the FlyDSL
A6W4 GEMM, its scales, and the MXFP4 dgrad copy with its scales), which the A6W4 forward and dgrad GEMMs read in place; its
weight takes no ``main_grad`` (Turbo's A6W4 op returns the gradient).

Refused at setup, never ignored: a ``Float6Linear`` of a wrap unit that cannot take it (frozen, not a plain tensor, backward
not MXFP4, an A6W6 weight whose backend is not ``FLYDSL_HYBRID``, ``eval_bf16``, a shape that is not 256 x 256 aligned, an A6W4
weight whose K is not a multiple of 1024), a tied weight, a Turbo without the plane ops, and no eligible weight at all.

Import-light: no torch at module level.
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.distributed import (
    flat_prequant_plan as plan_mod,
)

_LOG = logging.getLogger(__name__)

KEY = "primus_diffusion_precision.mxfp6_prequant_gather"
#: the kinds whose runtime exists
BUILT_KINDS = ("W6", "A6W4")

#: Primus-Turbo's plane API (``primus_turbo.pytorch.ops.mxfp6_prequant``; ``kernels/quantization/quantization_fp6_range.py``);
#: a module attribute so a test can stand in for it (:func:`turbo_ops`). What the runtime needs of it:
#:
#: * ``PLANE_FORMATS[fmt].density``: ``((plane, elements per byte), ...)`` of a plane format (``a6w6``: ``c0 c1 rs cc cs``);
#: * ``MXFP6RangePacker(rows, k, fmt, dtype, device)(x, planes)``: pack ``x`` (``[rows, k]``, ``rows`` and ``k`` multiples of 256;
#:   fp32 master rows are rounded to bf16 first, round to nearest) into ``planes`` (``{plane: 1-D uint8 view of the byte range
#:   those rows occupy}``): a range-closed pack, so the forward planes equal the same bytes of the pack of the whole weight and
#:   the dgrad planes are the range's own pack (re-laid by ``refill_ranges``);
#: * ``MXFP6PrequantizedWeight.from_format_planes("a6w4h16", {r4, rs, cc, cs}, n, k, cuts=, dtype=)`` (the ``A6W4`` kind only): the
#:   same for the A6W4 plane format (``PLANE_FORMATS["a6w4h16"]``: ``r4 rs cc cs``);
#: * ``MXFP6PrequantizedWeight.from_planes(c0, c1, row_s, col_q, col_s, n, k, cuts=, dtype=)``: the persistent weight over the
#:   planes of the whole weight (1-D uint8 views), a tensor subclass of shape ``[n, k]`` that ``gemm_fp6`` / ``mlp_fp6`` /
#:   ``mlp_proj_fp6`` read; ``cuts``: the rows where the weight's pieces (one per owner) start and end; its
#:   ``refill_ranges()`` writes the dgrad operand from the gathered pieces and is called after every gather.
_OPS = None
_REQUIRED_OPS = ("PLANE_FORMATS", "MXFP6RangePacker", "MXFP6PrequantizedWeight")
#: the Turbo plane format of each built weight kind
FORMAT_OF_KIND = {"W6": "a6w6", "A6W4": "a6w4h16"}


def turbo_ops():
    """Primus-Turbo's plane ops (imported on first use: Turbo is not needed to import the package)."""
    global _OPS
    if _OPS is None:
        from primus_turbo.pytorch.ops import mxfp6_prequant

        _OPS = mxfp6_prequant
    return _OPS


def require_ops(ops: Any, kinds: Sequence[str] = ()) -> Any:
    """``ops`` when it has the plane API (and, for each of ``kinds`` that needs more, what that kind needs), else a ``RuntimeError``
    naming what is missing."""
    missing = [name for name in _REQUIRED_OPS if not hasattr(ops, name)]
    if "MXFP6PrequantizedWeight" not in missing and not hasattr(ops.MXFP6PrequantizedWeight, "from_planes"):
        missing.append("MXFP6PrequantizedWeight.from_planes")
    if "A6W4" in kinds and not missing:
        if FORMAT_OF_KIND["A6W4"] not in getattr(ops, "PLANE_FORMATS", {}):
            missing.append(f"PLANE_FORMATS[{FORMAT_OF_KIND['A6W4']!r}] (the A6W4 planes)")
        if not hasattr(ops.MXFP6PrequantizedWeight, "from_format_planes"):
            missing.append("MXFP6PrequantizedWeight.from_format_planes (the A6W4 weight)")
        if not hasattr(ops, "mxfp6_range_unsupported"):
            missing.append("mxfp6_range_unsupported (the A6W4 operand rule)")
    if missing:
        raise RuntimeError(
            f"{KEY} on sharding zero1_flat needs Primus-Turbo's plane API (primus_turbo.pytorch.ops.mxfp6_prequant: "
            f"{', '.join(missing)} missing): this Turbo build predates the flat pre-quantized gather"
            + (" of the A6W4 forward" if "A6W4" in kinds else "")
        )
    return ops


def enabled_from_options() -> bool:
    return options.flag(KEY, False)


def unsupported(n: int, k: int, kind: str = "W6", ops: Any = None) -> Optional[str]:
    """Why an ``[n, k]`` weight of ``kind`` cannot be a range-closed weight of a flat bucket, or ``None``. The A6W4 forward's
    own operand rule (K a multiple of 1024) is Turbo's: ``ops.mxfp6_range_unsupported``, asked here when ``ops`` has it (a
    Turbo without it has no A6W4 planes either, and :func:`require_ops` refuses it before anything is allocated).
    """
    if n <= 0 or k <= 0 or n % plan_mod.ALIGN_ROWS or k % 256:
        return (
            f"N={n} and K={k} must be positive multiples of {plan_mod.ALIGN_ROWS} (a flat bucket's rank shards cut a weight "
            "on 256-row edges, and the planes are tiled at 256 x 256)"
        )
    rule = getattr(ops, "mxfp6_range_unsupported", None) if kind == "A6W4" else None
    return rule(n, k, FORMAT_OF_KIND[kind]) if rule is not None else None


def kind_of(module: Any) -> str:
    """The weight kind of a ``Float6Linear``: ``A6W4`` when its config runs the A6W4 forward, else ``W6``."""
    from primus.backends.diffusion.diffusers.quantization.turbo import is_a6w4

    return "A6W4" if is_a6w4(module) else "W6"


def validate_options() -> None:
    """The option rules of the key on ``zero1_flat`` (setup). The recipe rules (mxfp6 linear, MXFP4 backward, the
    FLYDSL_HYBRID backend, no bf16 eval) are the precision section's own; the per-weight rules are checked at the build.
    """
    if not enabled_from_options():
        return
    from primus.backends.diffusion.diffusers.quantization.precision import Precision

    Precision.from_options()  # raises the recipe rules (precision.py ``_validate_prequant_gather``)


# ------------------------------------------------------------------------------------------------- eligibility
class _Entry:
    __slots__ = ("name", "module", "attr", "n", "k", "kind")

    def __init__(self, name, module, attr, n, k, kind):
        self.name, self.module, self.attr, self.n, self.k, self.kind = name, module, attr, n, k, kind


def collect(base: Any, named: Sequence[Tuple[str, Any]], dp: int, ops: Any = None) -> Dict[str, _Entry]:
    """The weights that take the pre-quantized gather: the ``weight`` of every ``Float6Linear`` of the model's wrap units, by
    parameter name. Raises ``ValueError`` when one of them cannot (naming the modules), or when there is none. ``ops``: the Turbo
    plane ops, which own the A6W4 operand rule (:func:`unsupported`).
    """
    from primus.backends.diffusion.diffusers.distributed.mx6_prequant_gather import (
        ineligible,
    )
    from primus.backends.diffusion.diffusers.quantization.turbo import Float6Linear

    units = list(base.fsdp_wrap_units()) if hasattr(base, "fsdp_wrap_units") else []
    in_units = {id(m) for unit in units for m in unit.modules()}
    by_id = {id(p): name for name, p in named}
    counts: Dict[int, int] = {}
    for _name, p in base.named_parameters(remove_duplicate=False):
        counts[id(p)] = counts.get(id(p), 0) + 1
    entries: Dict[str, _Entry] = {}
    bad: Dict[str, List[str]] = {}
    for mname, module in base.named_modules():
        if type(module) is not Float6Linear or id(module) not in in_units:
            continue
        name = f"{mname}.weight" if mname else "weight"
        kind = kind_of(module)
        reason = ineligible(
            module, dp, lambda n, k, _world, _kind=kind: unsupported(n, k, _kind, ops), flat=True
        )
        if reason is None and id(module.weight) not in by_id:
            reason = "weight is not a trainable parameter of the flat buckets"
        if reason is None and counts.get(id(module.weight), 0) > 1:
            reason = "weight is shared by several modules (tied)"
        if reason is None and module.weight.dim() != 2:
            reason = f"weight has {module.weight.dim()} dimensions"
        if reason is not None:
            bad.setdefault(reason, []).append(name)
            continue
        n, k = module.weight.shape
        entries[by_id[id(module.weight)]] = _Entry(by_id[id(module.weight)], module, "weight", n, k, kind)
    if bad:
        detail = "; ".join(
            f"{why}: {', '.join(names[:3])}{' ...' if len(names) > 3 else ''} ({len(names)})"
            for why, names in bad.items()
        )
        raise ValueError(
            f"{KEY} on sharding zero1_flat gathers every Float6Linear weight of the wrap units pre-quantized, and some "
            f"cannot ({detail}); it needs primus_diffusion_precision linear: mxfp6 with mxfp6_backward: mxfp4, "
            "mxfp6_backend: flydsl_hybrid (not for the A6W4 forward, mxfp6_fprop_weight: mxfp4), no bf16 eval and weights "
            "that are multiples of 256 x 256 (the A6W4 forward adds Turbo's operand rule on K, named above when it fires)"
        )
    if not entries:
        raise ValueError(
            f"{KEY} is on but no Float6Linear in the model's wrap units takes it: it needs primus_diffusion_precision "
            "linear: mxfp6 on trainable linears inside the wrap units"
        )
    unbuilt = sorted({e.kind for e in entries.values()} - set(BUILT_KINDS))
    if unbuilt:  # pragma: no cover - W6 and A6W4 are the only kinds assigned now
        raise NotImplementedError(f"{KEY}: the weight kinds {unbuilt} are planned but not built")
    return entries


def prepare(
    base: Any, named: Sequence[Tuple[str, Any]], dp: int, ops: Any = None
) -> Optional["FlatPrequant"]:
    """``None`` unless the key is on; otherwise the :class:`FlatPrequant` of ``base``'s eligible weights (the Turbo plane
    ops are checked first: a Turbo without them is refused before anything is allocated)."""
    if not enabled_from_options():
        return None
    ops = require_ops(ops if ops is not None else turbo_ops())
    entries = collect(base, named, dp, ops)
    require_ops(ops, kinds={e.kind for e in entries.values()})
    return FlatPrequant(ops, entries, dp)


# ------------------------------------------------------------------------------------------------- the runtime
class _Works:
    """Several async collectives as one ``Work``-like object (``wait``)."""

    def __init__(self, works):
        self.works = list(works)

    def wait(self, *args, **kwargs):
        for w in self.works:
            if w is not None:
                w.wait(*args, **kwargs)
        return True


class WeightBucket:
    """The planes of one weight sub-bucket, the weights over them and this rank's pieces: what ``b.pq`` holds."""

    def __init__(self, owner: "FlatPrequant", plan: Any, rank: int, device: Any, alloc=None):
        import torch

        self.owner, self.kind, self.rank, self.dp = owner, plan.kind, rank, owner.dp
        self.shard, self.padded, self.device = plan.shard, plan.padded, device
        self.fmt = FORMAT_OF_KIND[plan.kind]
        self.densities: Dict[str, int] = dict(owner.ops.PLANE_FORMATS[self.fmt].density)
        for plane, d in self.densities.items():
            if d < 1 or self.shard % d or plan.padded % d:
                raise ValueError(
                    f"plane {plane} ({d} elements per byte) does not divide the shard {self.shard}"
                )
        make = (
            alloc
            if alloc is not None
            else (lambda numel, dtype, dev: torch.zeros(numel, dtype=dtype, device=dev))
        )
        #: plane -> the gathered plane (``dp`` rank slices, ``padded / density`` bytes); zero-filled, so the bytes between the
        #: weights and past the last one are zero on every rank
        self.planes = {p: make(plan.padded // d, torch.uint8, device) for p, d in self.densities.items()}
        self.items: List[Tuple[str, int, int, int, int]] = []  # (name, offset, numel, n, k)
        for name, offset, numel in plan.members:
            e = owner.entries[name]
            if e.n * e.k != numel:
                raise ValueError(f"{name}: shape {e.n}x{e.k} does not match its {numel} elements")
            self.items.append((name, offset, numel, e.n, e.k))
        #: this rank's pieces: (name, rows ra..rb of the weight, master slice lo..hi, the weight's offset, n, k)
        self.pieces: List[Tuple[str, int, int, int, int, int, int, int]] = []
        #: the rows where a weight's pieces (one per owner) start and end: ``from_planes(cuts=)``
        self.cuts: Dict[str, List[int]] = {}
        for name, offset, numel, n, k in self.items:
            self.cuts[name] = plan_mod.weight_cuts(offset, n, k, plan.shard, self.dp)
            rows = plan_mod.owned_pieces(offset, n, k, plan.shard, rank)
            if rows is not None:
                ra, rb = rows
                lo = offset + ra * k - rank * plan.shard
                self.pieces.append((name, ra, rb, lo, lo + (rb - ra) * k, offset, n, k))
        #: the Parameters (pre-quantized weights) over the planes, in member order
        self.weights: List[Any] = []
        owner.note_piece(max((hi - lo for _n, _ra, _rb, lo, hi, _o, _nn, _k in self.pieces), default=0))

    def view(self, plane: str, start: int, numel: int):
        """The bytes of ``numel`` elements from element ``start`` of the sub-bucket, in ``plane``."""
        d = self.densities[plane]
        if start % d or numel % d:
            raise ValueError(
                f"plane {plane}: {numel} elements from {start} are not whole bytes ({d} per byte)"
            )
        return self.planes[plane][start // d : (start + numel) // d]

    def views(self, start: int, numel: int) -> Dict[str, Any]:
        return {p: self.view(p, start, numel) for p in self.planes}

    def pack_owned(self, master: Any) -> None:
        """Pack this rank's pieces from its fp32 master shard into its slice of every plane."""
        import torch

        owner = self.owner
        with torch.no_grad():
            for _name, ra, rb, lo, hi, offset, _n, k in self.pieces:
                rows = rb - ra
                # fp32 -> bf16 (round to nearest even) into the owner's shared staging buffer, then Turbo's pack of the bf16 range
                stage = owner.stage(rows * k, self.device).view(rows, k)
                stage.copy_(master[lo:hi].view(rows, k))
                owner.packer(rows, k, self.fmt, self.device)(stage, self.views(offset + ra * k, rows * k))
        owner.stats["packs"] += len(self.pieces)

    def gather(self, group: Any, coalesce: bool) -> Any:
        """One in-place all-gather per plane: the rank's slice of the plane is the input. ``coalesce``: one RCCL group of the
        planes (the data-parallel group); otherwise the planes are launched one after the other (the copy-engine twin).
        """
        import torch.distributed as dist

        ops = [(plane, plane.view(self.dp, -1)[self.rank]) for plane in self.planes.values()]
        self.owner.stats["plane_gathers"] += len(ops)
        if coalesce:
            with dist._coalescing_manager(group=group, device=self.device, async_ops=True) as cm:
                for out, inp in ops:
                    dist.all_gather_into_tensor(out, inp, group=group)
            return cm
        return _Works(dist.all_gather_into_tensor(out, inp, group=group, async_op=True) for out, inp in ops)

    def after_gather(self) -> None:
        """The weights' post-gather work on the compute stream: ``refill_ranges`` (Turbo's interim dgrad re-layout; a no-op for a
        weight that one owner packed whole)."""
        for w in self.weights:
            w.refill_ranges()
        self.owner.stats["refills"] += len(self.weights)

    def nbytes(self) -> int:
        return sum(t.numel() for t in self.planes.values())


class FlatPrequant:
    """The pre-quantized weight gather of one ``FlatDataParallel`` (see the module docstring)."""

    def __init__(self, ops: Any, entries: Dict[str, _Entry], dp: int):
        self.ops, self.entries, self.dp = ops, entries, int(dp)
        self.stats = Counter(packs=0, plane_gathers=0, refills=0, exports=0)
        self.buckets: List[WeightBucket] = []
        #: parameter name -> bf16 tensor, from ``prepare_export``
        self._export: Optional[Dict[str, Any]] = None
        self._hooked: set = set()
        self._packers: Dict[Tuple[int, int, str], Any] = {}
        self._stage: Any = None
        self._max_piece = 0  # elements of the largest piece this rank packs in any weight bucket

    def note_piece(self, numel: int) -> None:
        self._max_piece = max(self._max_piece, numel)

    def packer(self, rows: int, k: int, fmt: str, device: Any) -> Any:
        """Turbo's owner pack of bf16 ``[rows, k]`` ranges, one per shape and shared by every weight bucket. The packs of a step run one
        after the other on the compute stream, so they share the staging buffer of :meth:`stage` (Turbo's packer of an fp32 range would
        keep one of its own per shape)."""
        import torch

        key = (rows, k, fmt)
        if key not in self._packers:
            self._packers[key] = self.ops.MXFP6RangePacker(rows, k, fmt, torch.bfloat16, device)
        return self._packers[key]

    def stage(self, numel: int, device: Any) -> Any:
        """A bf16 scratch of ``numel`` elements, a view of one buffer of the largest piece."""
        import torch

        if self._stage is None or self._stage.numel() < numel:
            self._stage = torch.empty(max(numel, self._max_piece), dtype=torch.bfloat16, device=device)
        return self._stage[:numel]

    # -- planning ---------------------------------------------------------------------------------------------------
    def kind_shape(self, name: str) -> Tuple[Optional[str], Optional[Tuple[int, int]]]:
        """``(kind, shape)`` of the :class:`~.flat_buckets.ParamSpec` of parameter ``name`` (``(None, None)``: bf16)."""
        e = self.entries.get(name)
        return (e.kind, (e.n, e.k)) if e is not None else (None, None)

    def new_bucket(self, plan: Any, rank: int, device: Any, alloc=None) -> WeightBucket:
        if plan.kind not in BUILT_KINDS:
            raise NotImplementedError(f"{KEY}: the weight kind {plan.kind} is planned but not built")
        wb = WeightBucket(self, plan, rank, device, alloc)
        self.buckets.append(wb)
        return wb

    # -- the weights --------------------------------------------------------------------------------------------------
    def install(self, wb: WeightBucket, name: str, offset: int, numel: int, main_grad: Any = None) -> Any:
        """Make the module's ``weight`` the persistent pre-quantized weight over the planes at ``offset``; returns the new
        Parameter (the one the gradient hook belongs to). ``main_grad``: the bf16 gradient-bucket view the weight's wgrad is
        written into (Turbo's main_grad path under ``primus_diffusion_parallel.flat_fused_wgrad``: the op overwrites this view,
        and the flat manager checks before the bucket's reduce-scatter that it was written); ``None``: the gradient is the
        parameter's ``.grad`` and the manager's hook copies it into the bucket."""
        import torch

        e = self.entries[name]
        v = wb.views(offset, numel)
        if e.kind == "A6W4":
            # Turbo's A6W4 op returns the weight gradient, there is no main_grad variant (``flat_fused_wgrad`` refuses it at setup)
            if main_grad is not None:
                raise ValueError(
                    f"{name}: the A6W4 pre-quantized weight takes no main_grad (Turbo's A6W4 op returns its gradient)"
                )
            weight = self.ops.MXFP6PrequantizedWeight.from_format_planes(
                FORMAT_OF_KIND["A6W4"],
                v,
                e.n,
                e.k,
                cuts=wb.cuts[name],
                dtype=torch.bfloat16,
                requires_grad=True,
            )
        else:
            extra = {} if main_grad is None else {"main_grad": main_grad}
            weight = self.ops.MXFP6PrequantizedWeight.from_planes(
                v["c0"],
                v["c1"],
                v["rs"],
                v["cc"],
                v["cs"],
                e.n,
                e.k,
                cuts=wb.cuts[name],
                dtype=torch.bfloat16,
                requires_grad=True,
                **extra,
            )
        param = torch.nn.Parameter(weight, requires_grad=True)
        setattr(e.module, e.attr, param)
        wb.weights.append(param)
        if id(e.module) not in self._hooked:
            self._hooked.add(id(e.module))
            e.module.register_state_dict_post_hook(self._state_dict_hook(e.attr, name))
        return param

    def rewrap(self, wb: WeightBucket, name: str) -> Any:
        """A fresh Parameter over the planes of weight ``name`` (the same planes, ranges and ``main_grad`` as the one the module
        holds), set on the module and in ``wb.weights`` in its place; returns it. The gradient hook goes on the result
        (``FlatDataParallel.rearm_grad_hooks``: ``Module.to`` swaps a tensor-subclass parameter's content and the hooks it had are gone).
        """
        import torch

        e = self.entries[name]
        old = getattr(e.module, e.attr)
        slot = next(i for i, w in enumerate(wb.weights) if w is old)
        param = torch.nn.Parameter(
            old, requires_grad=True
        )  # a detach of the weight: Turbo's _rewrap keeps planes, ranges, main_grad
        setattr(e.module, e.attr, param)
        wb.weights[slot] = param
        return param

    # -- the step ----------------------------------------------------------------------------------------------------
    def pack_and_gather(self, flat: Any, b: Any) -> Any:
        """After bucket ``b``'s optimizer step: pack the owned ranges, issue the plane gathers; the work to wait on."""
        self._export = None  # the weights changed: an export copy would be stale
        b.pq.pack_owned(b.master)
        group = flat._ag_group[b.index]
        coalesce = group is flat.dp_group and flat.nccl
        b.pq_pending = True
        if flat._ag_stream is not None and group is not flat.dp_group:
            # the copy-engine plane gathers go out from the side stream, as the bf16 gathers of ``zero1_flat`` do: launched from
            # the compute stream they serialise with the compute queued behind them
            return flat.launch_in_side_stream(lambda: b.pq.gather(group, coalesce))
        return b.pq.gather(group, coalesce)

    def finish(self, b: Any) -> None:
        """The gather of ``b`` has been waited: its weights' post-gather work (compute stream)."""
        if b.pq_pending:
            b.pq_pending = False
            b.pq.after_gather()

    # -- export --------------------------------------------------------------------------------------------------------
    def prepare_export(self, flat: Any) -> None:
        """A bf16 copy of every weight sub-bucket from the masters (a collective: every rank calls it, in the same place).

        The modules' ``state_dict`` then returns views of it instead of the pre-quantized weights (there is no resident bf16
        weight to read); the next optimizer step drops it."""
        import torch
        import torch.distributed as dist

        flat.wait_param_sync()
        out: Dict[str, Any] = {}
        with torch.no_grad():
            for b in flat.buckets:
                if b.pq is None:
                    continue
                full = torch.empty(b.padded, dtype=torch.bfloat16, device=b.master.device)
                shard = full.narrow(0, flat.dp_rank * b.shard, b.shard)
                # fp32 -> bf16, round to nearest even: the values the packs were made of
                shard.copy_(b.master)
                dist.all_gather_into_tensor(full, shard, group=flat.dp_group)
                for info in b.infos:
                    out[info.name] = full[info.offset : info.offset + info.numel].view(info.shape)
        self._export = out
        self.stats["exports"] += 1

    def _state_dict_hook(self, attr: str, name: str):
        """A ``state_dict`` post-hook of the module that owns weight ``name``: while an export copy exists, ``attr`` is that."""

        def hook(module, state_dict, prefix, local_metadata):
            if self._export is not None and name in self._export:
                state_dict[prefix + attr] = self._export[name]

        return hook

    # -- bookkeeping ------------------------------------------------------------------------------------------------
    def plane_bytes(self) -> int:
        return sum(wb.nbytes() for wb in self.buckets)
