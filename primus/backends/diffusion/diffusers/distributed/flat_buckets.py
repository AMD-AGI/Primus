###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_parallel.sharding: zero1_flat``: bf16 flat buckets with sharded fp32 masters (pure PyTorch).

The data-parallel scheme of Megatron's DDP with the distributed optimizer, without a fork of either:

* the trainable parameters are bf16 **views of flat bucket buffers**, resident on every rank (no per-step gather into
  new tensors, no copy-out);
* the gradients go into a second flat bf16 buffer of the same layout; each bucket is **reduce-scattered** as soon as its
  last gradient has arrived (backward order, ``reduce_scatter_tensor(async_op=True)`` from a post-accumulate-grad hook);
* the fp32 master weights and the Adam state are **sharded 1/DP**: rank ``r`` owns range ``r`` of every bucket, as one
  flat fp32 tensor per bucket (about 60 large tensors, not one per parameter), stepped by the stock
  ``torch.optim.AdamW`` (``fused=True``);
* after the step each rank writes its bf16 shard and an ``all_gather_into_tensor`` per bucket refills the resident
  buffer; the next forward waits for a bucket in a forward-pre-hook of the first module that needs it, so the gathers
  overlap the forward;
* with ``all_gather_backend: rccl_sdma`` (and ``sdma_modules``) the selected buckets' resident buffers come from the
  symmetric-memory pool and their all-gather runs on the copy engines (``distributed/sdma_all_gather.py``); every bucket
  then gathers in place: the rank's chunk of ``param_buf`` is the input, ``shard_buf`` stays the reduce-scatter output.
  The copy-engine gathers are launched in a dedicated high-priority stream (``_SideWork``): launched from the compute
  stream the copy-engine gather serialises with the compute kernels queued behind it, from that stream it overlaps;
* with ``flat_optimizer: overlap | fused`` (``distributed/flat_optim.py``) the optimizer walks the buckets one at a time
  in forward-need order and launches each bucket's all-gather as soon as its master is stepped; ``fused`` also reads the
  bf16 gradient shard directly (no fp32 gradient store) and writes the bf16 copy into ``param_buf`` in the same kernel.

Why a manager of our own and not ``DistributedDataParallel`` with a comm hook: DDP owns the bucket layout (and rebuilds
it after the first iteration), does not pad buckets to a multiple of the group size, keeps its bucket buffers private
and has no parameter all-gather; see the design note of the change that added this module.

Rules the code keeps:

* no ``record_stream``, no allocation per step: every buffer is allocated once at build; the only stream besides the
  compute stream is the one stream of the copy-engine gathers (``use_sdma_gather``), ordered after the compute stream
  at every launch and waited by the compute stream with an event;
* every collective goes through the data-parallel process group (or its zero-CTA twin) with ``async_op=True``; the
  compute stream waits with ``Work.wait()`` (no host synchronisation);
* every rank launches the same collectives in the same order: the reduce-scatters strictly in bucket order, the
  all-gathers in forward-need order;
* nothing here is traced by Dynamo: the gradient hooks run on ``AccumulateGrad`` in the autograd engine and the
  forward-pre-hooks sit on the outermost module of a unit, outside its compiled ``forward`` (the compile hook compiles
  ``forward`` instead of ``_call_impl`` for this sharding, see ``compile/hook.py``).

Limits (the README repeats them):

* ``final/`` and the export are the resident **bf16** weights: the fp32 masters are sharded optimizer state and are not
  exported (an fp32 export dtype only upcasts the bf16 values). Anything that reads the weights outside a forward calls
  :meth:`FlatDataParallel.wait_param_sync` first (``save_pretrained``, ``export_tensors``).
* Gradient accumulation accumulates in the bf16 buckets and reduce-scatters once per step; FSDP2's default reduce dtype
  accumulates in fp32. The MLPerf Flux recipe uses ``gradient_accumulation_steps: 1``.
* The weight wait is a forward-pre-hook on the module that owns the parameter, so code that reads a weight without
  calling that module, or traces the hook, is not supported.
* A model that declares parameters without a gradient (``grad_free_prefixes()``: Qwen-Image's last-block text stream) is
  refused (:func:`refuse_grad_free_parameters`): their zeroed views would be decayed by the optimizer every step.

Import-light: no torch at module level (``options.declare`` has to run when this module is imported).
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.distributed.state import get_parallel_mesh

_LOG = logging.getLogger(__name__)

FLAT_HOOK_ORDER = 400  # the FSDP and DDP hooks' slot: the three are mutually exclusive

FLAT = "zero1_flat"  #: the ``primus_diffusion_parallel.sharding`` value of this mode
KEY_BUCKET_MB = "primus_diffusion_parallel.flat_bucket_size_mb"
DEFAULT_BUCKET_MB = 256.0
KEY_SMALL_GRAD_BYTES = "primus_diffusion_parallel.flat_small_grad_bytes"
KEY_FUSED_WGRAD = "primus_diffusion_parallel.flat_fused_wgrad"
#: every parameter starts at a multiple of this many elements (128 bytes in bf16: the vector width of the GEMM / norm
#: kernels), and a bucket is padded to a multiple of ``dp x PARAM_ALIGN``
PARAM_ALIGN = 64

KEY_OPTIMIZER = "primus_diffusion_parallel.flat_optimizer"
#: ``stock``: ``torch.optim.AdamW(fused=True)`` over all buckets, then :meth:`FlatDataParallel.post_step` (a step post hook);
#: ``overlap``: ``flat_optim.FlatAdamW``, bucket by bucket, the same fused kernel, each bucket's all-gather launched right
#: after its step (bitwise equal to ``stock``); ``fused``: ``FlatAdamW`` with Primus-Turbo's ``flat_adamw_`` (bf16 gradient
#: in, bf16 weights out, no fp32 gradient store)
FLAT_OPTIMIZERS = ("stock", "overlap", "fused")

options.declare(
    "primus_diffusion_parallel",
    "flat_bucket_size_mb",
    "flat_small_grad_bytes",
    "flat_fused_wgrad",
    "flat_optimizer",
)


def bucket_mb_from_options() -> float:
    """``primus_diffusion_parallel.flat_bucket_size_mb`` (default 256): the bucket size cap in MiB of bf16 elements. A
    wrap unit is never split across buckets, so one larger than the cap is a bucket of its own."""
    value = options.number(KEY_BUCKET_MB, DEFAULT_BUCKET_MB)
    if value is None or value <= 0:
        raise ValueError(f"{KEY_BUCKET_MB} must be a positive number of MiB, got {value!r}")
    return float(value)


def small_grad_bytes_from_options() -> int:
    """``primus_diffusion_parallel.flat_small_grad_bytes`` (default 0 = off): a parameter whose gradient view in the bucket
    is smaller than this many bytes does not get its own copy kernel in the backward. Its gradient is held until the
    bucket is complete and the held gradients of the bucket go into their views with one batched ``_foreach_copy_`` (and
    one ``_foreach_add_`` for a micro-batch that accumulates), just before the bucket's reduce-scatter. The values are the
    ones the per-parameter copies write."""
    value = options.integer(KEY_SMALL_GRAD_BYTES, 0)
    if value is None or value < 0:
        raise ValueError(
            f"{KEY_SMALL_GRAD_BYTES} must be a non-negative number of bytes (0 = off), got {value!r}"
        )
    return int(value)


def fused_wgrad_from_options() -> bool:
    """``primus_diffusion_parallel.flat_fused_wgrad`` (default false): the weight gradients of the MXFP6 linears, of the
    fused MLP ops and of the bf16 adaLN modulation linears are written by Primus-Turbo's ops straight into their views of
    the bucket's gradient buffer (``weight.main_grad``), so the backward has no copy kernel for them. See
    ``distributed/flat_wgrad.py``."""
    return options.flag(KEY_FUSED_WGRAD, False)


def flat_optimizer_from_options() -> str:
    """``primus_diffusion_parallel.flat_optimizer`` (unset or blank: ``stock``); raises on anything outside
    ``FLAT_OPTIMIZERS``. ``overlap`` and ``fused`` are refused without ``sharding: zero1_flat`` (the sharding rules) and
    without ``optimizer.impl`` fused (the engine, which knows the impl)."""
    text = options.string(KEY_OPTIMIZER, "stock").lower()
    if text not in FLAT_OPTIMIZERS:
        raise ValueError(f"{KEY_OPTIMIZER} must be one of {FLAT_OPTIMIZERS}, got {text!r}")
    return text


# ------------------------------------------------------------------------------------------------- layout plan
@dataclass(frozen=True)
class ParamSpec:
    name: str
    numel: int
    group: str  #: parameters of one wrap unit (or one top-level module) share a group and stay in one bucket
    #: ``None``: gathered as bf16. Otherwise the pre-quantized weight kind (``flat_prequant_plan.KINDS``, ``W6`` now) the
    #: parameter is gathered as, with its 2-D ``shape`` ``(rows, K)``: it gets a range-closed sub-bucket
    kind: Optional[str] = None
    shape: Optional[Tuple[int, int]] = None


@dataclass
class BucketPlan:
    index: int  #: 0 holds the last forward parameters (ready first in backward)
    members: List[Tuple[str, int, int]]  #: ``(name, offset, numel)`` in forward order
    used: int  #: elements covered by the members (with the per-parameter alignment)
    padded: int  #: ``used`` rounded up to a multiple of ``dp x PARAM_ALIGN`` (a weight sub-bucket: ``dp x shard``)
    shard: int  #: ``padded / dp``: the elements one rank owns
    #: the weight kind of a pre-quantized weight sub-bucket, ``None`` for a bf16 bucket
    kind: Optional[str] = None
    group: int = 0  #: the sub-buckets of one group (weights, then the rest) share it (``flat_prequant_plan``)


def _round_up(value: int, multiple: int) -> int:
    return -(-value // multiple) * multiple


def plan_buckets(
    specs: Sequence[ParamSpec], dp: int, cap_elems: int, align: int = PARAM_ALIGN
) -> List[BucketPlan]:
    """The bucket layout for parameters given in forward order.

    Consecutive parameters with the same ``group`` form a run; a run is never split. Runs are packed in **reverse**
    forward order (the order in which backward finishes them) into buckets of at most ``cap_elems`` elements (a run larger
    than the cap is a bucket of its own); inside a bucket the parameters are back in forward order. Pure Python: no torch.
    """
    if dp < 1:
        raise ValueError(f"data-parallel size must be >= 1, got {dp}")
    if cap_elems < 1:
        raise ValueError(f"bucket cap must be >= 1 element, got {cap_elems}")
    if any(spec.kind is not None for spec in specs):
        # pre-quantized weights: range-closed weight sub-buckets next to a bf16 rest sub-bucket per group
        from primus.backends.diffusion.diffusers.distributed import flat_prequant_plan

        subs = flat_prequant_plan.plan_prequant_buckets(specs, dp, cap_elems, align)
        return [
            BucketPlan(i, sub["members"], sub["used"], sub["padded"], sub["shard"], sub["kind"], sub["group"])
            for i, sub in enumerate(subs)
        ]
    runs: List[Tuple[str, List[ParamSpec]]] = []
    for spec in specs:
        if runs and runs[-1][0] == spec.group:
            runs[-1][1].append(spec)
        else:
            runs.append((spec.group, [spec]))

    def elems(run: Tuple[str, List[ParamSpec]]) -> int:
        return sum(_round_up(s.numel, align) for s in run[1])

    packed: List[List[Tuple[str, List[ParamSpec]]]] = []
    current: List[Tuple[str, List[ParamSpec]]] = []
    current_elems = 0
    for run in reversed(runs):
        size = elems(run)
        if current and current_elems + size > cap_elems:
            packed.append(current)
            current, current_elems = [], 0
        current.append(run)
        current_elems += size
    if current:
        packed.append(current)

    plans: List[BucketPlan] = []
    for index, bucket_runs in enumerate(packed):
        members: List[Tuple[str, int, int]] = []
        offset = 0
        for _group, run_specs in reversed(bucket_runs):
            for spec in run_specs:
                members.append((spec.name, offset, spec.numel))
                offset += _round_up(spec.numel, align)
        padded = _round_up(offset, dp * align)
        plans.append(BucketPlan(index, members, offset, padded, padded // dp))
    return plans


# -------------------------------------------------------------------------------------------------- the manager
class _Param:
    __slots__ = ("name", "param", "bucket", "offset", "numel", "shape", "view", "has_grad", "small", "fused")

    def __init__(self, name, param, bucket, offset, numel, shape, view):
        self.name, self.param, self.bucket, self.offset, self.numel, self.shape = (
            name,
            param,
            bucket,
            offset,
            numel,
            shape,
        )
        #: the parameter's slice of the bucket's bf16 gradient buffer, shaped like the parameter
        self.view = view
        self.has_grad = False  #: a gradient reached ``view`` in this step (first one copies, later ones add)
        #: its gradient is held in the bucket and copied in with the others at the bucket's end (``flat_small_grad_bytes``)
        self.small = False
        #: Turbo's op writes its weight gradient into ``view`` (``param.main_grad``): the hook has nothing to copy
        #: (``flat_fused_wgrad``, set by :meth:`FlatDataParallel.mark_fused`)
        self.fused = False


class _SideWork:
    """Handle of an all-gather launched inside a side stream: ``wait()`` waits for the collective and makes the
    current (compute) stream wait for the side stream's work up to the launch, like the Work handle the other buckets
    carry (every ``ag_work.wait()`` site of the manager works on both)."""

    __slots__ = ("work", "event")

    def __init__(self, work: Any, event: Any):
        self.work = work
        self.event = event

    def wait(self) -> None:
        import torch

        self.work.wait()
        torch.cuda.current_stream().wait_event(self.event)


class _Bucket:
    __slots__ = (
        "index", "padded", "shard", "infos", "param_buf", "grad_buf", "shard_buf", "master", "grad32",
        "seen", "ready", "rs_work", "ag_work", "copy_dst", "copy_src", "add_dst", "add_src", "kind", "pq", "pq_pending",
    )  # fmt: skip


class FlatDataParallel:
    """Owns the flat layout, the gradient hooks, the collectives and the master shards of one model.

    ``named_params`` are ``(name, Parameter)`` in forward order; ``owners[i]`` is the module whose forward first needs
    parameter ``i`` (the forward-pre-hook that waits for its bucket goes there); ``groups[i]`` keys the bucket packing
    (:class:`ParamSpec`). The parameters are fp32 (or bf16) on entry; they become bf16 views of the bucket buffers and
    keep their module tree, names and ``requires_grad``. ``sdma`` (a ``sdma_all_gather.FlatSdma``, ``None`` by default)
    moves the all-gather of the buckets it selects to the copy engines: their ``param_buf`` is allocated from its
    symmetric pool and every bucket gathers in place. ``fused_step`` (``flat_optimizer: fused``) drops the fp32 gradient
    store: the optimizer reads the bf16 gradient shard (``shard_buf``) itself and writes the bf16 weights into the rank's
    chunk of ``param_buf``, so every bucket gathers in place (``shard_buf`` is then the kernel's input and could not also
    be its output).
    ``prequant`` (a ``flat_prequant.FlatPrequant``, ``None`` by default)
    gathers the linear weights it names as pre-quantized planes instead of bf16: they sit in range-closed weight
    sub-buckets (``flat_prequant_plan``) that have no resident bf16 copy (``b.param_buf`` is ``None``, ``b.pq`` holds the
    planes), and the module's weight becomes the persistent pre-quantized weight over them.
    """

    #: ``flat_fused_wgrad`` (set by :meth:`mark_fused`): some weights' gradients are written into their views by Turbo's ops
    fused_wgrad = False
    _fused_all: frozenset = frozenset()  #: ``(data_ptr, numel, dtype)`` of every fused view
    _fused_by_bucket: Dict[int, frozenset] = {}  #: the same per bucket, what ``_launch_ready`` validates
    _ownership: Any = None  #: Turbo's ``core.grad_ownership`` module
    _capture_checked = False  #: this step's first fused gradient checked that no CUDA graph is being captured

    def __init__(
        self,
        named_params: Sequence[Tuple[str, Any]],
        owners: Sequence[Any],
        groups: Sequence[str],
        dp_group: Any,
        dp_rank: int,
        dp_size: int,
        bucket_cap_bytes: int,
        small_grad_bytes: Optional[int] = None,
        sdma: Optional[Any] = None,
        fused_step: bool = False,
        prequant: Optional[Any] = None,
    ):
        import torch
        import torch.distributed as dist

        if not named_params:
            raise ValueError("zero1_flat: the model has no trainable floating-point parameters")
        if not (len(named_params) == len(owners) == len(groups)):
            raise ValueError("named_params, owners and groups must have the same length")
        self.dp_group, self.dp_rank, self.dp_size = dp_group, int(dp_rank), int(dp_size)
        #: collectives launched / waits done since build (tests, logs)
        self.stats = {"rs": 0, "ag": 0, "waits": 0}
        self._sync = True  #: False inside ``no_sync()``: gradients accumulate, no reduce-scatter
        self._synced = False  #: ``finish_grad_sync`` ran for this step
        self._reported_no_grad = False  #: the first parameter without a gradient was logged (once per run)
        self._next = 0  #: first bucket whose reduce-scatter is not launched yet (strict bucket order)
        self._handles: List[Any] = []
        #: the post-accumulate-grad hook handle of ``self.params[i]`` (``rearm_grad_hooks`` replaces the ones of the pre-quantized weights)
        self._grad_handles: List[Any] = []
        self._opt: Optional[Any] = None
        #: the model whose parameters the manager took over (``watch``) and whether ``finish_grad_sync`` checked, since the last
        #: build or resume, that ``self.params[i].param`` are the objects the model holds
        self._base_ref: Any = None
        self._identity_checked = False
        #: the gradients under this many bytes are copied into their views in one batch per bucket (0 = each on its own)
        self.small_grad_bytes = (
            small_grad_bytes_from_options() if small_grad_bytes is None else int(small_grad_bytes)
        )
        if self.small_grad_bytes < 0:
            raise ValueError(f"small_grad_bytes must be >= 0, got {self.small_grad_bytes}")
        # NCCL / RCCL average in the collective; the other backends sum and the cast below scales by 1/dp
        self._avg = "nccl" in str(dist.get_backend(dp_group)).lower()
        # the group is RCCL: the plane gathers of a bucket go out as one coalesced group
        self.nccl = self._avg
        self._prequant = prequant
        self._op = dist.ReduceOp.AVG if self._avg else dist.ReduceOp.SUM
        bf16, fp32 = torch.bfloat16, torch.float32
        device = named_params[0][1].device
        for name, p in named_params:
            if p.dtype not in (fp32, bf16):
                raise ValueError(f"zero1_flat: parameter {name} is {p.dtype}; fp32 or bf16 is required")
            if p.device != device:
                raise ValueError(f"zero1_flat: parameter {name} is on {p.device}, expected {device}")

        by_name = dict(named_params)
        specs = [
            ParamSpec(n, p.numel(), g, *(prequant.kind_shape(n) if prequant is not None else (None, None)))
            for (n, p), g in zip(named_params, groups)
        ]
        plans = plan_buckets(specs, self.dp_size, max(1, int(bucket_cap_bytes) // 2))
        #: the group of each bucket's all-gather; ``_inplace``: the gather's input is the rank's chunk of ``param_buf``
        #: (set with the copy-engine buckets, see ``use_sdma_gather``) and not ``shard_buf``
        self._ag_group: List[Any] = [dp_group] * len(plans)
        self._inplace = bool(fused_step)
        self.fused_step = bool(fused_step)
        self._symm_handles: List[Any] = []
        #: the stream the twin-group gathers are launched in (``use_sdma_gather``); ``None``: the current stream
        self._ag_stream: Any = None
        # before any allocation: a selection that matches no bucket fails here
        sdma_ids = (
            frozenset(sdma.select((pl.index, [m[0] for m in pl.members]) for pl in plans))
            if sdma is not None
            else frozenset()
        )
        total_shard = sum(pl.shard for pl in plans)
        # whole-shard storages: the buckets' shard views are slices of them, so the casts, the norm and the
        # checkpoint touch one flat tensor each
        self._master_store = torch.zeros(total_shard, dtype=fp32, device=device)
        # ``fused_step``: no fp32 gradient shard; the bf16 store is the gradient
        self._grad32_store = None if fused_step else torch.zeros(total_shard, dtype=fp32, device=device)
        self._shard_store = torch.zeros(total_shard, dtype=bf16, device=device)

        self.buckets: List[_Bucket] = []
        self.params: List[_Param] = []
        owner_buckets: Dict[int, Tuple[Any, set]] = {}
        owner_of = {name: owner for (name, _p), owner in zip(named_params, owners)}
        shard_at = 0
        for plan in plans:
            b = _Bucket()
            b.index, b.padded, b.shard = plan.index, plan.padded, plan.shard
            b.kind, b.pq, b.pq_pending = plan.kind, None, False
            if plan.kind is not None:  # a pre-quantized weight sub-bucket: planes, no resident bf16 copy
                b.param_buf = None
                b.pq = prequant.new_bucket(
                    plan, self.dp_rank, device, sdma.alloc if plan.index in sdma_ids else None
                )
            elif plan.index in sdma_ids:  # from the symmetric pool; rendezvoused at the end of the build
                b.param_buf = sdma.alloc(plan.padded, bf16, device)
            else:
                b.param_buf = torch.zeros(plan.padded, dtype=bf16, device=device)
            b.grad_buf = torch.zeros(plan.padded, dtype=bf16, device=device)
            b.master = self._master_store[shard_at : shard_at + plan.shard]
            b.grad32 = None if fused_step else self._grad32_store[shard_at : shard_at + plan.shard]
            b.shard_buf = self._shard_store[shard_at : shard_at + plan.shard]
            b.infos, b.seen, b.ready, b.rs_work, b.ag_work = [], 0, False, None, None
            #: the held gradients of this step: ``copy_*`` first reach their view (copied), ``add_*`` accumulate (added)
            b.copy_dst, b.copy_src, b.add_dst, b.add_src = [], [], [], []
            shard_at += plan.shard
            lo_shard = self.dp_rank * plan.shard
            hi_shard = lo_shard + plan.shard
            for name, offset, numel in plan.members:
                p = old = by_name[name]
                # the fp32 values: masters are taken from these, not from rounded ones
                flat = p.detach().reshape(-1)
                if b.pq is None:
                    b.param_buf[offset : offset + numel].copy_(flat)  # round to nearest even
                lo, hi = max(offset, lo_shard), min(offset + numel, hi_shard)
                if lo < hi:
                    b.master[lo - lo_shard : hi - lo_shard].copy_(flat[lo - offset : hi - offset])
                shape = tuple(p.shape)
                if b.pq is None:
                    p.data = b.param_buf[offset : offset + numel].view(shape)
                else:  # the module's weight becomes the pre-quantized weight over the planes; the hooks go on it
                    p = prequant.install(b.pq, name, offset, numel)
                info = _Param(
                    name, p, plan.index, offset, numel, shape, b.grad_buf[offset : offset + numel].view(shape)
                )
                info.small = numel * b.grad_buf.element_size() < self.small_grad_bytes
                b.infos.append(info)
                self.params.append(info)
                self._grad_handles.append(p.register_post_accumulate_grad_hook(self._make_grad_hook(info, b)))
                entry = owner_buckets.setdefault(id(owner_of[name]), (owner_of[name], set()))
                entry[1].add(plan.index)
                del flat
                # the module holds the pre-quantized weight now: free the fp32 weight it replaced
                if p is not old:
                    old.data = torch.empty(0, dtype=old.dtype, device=old.device)
            if not fused_step:
                b.master.grad = b.grad32  # the optimizer reads the fp32 shard gradient from here
            self.buckets.append(b)
        #: ``fused_step`` with pre-quantized weight buckets: where the fused kernel's bf16 output of those buckets goes (``chunk``)
        self._pq_scratch = None
        if fused_step and any(b.pq is not None for b in self.buckets):
            self._pq_scratch = torch.empty(
                max(b.shard for b in self.buckets if b.pq is not None), dtype=bf16, device=device
            )
        for module, bucket_ids in owner_buckets.values():
            # prepend: the wait runs before any pre-hook registered earlier (quantizing or gathering hooks read the
            # weights in a forward-pre-hook of their own)
            self._handles.append(
                module.register_forward_pre_hook(self._make_prewait(sorted(bucket_ids)), prepend=True)
            )
        self.n_modules_hooked = len(owner_buckets)
        self._sdma_buckets = len(sdma_ids)
        if sdma_ids:
            sdma.attach(self, sorted(sdma_ids))  # a collective: the rendezvous of every selected buffer

    # ---------------------------------------------------------------- backward: gradient copy-in, reduce-scatter
    def _make_grad_hook(self, info: _Param, bucket: _Bucket):
        def hook(param):
            grad = param.grad
            if grad is None:
                return
            if info.fused:
                # Turbo's op wrote this weight's gradient into ``info.view`` (``param.main_grad``) in the backward and
                # autograd got its cached placeholder: nothing to copy, drop the placeholder (the next step's
                # AccumulateGrad then takes the placeholder it is given instead of accumulating into this one)
                self._fused_arrived(info)
            elif info.small and self._sync:
                # held until the bucket is complete: one batched copy (and one batched add) for all of its small
                # gradients instead of one kernel each. The first gradient of the step copies, a later one adds, as below
                if info.has_grad:
                    bucket.add_dst.append(info.view)
                    bucket.add_src.append(grad)
                else:
                    bucket.copy_dst.append(info.view)
                    bucket.copy_src.append(grad)
                    info.has_grad = True
            elif info.has_grad:  # a later micro-batch of the same step: accumulate in the bf16 bucket
                info.view.add_(grad)
            else:
                info.view.copy_(grad)
                info.has_grad = True
            param.grad = None  # the bucket holds it; the temporary is freed
            if not self._sync:
                # an accumulating micro-batch counts nothing: a parameter without a gradient in it would leave the
                # count short and the next micro-batch would complete the bucket on a carried-over number, launching
                # the reduce-scatter before this backward's gradients have all been copied in
                return
            bucket.seen += 1
            if bucket.seen == len(bucket.infos):
                bucket.seen = 0
                bucket.ready = True
                self._flush_held(bucket)
                self._launch_ready()

        return hook

    def _fused_arrived(self, info: _Param) -> None:
        """A fused weight's gradient reached its hook: Turbo's op stored it into the view, so only the bookkeeping is left.
        Refused in a ``no_sync`` micro-batch (the op overwrites: a second micro-batch would erase the first one's
        gradient) and while a CUDA graph is being captured (the op reports its store to ``core.grad_ownership`` only
        outside a capture, so the step could not be validated)."""
        if not self._sync:
            raise RuntimeError(
                f"{KEY_FUSED_WGRAD}: the gradient of {info.name} arrived in a no_sync micro-batch; the fused weight "
                "gradients overwrite their buffer, so gradient accumulation is not supported (use "
                "gradient_accumulation_steps: 1 or turn the key off)"
            )
        if not self._capture_checked:
            import torch

            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"{KEY_FUSED_WGRAD}: the backward is being captured in a CUDA graph; Turbo reports its stores to "
                    "core.grad_ownership only outside a capture, so the gradients of the fused weights could not be "
                    "validated (turn the key off, or do not capture the backward)"
                )
            self._capture_checked = True
        info.has_grad = True

    @staticmethod
    def _flush_held(bucket: _Bucket) -> None:
        """Write the bucket's held small gradients into their views: one ``_foreach_copy_`` for the parameters whose first
        gradient of the step this is, one ``_foreach_add_`` for those that accumulate. No-op when nothing is held.
        """
        if not (bucket.copy_src or bucket.add_src):
            return
        import torch

        if bucket.copy_src:
            torch._foreach_copy_(bucket.copy_dst, bucket.copy_src)
            bucket.copy_dst, bucket.copy_src = [], []
        if bucket.add_src:
            torch._foreach_add_(bucket.add_dst, bucket.add_src)
            bucket.add_dst, bucket.add_src = [], []

    def rearm_grad_hooks(self) -> None:
        """Make every pre-quantized weight a fresh ``nn.Parameter`` with a fresh gradient hook, after a ``module.to(...)``.

        A post-accumulate-grad hook lives in the autograd metadata of the tensor it was registered on, and ``nn.Module._apply`` swaps
        the content of a parameter that is a traceable wrapper tensor subclass (``torch.utils.swap_tensors``: the pre-quantized weights
        of ``flat_prequant``, which hold several inner tensors) even when the device and dtype do not change. The swapped-in tensor has
        no hook, and registering one on it again does not fire either: the weight's gradient stays in ``param.grad`` (a bf16 copy of
        every weight resident until the next ``zero_grad``), its bucket never becomes ready in backward (every reduce-scatter waits for
        ``finish_grad_sync``) and ``finish_grad_sync`` writes a zero gradient: the weight only decays. The engine calls this right
        after the ``model.to(device)`` that ends the build; a plain bf16 parameter keeps its hook and is not touched. A fused weight
        (``flat_fused_wgrad``) is wired again on the fresh Parameter. Idempotent.
        """
        if self._prequant is None:
            return
        for i, info in enumerate(self.params):
            b = self.buckets[info.bucket]
            if b.pq is None:
                continue
            self._grad_handles[i].remove()
            info.param = self._prequant.rewrap(b.pq, info.name)
            if info.fused:
                # ``flat_fused_wgrad`` wired this weight at the build (``main_grad`` = its bucket view, ``grad_added_to_main_grad``,
                # on the Parameter the build made): the fresh Parameter is the fused site now, whatever the Turbo version's ``_rewrap`` copies
                info.param.main_grad = info.view
                info.param.grad_added_to_main_grad = True
            self._grad_handles[i] = info.param.register_post_accumulate_grad_hook(
                self._make_grad_hook(info, b)
            )

    def _launch_ready(self) -> None:
        """Reduce-scatter every ready bucket from the first not yet launched on: strict bucket order, so every rank
        issues the same sequence whatever order autograd finished the buckets in."""
        import torch.distributed as dist

        while self._next < len(self.buckets) and self.buckets[self._next].ready:
            b = self.buckets[self._next]
            self._next += 1
            # a bucket ``finish_grad_sync`` marked ready (a parameter without a gradient left its count short) still
            # holds the gradients that did arrive
            self._flush_held(b)
            if self.fused_wgrad:
                self._validate_fused(b)
            if b.ag_work is not None:  # the shard buffer is the all-gather input until it has been waited
                b.ag_work.wait()
                b.ag_work = None
            b.rs_work = dist.reduce_scatter_tensor(
                b.shard_buf, b.grad_buf, op=self._op, group=self.dp_group, async_op=True
            )
            self.stats["rs"] += 1

    def _validate_fused(self, bucket: _Bucket) -> None:
        """Before the bucket's reduce-scatter: every fused view of it was overwritten by a Turbo op in this step (the ops
        report each store to ``core.grad_ownership``; ``zero_grad`` told it which views were left uncleared). A missing
        store raises here instead of reducing last step's gradient."""
        slices = self._fused_by_bucket.get(bucket.index)
        if slices:
            self._ownership.validate_overwritten(slices)

    @contextlib.contextmanager
    def no_sync(self):
        """Gradient accumulation: skip the reduce-scatter (the bf16 bucket accumulates); the last micro-batch reduces."""
        if self.fused_wgrad:
            raise RuntimeError(
                f"{KEY_FUSED_WGRAD}: the fused weight gradients overwrite their buffer, so no_sync (gradient accumulation) "
                "is not supported with it"
            )
        prev, self._sync = self._sync, False
        try:
            yield
        finally:
            self._sync = prev

    def zero_grad(self) -> None:
        """Start of a step: drain what is in flight, reset the counters. No memset: the first gradient of a step is
        copied into its bucket view, not accumulated."""
        for b in self.buckets:
            if b.rs_work is not None:
                b.rs_work.wait()
                b.rs_work = None
            b.ready, b.seen = False, 0
            # gradients held by a backward that never completed its bucket (a dropped step, a rollback) are not carried over
            b.copy_dst, b.copy_src, b.add_dst, b.add_src = [], [], [], []
        self._next, self._synced = 0, False
        if self.fused_wgrad:
            # the fused views are not cleared (the ops overwrite them): tell the ownership log which ones to expect
            self._ownership.begin_step()
            self._ownership.note_skipped(self._fused_all)
            self._capture_checked = False
        for info in self.params:
            info.has_grad = False
            info.param.grad = None

    def watch(self, base: Any) -> None:
        """Remember ``base`` (a weak reference): the first :meth:`finish_grad_sync` after the build, and after every
        :meth:`sync_params_from_masters` (a resume), checks that every parameter the manager holds is the object ``base``
        holds. A parameter that was replaced without the manager knowing (``load_state_dict(assign=True)``, a rebuilt
        module) has no hook, so its gradient would be dropped and the weight would only decay; the lost-gradient check
        cannot see it because the new object never received one."""
        import weakref

        self._base_ref = weakref.ref(base)
        self._identity_checked = False

    def _check_params_are_the_models(self) -> None:
        self._identity_checked = True
        if self._base_ref is None:  # ``watch`` was never called: nothing to compare with
            return
        base = self._base_ref()
        if base is None:
            _LOG.warning(
                "zero1_flat: the model object watched at build is gone, so the check that every parameter the manager holds "
                "is still the model's cannot run (a parameter replaced after the build would train on a zero gradient)"
            )
            return
        live = {id(p) for p in base.parameters()}
        stale = [info.name for info in self.params if id(info.param) not in live]
        if stale:
            raise RuntimeError(
                f"zero1_flat: {len(stale)} parameter(s) of the manager are no longer the model's parameters "
                f"({', '.join(stale[:3])}{' ...' if len(stale) > 3 else ''}): a parameter was replaced after the build "
                "(load_state_dict(assign=True), a rebuilt module); its gradient hook and its bucket view are gone"
            )

    def finish_grad_sync(self) -> None:
        """End of backward: complete the reduce-scatters and expose the fp32 shard gradients (``master.grad``), already
        averaged over the data-parallel group. Idempotent within a step. With ``fused_step`` there is no fp32 copy: the
        optimizer reads the reduce-scatter output (``shard_buf``) itself."""
        if self._synced:
            return
        if not self._identity_checked:
            self._check_params_are_the_models()
        missing = [info for info in self.params if not info.has_grad]
        lost = []
        for info in missing:  # a parameter that got no gradient: its view holds last step's values
            # a gradient reached it and the hook did not take it: never a zero gradient
            if info.param.grad is not None:
                lost.append(info.name)
            else:
                info.view.zero_()
        if lost:
            raise RuntimeError(
                f"zero1_flat: {len(lost)} parameter(s) hold a gradient their hook never took ({', '.join(lost[:3])}"
                f"{' ...' if len(lost) > 3 else ''}): the post-accumulate-grad hook was dropped. A tensor-subclass parameter (a "
                "pre-quantized weight) loses its hook when nn.Module.to swaps its content; call FlatDataParallel.rearm_grad_hooks() after "
                "every module.to(...) of the model"
            )
        if missing and not self._reported_no_grad:
            self._reported_no_grad = True
            _log_rank_0(
                f"zero1_flat: parameter {missing[0].name} got no gradient in this step ({len(missing)} parameters in all). "
                "Its bucket never completes in the backward, so its reduce-scatter and those of every later bucket (strict "
                "bucket order) start when the backward ends instead of overlapping it. Logged once per run"
            )
        for b in self.buckets[self._next :]:
            b.ready = True
        self._launch_ready()
        for b in self.buckets:
            if b.rs_work is not None:
                b.rs_work.wait()
                b.rs_work = None
        if not self.fused_step:
            self._grad32_store.copy_(self._shard_store)  # bf16 -> fp32, one kernel over the whole local shard
            if not self._avg:
                self._grad32_store.mul_(1.0 / self.dp_size)
            for b in self.buckets:
                # re-attached: an optimizer ``zero_grad(set_to_none=True)`` may have cleared it
                b.master.grad = b.grad32
        self._synced = True

    def global_grad_norm(self):
        """The 2-norm of the data-parallel-mean gradient: the local sum of squares of this rank's fp32 shard (padding is
        zero) and one scalar all-reduce. A device scalar: no host read. With ``fused_step`` the norm reads the bf16 store
        and accumulates in fp32 (``vector_norm(..., dtype=float32)``): the same values, not necessarily the same bits as
        the norm of an fp32 copy (the reduction may group the elements differently)."""
        import torch
        import torch.distributed as dist

        if self.fused_step:
            local = torch.linalg.vector_norm(self._shard_store, dtype=torch.float32)
            if not self._avg:  # the store holds the sum over the group
                local = local / self.dp_size
        else:
            local = torch.linalg.vector_norm(self._grad32_store)
        total = local * local
        dist.all_reduce(total, group=self.dp_group)
        return torch.sqrt(total)

    def mark_fused(self, infos: Sequence[_Param]) -> None:
        """``flat_fused_wgrad``: the gradients of ``infos`` are written into their views (``param.main_grad``) by Turbo's ops
        in the backward. The hook then copies nothing for them, ``zero_grad`` tells ``core.grad_ownership`` which views
        it left uncleared and ``_launch_ready`` checks before each reduce-scatter that every one was overwritten. Called
        once at build (``flat_wgrad.wire_fused_wgrad``), after the parameters carry ``main_grad``."""
        from primus_turbo.pytorch.core import grad_ownership

        by_bucket: Dict[int, set] = {}
        for info in infos:
            info.fused = True
            view = info.view
            by_bucket.setdefault(info.bucket, set()).add((view.data_ptr(), view.numel(), view.dtype))
        self._fused_by_bucket = {k: frozenset(v) for k, v in by_bucket.items()}
        self._fused_all = frozenset().union(*self._fused_by_bucket.values()) if by_bucket else frozenset()
        self._ownership = grad_ownership
        self.fused_wgrad = bool(by_bucket)

    # ---------------------------------------------------------------- the optimizer on the master shards
    def master_params(self) -> List[Any]:
        """One fp32 tensor per bucket (the rank's shard of it), the parameters the optimizer steps."""
        return [b.master for b in self.buckets]

    @property
    def grad_is_sum(self) -> bool:
        """The reduce-scatter output is the **sum** over the group (a backend without an averaging reduce, gloo in the
        tests), so the mean is one more division by the group size."""
        return not self._avg

    def attach_optimizer(self, optimizer: Any, post_hook: bool = True) -> None:
        """Run :meth:`post_step` after every ``optimizer.step()`` (the shard cast and the all-gathers). ``post_hook=False``
        for an optimizer that calls :meth:`post_bucket` itself, bucket by bucket (``flat_optim.FlatAdamW``).
        """
        self._opt = optimizer
        if post_hook:
            self._handles.append(
                optimizer.register_step_post_hook(lambda _opt, _args, _kwargs: self.post_step())
            )

    def post_step(self) -> None:
        """Masters -> bf16 shard -> all-gather into the resident buffer, buckets in the order the forward needs them (the
        last bucket holds the first forward parameters). A dropped step (``found_inf``) leaves the masters unchanged: the
        cast and the gather then reproduce the same bf16 values."""
        for b in reversed(self.buckets):
            self.post_bucket(b)

    def chunk(self, b: _Bucket) -> Any:
        """The rank's shard of the bucket's resident buffer: the in-place all-gather's input, and where the fused step
        writes the bf16 weights. A pre-quantized weight bucket has no resident bf16 copy (its planes are packed from the
        fp32 master in :meth:`post_bucket`): the fused step's bf16 output goes to one scratch shared by those buckets
        (written by one bucket's kernel at a time and never read)."""
        if b.param_buf is None:
            if self._pq_scratch is None:
                raise RuntimeError(
                    f"zero1_flat: bucket {b.index} holds a pre-quantized weight, which has no resident bf16 copy, and the "
                    "manager has no scratch for its bf16 shard: the scratch exists only with flat_optimizer: fused "
                    "(the fused step is the one caller that needs it)"
                )
            return self._pq_scratch.narrow(0, 0, b.shard)
        return b.param_buf.narrow(0, self.dp_rank * b.shard, b.shard)

    def settle_bucket(self, b: _Bucket) -> None:
        """Wait for the collectives that still own the bucket's buffers: the reduce-scatter (``shard_buf``) and the last
        all-gather (``param_buf``). Before anything writes either."""
        # ``shard_buf`` is the reduce-scatter output of the backward as well: a reduce-scatter still in flight (a
        # step that is dropped between the backward and the optimizer, a rollback) must have landed before the
        # masters are written over it, or it would land afterwards and the gather would carry gradient bytes
        if b.rs_work is not None:
            b.rs_work.wait()
            b.rs_work = None
        # no forward ran since the last gather: finish it before the buffer is rewritten
        if b.ag_work is not None:
            b.ag_work.wait()
            b.ag_work = None

    def post_bucket(self, b: _Bucket, copy_master: bool = True) -> None:
        """One bucket of :meth:`post_step`: its master shard -> bf16 -> the all-gather into ``param_buf``. Out of place
        (the shard goes through ``shard_buf``) unless the copy-engine gather is attached, then in place: the rank's chunk
        of ``param_buf`` is written and is the input, on the twin group for a selected bucket and on the data-parallel
        group for the others (the same bytes; ``shard_buf`` is only the reduce-scatter output). ``copy_master=False``
        (in place only): the chunk already holds the bf16 weights, the fused step wrote them; only the gather is launched.
        """
        import torch
        import torch.distributed as dist

        self.settle_bucket(b)
        if b.pq is not None:  # a weight sub-bucket: pack the owned rows into the planes and gather the planes
            b.ag_work = self._prequant.pack_and_gather(self, b)
            self.stats["ag"] += 1
            return
        if self._inplace:
            chunk = self.chunk(b)
            if copy_master:
                with torch.no_grad():
                    # fp32 -> bf16, round to nearest even, straight into the resident buffer
                    chunk.copy_(b.master)
            group = self._ag_group[b.index]
            if self._ag_stream is not None and group is not self.dp_group:
                b.ag_work = self._launch_in_side_stream(b.param_buf, chunk, group)
            else:
                b.ag_work = dist.all_gather_into_tensor(b.param_buf, chunk, group=group, async_op=True)
        else:
            if not copy_master:
                raise RuntimeError("post_bucket(copy_master=False) needs the in-place gather")
            b.shard_buf.copy_(b.master)  # fp32 -> bf16, round to nearest even
            b.ag_work = dist.all_gather_into_tensor(
                b.param_buf, b.shard_buf, group=self.dp_group, async_op=True
            )
        self.stats["ag"] += 1

    def _launch_in_side_stream(self, out: Any, chunk: Any, group: Any) -> _SideWork:
        """The all-gather of ``chunk`` into ``out`` on ``group``, launched inside the side stream. The side stream
        first waits for the compute stream (the chunk was just written there); the handle makes the compute stream wait
        for the collective and for the side stream's work up to the launch."""
        import torch.distributed as dist

        return self.launch_in_side_stream(
            lambda: dist.all_gather_into_tensor(out, chunk, group=group, async_op=True)
        )

    def launch_in_side_stream(self, launch: Any) -> _SideWork:
        """``launch()`` (it issues the collective(s) and returns their Work) inside the side stream; the handle makes the
        compute stream wait for the work and for the side stream up to the launch. The pre-quantized weight buckets use it
        for their plane gathers."""
        import torch

        stream = self._ag_stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            work = launch()
            event = torch.cuda.Event()
            event.record(stream)
        return _SideWork(work, event)

    def use_sdma_gather(
        self, group: Any, bucket_ids: Sequence[int], handles: Sequence[Any] = (), stream: Any = None
    ) -> None:
        """Gather the buckets ``bucket_ids`` on ``group`` (the zero-CTA twin of the data-parallel group; their
        ``param_buf`` is rendezvoused symmetric memory) and every bucket in place from now on. Called by
        ``sdma_all_gather.attach_flat``. ``handles`` are the rendezvous handles, kept alive with the buffers. ``stream``
        (a high-priority ``torch.cuda.Stream``) is where the twin-group gathers are launched, ``None`` launches them in
        the current stream: a copy-engine gather launched from the compute stream does not overlap compute that is
        queued behind it, a gather launched from a high-priority side stream does."""
        for i in bucket_ids:
            self._ag_group[i] = group
        self._inplace = True
        self._symm_handles = list(handles)
        self._ag_stream = stream

    def symm_buffers(self, index: int) -> List[Any]:
        """The symmetric-pool buffers of bucket ``index`` that the copy-engine attach rendezvouses: its ``param_buf``, or the
        planes of a pre-quantized weight bucket."""
        b = self.buckets[index]
        return [b.param_buf] if b.pq is None else list(b.pq.planes.values())

    def prepare_export(self) -> None:
        """A collective: before an export reads the weights (``save_pretrained``, ``export_tensors``), refresh the bf16
        weights of the pre-quantized buckets from the masters (they have no resident bf16 copy). A no-op without them. The
        call is the export's own; :meth:`wait_param_sync` stays a stream wait."""
        self.wait_param_sync()
        if self._prequant is not None:
            self._prequant.prepare_export(self)

    def wait_param_sync(self) -> None:
        """Wait for every pending all-gather (the compute stream, not the host); a pre-quantized weight bucket then runs its
        weights' post-gather work."""
        for b in self.buckets:
            if b.ag_work is not None:
                b.ag_work.wait()
                b.ag_work = None
            if b.pq_pending:
                self._prequant.finish(b)

    def sync_params_from_masters(self) -> None:
        """Rebuild the bf16 weights of every rank from the masters (after a checkpoint load). A collective. The
        gradients of a backward that has not been stepped (a rollback) are dropped: the reduce-scatters in flight are
        waited and the per-step state is reset, so the next step starts clean."""
        self.zero_grad()
        self.post_step()
        self.wait_param_sync()
        self._identity_checked = False  # a resume may have replaced parameters: check again at the next step

    def _make_prewait(self, bucket_ids: List[int]):
        def hook(_module, _args):
            for i in bucket_ids:
                b = self.buckets[i]
                if b.ag_work is not None:
                    b.ag_work.wait()
                    b.ag_work = None
                    self.stats["waits"] += 1
                if b.pq_pending:  # a weight bucket: the post-gather work of its weights, after the wait
                    self._prequant.finish(b)

        return hook

    # ---------------------------------------------------------------- checkpoint, layout, debugging
    def layout_signature(self) -> Dict[str, Any]:
        """What a checkpoint must match to be loaded: the data-parallel size, the bucket sizes, the parameters."""
        names = hashlib.sha256()
        for info in self.params:
            names.update(f"{info.name}:{info.numel};".encode())
        signature = {
            "dp_size": self.dp_size,
            "buckets": [b.padded for b in self.buckets],
            "params_sha256": names.hexdigest(),
        }
        if self._prequant is not None:  # the weight sub-buckets lay the parameters out differently
            signature["prequant"] = [b.kind for b in self.buckets]
        return signature

    def state_dict(self, optimizer: Any) -> Dict[str, Any]:
        """This rank's shard of the masters and of the Adam state, as the live tensors (DCP saves them, and loads into
        them in place). Keys carry the data-parallel rank, so every rank writes its own; the optimizer state is created
        first when no step has run yet."""
        ensure_optimizer_state(optimizer)
        shard: Dict[str, Any] = {}
        for b in self.buckets:
            st = optimizer.state[b.master]
            entry = {
                "master": b.master,
                "exp_avg": st["exp_avg"],
                "exp_avg_sq": st["exp_avg_sq"],
                "step": st["step"],
            }
            if "max_exp_avg_sq" in st:
                entry["max_exp_avg_sq"] = st["max_exp_avg_sq"]
            shard[f"b{b.index}"] = entry
        return {f"dp{self.dp_rank}": shard}

    def full_masters(self) -> Dict[str, Any]:
        """Every parameter's fp32 master, gathered over the group (tests and debugging: a collective that allocates)."""
        return self._gather_full("master")

    def full_grads(self) -> Dict[str, Any]:
        """Every parameter's fp32 data-parallel-mean gradient (tests and debugging: a collective that allocates). With
        ``fused_step`` the shard is upcast from the bf16 store."""
        self.finish_grad_sync()
        return self._gather_full("grad32")

    def _gather_full(self, attr: str) -> Dict[str, Any]:
        import torch
        import torch.distributed as dist

        out: Dict[str, Any] = {}
        for b in self.buckets:
            if (
                attr == "grad32" and self.fused_step
            ):  # no fp32 store: the bf16 shard, as the cast would have made it
                shard = b.shard_buf.float()
                if not self._avg:
                    shard.mul_(1.0 / self.dp_size)
            else:
                shard = getattr(b, attr)
            full = torch.empty(b.padded, dtype=torch.float32, device=shard.device)
            dist.all_gather_into_tensor(full, shard.contiguous(), group=self.dp_group)
            for info in b.infos:
                out[info.name] = full[info.offset : info.offset + info.numel].view(info.shape).clone()
        return out

    def describe(self) -> str:
        # bf16 weights (the planes of a pre-quantized weight bucket) + bf16 gradients; per shard element: fp32 master 4 + fp32
        # gradient 4 (not with fused_step) + bf16 scratch 2 + Adam m, v 8
        per_shard = 14 if self.fused_step else 18
        weight_bytes = sum(b.padded * 2 for b in self.buckets if b.pq is None) + sum(
            b.pq.nbytes() for b in self.buckets if b.pq is not None
        )
        bytes_per_rank = (
            weight_bytes
            + sum(b.padded for b in self.buckets) * 2
            + sum(b.shard for b in self.buckets) * per_shard
        )
        store = (
            "(bf16 weights + bf16 gradients + fp32 masters + Adam state; no fp32 gradient shard)"
            if self.fused_step
            else "(bf16 weights + bf16 gradients + fp32 masters + fp32 gradient shard + Adam state)"
        )
        planes = (
            f", {sum(b.pq is not None for b in self.buckets)} pre-quantized weight buckets "
            f"({self._prequant.plane_bytes() / 2**30:.2f} GiB of planes, no resident bf16 copy)"
            if self._prequant is not None
            else ""
        )
        text = (
            f"zero1_flat: {len(self.buckets)} buckets over {len(self.params)} parameters, dp {self.dp_size}, "
            f"{self.n_modules_hooked} forward-wait hooks, about {bytes_per_rank / 2**30:.1f} GiB of flat buffers per rank "
            f"{store}" + planes
        )
        if self._sdma_buckets:
            text += f", copy-engine all-gather on {self._sdma_buckets} buckets"
        if self.fused_step:
            text += ", fused optimizer step (in-place gather)"
        if self.small_grad_bytes:
            small = sum(1 for info in self.params if info.small)
            text += (
                f"; {small} of the {len(self.params)} gradients (under {self.small_grad_bytes} bytes) are copied in "
                "one batch per bucket"
            )
        if self.fused_wgrad:
            fused = sum(1 for info in self.params if info.fused)
            text += (
                f"; {fused} of the {len(self.params)} gradients are written into their views by Turbo's ops "
                "(flat_fused_wgrad: no copy-in for them)"
            )
        return text

    def close(self) -> None:
        """Remove every hook (the parameters stay bf16 views)."""
        for handle in self._handles + self._grad_handles:
            handle.remove()
        self._handles = []
        self._grad_handles = []


def ensure_optimizer_state(optimizer: Any) -> None:
    """Create the AdamW state of every parameter that has none (what ``AdamW.step`` would do on first use), so a
    checkpoint can be loaded into it before the first step and saved after zero steps."""
    import torch

    try:
        from torch.optim.optimizer import _get_scalar_dtype
    except ImportError:  # pragma: no cover - a torch without the helper
        _get_scalar_dtype = None  # noqa: N806
    for group in optimizer.param_groups:
        for p in group["params"]:
            if len(optimizer.state[p]) > 0:
                continue
            state = optimizer.state[p]
            if group.get("capturable") or group.get("fused"):
                dtype = _get_scalar_dtype(is_fused=group.get("fused")) if _get_scalar_dtype else torch.float32
                state["step"] = torch.zeros((), dtype=dtype, device=p.device)
            else:
                dtype = _get_scalar_dtype() if _get_scalar_dtype else torch.float32
                state["step"] = torch.tensor(0.0, dtype=dtype)
            state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            if group.get("amsgrad"):
                state["max_exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)


# --------------------------------------------------------------------------------------------- build hook
def flat_of(model: Any) -> Optional[FlatDataParallel]:
    """The manager a build hook attached to ``model`` (or its PEFT wrapper), else ``None``."""
    return getattr(model, "__dict__", {}).get("_primus_flat")


def _outer_units(base: Any) -> List[Any]:
    """The model's wrap units, each as the outermost module that calls it (an activation-checkpoint wrapper hides the
    block): the forward-pre-hook of the all-gather wait goes on that module, outside the compiled ``forward``.
    """
    units = list(base.fsdp_wrap_units()) if hasattr(base, "fsdp_wrap_units") else []
    wrapper_of = {}
    for module in base.modules():
        inner = getattr(module, "_checkpoint_wrapped_module", None)
        if inner is not None:
            wrapper_of[id(inner)] = module
    return [wrapper_of.get(id(u), u) for u in units]


def apply_flat(
    model: Any,
    pmesh: Any,
    device: Any = None,
    bucket_mb: Optional[float] = None,
    fused_wgrad: Optional[bool] = None,
) -> Any:
    """Turn ``model``'s trainable parameters into bf16 views of flat buckets over the data-parallel group and attach the
    manager as ``model._primus_flat``. The engine builds the optimizer on ``flat.master_params()``. ``fused_wgrad``
    (default: ``primus_diffusion_parallel.flat_fused_wgrad``) hands the weights Turbo's ops can write their views of the
    gradient buffer as ``main_grad`` (:func:`wire_fused_wgrad`)."""
    if device is not None:
        # the views must be made on the final device: a later ``.to`` would copy them away
        model = model.to(device)
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    refuse_grad_free_parameters(base)
    units = _outer_units(base)
    unit_of: Dict[int, Tuple[int, Any]] = {}
    for k, unit in enumerate(units):
        for p in unit.parameters():
            unit_of.setdefault(id(p), (k, unit))
    owner_of: Dict[int, Any] = {}
    for module in base.modules():
        for p in module._parameters.values():
            if p is not None:
                owner_of.setdefault(id(p), module)
    named: List[Tuple[str, Any]] = []
    owners: List[Any] = []
    groups: List[str] = []
    for name, p in base.named_parameters():  # registration order, shared parameters once
        if not (p.requires_grad and p.is_floating_point()):
            continue
        hit = unit_of.get(id(p))
        if hit is not None:
            owners.append(hit[1])
            groups.append(f"unit:{hit[0]}")
        else:
            owners.append(owner_of[id(p)])
            groups.append("module:" + name.split(".")[0])
        named.append((name, p))
    mb = bucket_mb if bucket_mb is not None else bucket_mb_from_options()
    # the pre-quantized weight gather (``mxfp6_prequant_gather``): which weights, checked before anything is allocated
    prequant = _prepare_prequant(base, named, pmesh)
    flat = FlatDataParallel(
        named,
        owners,
        groups,
        pmesh.dp_group,
        pmesh.dp_rank,
        pmesh.dp_size,
        int(mb * 2**20),
        sdma=_prepare_sdma(pmesh),
        fused_step=flat_optimizer_from_options() == "fused",
        prequant=prequant,
    )
    # not an nn.Module child: state_dict and parameters unchanged
    object.__setattr__(model, "_primus_flat", flat)
    flat.watch(base)
    if fused_wgrad if fused_wgrad is not None else fused_wgrad_from_options():
        wire_fused_wgrad(base, flat)
    # One all-gather per bucket: the resident bf16 weights of every rank become the rounded masters (the ranks' shards
    # concatenated), so step 1 does not rely on the initialisation being identical on every rank (``init: default``
    # does not promise it; a rank's local bf16 copy would otherwise be the rounding of its own initial weights). If the
    # initialisations did differ, the model is the mixture the sharded masters hold, the same on every rank. A collective.
    flat.sync_params_from_masters()
    flat.stats.update(rs=0, ag=0, waits=0)  # the counters are for the steps, not for the build gather
    _LOG.info("[diffusers] %s", flat.describe())
    _log_rank_0(flat.describe())
    return model


def wire_fused_wgrad(base: Any, flat: FlatDataParallel) -> int:
    """``flat_fused_wgrad``: the main_grad wiring of :func:`apply_flat`, in ``distributed/flat_wgrad.py``."""
    from primus.backends.diffusion.diffusers.distributed import flat_wgrad

    return flat_wgrad.wire_fused_wgrad(base, flat)


def _prepare_prequant(base: Any, named: Sequence[Tuple[str, Any]], pmesh: Any) -> Optional[Any]:
    """``None`` unless ``primus_diffusion_precision.mxfp6_prequant_gather`` is on; otherwise the ``flat_prequant.FlatPrequant``
    of the model's eligible ``Float6Linear`` weights (refused here, naming the weights that cannot take it).
    """
    from primus.backends.diffusion.diffusers.distributed import flat_prequant

    return flat_prequant.prepare(base, named, pmesh.dp_size)


def _prepare_sdma(pmesh: Any) -> Optional[Any]:
    """``None`` unless ``all_gather_backend: rccl_sdma``. Otherwise the zero-CTA twin of the data-parallel group and the
    symmetric-memory pool the selected buckets' ``param_buf`` are allocated from (``sdma_all_gather.prepare_flat``; a
    collective: every rank reaches it in the same place, before the manager's first allocation)."""
    from primus.backends.diffusion.diffusers.distributed import sdma_all_gather

    if sdma_all_gather.all_gather_backend_from_options() != "rccl_sdma":
        return None
    return sdma_all_gather.prepare_flat(pmesh.dp_group, sdma_all_gather.sdma_modules_from_options())


def _log_rank_0(message: str) -> None:
    """Rank-0 line in the run log (never fails the run)."""
    try:
        from primus.core.utils.module_utils import log_rank_0

        log_rank_0(f"[diffusers] {message}")
    except Exception:  # logging must never fail a build
        _LOG.debug("rank-0 log line not written", exc_info=True)


#: ``(parallelism key, axis)`` of the model-parallel degrees ``zero1_flat`` has not been run with: the buckets and the
#: data-parallel group of the flat optimizer are laid out for plain data parallelism
_MODEL_PARALLEL_AXES = (("tp_size", "tensor"), ("pp_size", "pipeline"), ("ep_size", "expert"))


def refuse_model_parallel(parallelism: Any) -> None:
    """``sharding: zero1_flat`` with tensor, pipeline or expert parallelism (degree > 1) is refused at setup.

    The keys are read by name, like ``sp_size``: they exist only once those parallelism backends are merged, so on a
    base without them this check is inert. The refusal lifts only together with a CPU parity test of the flat buckets
    under that axis."""
    for axis, name in _MODEL_PARALLEL_AXES:
        if int(parallelism.get(axis, 1) or 1) > 1:
            raise ValueError(
                f"primus_diffusion_parallel.sharding: {FLAT} is refused with {name} parallelism (parallelism.{axis} > 1): "
                "the flat buckets and the sharded optimizer are not tested with it; use sharding: zero2 / zero3"
            )


def refuse_grad_free_parameters(base: Any) -> None:
    """``sharding: zero1_flat`` with a model that declares trainable parameters without a gradient is refused at build.

    A model declares them in ``grad_free_prefixes()`` (Qwen-Image: the text stream of its last block, whose output stock
    diffusers drops). Every other sharding leaves such a parameter alone, its ``.grad`` stays ``None``. The flat
    buckets give it a zero gradient (:meth:`FlatDataParallel.finish_grad_sync` zeroes its view), so the optimizer still
    steps it: the decoupled weight decay of AdamW shrinks it every step, a drift the run would not show in its loss.
    Models that declare nothing are unaffected. The refusal lifts once a parameter without a gradient is kept out of the
    buckets and out of the optimizer step."""
    from primus.backends.diffusion.diffusers.export.names import clean_name

    declared = getattr(base, "grad_free_prefixes", None)
    prefixes = tuple(declared()) if callable(declared) else ()
    if not prefixes:
        return
    names = [n for n, p in base.named_parameters() if p.requires_grad and clean_name(n).startswith(prefixes)]
    if names:
        raise ValueError(
            f"primus_diffusion_parallel.sharding: {FLAT} is refused for {type(base).__name__}: {len(names)} of its trainable "
            f"parameters get no gradient (it declares them in grad_free_prefixes(), e.g. {names[0]}). The flat buckets give them "
            "a zero gradient and the optimizer's weight decay moves them every step; use sharding: zero2 / zero3 / zero1 / ddp, "
            "which leave them unchanged"
        )


def validate_flat(dp_replicate: int, cp: int, grad_accum: int = 1) -> None:
    """The composition rules of ``sharding: zero1_flat``, raised at setup. ``grad_accum`` is
    ``training.gradient_accumulation_steps`` (``flat_fused_wgrad`` refuses more than 1)."""
    from primus.backends.diffusion.diffusers.distributed import fsdp
    from primus.backends.diffusion.diffusers.distributed.sdma_all_gather import (
        all_gather_backend_from_options,
        sdma_modules_from_options,
        validate_options,
    )

    key = "primus_diffusion_parallel.sharding"
    # the copy-engine gather takes the flat buckets ``sdma_modules`` selects (checked at the build, when the buckets
    # exist); here the key pair: ``sdma_modules`` needs ``rccl_sdma`` and ``rccl_sdma`` needs ``sdma_modules``
    validate_options(all_gather_backend_from_options(), sdma_modules_from_options())
    # the pre-quantized weight gather is a flat-bucket feature here (``flat_prequant``): its recipe rules are the precision
    # section's, its per-weight rules are checked at the build
    from primus.backends.diffusion.diffusers.distributed import flat_prequant

    flat_prequant.validate_options()
    if dp_replicate > 1:
        raise ValueError(
            f"{key}: {FLAT} is refused with parallelism.dp_replicate > 1 (the whole data-parallel group shards the optimizer)"
        )
    if cp > 1:
        raise ValueError(
            f"{key}: {FLAT} is refused with parallelism.sp_size > 1: the context-parallel gradients are partial sums "
            "and the data-parallel mean would divide by dp x cp, not dp"
        )
    if fsdp.param_dtype_from_options() != "float32":
        raise ValueError(
            f"{key}: {FLAT} keeps fp32 master weights next to bf16 resident weights; primus_diffusion_parallel.param_dtype "
            "must be float32 (the default)"
        )
    reduce_key = "primus_diffusion_parallel.reduce_dtype"
    if options.explicit(reduce_key) and fsdp.reduce_dtype_from_options() != "bfloat16":
        raise ValueError(
            f"{key}: {FLAT} reduce-scatters its bf16 gradient buckets; {reduce_key} must be bfloat16 or unset, not "
            f"{fsdp.reduce_dtype_from_options()}"
        )
    if (options.integer("primus_diffusion_lora.rank", 0) or 0) > 0:
        raise ValueError(
            f"{key}: {FLAT} is refused with LoRA (the adapter is small and the base weights are frozen)"
        )
    bucket_mb_from_options()
    small_grad_bytes_from_options()
    if fused_wgrad_from_options():
        from primus.backends.diffusion.diffusers.distributed import flat_wgrad

        flat_wgrad.validate_setup(grad_accum)
    flat_optimizer_from_options()


class FlatBuildHook:
    name = "zero1_flat"
    order = FLAT_HOOK_ORDER

    def applies(self, model: Any, config: Any) -> bool:
        from primus.backends.diffusion.diffusers.distributed.ddp import (
            sharding_from_options,
        )

        pmesh = get_parallel_mesh()
        applies = pmesh is not None and pmesh.mesh is not None and sharding_from_options() == FLAT
        if not applies and sharding_from_options() == FLAT:
            # The buckets are built only with a device mesh. The FSDP hook leaves the keys this layout reads out of its
            # warning, so with no mesh (a single process) nothing reads them: say so here, as the FSDP hook does for the
            # keys it does not read.
            from primus.backends.diffusion.diffusers.distributed.fsdp import (
                FSDP_KEYS_READ_BY_LAYOUT,
            )

            ignored = [
                k
                for k in FSDP_KEYS_READ_BY_LAYOUT.get(FLAT, ())
                if options.explicit(f"primus_diffusion_parallel.{k}")
            ]
            if ignored:
                _LOG.warning(
                    "primus_diffusion_parallel.%s ignored: %s is not applied (no device mesh, single process)",
                    ", ".join(ignored),
                    FLAT,
                )
        return applies

    def apply(self, model: Any, config: Any) -> Any:
        pmesh = get_parallel_mesh()
        if pmesh.dims.dp_replicate > 1 or pmesh.dims.cp > 1:
            raise ValueError(
                f"{FLAT} needs dp_replicate = 1 and sp_size = 1 (dp_replicate={pmesh.dims.dp_replicate}, "
                f"cp={pmesh.dims.cp})"
            )
        return apply_flat(model, pmesh, device=getattr(config, "device", None))
