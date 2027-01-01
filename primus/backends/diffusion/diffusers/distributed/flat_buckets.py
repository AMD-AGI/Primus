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
  overlap the forward.

Why a manager of our own and not ``DistributedDataParallel`` with a comm hook: DDP owns the bucket layout (and rebuilds
it after the first iteration), does not pad buckets to a multiple of the group size, keeps its bucket buffers private
and has no parameter all-gather; see the design note of the change that added this module.

Rules the code keeps:

* no stream, no ``record_stream``, no allocation per step: every buffer is allocated once at build;
* every collective goes through the data-parallel process group with ``async_op=True``; the compute stream waits with
  ``Work.wait()`` (no host synchronisation);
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
#: every parameter starts at a multiple of this many elements (128 bytes in bf16: the vector width of the GEMM / norm
#: kernels), and a bucket is padded to a multiple of ``dp x PARAM_ALIGN``
PARAM_ALIGN = 64

options.declare("primus_diffusion_parallel", "flat_bucket_size_mb", "flat_small_grad_bytes")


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


# ------------------------------------------------------------------------------------------------- layout plan
@dataclass(frozen=True)
class ParamSpec:
    name: str
    numel: int
    group: str  #: parameters of one wrap unit (or one top-level module) share a group and stay in one bucket


@dataclass
class BucketPlan:
    index: int  #: 0 holds the last forward parameters (ready first in backward)
    members: List[Tuple[str, int, int]]  #: ``(name, offset, numel)`` in forward order
    used: int  #: elements covered by the members (with the per-parameter alignment)
    padded: int  #: ``used`` rounded up to a multiple of ``dp x PARAM_ALIGN``
    shard: int  #: ``padded / dp``: the elements one rank owns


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
    __slots__ = ("name", "param", "bucket", "offset", "numel", "shape", "view", "has_grad", "small")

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


class _Bucket:
    __slots__ = (
        "index", "padded", "shard", "infos", "param_buf", "grad_buf", "shard_buf", "master", "grad32",
        "seen", "ready", "rs_work", "ag_work", "copy_dst", "copy_src", "add_dst", "add_src",
    )  # fmt: skip


class FlatDataParallel:
    """Owns the flat layout, the gradient hooks, the collectives and the master shards of one model.

    ``named_params`` are ``(name, Parameter)`` in forward order; ``owners[i]`` is the module whose forward first needs
    parameter ``i`` (the forward-pre-hook that waits for its bucket goes there); ``groups[i]`` keys the bucket packing
    (:class:`ParamSpec`). The parameters are fp32 (or bf16) on entry; they become bf16 views of the bucket buffers and
    keep their module tree, names and ``requires_grad``.
    """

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
        self._opt: Optional[Any] = None
        #: the gradients under this many bytes are copied into their views in one batch per bucket (0 = each on its own)
        self.small_grad_bytes = (
            small_grad_bytes_from_options() if small_grad_bytes is None else int(small_grad_bytes)
        )
        if self.small_grad_bytes < 0:
            raise ValueError(f"small_grad_bytes must be >= 0, got {self.small_grad_bytes}")
        # NCCL / RCCL average in the collective; the other backends sum and the cast below scales by 1/dp
        self._avg = "nccl" in str(dist.get_backend(dp_group)).lower()
        self._op = dist.ReduceOp.AVG if self._avg else dist.ReduceOp.SUM
        bf16, fp32 = torch.bfloat16, torch.float32
        device = named_params[0][1].device
        for name, p in named_params:
            if p.dtype not in (fp32, bf16):
                raise ValueError(f"zero1_flat: parameter {name} is {p.dtype}; fp32 or bf16 is required")
            if p.device != device:
                raise ValueError(f"zero1_flat: parameter {name} is on {p.device}, expected {device}")

        by_name = dict(named_params)
        specs = [ParamSpec(n, p.numel(), g) for (n, p), g in zip(named_params, groups)]
        plans = plan_buckets(specs, self.dp_size, max(1, int(bucket_cap_bytes) // 2))
        total_shard = sum(pl.shard for pl in plans)
        # whole-shard storages: the buckets' shard views are slices of them, so the casts, the norm and the
        # checkpoint touch one flat tensor each
        self._master_store = torch.zeros(total_shard, dtype=fp32, device=device)
        self._grad32_store = torch.zeros(total_shard, dtype=fp32, device=device)
        self._shard_store = torch.zeros(total_shard, dtype=bf16, device=device)

        self.buckets: List[_Bucket] = []
        self.params: List[_Param] = []
        owner_buckets: Dict[int, Tuple[Any, set]] = {}
        owner_of = {name: owner for (name, _p), owner in zip(named_params, owners)}
        shard_at = 0
        for plan in plans:
            b = _Bucket()
            b.index, b.padded, b.shard = plan.index, plan.padded, plan.shard
            b.param_buf = torch.zeros(plan.padded, dtype=bf16, device=device)
            b.grad_buf = torch.zeros(plan.padded, dtype=bf16, device=device)
            b.master = self._master_store[shard_at : shard_at + plan.shard]
            b.grad32 = self._grad32_store[shard_at : shard_at + plan.shard]
            b.shard_buf = self._shard_store[shard_at : shard_at + plan.shard]
            b.infos, b.seen, b.ready, b.rs_work, b.ag_work = [], 0, False, None, None
            #: the held gradients of this step: ``copy_*`` first reach their view (copied), ``add_*`` accumulate (added)
            b.copy_dst, b.copy_src, b.add_dst, b.add_src = [], [], [], []
            shard_at += plan.shard
            lo_shard = self.dp_rank * plan.shard
            hi_shard = lo_shard + plan.shard
            for name, offset, numel in plan.members:
                p = by_name[name]
                # the fp32 values: masters are taken from these, not from rounded ones
                flat = p.detach().reshape(-1)
                b.param_buf[offset : offset + numel].copy_(flat)  # round to nearest even
                lo, hi = max(offset, lo_shard), min(offset + numel, hi_shard)
                if lo < hi:
                    b.master[lo - lo_shard : hi - lo_shard].copy_(flat[lo - offset : hi - offset])
                shape = tuple(p.shape)
                p.data = b.param_buf[offset : offset + numel].view(shape)
                info = _Param(
                    name, p, plan.index, offset, numel, shape, b.grad_buf[offset : offset + numel].view(shape)
                )
                info.small = numel * b.grad_buf.element_size() < self.small_grad_bytes
                b.infos.append(info)
                self.params.append(info)
                self._handles.append(p.register_post_accumulate_grad_hook(self._make_grad_hook(info, b)))
                entry = owner_buckets.setdefault(id(owner_of[name]), (owner_of[name], set()))
                entry[1].add(plan.index)
                del flat
            b.master.grad = b.grad32  # the optimizer reads the fp32 shard gradient from here
            self.buckets.append(b)
        for module, bucket_ids in owner_buckets.values():
            # prepend: the wait runs before any pre-hook registered earlier (quantizing or gathering hooks read the
            # weights in a forward-pre-hook of their own)
            self._handles.append(
                module.register_forward_pre_hook(self._make_prewait(sorted(bucket_ids)), prepend=True)
            )
        self.n_modules_hooked = len(owner_buckets)

    # ---------------------------------------------------------------- backward: gradient copy-in, reduce-scatter
    def _make_grad_hook(self, info: _Param, bucket: _Bucket):
        def hook(param):
            grad = param.grad
            if grad is None:
                return
            if info.small and self._sync:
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
            if b.ag_work is not None:  # the shard buffer is the all-gather input until it has been waited
                b.ag_work.wait()
                b.ag_work = None
            b.rs_work = dist.reduce_scatter_tensor(
                b.shard_buf, b.grad_buf, op=self._op, group=self.dp_group, async_op=True
            )
            self.stats["rs"] += 1

    @contextlib.contextmanager
    def no_sync(self):
        """Gradient accumulation: skip the reduce-scatter (the bf16 bucket accumulates); the last micro-batch reduces."""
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
        for info in self.params:
            info.has_grad = False
            info.param.grad = None

    def finish_grad_sync(self) -> None:
        """End of backward: complete the reduce-scatters and expose the fp32 shard gradients (``master.grad``), already
        averaged over the data-parallel group. Idempotent within a step."""
        if self._synced:
            return
        missing = [info for info in self.params if not info.has_grad]
        for info in missing:  # a parameter that got no gradient: its view holds last step's values
            info.view.zero_()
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
        self._grad32_store.copy_(self._shard_store)  # bf16 -> fp32, one kernel over the whole local shard
        if not self._avg:
            self._grad32_store.mul_(1.0 / self.dp_size)
        for b in self.buckets:
            # re-attached: an optimizer ``zero_grad(set_to_none=True)`` may have cleared it
            b.master.grad = b.grad32
        self._synced = True

    def global_grad_norm(self):
        """The 2-norm of the data-parallel-mean gradient: the local sum of squares of this rank's fp32 shard (padding is
        zero) and one scalar all-reduce. A device scalar: no host read."""
        import torch
        import torch.distributed as dist

        local = torch.linalg.vector_norm(self._grad32_store)
        total = local * local
        dist.all_reduce(total, group=self.dp_group)
        return torch.sqrt(total)

    # ---------------------------------------------------------------- the optimizer on the master shards
    def master_params(self) -> List[Any]:
        """One fp32 tensor per bucket (the rank's shard of it), the parameters the optimizer steps."""
        return [b.master for b in self.buckets]

    def attach_optimizer(self, optimizer: Any) -> None:
        """Run :meth:`post_step` after every ``optimizer.step()`` (the shard cast and the all-gathers)."""
        self._opt = optimizer
        self._handles.append(optimizer.register_step_post_hook(lambda _opt, _args, _kwargs: self.post_step()))

    def post_step(self) -> None:
        """Masters -> bf16 shard -> all-gather into the resident buffer, buckets in the order the forward needs them (the
        last bucket holds the first forward parameters). A dropped step (``found_inf``) leaves the masters unchanged: the
        cast and the gather then reproduce the same bf16 values."""
        import torch.distributed as dist

        for b in reversed(self.buckets):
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
            b.shard_buf.copy_(b.master)  # fp32 -> bf16, round to nearest even
            b.ag_work = dist.all_gather_into_tensor(
                b.param_buf, b.shard_buf, group=self.dp_group, async_op=True
            )
            self.stats["ag"] += 1

    def wait_param_sync(self) -> None:
        """Wait for every pending all-gather (the compute stream, not the host)."""
        for b in self.buckets:
            if b.ag_work is not None:
                b.ag_work.wait()
                b.ag_work = None

    def sync_params_from_masters(self) -> None:
        """Rebuild the bf16 weights of every rank from the masters (after a checkpoint load). A collective. The
        gradients of a backward that has not been stepped (a rollback) are dropped: the reduce-scatters in flight are
        waited and the per-step state is reset, so the next step starts clean."""
        self.zero_grad()
        self.post_step()
        self.wait_param_sync()

    def _make_prewait(self, bucket_ids: List[int]):
        def hook(_module, _args):
            for i in bucket_ids:
                b = self.buckets[i]
                if b.ag_work is not None:
                    b.ag_work.wait()
                    b.ag_work = None
                    self.stats["waits"] += 1

        return hook

    # ---------------------------------------------------------------- checkpoint, layout, debugging
    def layout_signature(self) -> Dict[str, Any]:
        """What a checkpoint must match to be loaded: the data-parallel size, the bucket sizes, the parameters."""
        names = hashlib.sha256()
        for info in self.params:
            names.update(f"{info.name}:{info.numel};".encode())
        return {
            "dp_size": self.dp_size,
            "buckets": [b.padded for b in self.buckets],
            "params_sha256": names.hexdigest(),
        }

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
        """Every parameter's fp32 data-parallel-mean gradient (tests and debugging: a collective that allocates)."""
        self.finish_grad_sync()
        return self._gather_full("grad32")

    def _gather_full(self, attr: str) -> Dict[str, Any]:
        import torch
        import torch.distributed as dist

        out: Dict[str, Any] = {}
        for b in self.buckets:
            full = torch.empty(b.padded, dtype=torch.float32, device=getattr(b, attr).device)
            dist.all_gather_into_tensor(full, getattr(b, attr).contiguous(), group=self.dp_group)
            for info in b.infos:
                out[info.name] = full[info.offset : info.offset + info.numel].view(info.shape).clone()
        return out

    def describe(self) -> str:
        # bf16 weights + bf16 gradients; per shard element: fp32 master 4 + fp32 gradient 4 + bf16 scratch 2 + Adam m, v 8
        bytes_per_rank = sum(b.padded for b in self.buckets) * 2 * 2 + sum(b.shard for b in self.buckets) * 18
        text = (
            f"zero1_flat: {len(self.buckets)} buckets over {len(self.params)} parameters, dp {self.dp_size}, "
            f"{self.n_modules_hooked} forward-wait hooks, about {bytes_per_rank / 2**30:.1f} GiB of flat buffers per rank "
            "(bf16 weights + bf16 gradients + fp32 masters + fp32 gradient shard + Adam state)"
        )
        if self.small_grad_bytes:
            small = sum(1 for info in self.params if info.small)
            text += (
                f"; {small} of the {len(self.params)} gradients (under {self.small_grad_bytes} bytes) are copied in "
                "one batch per bucket"
            )
        return text

    def close(self) -> None:
        """Remove every hook (the parameters stay bf16 views)."""
        for handle in self._handles:
            handle.remove()
        self._handles = []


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


def apply_flat(model: Any, pmesh: Any, device: Any = None, bucket_mb: Optional[float] = None) -> Any:
    """Turn ``model``'s trainable parameters into bf16 views of flat buckets over the data-parallel group and attach the
    manager as ``model._primus_flat``. The engine builds the optimizer on ``flat.master_params()``."""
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
    flat = FlatDataParallel(
        named,
        owners,
        groups,
        pmesh.dp_group,
        pmesh.dp_rank,
        pmesh.dp_size,
        int(mb * 2**20),
    )
    # not an nn.Module child: state_dict and parameters unchanged
    object.__setattr__(model, "_primus_flat", flat)
    # One all-gather per bucket: the resident bf16 weights of every rank become the rounded masters (the ranks' shards
    # concatenated), so step 1 does not rely on the initialisation being identical on every rank (``init: default``
    # does not promise it; a rank's local bf16 copy would otherwise be the rounding of its own initial weights). If the
    # initialisations did differ, the model is the mixture the sharded masters hold, the same on every rank. A collective.
    flat.sync_params_from_masters()
    flat.stats.update(rs=0, ag=0, waits=0)  # the counters are for the steps, not for the build gather
    _LOG.info("[diffusers] %s", flat.describe())
    _log_rank_0(flat.describe())
    return model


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


def validate_flat(dp_replicate: int, cp: int) -> None:
    """The composition rules of ``sharding: zero1_flat``, raised at setup."""
    from primus.backends.diffusion.diffusers.distributed import fsdp
    from primus.backends.diffusion.diffusers.distributed.sdma_all_gather import (
        BACKEND_KEY,
        all_gather_backend_from_options,
    )

    key = "primus_diffusion_parallel.sharding"
    if all_gather_backend_from_options() != "nccl":
        raise ValueError(
            f"{key}: {FLAT} gathers its own flat buffers, so {BACKEND_KEY} has nothing to replace in this version; "
            "remove it or use sharding: zero2 / zero3"
        )
    prequant_key = "primus_diffusion_precision.mxfp6_prequant_gather"
    if options.flag(prequant_key, False):
        raise ValueError(
            f"{key}: {FLAT} gathers its own flat bf16 buffers, so {prequant_key} (it packs each rank's FSDP2 shard and "
            "gathers the packs) has nothing to attach to in this version; remove it or use sharding: zero2 / zero3"
        )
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
