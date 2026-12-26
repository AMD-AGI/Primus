###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Gather the expert weights in the 8-bit form the expert kernels read.

By default every rank of an expert data-parallel group all-gathers each expert bucket in
BFloat16 and reads the gathered bytes once, to quantize them to FP8 E4M3 (tensorwise) in
the first micro-batch's forward. With ``expert_fp8_param_gather`` each rank quantizes its
own shard right after the optimizer step and the all-gather moves uint8.

For FINITE weights the cache and its scale are bit-identical to quantize-after-gather. That
rests on five conditions, kept here:

1. the shard is quantized from the bucket's BFloat16 buffer after the optimizer's copy-back
   (the values the BFloat16 gather would deliver), never from the FP32 master;
2. the absolute maximum of every expert weight tensor is reduced over the expert
   data-parallel group (one float32 MAX all-reduce a step and model chunk) BEFORE any rank
   quantizes;
3. the group maximum enters the quantize kernel as its "magnitude partials" input, so the
   scale and its reciprocal come from the kernel's own two float32 divisions;
4. the local maximum is exact on the BFloat16 values (see ``local_abs_max_and_flag``);
5. the gathered bytes are unpadded and are placed into the padded layout the consuming op
   expects afterwards; pad positions are zero and never enter the maximum.

Non-finite weights. The whole-tensor quantize's result with a NaN present depends on which
of the kernel's threads met it, so no rule on shards reproduces it. Each rank therefore also
reduces a flag (its range holds a NaN or an infinity) in the same all-reduce; when any rank
of the group raised it, that step's gather is the BFloat16 one and the cache is built by the
whole-tensor quantize, as with the option off, with a warning.

Host and device. The maxima are taken on the device without a magnitude copy and nothing
after the optimizer step waits for the device. The one value the host reads per step and
model chunk is the reduced non-finite flag, when it dispatches the step's first expert
gather: that gather needs the all-reduce's result on the device in any case.

Releasing the uint8 buffers (``expert_fp8_gather_release_u8``). Each bucket's uint8 buffer is
read last when the step's first micro-batch places the gathered bytes into the layers' padded
caches; the caches are copies. With the option on, a bucket group's uint8 buffers lose their
storage (``untyped_storage().resize_(0)``) once every tensor of the group has built its cache
from them, and also when the step's expert gather is the BFloat16 one (no cache is built from
them then), and get it back (``_grow``) before the next optimizer step quantizes the rank's
shard into them. A uint8 gather is dispatched only after that quantize (``fresh``), so every
path that reads the buffer (the placement, the self-check, the forced gather that finishes a
pending uint8 gather) finds it allocated. The buffers stay allocated for the rest of the step
when a forced gather finishes a pending uint8 gather (its caches are then the whole-tensor
quantize's), when a tensor of the group does not build its cache from them, and for a group
taken off the 8-bit gather. The bytes that no tensor covers (bucket padding) are not re-zeroed:
they are gathered but never read. Nothing of the arithmetic changes.

The BFloat16 buffer stays allocated. With the option on, the other ranks' parts of it are
stale between forced synchronous gathers; every path that disables the forward pre-hooks
(evaluation, checkpointing, weight hashes, shutdown) forces a BFloat16 gather, as with the
option off.

Nothing in this module runs unless the patch in
``patches/parallelism/expert_fp8_gather_patches.py`` installed it, and its wrappers pass
straight through while ``STATE.enabled`` is false.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

from primus.core.utils.bit_compare import first_difference
from primus.core.utils.module_utils import log_rank_all, warning_rank_all

TAG = "[expert-fp8-gather]"

# Row length of the 2-D view a shard range is quantized through. A flat range handed to the
# kernel as one row of ~1e8 elements would run in a single block; rows of 2048 BFloat16
# (4096 bytes) keep every lane busy. The cast is elementwise, so the row length does not
# change a byte (checked by the self-check mode on the device).
QUANT_ROW = 2048


# ---------------------------------------------------------------------------
# Arithmetic (no Megatron, no device): unit-tested on CPU.
# ---------------------------------------------------------------------------
def local_abs_max_and_flag(flat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Absolute maximum of a 1-D range and whether the range holds a non-finite value, both
    0-dim float32 tensors left on the device (the flag is 1.0 or 0.0).

    One reduction over the range: no magnitude copy, and no value is asked of the device (the
    host does not wait). The widening of a 16-bit float to float32 is exact and a maximum is
    exact and order-independent, so for finite values this equals the kernel's first launch.
    An empty range gives 0, the kernel's accumulator start. The reduction returns NaN when the
    range holds a NaN and infinity when it holds one: either raises the flag, and the maximum
    returned beside a NaN is 0 (it is not used: a raised flag sends the step to the BFloat16
    gather).
    """
    if flat.numel() == 0:
        zero = torch.zeros((), dtype=torch.float32, device=flat.device)
        return zero, zero.clone()
    amax = torch.linalg.vector_norm(flat, ord=float("inf")).to(torch.float32)
    flag = (~torch.isfinite(amax)).to(torch.float32)
    return torch.nan_to_num(amax, nan=0.0, posinf=float("inf")), flag


def local_abs_max(flat: torch.Tensor) -> torch.Tensor:
    """The maximum of ``local_abs_max_and_flag`` alone."""
    return local_abs_max_and_flag(flat)[0]


def shard_ranges(
    param_ranges: List[Tuple[int, int]], shard_start: int, shard_end: int
) -> List[Tuple[int, int]]:
    """Intersect each parameter's bucket-local [start, end) with the rank's shard.

    Returns one (lo, hi) per parameter; lo == hi when the rank holds none of it.
    """
    out = []
    for start, end in param_ranges:
        lo = max(start, shard_start)
        hi = min(end, shard_end)
        if hi < lo:
            lo = hi = start
        out.append((lo, hi))
    return out


def _turbo_quantize(x: torch.Tensor, amax_partials: torch.Tensor):
    """The device quantize, with the group maximum as the kernel's magnitude partials."""
    from primus_turbo.pytorch.core.low_precision import float8_e4m3
    from primus_turbo.pytorch.kernels.quantization.quantization_impl import (
        quantize_fp8_tensorwise_pad_impl,
    )

    # float8_e4m3 is the dtype the weight cache is quantized to (the dest_dtype of prepare_weights).
    return quantize_fp8_tensorwise_pad_impl(
        x, float8_e4m3, pad_n=False, k_align=1, amax_partials=amax_partials
    )


# Tests replace this with a CPU reference of the kernel's arithmetic.
quantize_with_partials = _turbo_quantize


def scale_inv_from_group_max(group_max: torch.Tensor) -> torch.Tensor:
    """``scale_inv`` as the kernel computes it from the partials (condition 3), for a rank
    that holds no element of a tensor: the kernel's scale launch on a 16-element dummy gives
    it the reciprocal the ranks that quantize a part of the tensor get from their own call.
    """
    dummy = _DUMMY.get(group_max.device)
    if dummy is None:
        dummy = _DUMMY[group_max.device] = torch.zeros(16, dtype=torch.bfloat16, device=group_max.device)
    _, scale_inv = quantize_with_partials(dummy, group_max.reshape(1).contiguous())
    return scale_inv


_DUMMY: Dict[object, torch.Tensor] = {}


def quantize_range_into(
    flat: torch.Tensor, group_max: torch.Tensor, out_u8: torch.Tensor
) -> Optional[torch.Tensor]:
    """Quantize a 1-D BFloat16 range with the group maximum into ``out_u8`` (same length).

    Returns the ``scale_inv`` the kernel computed from the partials (a function of the
    partials alone, whatever the range), or None for an empty range, which launches nothing.
    """
    n = flat.numel()
    assert out_u8.numel() == n and out_u8.dtype == torch.uint8
    if n == 0:
        return None
    partials = group_max.reshape(1).contiguous()
    body = (n // QUANT_ROW) * QUANT_ROW
    scale_inv = None
    if body:
        q, scale_inv = quantize_with_partials(flat[:body].view(-1, QUANT_ROW), partials)
        out_u8[:body].copy_(q.reshape(-1).view(torch.uint8))
    if body < n:
        q, tail_scale_inv = quantize_with_partials(flat[body:], partials)
        out_u8[body:].copy_(q.reshape(-1).view(torch.uint8))
        if scale_inv is None:
            scale_inv = tail_scale_inv
    return scale_inv


def place_padded(u8_param: torch.Tensor, shape, pad_last: int, pad_penultimate: int) -> torch.Tensor:
    """Unpadded gathered bytes of one [G, N, K] tensor -> uint8 [G, Np, Kp], pads zero."""
    g, n, k = shape
    kp = -(-k // pad_last) * pad_last if pad_last and pad_last > 1 else k
    np_ = -(-n // pad_penultimate) * pad_penultimate if pad_penultimate and pad_penultimate > 1 else n
    out = torch.empty((g, np_, kp), dtype=torch.uint8, device=u8_param.device)
    out[:, :n, :k].copy_(u8_param.view(g, n, k))
    if kp > k:
        out[:, :, k:].zero_()
    if np_ > n:
        out[:, n:, :k].zero_()
    return out


def _as_bytes(t: torch.Tensor) -> torch.Tensor:
    """The tensor's bytes, flat (a 0-dim tensor's too)."""
    return t.contiguous().view(torch.uint8).reshape(-1) if t.dim() else t.reshape(1).view(torch.uint8)


def read_flag(flag: torch.Tensor) -> bool:
    """The host's one read per step and model chunk (tests count the calls)."""
    return bool(flag.item() > 0)


def _primus_turbo_extension():
    from primus.backends.megatron.core.extensions import primus_turbo as ext

    return ext


# Tests replace this with stand-ins for Primus's grouped linear and weight cache.
get_ext = _primus_turbo_extension


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
@dataclass
class _Entry:
    name: str
    param: torch.nn.Parameter
    module: torch.nn.Module
    bucket_plan: "_BucketPlan"
    start: int  # bucket-local range of the whole tensor
    end: int
    lo: int  # this rank's part of it (lo == hi: none)
    hi: int
    scale_inv: Optional[torch.Tensor] = None
    valid: bool = False  # this step's uint8 gather for the tensor has completed
    used: bool = False


@dataclass
class _BucketPlan:
    bucket: object
    group: object  # the bucket group the bucket belongs to
    u8: torch.Tensor  # the bucket's uint8 buffer (padded bucket size, as param_data)
    u8_shard: torch.Tensor  # this rank's shard of it (a view)
    entries: List[_Entry] = field(default_factory=list)


@dataclass
class _Chunk:
    """One model chunk's expert bucket groups that gather in 8 bits, and what is the same for
    all of them: the process group and the flat list of their tensors (fixed after set-up)."""

    process_group: object
    groups: List[object]
    entries: List[_Entry]
    nonfinite: Optional[torch.Tensor] = None  # the reduced flag of the latest optimizer step, on the device
    nonfinite_step: int = 0  # the step for which the host has read it
    nonfinite_host: bool = False


@dataclass
class _GroupState:
    plans: List[_BucketPlan]
    chunk: Optional[_Chunk] = None
    fresh: bool = False  # the shard was quantized after the latest optimizer step
    inflight_u8: bool = False  # the pending / last non-forced gather was the uint8 one
    with_bf16: bool = False  # ... and the BFloat16 gather was issued beside it (self-check)


class _State:
    def __init__(self):
        self.reset()

    def reset(self, enabled: bool = False, check_steps: int = 0, release_u8: bool = False) -> None:
        """Forget every model (a new training in the same process starts clean)."""
        self.enabled = enabled
        self.check_steps = check_steps
        self.release_u8 = release_u8  # free the uint8 buffers between the cache build and the next step
        self.u8_step = 0  # the latest step whose expert gather was the 8-bit one
        self.u8_step_checked = False  # ... and whether the self-check covers that step
        self.u8_steps_checked = 0  # how many steps' 8-bit gathers the self-check has covered
        self.step = 1  # 1-based index of the training step whose forward comes next
        self.setup_done = False
        self.by_module: Dict[int, _Entry] = {}
        self.current: Optional[_Entry] = None
        self.rank = -1
        self.owner: Optional[int] = None  # id of the distributed optimizer that owns the expert buffers
        self.chunks: List[_Chunk] = []
        self.fallback_groups = 0

    def begin_u8_gather(self) -> None:
        """An 8-bit gather is being dispatched for the step in progress. The step's first one
        decides whether the self-check covers the step: it covers the first ``check_steps``
        steps whose gather IS 8-bit. A step that takes the BFloat16 gather instead (the first
        step, a non-finite weight, a forced gather) has nothing to compare and uses up none."""
        if self.u8_step != self.step:
            self.u8_step = self.step
            self.u8_step_checked = self.u8_steps_checked < self.check_steps
            if self.u8_step_checked:
                self.u8_steps_checked += 1

    def checking(self) -> bool:
        """Whether the self-check covers the step in progress (see ``begin_u8_gather``)."""
        return self.u8_step_checked and self.u8_step == self.step


STATE = _State()


# ---------------------------------------------------------------------------
# Set-up (the first optimizer step after which the 8-bit gather can run)
# ---------------------------------------------------------------------------
def _plans_of(group, owners, shard_buffer) -> Optional[List[_BucketPlan]]:
    """The group's buckets as 8-bit plans, or None when the group cannot gather in 8 bits."""
    size = group.intra_distributed_optimizer_instance_size
    rank = group.intra_distributed_optimizer_instance_rank
    if not group.buckets:
        return None
    plans = []
    for bucket in group.buckets:
        data = bucket.param_data
        if (
            data is None
            or data.dim() != 1
            or data.dtype != torch.bfloat16
            or not data.is_contiguous()
            or data.numel() % size != 0
            or any(id(p) not in owners for p in bucket.params_list)
        ):
            return None
        u8 = torch.zeros(data.numel(), dtype=torch.uint8, device=data.device)
        plan = _BucketPlan(bucket=bucket, group=group, u8=u8, u8_shard=shard_buffer(u8, size)[rank])
        shard = data.numel() // size
        s0, s1 = rank * shard, (rank + 1) * shard
        ranges = [bucket.param_to_index[p] for p in bucket.params_list]
        for param, (start, end), (lo, hi) in zip(bucket.params_list, ranges, shard_ranges(ranges, s0, s1)):
            module, name = owners[id(param)]
            plan.entries.append(_Entry(name, param, module, plan, start, end, lo, hi))
        plans.append(plan)
    return plans


def _agree(process_group, candidates, device) -> List[bool]:
    """Whether each expert bucket group gathers in 8 bits, agreed over the expert
    data-parallel group: yes only if every rank of the group says yes. One MAX all-reduce at
    set-up of [yes..., no...]; a group some ranks accept and others refuse is refused by all
    (ranks that dispatched different gathers would wait for each other for ever)."""
    yes = torch.tensor([1.0 if plans is not None else 0.0 for _, plans in candidates], device=device)
    votes = torch.cat([yes, 1.0 - yes])
    torch.distributed.all_reduce(votes, op=torch.distributed.ReduceOp.MAX, group=process_group)
    votes = votes.tolist()
    n = len(candidates)
    agreed = []
    for i in range(n):
        any_yes, any_no = votes[i] > 0, votes[n + i] > 0
        if any_yes and any_no:
            warning_rank_all(
                f"{TAG} rank={STATE.rank}: the ranks of an expert data-parallel group disagree on whether "
                f"expert bucket group {i} can gather in 8 bits; it stays on the BFloat16 gather on all of them."
            )
        agreed.append(not any_no)
    return agreed


def _setup(optimizer) -> None:
    from megatron.core.distributed.param_and_grad_buffer import shard_buffer

    ext = get_ext()
    st = STATE
    st.rank = torch.distributed.get_rank()
    total_buckets = 0
    expert_groups = 0
    for model_chunk in optimizer.model_chunks:
        owners = {}
        for mod_name, module in model_chunk.module.named_modules():
            if isinstance(module, ext.PrimusTurboGroupedLinear) and isinstance(
                getattr(module, "weights", None), torch.nn.Parameter
            ):
                owners[id(module.weights)] = (module, f"{mod_name}.weights")
        candidates = [
            (group, _plans_of(group, owners, shard_buffer))
            for group in getattr(model_chunk, "expert_parallel_bucket_groups", [])
        ]
        expert_groups += len(candidates)
        devices = [g.buckets[0].param_data.device for g, _ in candidates if g.buckets]
        if not devices:
            st.fallback_groups += len(candidates)
            continue
        process_group = candidates[0][0].intra_distributed_optimizer_instance_group
        agreed = _agree(process_group, candidates, devices[0])
        chunk = _Chunk(process_group=process_group, groups=[], entries=[])
        for (group, plans), ok in zip(candidates, agreed):
            if not ok:
                st.fallback_groups += 1
                continue
            for plan in plans:
                for entry in plan.entries:
                    st.by_module[id(entry.module)] = entry
                    chunk.entries.append(entry)
            group._primus_fp8_gather = _GroupState(plans=plans, chunk=chunk)
            chunk.groups.append(group)
            total_buckets += len(plans)
        if chunk.groups:
            st.chunks.append(chunk)
    st.setup_done = True
    n_groups = sum(len(c.groups) for c in st.chunks)
    u8_bytes = sum(p.u8.numel() for c in st.chunks for g in c.groups for p in g._primus_fp8_gather.plans)
    log_rank_all(
        f"{TAG} setup rank={st.rank} expert_bucket_groups_8bit={n_groups} buckets={total_buckets} "
        f"tensors={len(st.by_module)} fallback_bf16_groups={st.fallback_groups} "
        f"u8_buffer_bytes={u8_bytes} check_steps={st.check_steps}"
    )
    if expert_groups and not n_groups:
        raise RuntimeError(
            f"{TAG} expert_fp8_param_gather is on but none of this rank's {expert_groups} expert bucket "
            "group(s) can gather in 8 bits: a group qualifies when all its buckets are contiguous BFloat16 "
            "buffers that hold only Primus-Turbo grouped expert weights, on every rank of its expert "
            "data-parallel group. Turn the option off for this model."
        )
    if st.fallback_groups:
        warning_rank_all(
            f"{TAG} rank={st.rank}: {st.fallback_groups} of {expert_groups} expert bucket group(s) stay on the "
            "BFloat16 gather (they hold something other than Primus-Turbo grouped expert weights)."
        )


def _grow(plans: List[_BucketPlan]) -> None:
    """Give released uint8 buffers their storage back (contents undefined until written)."""
    for plan in plans:
        storage = plan.u8.untyped_storage()
        if storage.nbytes() != plan.u8.numel():
            storage.resize_(plan.u8.numel())


def _release(plans: List[_BucketPlan]) -> None:
    for plan in plans:
        plan.u8.untyped_storage().resize_(0)


def _release_if_all_built(group) -> None:
    """Free the group's uint8 buffers once every tensor of the group has built its cache from
    them in this step (``expert_fp8_gather_release_u8``)."""
    gs: Optional[_GroupState] = group.__dict__.get("_primus_fp8_gather")
    if gs is None or gs.inflight_u8:
        return
    if all(e.used for plan in gs.plans for e in plan.entries):
        _release(gs.plans)


def _drop_group(group, why: str) -> None:
    """Take a bucket group off the 8-bit gather for the rest of the run."""
    st = STATE
    gs: Optional[_GroupState] = group.__dict__.pop("_primus_fp8_gather", None)
    if gs is None:
        return
    dropped = {id(e) for plan in gs.plans for e in plan.entries}
    for plan in gs.plans:
        for e in plan.entries:
            e.valid = False
            st.by_module.pop(id(e.module), None)
    chunk = gs.chunk
    chunk.groups = [g for g in chunk.groups if g is not group]
    chunk.entries = [e for e in chunk.entries if id(e) not in dropped]
    if not chunk.groups:
        st.chunks = [c for c in st.chunks if c is not chunk]
    st.fallback_groups += 1
    warning_rank_all(
        f"{TAG} rank={st.rank} step={st.step}: an expert bucket group goes back to the BFloat16 gather: {why}"
    )


# ---------------------------------------------------------------------------
# After the optimizer step: local maxima and flags, the MAX all-reduce, the shard quantize.
# ---------------------------------------------------------------------------
@torch.no_grad()
def after_optimizer_step(optimizer) -> None:
    """Everything here is issued to the device and returns: the host waits for nothing (the
    all-reduce orders the streams; it does not hold the host)."""
    st = STATE
    if not st.setup_done:
        _setup(optimizer)
    for chunk in st.chunks:
        entries = chunk.entries
        pairs = [local_abs_max_and_flag(e.bucket_plan.bucket.param_data[e.lo : e.hi]) for e in entries]
        local = torch.stack([m for m, _ in pairs] + [f for _, f in pairs])
        # Condition 2: the group's maximum, before any rank quantizes; and, in the same call,
        # whether any rank's part of a tensor is not finite. One small tensor for all the
        # tensors of the stage's expert bucket groups.
        torch.distributed.all_reduce(local, op=torch.distributed.ReduceOp.MAX, group=chunk.process_group)
        n = len(entries)
        chunk.nonfinite = local[n:].amax() if n else None
        for g in chunk.groups:
            _grow(g._primus_fp8_gather.plans)
        for i, e in enumerate(entries):
            group_max = local[i]
            e.valid = False
            e.used = False
            plan = e.bucket_plan
            scale_inv = quantize_range_into(
                plan.bucket.param_data[e.lo : e.hi], group_max, plan.u8[e.lo : e.hi]
            )
            e.scale_inv = scale_inv if scale_inv is not None else scale_inv_from_group_max(group_max)
        for g in chunk.groups:
            g._primus_fp8_gather.fresh = True


def _nonfinite(chunk: _Chunk) -> bool:
    """Whether the latest optimizer step left a non-finite expert weight on some rank of the
    group. Read from the device once per step and chunk, by whichever gather is dispatched
    first; every rank of the group reads the same reduced value, so all decide alike."""
    st = STATE
    if chunk.nonfinite_step != st.step:
        chunk.nonfinite_step = st.step
        chunk.nonfinite_host = chunk.nonfinite is not None and read_flag(chunk.nonfinite)
        if chunk.nonfinite_host:
            warning_rank_all(
                f"{TAG} rank={st.rank} step={st.step}: an expert weight is not finite on a rank of the expert "
                "data-parallel group; this step's expert gather is the BFloat16 one."
            )
    return chunk.nonfinite_host


# ---------------------------------------------------------------------------
# The bucket group's gather
# ---------------------------------------------------------------------------
def make_start_param_sync(original):
    from megatron.core.distributed import param_and_grad_buffer as pgb
    from megatron.core.num_microbatches_calculator import get_num_microbatches
    from torch.distributed.distributed_c10d import _coalescing_manager

    def start_param_sync(self, force_sync: bool = False):
        gs: Optional[_GroupState] = self.__dict__.get("_primus_fp8_gather") if STATE.enabled else None
        if gs is None:
            return original(self, force_sync=force_sync)
        if force_sync:
            # A caller that turns the hooks off needs the whole BFloat16 buffer (evaluation,
            # checkpoint, weight hash, shutdown). Finish a pending uint8 gather, then run the
            # synchronous BFloat16 gather unchanged; the cache of this step is then rebuilt by
            # the whole-tensor quantize.
            if gs.inflight_u8 and not gs.with_bf16:
                if self.param_gather_handle is not None:
                    self.param_gather_handle.wait()
                    self.param_gather_handle = None
                gs.inflight_u8 = False
                for plan in gs.plans:
                    for e in plan.entries:
                        e.valid = False
            return original(self, force_sync=True)
        if not gs.fresh or get_num_microbatches() == 1 or _nonfinite(gs.chunk):
            # No shard was quantized for this step (first step, or after a forced gather), the
            # direct path will read the BFloat16 weights, or a weight is not finite: the
            # BFloat16 gather.
            # With the release option the uint8 buffers are freed here too: nothing reads them
            # before the next optimizer step grows them, unless a uint8 gather of this group is
            # still in flight (Megatron's own path then refuses the second gather).
            pending = gs.inflight_u8 or self.param_gather_handle is not None
            gs.fresh = False
            gs.inflight_u8 = False
            if STATE.release_u8 and not pending:
                _release(gs.plans)
            return original(self, force_sync=False)

        assert self.param_gather_handle is None
        st = STATE
        st.begin_u8_gather()
        group = self.intra_distributed_optimizer_instance_group
        check = st.checking()
        _grow(gs.plans)
        with _coalescing_manager(group, async_ops=True) as cm:
            for idx, plan in enumerate(gs.plans):
                pgb.dist_all_gather_func(plan.u8, plan.u8_shard, group=group, async_op=True)
                if check:
                    bucket = plan.bucket
                    if self.cached_param_buffer_shard_list[idx] is None:
                        self.cached_param_buffer_shard_list[idx] = pgb.shard_buffer(
                            bucket.param_data, self.intra_distributed_optimizer_instance_size
                        )
                    pgb.dist_all_gather_func(
                        bucket.param_data,
                        self.cached_param_buffer_shard_list[idx][
                            self.intra_distributed_optimizer_instance_rank
                        ],
                        group=group,
                        async_op=True,
                    )
        self.param_gather_handle = cm
        self.param_gather_dispatched = True
        gs.fresh = False
        gs.inflight_u8 = True
        gs.with_bf16 = check
        return None

    start_param_sync._primus_expert_fp8_gather = True
    return start_param_sync


def make_post_param_sync(original):
    def _post_param_sync(self):
        original(self)
        gs: Optional[_GroupState] = self.__dict__.get("_primus_fp8_gather") if STATE.enabled else None
        if gs is not None and gs.inflight_u8:
            gs.inflight_u8 = False
            for plan in gs.plans:
                for e in plan.entries:
                    e.valid = True
                    e.used = False
        return None

    _post_param_sync._primus_expert_fp8_gather = True
    return _post_param_sync


# ---------------------------------------------------------------------------
# The cache: placement instead of quantize
# ---------------------------------------------------------------------------
def make_prepare_weights(original):
    def prepare_weights(self, x, turbo_op: str = "grouped_gemm", weight_role: str = "b"):
        st = STATE
        entry = st.by_module.get(id(self)) if st.enabled else None
        if entry is None or not entry.valid or not self.is_first_microbatch:
            return original(self, x, turbo_op, weight_role)
        entry.valid = False
        st.current = entry
        try:
            result = original(self, x, turbo_op, weight_role)
        finally:
            st.current = None
        if entry.used:
            return result
        # This step's gather moved 8-bit bytes, but the layer did not build its weight cache
        # from them: it runs outside the tensorwise FP8 path (a per-layer override), so it
        # reads the BFloat16 weights, and the other ranks' parts of those are stale. Every
        # rank of the expert data-parallel group reaches this point for the same layer: take
        # the layer's bucket group off the 8-bit gather for good, gather it in BFloat16 now,
        # and prepare the weights again from the complete buffer.
        group = entry.bucket_plan.group
        _drop_group(group, f"{entry.name} does not build its weight cache from the gathered bytes")
        group.start_param_sync(force_sync=True)
        self.is_first_microbatch = True
        return original(self, x, turbo_op, weight_role)

    prepare_weights._primus_expert_fp8_gather = True
    return prepare_weights


def make_create_quantized_weight_buffers(original, ext):
    def _maybe_create_quantized_weight_buffers(
        weight, dest_dtype, quant_config, disable_parameter_transpose_cache, weight_pad=None
    ):
        st = STATE
        entry = st.current if st.enabled else None
        if entry is None or weight is not entry.param:
            return original(
                weight, dest_dtype, quant_config, disable_parameter_transpose_cache, weight_pad=weight_pad
            )
        qc = quant_config.data()
        if qc.granularity != ext.ScalingGranularity.TENSORWISE or not weight_pad or weight.dim() != 3:
            # Not the cache the gathered bytes fit: leave it unbuilt here; prepare_weights then
            # sends the layer's bucket group back to the BFloat16 gather.
            return original(
                weight, dest_dtype, quant_config, disable_parameter_transpose_cache, weight_pad=weight_pad
            )
        plan = entry.bucket_plan
        data = place_padded(
            plan.u8[entry.start : entry.end],
            tuple(weight.shape),
            weight_pad.get("pad_align_last", 0),
            weight_pad.get("pad_align_penultimate", 0),
        ).view(dest_dtype)
        rowwise = ext.PrimusTurboQuantizedTensor(
            data,
            entry.scale_inv,
            shape=weight.size(),
            orig_dtype=weight.dtype,
            dest_dtype=dest_dtype,
            granularity=qc.granularity,
            block_size=qc.block_size,
            scaling_recipe=ext.ScalingRecipe(),
            scale_rounding_mode=0,
            requires_grad=weight.requires_grad,
            quantized_axis=-1,
            is_grouped_tensor=False,
        )
        colwise = None if disable_parameter_transpose_cache else rowwise.transpose(-2, -1)
        entry.used = True

        if st.checking():
            ref_row, ref_col = original(
                weight, dest_dtype, quant_config, disable_parameter_transpose_cache, weight_pad=weight_pad
            )
            pairs = [
                ("data", rowwise._data, ref_row._data),
                ("scale_inv", rowwise._scale_inv, ref_row._scale_inv),
            ]
            if (colwise is None) != (ref_col is None):
                pairs.append(("transposed-present", torch.zeros(1), torch.ones(1)))
            elif colwise is not None:
                pairs.append(("data_t", colwise._data, ref_col._data))
            for what, new, ref in pairs:
                where = first_difference(_as_bytes(new), _as_bytes(ref))
                if where is not None:
                    msg = (
                        f"MISMATCH step={st.step} rank={st.rank} tensor={entry.name} what={what} "
                        f"first_differing_byte={where} shape_new={tuple(new.shape)} "
                        f"shape_ref={tuple(ref.shape)}"
                    )
                    warning_rank_all(f"{TAG} {msg}")
                    raise RuntimeError(f"{TAG} {msg}")
        if st.release_u8:
            _release_if_all_built(plan.group)
        return rowwise, colwise

    _maybe_create_quantized_weight_buffers._primus_expert_fp8_gather = True
    return _maybe_create_quantized_weight_buffers


def _owns_expert_buffers(optimizer) -> bool:
    expert = {
        id(buffer)
        for chunk in getattr(optimizer, "model_chunks", [])
        for buffer in getattr(chunk, "expert_parallel_buffers", [])
    }
    return any(id(buffer) in expert for buffer in getattr(optimizer, "buffers", []))


def make_step_with_ready_grads(original):
    from megatron.core.num_microbatches_calculator import get_num_microbatches

    def step_with_ready_grads(self):
        result = original(self)
        # Megatron builds one DistributedOptimizer for the dense buffers and one for the expert
        # buffers and steps them in turn; only the expert one has just written the expert
        # shards back.
        if STATE.enabled and not getattr(self, "is_stub_optimizer", False) and _owns_expert_buffers(self):
            if STATE.owner is None:
                STATE.owner = id(self)
            elif STATE.owner != id(self):
                raise RuntimeError(
                    f"{TAG} more than one distributed optimizer owns expert buffers; the 8-bit gather "
                    "handles one."
                )
            STATE.step += 1
            # With one micro-batch a step the expert kernels read the BFloat16 weights and the
            # gather stays the BFloat16 one: no maxima, no all-reduce, no quantize, no buffers.
            # The count is the same on every rank, so all skip alike.
            if get_num_microbatches() != 1:
                after_optimizer_step(self)
        return result

    step_with_ready_grads._primus_expert_fp8_gather = True
    return step_with_ready_grads
