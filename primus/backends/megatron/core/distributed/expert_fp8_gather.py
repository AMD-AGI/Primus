###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Gather the expert weights in the 8-bit form the expert kernels read.

Nothing on the step's path waits for the device or touches a file: the maxima are taken on
the device without a magnitude copy and without asking the device for a value.

Today every rank of an expert data-parallel group all-gathers each expert bucket in
BFloat16 and reads the gathered bytes once, to quantize them to FP8 E4M3 (tensorwise) in
the first micro-batch's forward. With ``expert_fp8_param_gather`` each rank quantizes its
own shard right after the optimizer step and the all-gather moves uint8.

Bit identity with quantize-after-gather rests on five conditions, kept here:

1. the shard is quantized from the bucket's BFloat16 buffer after the optimizer's copy-back
   (the values today's gather would deliver), never from the FP32 master;
2. the absolute maximum of every expert weight tensor is reduced over the expert
   data-parallel group (one float32 MAX all-reduce a step and model chunk) BEFORE any rank
   quantizes;
3. the group maximum enters the quantize kernel as its "magnitude partials" input, so the
   scale and its reciprocal come from the kernel's own two float32 divisions;
4. the local maximum is exact on the BFloat16 values (see ``local_abs_max``; a range that holds
   a NaN contributes 0, decided on the device);
5. the gathered bytes are unpadded and are placed into the padded layout the consuming op
   expects afterwards; pad positions are zero and never enter the maximum.

The BFloat16 buffer stays allocated. With the option on, the other ranks' parts of it are
stale between forced synchronous gathers; every path that disables the forward pre-hooks
(evaluation, checkpointing, weight hashes, shutdown) forces a BFloat16 gather as today.

Nothing in this module runs unless the patch in
``patches/parallelism/expert_fp8_gather_patches.py`` installed it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

TAG = "[expert-fp8-gather]"

# Row length of the 2-D view a shard range is quantized through. A flat range handed to the
# kernel as one row of ~1e8 elements would run in a single block; rows of 2048 BFloat16
# (4096 bytes) keep every lane busy. The cast is elementwise, so the row length does not
# change a byte (checked by the self-check mode on the device).
QUANT_ROW = 2048


# ---------------------------------------------------------------------------
# Arithmetic (no Megatron, no device): unit-tested on CPU.
# ---------------------------------------------------------------------------
def local_abs_max(flat: torch.Tensor) -> torch.Tensor:
    """Absolute maximum of a 1-D range as a 0-dim float32 tensor, left on the device.

    One reduction over the range: no magnitude copy, and no value is asked of the device (the
    host does not wait). The widening of a 16-bit float to float32 is exact and a maximum is
    exact and order-independent, so for finite and infinite values this equals the kernel's
    first launch. An empty range gives 0, the kernel's accumulator start. A range that holds a
    NaN gives 0 (the reduction returns NaN and it is replaced on the device): the kernel's own
    result with a NaN present depends on which of its threads met it, so no shard rule
    reproduces it; training has failed by then.
    """
    if flat.numel() == 0:
        return torch.zeros((), dtype=torch.float32, device=flat.device)
    amax = torch.linalg.vector_norm(flat, ord=float("inf")).to(torch.float32)
    return torch.nan_to_num(amax, nan=0.0, posinf=float("inf"))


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

    # float8_e4m3 is the dtype today's cache is quantized to (the dest_dtype of prepare_weights).
    return quantize_fp8_tensorwise_pad_impl(
        x, float8_e4m3, pad_n=False, k_align=1, amax_partials=amax_partials
    )


# Tests replace this with a CPU reference of the kernel's arithmetic.
quantize_with_partials = _turbo_quantize


def scale_inv_from_group_max(group_max: torch.Tensor) -> torch.Tensor:
    """``scale_inv`` as the kernel computes it from the partials (condition 3).

    Runs the kernel's scale launch on a 16-element dummy so a rank that holds no element of
    a tensor still gets the same reciprocal as the ranks that do.
    """
    dummy = _DUMMY.get(group_max.device)
    if dummy is None:
        dummy = _DUMMY[group_max.device] = torch.zeros(16, dtype=torch.bfloat16, device=group_max.device)
    _, scale_inv = quantize_with_partials(dummy, group_max.reshape(1).contiguous())
    return scale_inv


_DUMMY: Dict[object, torch.Tensor] = {}


def quantize_range_into(flat: torch.Tensor, group_max: torch.Tensor, out_u8: torch.Tensor) -> None:
    """Quantize a 1-D BFloat16 range with the group maximum into ``out_u8`` (same length)."""
    n = flat.numel()
    assert out_u8.numel() == n and out_u8.dtype == torch.uint8
    if n == 0:
        return
    partials = group_max.reshape(1).contiguous()
    body = (n // QUANT_ROW) * QUANT_ROW
    if body:
        q, _ = quantize_with_partials(flat[:body].view(-1, QUANT_ROW), partials)
        out_u8[:body].copy_(q.reshape(-1).view(torch.uint8))
    if body < n:
        q, _ = quantize_with_partials(flat[body:], partials)
        out_u8[body:].copy_(q.reshape(-1).view(torch.uint8))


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


def first_difference(a: torch.Tensor, b: torch.Tensor) -> Optional[int]:
    """Flat index of the first differing byte of two equally shaped byte tensors, or None."""
    if a.shape != b.shape:
        return 0
    if torch.equal(a, b):
        return None
    return int((a.reshape(-1) != b.reshape(-1)).nonzero()[0].item())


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
    u8: torch.Tensor  # the bucket's uint8 buffer (padded bucket size, as param_data)
    u8_shard: torch.Tensor  # this rank's shard of it (a view)
    entries: List[_Entry] = field(default_factory=list)


@dataclass
class _GroupState:
    plans: List[_BucketPlan]
    fresh: bool = False  # the shard was quantized after the latest optimizer step
    inflight_u8: bool = False  # the pending / last non-forced gather was the uint8 one
    with_bf16: bool = False  # ... and the BFloat16 gather was issued beside it (self-check)


class _State:
    def __init__(self):
        self.enabled = False
        self.check_steps = 0
        self.step = 1  # 1-based index of the training step whose forward comes next
        self.setup_done = False
        self.by_module: Dict[int, _Entry] = {}
        self.current: Optional[_Entry] = None
        self.rank = -1
        self.owner: Optional[int] = None  # id of the distributed optimizer that owns the expert buffers
        self.chunks: List[Tuple[object, List[object]]] = []  # (process group, [bucket groups])
        self.fallback_groups = 0

    def checking(self) -> bool:
        return self.check_steps > 0 and self.step <= self.check_steps


STATE = _State()


def _log(msg: str) -> None:
    print(f"{TAG} {msg}", flush=True)


# ---------------------------------------------------------------------------
# Setup (first optimizer step)
# ---------------------------------------------------------------------------
def _setup(optimizer) -> None:
    from megatron.core.distributed.param_and_grad_buffer import shard_buffer

    from primus.backends.megatron.core.extensions import primus_turbo as ext

    st = STATE
    st.rank = torch.distributed.get_rank()
    total_buckets = 0
    for chunk in optimizer.model_chunks:
        owners = {}
        for mod_name, module in chunk.module.named_modules():
            if isinstance(module, ext.PrimusTurboGroupedLinear) and isinstance(
                getattr(module, "weights", None), torch.nn.Parameter
            ):
                owners[id(module.weights)] = (module, f"{mod_name}.weights")
        groups = []
        for group in getattr(chunk, "expert_parallel_bucket_groups", []):
            size = group.intra_distributed_optimizer_instance_size
            rank = group.intra_distributed_optimizer_instance_rank
            plans = []
            ok = bool(group.buckets)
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
                    ok = False
                    break
                u8 = torch.zeros(data.numel(), dtype=torch.uint8, device=data.device)
                plan = _BucketPlan(bucket=bucket, u8=u8, u8_shard=shard_buffer(u8, size)[rank])
                shard = data.numel() // size
                s0, s1 = rank * shard, (rank + 1) * shard
                ranges = [bucket.param_to_index[p] for p in bucket.params_list]
                for param, (start, end), (lo, hi) in zip(
                    bucket.params_list, ranges, shard_ranges(ranges, s0, s1)
                ):
                    module, name = owners[id(param)]
                    entry = _Entry(name, param, module, plan, start, end, lo, hi)
                    plan.entries.append(entry)
                plans.append(plan)
            if not ok:
                st.fallback_groups += 1
                continue
            for plan in plans:
                for entry in plan.entries:
                    st.by_module[id(entry.module)] = entry
            group._primus_fp8_gather = _GroupState(plans=plans)
            groups.append(group)
            total_buckets += len(plans)
        if groups:
            st.chunks.append((groups[0].intra_distributed_optimizer_instance_group, groups))
    st.setup_done = True
    n_groups = sum(len(g) for _, g in st.chunks)
    u8_bytes = sum(p.u8.numel() for _, gs in st.chunks for g in gs for p in g._primus_fp8_gather.plans)
    _log(
        f"setup rank={st.rank} expert_bucket_groups_8bit={n_groups} buckets={total_buckets} "
        f"tensors={len(st.by_module)} fallback_bf16_groups={st.fallback_groups} "
        f"u8_buffer_bytes={u8_bytes} check_steps={st.check_steps}"
    )


# ---------------------------------------------------------------------------
# After the optimizer step: local maxima, the MAX all-reduce, the shard quantize.
# ---------------------------------------------------------------------------
@torch.no_grad()
def after_optimizer_step(optimizer) -> None:
    """Everything here is issued to the device and returns: the host waits for nothing (the
    all-reduce orders the streams; it does not hold the host)."""
    st = STATE
    if not st.setup_done:
        _setup(optimizer)
    st.step += 1
    for process_group, groups in st.chunks:
        entries = [e for g in groups for p in g._primus_fp8_gather.plans for e in p.entries]
        local = torch.stack(
            [local_abs_max(e.bucket_plan.bucket.param_data[e.lo : e.hi]) for e in entries]
        ).contiguous()
        # Condition 2: the group's maximum, before any rank quantizes. One small tensor for all
        # the tensors of the stage's expert bucket groups.
        torch.distributed.all_reduce(local, op=torch.distributed.ReduceOp.MAX, group=process_group)
        for i, e in enumerate(entries):
            group_max = local[i]
            e.scale_inv = scale_inv_from_group_max(group_max)
            e.valid = False
            e.used = False
            plan = e.bucket_plan
            quantize_range_into(plan.bucket.param_data[e.lo : e.hi], group_max, plan.u8[e.lo : e.hi])
        for g in groups:
            g._primus_fp8_gather.fresh = True


# ---------------------------------------------------------------------------
# The bucket group's gather
# ---------------------------------------------------------------------------
def make_start_param_sync(original):
    from megatron.core.distributed import param_and_grad_buffer as pgb
    from megatron.core.num_microbatches_calculator import get_num_microbatches
    from torch.distributed.distributed_c10d import _coalescing_manager

    def start_param_sync(self, force_sync: bool = False):
        gs: Optional[_GroupState] = self.__dict__.get("_primus_fp8_gather")
        if gs is None:
            return original(self, force_sync=force_sync)
        if force_sync:
            # A caller that turns the hooks off needs the whole BFloat16 buffer (evaluation,
            # checkpoint, weight hash, shutdown). Finish a pending uint8 gather, then run the
            # synchronous BFloat16 gather exactly as today; the cache of this step is then
            # rebuilt by today's quantize.
            if self.param_gather_handle is not None and gs.inflight_u8 and not gs.with_bf16:
                self.param_gather_handle.wait()
                self.param_gather_handle = None
            if gs.inflight_u8 and not gs.with_bf16:
                gs.inflight_u8 = False
                for plan in gs.plans:
                    for e in plan.entries:
                        e.valid = False
            return original(self, force_sync=True)
        if not gs.fresh or get_num_microbatches() == 1:
            # No shard was quantized for this step (first step, or after a forced gather), or
            # the direct path will read the BFloat16 weights: today's gather.
            gs.inflight_u8 = False
            return original(self, force_sync=False)

        assert self.param_gather_handle is None
        group = self.intra_distributed_optimizer_instance_group
        check = STATE.checking()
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

    start_param_sync._primus_expert_fp8_gather = True
    return start_param_sync


def make_post_param_sync(original):
    def _post_param_sync(self):
        original(self)
        gs: Optional[_GroupState] = self.__dict__.get("_primus_fp8_gather")
        if gs is not None and gs.inflight_u8:
            gs.inflight_u8 = False
            for plan in gs.plans:
                for e in plan.entries:
                    e.valid = True
                    e.used = False

    _post_param_sync._primus_expert_fp8_gather = True
    return _post_param_sync


# ---------------------------------------------------------------------------
# The cache: placement instead of quantize
# ---------------------------------------------------------------------------
def make_prepare_weights(original):
    def prepare_weights(self, x, turbo_op: str = "grouped_gemm", weight_role: str = "b"):
        st = STATE
        entry = st.by_module.get(id(self))
        if entry is None or not entry.valid or not self.is_first_microbatch:
            return original(self, x, turbo_op, weight_role)
        entry.valid = False
        st.current = entry
        try:
            result = original(self, x, turbo_op, weight_role)
        finally:
            st.current = None
        if not entry.used:
            raise RuntimeError(
                f"{TAG} {entry.name}: this step's expert gather moved 8-bit bytes but the "
                "weight cache was not rebuilt from them; the BFloat16 weights of the other "
                "ranks are stale. Refusing to go on."
            )
        return result

    prepare_weights._primus_expert_fp8_gather = True
    return prepare_weights


def make_create_quantized_weight_buffers(original, ext):
    def _maybe_create_quantized_weight_buffers(
        weight, dest_dtype, quant_config, disable_parameter_transpose_cache, weight_pad=None
    ):
        st = STATE
        entry = st.current
        if entry is None or weight is not entry.param:
            return original(
                weight, dest_dtype, quant_config, disable_parameter_transpose_cache, weight_pad=weight_pad
            )
        qc = quant_config.data()
        if qc.granularity != ext.ScalingGranularity.TENSORWISE or not weight_pad or weight.dim() != 3:
            raise NotImplementedError(
                f"{TAG} {entry.name}: gathered bytes are placed only into the padded "
                f"tensorwise cache of a [G, N, K] weight (granularity={qc.granularity}, "
                f"weight_pad={weight_pad}, shape={tuple(weight.shape)})."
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
                where = first_difference(
                    (
                        new.contiguous().view(torch.uint8).reshape(-1)
                        if new.dim()
                        else new.reshape(1).view(torch.uint8)
                    ),
                    (
                        ref.contiguous().view(torch.uint8).reshape(-1)
                        if ref.dim()
                        else ref.reshape(1).view(torch.uint8)
                    ),
                )
                if where is not None:
                    msg = (
                        f"MISMATCH step={st.step} rank={st.rank} tensor={entry.name} what={what} "
                        f"first_differing_byte={where} shape_new={tuple(new.shape)} "
                        f"shape_ref={tuple(ref.shape)}"
                    )
                    _log(msg)
                    raise RuntimeError(f"{TAG} {msg}")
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
    def step_with_ready_grads(self):
        result = original(self)
        # Megatron builds one DistributedOptimizer for the dense buffers and one for the expert
        # buffers and steps them in turn; only the expert one has just written the expert
        # shards back.
        if not getattr(self, "is_stub_optimizer", False) and _owns_expert_buffers(self):
            if STATE.owner is None:
                STATE.owner = id(self)
            elif STATE.owner != id(self):
                raise RuntimeError(
                    f"{TAG} more than one distributed optimizer owns expert buffers; the 8-bit gather "
                    "handles one."
                )
            after_optimizer_step(self)
        return result

    step_with_ready_grads._primus_expert_fp8_gather = True
    return step_with_ready_grads
