###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``expert_grad_reduce_fp8``: reduce-scatter the expert gradients as FP8 bytes, summed in FP32.

For an expert bucket of ``G * C`` elements over an expert data-parallel group of ``G`` ranks, rank
``r`` ends with ``shard[r] = sum_j chunk_r(g_j)`` (divided by ``G`` with ``average_in_collective``),
as with Megatron's reduce-scatter, but the wire carries FP8:

1. each rank quantizes every destination chunk of its gradient (already scaled, or scaled inside the
   quantize with ``expert_grad_reduce_fp8_fold_scale``, which then leaves the rest of the bucket unscaled:
   only this rank's shard is read after the reduce) to FP8, with one
   FP32 scale per block of ``block`` elements (``block=0``: one per chunk), the scale mapping the
   block's absolute maximum to the format's maximum;
2. one all-to-all over the group moves, per destination, the chunk's FP8 bytes followed by its
   scales (``C + 4 * ceil(C / block)`` bytes, plus up to 3 bytes so the scales are aligned);
3. each rank dequantizes the ``G`` chunks it received and sums them in FP32, in rank order, and
   writes the sum into its shard of the bucket's gradient buffer (its dtype, as now).

The compute stream never waits for the network: the quantize runs on a quantize stream, the
all-to-all on the communication library's stream, the sum on a sum stream. ``wait()`` of the
returned handle makes the current stream wait for the shard. The 8-bit send and receive buffers
(``DEPTH`` pairs, each the size of the largest expert bucket in FP8 plus its scales) are kept for
the whole training and reused bucket after bucket. On the GPU the quantize and the sum are one
Triton kernel each (for a power-of-two block of at least 16); the PyTorch functions below are the
reference and the CPU path.

Non-finite gradients: a block holding an Inf or a NaN gets a NaN scale, so the shard is NaN over
that whole block (the native reduce-scatter gives Inf or NaN only at the element itself), and the
step's gradient norm reports it. Expert bucket groups of one rank, and calls with
``force_all_reduce``, keep Megatron's own path.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

FORMATS = {"e4m3": torch.float8_e4m3fn, "e5m2": torch.float8_e5m2}

# The largest finite FP32: a block whose maximum is tiny but not zero (below about 1e-36) would get
# an infinite scale, turning its zeros into NaN (0 * inf); the scale is capped here instead.
_SCALE_MAX = torch.finfo(torch.float32).max

# Elements quantized or summed per pass: bounds the FP32 work buffers (128 MB each).
SLICE = 1 << 25

# Send/receive buffer pairs, reused in turn: the quantize of a bucket waits on the GPU for the sum of
# the bucket that last used its pair. One pair: the quantize of a bucket (about a millisecond) does
# not overlap the previous bucket's all-to-all, and the extra memory is one bucket's FP8 bytes, twice.
DEPTH = 1


class _State:
    def __init__(self):
        self.reset()

    def reset(
        self,
        enabled: bool = False,
        fmt: str = "e4m3",
        block: int = 1024,
        all_buckets: bool = False,
        fold_scale: bool = False,
    ) -> None:
        self.enabled = enabled
        # expert_grad_reduce_fp8_fold_scale: apply the bucket's power-of-two gradient scaling inside the
        # quantize kernel instead of a separate multiply of the whole bucket on the compute stream
        self.fold_scale = fold_scale
        self.all_buckets = all_buckets  # tests only: every bucket group, dense ones too
        self.dtype = FORMATS[fmt]
        self.block = block
        self.streams = {}
        self.slots = [[None, None, None] for _ in range(DEPTH)]  # [send, recv, event of its last sum]
        self.turn = 0
        self.dispatches = 0

    def stream_pair(self, device: torch.device):
        """(quantize stream, sum stream) of ``device``."""
        if device not in self.streams:
            self.streams[device] = (torch.cuda.Stream(device=device), torch.cuda.Stream(device=device))
        return self.streams[device]


STATE = _State()


def num_scales(numel: int, block: int) -> int:
    return math.ceil(numel / block) if block else 1


def scale_offset(chunk: int) -> int:
    """Byte offset of the FP32 scales in a destination's record: after the chunk's FP8 bytes,
    rounded up to 4 so the scales are aligned (Megatron pads a bucket only to a multiple of the
    group size times a power of two, so a rank's chunk need not be a multiple of 4)."""
    return (chunk + 3) // 4 * 4


def record_bytes(chunk: int, block: int) -> int:
    """Bytes per destination on the wire: the FP8 chunk, padding to 4, the FP32 scales."""
    return scale_offset(chunk) + 4 * num_scales(chunk, block)


def _blocks(start: int, stop: int, block: int):
    """[start, stop) cut into the 2-D (rows, block) body and the 1-row tail, with their scale indices."""
    width = block or (stop - start)
    full = (stop - start) // width * width
    first = start // width
    if full:
        yield start, start + full, width, first
    if start + full < stop:
        yield start + full, stop, stop - start - full, first + full // width


def _slices(numel: int, block: int):
    step = max(block, SLICE // block * block) if block else numel
    for start in range(0, numel, step):
        yield start, min(start + step, numel)


def quantize_into(x: torch.Tensor, q: torch.Tensor, inv_scales: torch.Tensor, dtype, block: int) -> None:
    """Quantize the 1-D ``x`` into ``q`` (``dtype``) with one scale per ``block`` elements;
    ``inv_scales`` gets the dequantize multipliers (amax / format max)."""
    fmax = torch.finfo(dtype).max
    for start, stop in _slices(x.numel(), block):
        for lo, hi, width, s0 in _blocks(start, stop, block):
            rows = x[lo:hi].view(-1, width).float()
            amax = rows.abs().amax(dim=1, keepdim=True)
            scale = torch.where(amax > 0, fmax / amax, torch.ones_like(amax)).clamp_(max=_SCALE_MAX)
            # amax * (fmax / amax) can round above fmax, which e4m3fn casts to NaN on some devices.
            q[lo:hi].view(-1, width).copy_((rows * scale).clamp_(-fmax, fmax))
            inv = scale.reciprocal_().view(-1)
            inv[~torch.isfinite(rows).all(dim=1)] = float("nan")  # a non-finite block sums to NaN
            inv_scales[s0 : s0 + rows.shape[0]].copy_(inv)


def dequantize_sum_into(
    out: torch.Tensor, q: torch.Tensor, inv_scales: torch.Tensor, block: int, divisor: int
) -> None:
    """``out = (sum over rows j, in order, of q[j] * inv_scales[j]) / divisor``, in FP32; ``q`` is (G, C)."""
    for start, stop in _slices(q.shape[1], block):
        acc = torch.zeros(stop - start, dtype=torch.float32, device=out.device)
        for j in range(q.shape[0]):
            for lo, hi, width, s0 in _blocks(start, stop, block):
                part = q[j, lo:hi].float().view(-1, width)
                part.mul_(inv_scales[j, s0 : s0 + part.shape[0], None])
                acc[lo - start : hi - start].add_(part.view(-1))
        if divisor != 1:
            acc.div_(divisor)
        out[start:stop].copy_(acc)


# The GPU path: one fused pass each (Triton).
_KERNELS = None


def _kernels():
    global _KERNELS
    if _KERNELS is None:
        import triton
        import triton.language as tl

        @triton.jit
        def quantize_kernel(
            x_ptr, q_ptr, s_ptr, chunk, record, soff, nblocks, fmax, scale_max, factor, BLOCK: tl.constexpr
        ):
            # One program per (destination j, block b): x[j*chunk + b*BLOCK ...] -> q[j*record + b*BLOCK ...],
            # its dequantize multiplier at s[(j*record + soff) / 4 + b].
            pid = tl.program_id(0)
            j = pid // nblocks
            b = pid % nblocks
            offs = b * BLOCK + tl.arange(0, BLOCK)
            mask = offs < chunk
            x = tl.load(x_ptr + j.to(tl.int64) * chunk + offs, mask=mask, other=0.0).to(tl.float32)
            # The bucket's gradient scaling factor (a power of two), applied here instead of a
            # separate multiply of the whole bucket: the same products, bit for bit.
            x = x * factor
            amax = tl.max(tl.abs(x), axis=0)
            # tl.max/minimum need not propagate NaN: flag a non-finite block explicitly.
            nonfinite = tl.max(((x != x) | (tl.abs(x) == float("inf"))).to(tl.int32), axis=0)
            scale = tl.where(amax > 0, tl.minimum(fmax / amax, scale_max), 1.0)
            q = tl.minimum(tl.maximum(x * scale, -fmax), fmax)
            tl.store(q_ptr + j.to(tl.int64) * record + offs, q.to(q_ptr.dtype.element_ty), mask=mask)
            inv = tl.where(nonfinite > 0, float("nan"), 1.0 / scale)
            tl.store(s_ptr + (j.to(tl.int64) * record + soff) // 4 + b, inv)

        @triton.jit
        def sum_kernel(
            q_ptr,
            s_ptr,
            out_ptr,
            chunk,
            record,
            soff,
            nblocks,
            inv_divisor,
            G: tl.constexpr,
            BLOCK: tl.constexpr,
        ):
            # One program per block b of the chunk: out[b] = sum_j q[j, b] * s[j, b], in rank order, in FP32.
            b = tl.program_id(0)
            offs = b * BLOCK + tl.arange(0, BLOCK)
            mask = offs < chunk
            acc = tl.zeros([BLOCK], dtype=tl.float32)
            for j in tl.static_range(G):
                base = record.to(tl.int64) * j
                q = tl.load(q_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                s = tl.load(s_ptr + (base + soff) // 4 + b)
                acc += q * s
            if inv_divisor != 1.0:
                acc = acc * inv_divisor
            tl.store(out_ptr + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)

        _KERNELS = (quantize_kernel, sum_kernel)
    return _KERNELS


def fold_exact(factor: float) -> bool:
    """Whether ``factor`` can go into the quantize: a positive power of two in FP32's normal range, so the
    kernel's FP32 multiply is exact (the bucket's own BFloat16 multiply differs only where it would underflow
    into BFloat16 subnormals, far below any FP8 block scale's resolution)."""
    mantissa, exponent = math.frexp(float(factor))
    return mantissa == 0.5 and -125 <= exponent <= 128


def fused(block: int) -> bool:
    """Whether the GPU path uses the fused kernels (a power-of-two block); else the reference."""
    return block >= 16 and block & (block - 1) == 0


def quantize_fused(
    grad: torch.Tensor, send: torch.Tensor, size: int, chunk: int, dtype, block: int, factor: float = 1.0
) -> None:
    quantize_kernel, _ = _kernels()
    nblocks = num_scales(chunk, block)
    quantize_kernel[(size * nblocks,)](
        grad,
        send.view(dtype),
        send.view(torch.float32),
        chunk,
        send.shape[1],
        scale_offset(chunk),
        nblocks,
        torch.finfo(dtype).max,
        _SCALE_MAX,
        factor,
        BLOCK=block,
        num_warps=4,
    )


def sum_fused(
    recv: torch.Tensor, shard: torch.Tensor, size: int, chunk: int, dtype, block: int, divisor: int
) -> None:
    _, sum_kernel = _kernels()
    nblocks = num_scales(chunk, block)
    sum_kernel[(nblocks,)](
        recv.view(dtype),
        recv.view(torch.float32),
        shard,
        chunk,
        recv.shape[1],
        scale_offset(chunk),
        nblocks,
        1.0 / divisor,
        G=size,
        BLOCK=block,
        num_warps=4,
    )


class _Handle:
    def __init__(self, event: Optional[torch.cuda.Event]):
        self.event = event

    def wait(self):
        if self.event is not None:
            torch.cuda.current_stream(self.event.device).wait_event(self.event)


def reduce_scatter_fp8(
    shard: torch.Tensor,
    grad: torch.Tensor,
    group,
    average: bool,
    dtype=None,
    block: Optional[int] = None,
    factor: float = 1.0,
) -> _Handle:
    """Reduce-scatter ``grad`` into ``shard`` (this rank's chunk of ``grad``) over ``group``, through FP8.

    On a GPU: the quantize runs on a quantize stream (after the current stream's work), the
    all-to-all on the communication library's stream, the sum on a sum stream; the handle's
    ``wait()`` orders the current stream after the sum. On the CPU it is done when this returns."""
    dtype = STATE.dtype if dtype is None else dtype
    block = STATE.block if block is None else block
    size = group.size()
    chunk = grad.numel() // size
    assert chunk * size == grad.numel(), (grad.numel(), size)
    assert shard.numel() == chunk
    soff = scale_offset(chunk)
    record = record_bytes(chunk, block)

    def quantize_unfused(send):
        """The PyTorch reference, destination by destination (the CPU path and odd blocks)."""
        for j in range(size):
            part = grad[j * chunk : (j + 1) * chunk]
            quantize_into(
                part * factor if factor != 1.0 else part,
                send[j, :chunk].view(dtype),
                send[j, soff:].view(torch.float32),
                dtype,
                block,
            )

    def dequantize(recv):
        if recv.is_cuda and fused(block):
            sum_fused(recv, shard, size, chunk, dtype, block, size if average else 1)
            return
        dequantize_sum_into(
            shard,
            recv[:, :chunk].view(dtype),
            recv[:, soff:].view(torch.float32),
            block,
            size if average else 1,
        )

    if not grad.is_cuda:
        send = torch.empty((size, record), dtype=torch.uint8, device=grad.device)
        quantize_unfused(send)
        recv = torch.empty_like(send)
        torch.distributed.all_to_all_single(recv, send, group=group)
        dequantize(recv)
        return _Handle(None)

    q_stream, s_stream = STATE.stream_pair(grad.device)
    slot = STATE.slots[STATE.turn % DEPTH]
    STATE.turn += 1
    q_stream.wait_stream(torch.cuda.current_stream(grad.device))
    if slot[2] is not None:
        q_stream.wait_event(slot[2])
    with torch.cuda.stream(q_stream):
        if slot[0] is None or slot[0].numel() < size * record:
            slot[0] = slot[1] = None
            slot[0] = torch.empty(size * record, dtype=torch.uint8, device=grad.device)
            slot[1] = torch.empty_like(slot[0])
        send = slot[0][: size * record].view(size, record)
        recv = slot[1][: size * record].view(size, record)
        if fused(block):
            quantize_fused(grad, send, size, chunk, dtype, block, factor)
        else:
            quantize_unfused(send)
        work = torch.distributed.all_to_all_single(recv, send, group=group, async_op=True)
    with torch.cuda.stream(s_stream):
        work.wait()  # the sum stream waits for the all-to-all; the host does not block
        dequantize(recv)
        event = torch.cuda.Event()
        event.record(s_stream)
    slot[2] = event
    return _Handle(event)


class _Handles:
    def __init__(self, handles):
        self.handles = handles

    def wait(self):
        for handle in self.handles:
            handle.wait()


def is_expert_group(bucket_group) -> bool:
    """Whether the bucket group holds expert-parallel parameters (Megatron's ``allreduce=False``)."""
    cached = getattr(bucket_group, "_primus_is_expert_group", None)
    if cached is None:
        params = bucket_group.params
        cached = bool(params) and all(not getattr(p, "allreduce", True) for p in params)
        bucket_group._primus_is_expert_group = cached
    return cached


def takes(bucket_group, force_all_reduce: bool = False) -> bool:
    """Whether this option reduce-scatters ``bucket_group`` (else Megatron's path, or the
    copy-engine wrapper outside this one, does)."""
    ddp_config = bucket_group.ddp_config
    return bool(
        STATE.enabled
        and not force_all_reduce
        and (STATE.all_buckets or is_expert_group(bucket_group))
        and ddp_config.use_distributed_optimizer
        and ddp_config.num_distributed_optimizer_instances == 1
        # One rank: Megatron's reduce-scatter moves nothing; FP8 would only add rounding.
        and bucket_group.intra_distributed_optimizer_instance_size > 1
    )


def make_start_grad_sync(original):
    """Expert bucket groups reduce-scatter through ``reduce_scatter_fp8``; every other call goes
    to ``original``. Mirrors Megatron's distributed-optimizer branch of ``start_grad_sync``
    (first-batch no-op, CUDA-graph events, extra main grads, checks, scaling), swapping the
    collective."""
    from megatron.core.distributed.param_and_grad_buffer import shard_buffer

    def start_grad_sync(self, force_all_reduce: Optional[bool] = False):
        if not takes(self, force_all_reduce):
            return original(self, force_all_reduce=force_all_reduce)
        if self.is_first_batch and self.grad_reduce_handle is not None:
            return None
        # As Megatron: drain the predecessor bucket group's reduce when the two are linked.
        previous = getattr(self, "previous_grad_reduce_bucket_group", None)
        if previous is not None and previous.grad_reduce_handle is not None:
            previous.finish_grad_sync(force_all_reduce=force_all_reduce)
        assert (
            self.grad_reduce_handle is None
        ), "Should not have multiple communication calls outstanding at once"

        if torch.cuda.is_available():
            current = torch.cuda.current_stream()
            seen = set()
            for bucket in self.buckets:
                for param in getattr(bucket, "params_list", ()):
                    event = getattr(param, "_cudagraph_wgrad_ready_event", None)
                    if event is not None and id(event) not in seen:
                        current.wait_event(event)
                        seen.add(id(event))

        with torch.no_grad():
            for bucket in self.buckets:
                for param in getattr(bucket, "params_with_extra_main_grads", ()):
                    view = getattr(param, "main_grad_copy_in_grad_buffer", None)
                    if view is not None:
                        view.copy_(param.main_grad)

        if self.ddp_config.check_for_nan_in_grad or self.ddp_config.check_for_large_grads:
            self.check_grads(
                check_for_nan_or_inf=self.ddp_config.check_for_nan_in_grad,
                check_for_large=self.ddp_config.check_for_large_grads,
            )

        handles = []
        with torch.no_grad():
            for idx, bucket in enumerate(self.buckets):
                factor = 1.0
                if bucket.gradient_scaling_factor != 1.0:
                    if STATE.fold_scale and fold_exact(bucket.gradient_scaling_factor):
                        # Folded into the quantize: only this rank's shard is read afterwards,
                        # and the sum writes it.
                        factor = float(bucket.gradient_scaling_factor)
                    else:
                        bucket.grad_data *= bucket.gradient_scaling_factor
                if self.cached_grad_buffer_shard_list[idx] is None:
                    self.cached_grad_buffer_shard_list[idx] = shard_buffer(
                        bucket.grad_data, self.intra_distributed_optimizer_instance_size
                    )
                shard = self.cached_grad_buffer_shard_list[idx][
                    self.intra_distributed_optimizer_instance_rank
                ]
                handles.append(
                    reduce_scatter_fp8(
                        shard,
                        bucket.grad_data,
                        self.intra_distributed_optimizer_instance_group,
                        average=self.ddp_config.average_in_collective,
                        factor=factor,
                    )
                )
        if STATE.dispatches == 0:
            from primus.core.utils.module_utils import log_rank_0

            numel = sum(b.grad_data.numel() for b in self.buckets)
            log_rank_0(
                f"[expert_grad_reduce_fp8] first 8-bit expert reduce-scatter: {numel} elements over "
                f"{self.intra_distributed_optimizer_instance_size} ranks, {STATE.dtype}, block {STATE.block}"
            )
        STATE.dispatches += 1
        self.grad_reduce_dispatched = True  # as the copy-engine replacement records it
        handle = handles[0] if len(handles) == 1 else _Handles(handles)
        if self.ddp_config.overlap_grad_reduce:
            self.grad_reduce_handle = handle
        else:
            handle.wait()
            self.grad_reduce_handle = None
        return None

    start_grad_sync.__wrapped__ = original
    start_grad_sync.__name__ = "start_grad_sync"
    start_grad_sync.__doc__ = original.__doc__
    start_grad_sync._primus_expert_grad_reduce_fp8 = True
    return start_grad_sync
