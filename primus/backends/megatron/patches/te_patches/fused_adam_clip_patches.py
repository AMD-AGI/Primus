###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Fuse global gradient clipping into the ROCm Transformer Engine Adam kernel.

Set ``PRIMUS_FUSED_ADAM_CLIP=1`` to retain Megatron's global-norm calculation
but defer application of its clip coefficient to Adam while the gradient is
already resident in registers.

GPT-OSS gives TE FP32 gradients and FP32 optimizer parameters. Moments may be
FP32 or BF16; arithmetic remains FP32 in either case. TE's ROCm non-capturable
path is important here: it uses one custom
device-metadata Adam launch instead of the generic path's many launches. This
patch preserves that layout and compiles a small Primus-owned HIP extension
with a device-resident norm argument. It does not modify the TE installation.

The global norm and clip coefficient remain device-resident. The Adam kernel
loads the one-element norm tensor and derives the coefficient in-kernel, so the
optimizer no longer drains the GPU pipeline through ``Tensor.item()``.

With ``use_precision_aware_optimizer`` and TE's ``store_param_remainders`` (BF16 params, FP32
``main_params_dtype``), TE keeps each FP32 master as the BF16 param plus an int16 remainder of its low 16
bits and steps them through ``multi_tensor_adam_param_remainder``; the same kernel then rebuilds the master
from the two, updates it in FP32 and writes both back (TE's encoding: the param is the master rounded to
nearest with ties away from zero, not to even as the FP32-master path's BF16 copy). The master arithmetic
is the FP32-master path's; per parameter the step moves 2 bytes less and the optimizer state holds 2
bytes less.

``PRIMUS_FUSED_ADAM_EXPERT_GRAD_SCALE=1`` also moves DDP's expert gradient
scaling (``expert_dp / dp`` with ``average_in_collective``, else ``1 / dp``) from
a pass over the expert gradient buffers into the same in-register multiply. The
expert buffers then hold unscaled gradients until Adam, and the global norm
weights the expert part by the factor.

``PRIMUS_FUSED_ADAM_TOKEN_GRAD_SCALE=1`` does the same for the gradient scaling
of a per-token loss (``calculate_per_token_loss``: ``1 / num_tokens`` over every
gradient buffer after the backward, a read-modify-write pass over all
gradients; 19 ms of a Muse Spark SFT proxy step with 19.3e9 fp32 gradients on
one MI455X). ``DistributedDataParallel.scale_gradients`` only remembers the
factor; the chained optimizer step multiplies the global norm by it and Adam
applies it together with the clip coefficient, in registers. The Adam kernel
takes the factor as a host scalar, so it is read from the device where Megatron
passes it on as a tensor: the host waits for the backward there, once per step,
before it launches the optimizer (not for a step captured in a CUDA graph). The
buffers hold
unscaled gradients until Adam, and the update differs from the scaled-buffer one
by the rounding of one fp32 multiply instead of two. Zeroing the gradients at
the start of a forward/backward pass (``zero_grad_buffer``, an optimizer's
``zero_grad``) forgets a factor that no step took: a pass that the rerun state
machine repeats starts from none. A step the factor cannot
ride is scaled on the buffers as Megatron does, before its gradients are
prepared: an optimizer that is not a chain of distributed optimizers over
exactly the model chunks that deferred, chunks with different factors, a step
that does not go through the chained step.
"""

from __future__ import annotations

import math
import os
import weakref
from functools import wraps
from pathlib import Path
from typing import Any

import torch

from primus.backends.megatron.patches._patch_guard import is_patched, mark_patched
from primus.core.patches import PatchContext, register_patch
from primus.core.utils.module_utils import log_rank_0

_PATCH_KEY = "megatron.optimizer.te_fused_adam_clip"
_EXTENSION_NAME = "primus_te_fused_adam_clip_v8"
_extension = None


def _enabled() -> bool:
    return os.environ.get("PRIMUS_FUSED_ADAM_CLIP", "0") == "1"


def _bf16_writeback_enabled() -> bool:
    return os.environ.get("PRIMUS_FUSED_ADAM_BF16_WRITEBACK", "0") == "1"


def _bf16_grad_enabled() -> bool:
    return os.environ.get("PRIMUS_FUSED_ADAM_BF16_GRAD", "0") == "1"


def _static_bf16_loss_scale_cpu_enabled() -> bool:
    return os.environ.get("PRIMUS_STATIC_BF16_LOSS_SCALE_CPU", "0") == "1"


def _uses_static_bf16_unity_scale(optimizer) -> bool:
    """Return whether every concrete optimizer uses BF16 without a grad scaler."""

    children = getattr(optimizer, "chained_optimizers", None)
    optimizers = children if children is not None else [optimizer]
    return bool(optimizers) and all(
        getattr(child.config, "bf16", False) and getattr(child, "grad_scaler", None) is None
        for child in optimizers
    )


def _mcore_master_enabled() -> bool:
    return os.environ.get("PRIMUS_FUSED_ADAM_MCORE_MASTER", "0") == "1"


def _expert_grad_scale_enabled() -> bool:
    return os.environ.get("PRIMUS_FUSED_ADAM_EXPERT_GRAD_SCALE", "0") == "1"


def _defer_expert_grad_scaling(ddp) -> None:
    """Leave DDP's expert gradient buffers unscaled and tag their params with the factor."""

    for buffer in ddp.expert_parallel_buffers:
        factor = float(buffer.gradient_scaling_factor)
        if factor == 1.0:
            continue
        buffer.gradient_scaling_factor = 1.0
        for bucket in buffer.buckets:
            bucket.gradient_scaling_factor = 1.0
        for param in buffer.params:
            param._primus_deferred_grad_scale = factor


def _token_grad_scale_enabled() -> bool:
    return os.environ.get("PRIMUS_FUSED_ADAM_TOKEN_GRAD_SCALE", "0") == "1"


# model chunk -> (the factor its gradient buffers still owe, Megatron's scale_gradients): the
# gradient scaling of the step in flight that Adam is to apply.
_DEFERRED_SCALE = weakref.WeakKeyDictionary()


def _defer_scale_gradients(ddp, scaling_factor, original) -> None:
    """``DistributedDataParallel.scale_gradients`` that leaves the buffers alone and remembers the
    factor. ``original``: Megatron's method, for a step that has to scale the buffers after all."""

    # the Adam kernel takes the factor as a host scalar. Megatron passes 1 / clamp(num_tokens, 1)
    # as a device tensor: this read waits for the backward
    factor = float(scaling_factor)
    kept = _DEFERRED_SCALE.get(ddp)
    if kept is not None:
        factor *= kept[0]
    _DEFERRED_SCALE[ddp] = (factor, original)


def _drop_deferred_scale(ddp) -> None:
    """The gradients a deferred factor belonged to are being zeroed."""

    _DEFERRED_SCALE.pop(ddp, None)


def _apply_deferred_scales() -> None:
    """Scale the gradient buffers by every factor still owed, the way Megatron does."""

    owed = list(_DEFERRED_SCALE.items())
    _DEFERRED_SCALE.clear()
    for ddp, (factor, original) in owed:
        if factor != 1.0:
            original(ddp, factor)


def _take_deferred_scale(optimizer) -> float:
    """The factor the model chunks of ``optimizer`` deferred in this step, for its Adams to apply
    (1.0 when none did). Called before the gradients are prepared: a state that one factor inside
    Adam cannot express is settled on the buffers here and gives 1.0."""

    if not _DEFERRED_SCALE:
        return 1.0
    children = getattr(optimizer, "chained_optimizers", None) or [optimizer]
    chunks, known = set(), True
    for child in children:
        if getattr(child, "is_stub_optimizer", False):
            continue
        model_chunks = getattr(child, "model_chunks", None)
        if model_chunks is None:
            known = False
            break
        chunks.update(model_chunks)
    factors = {factor for factor, _ in _DEFERRED_SCALE.values()}
    if known and len(factors) == 1 and set(_DEFERRED_SCALE) == chunks:
        _DEFERRED_SCALE.clear()
        return factors.pop()
    _apply_deferred_scales()
    return 1.0


def _defer_ddp_scale_gradients(ddp_type) -> None:
    """``ddp_type.scale_gradients`` remembers its factor for Adam; ``zero_grad_buffer`` forgets it."""

    original_scale_gradients = ddp_type.scale_gradients
    original_zero_grad_buffer = ddp_type.zero_grad_buffer

    @wraps(original_scale_gradients)
    def patched_scale_gradients(self, scaling_factor):
        _defer_scale_gradients(self, scaling_factor, original_scale_gradients)

    @wraps(original_zero_grad_buffer)
    def patched_zero_grad_buffer(self, *args, **kwargs):
        _drop_deferred_scale(self)
        return original_zero_grad_buffer(self, *args, **kwargs)

    ddp_type.scale_gradients = patched_scale_gradients
    ddp_type.zero_grad_buffer = patched_zero_grad_buffer


def _forget_scale_on_optimizer_zero_grad(optimizer_type) -> None:
    """``optimizer_type.zero_grad`` forgets the factors its model chunks deferred, as their
    ``zero_grad_buffer`` does. Megatron zeroes both at the start of every forward/backward pass,
    also of one the rerun state machine repeats before the optimizer steps; a patch that
    replaces ``zero_grad_buffer`` after this one (FP8 delayed scaling's streamed zeroing) takes
    the forgetting there with it, and the repeated pass's factor would multiply the first's.
    An optimizer that does not list its model chunks (Megatron's non-distributed ones, built
    over every chunk of the model) forgets every factor."""

    original_zero_grad = optimizer_type.zero_grad

    @wraps(original_zero_grad)
    def patched_zero_grad(self, *args, **kwargs):
        if _DEFERRED_SCALE:
            chunks = getattr(self, "model_chunks", None)
            if chunks is None:
                _DEFERRED_SCALE.clear()
            else:
                for chunk in chunks:
                    _drop_deferred_scale(chunk)
        return original_zero_grad(self, *args, **kwargs)

    optimizer_type.zero_grad = patched_zero_grad


def _settle_scale_before_prepare_grads(optimizer_type) -> None:
    """``optimizer_type.prepare_grads`` first scales the buffers by any factor still owed: a step
    that is not the chained step with the device clip (which takes the factor before it prepares
    the gradients) gets Megatron's scaled buffers."""

    original_prepare_grads = optimizer_type.prepare_grads

    @wraps(original_prepare_grads)
    def patched_prepare_grads(self, *args, **kwargs):
        if _DEFERRED_SCALE:
            _apply_deferred_scales()
        return original_prepare_grads(self, *args, **kwargs)

    optimizer_type.prepare_grads = patched_prepare_grads


def _install_token_grad_scale(ddp_type, optimizer_base, chained_type) -> None:
    """PRIMUS_FUSED_ADAM_TOKEN_GRAD_SCALE: ``ddp_type.scale_gradients`` is left to Adam, and every
    optimizer class under ``optimizer_base`` that prepares or zeroes gradients itself settles or
    forgets the factor there (``chained_type`` asks its children for both)."""

    _defer_ddp_scale_gradients(ddp_type)
    seen, stack = set(), [optimizer_base]
    while stack:
        optimizer_type = stack.pop()
        stack.extend(optimizer_type.__subclasses__())
        if optimizer_type in seen or optimizer_type is chained_type or optimizer_type is optimizer_base:
            continue
        seen.add(optimizer_type)
        if "prepare_grads" in vars(optimizer_type):
            _settle_scale_before_prepare_grads(optimizer_type)
        if "zero_grad" in vars(optimizer_type):
            _forget_scale_on_optimizer_zero_grad(optimizer_type)


def _grad_prescale(optimizer) -> float:
    """The gradient factor DDP deferred to Adam for this optimizer's params (1.0 if none)."""

    if not _expert_grad_scale_enabled() or getattr(optimizer, "is_stub_optimizer", False):
        return 1.0
    cached = getattr(optimizer, "_primus_grad_prescale", None)
    if cached is not None:
        return cached
    model_groups = getattr(optimizer, "model_float16_groups", None)
    if model_groups is None:
        raise RuntimeError("PRIMUS_FUSED_ADAM_EXPERT_GRAD_SCALE requires Megatron's DistributedOptimizer")
    scales = {
        getattr(param, "_primus_deferred_grad_scale", 1.0)
        for group in (*model_groups, *optimizer.model_fp32_groups)
        for param in group
    }
    if len(scales) > 1:
        raise RuntimeError(
            "PRIMUS_FUSED_ADAM_EXPERT_GRAD_SCALE found one optimizer with several deferred "
            f"gradient scales {sorted(scales)}; expert and dense params must use separate optimizers"
        )
    optimizer._primus_grad_prescale = scales.pop() if scales else 1.0
    return optimizer._primus_grad_prescale


def _clip_coeff(total_norm: float, max_norm: float) -> float:
    """Return Megatron's gradient clipping coefficient."""

    return min(1.0, float(max_norm) / (float(total_norm) + 1.0e-6))


def _grads_for_grad_norm(optimizer):
    """Gradients of the main norm. Megatron-core 0.19 renamed ``get_main_grads_for_grad_norm``."""

    getter = getattr(optimizer, "get_grads_for_grad_norm", None)
    if getter is None:
        getter = optimizer.get_main_grads_for_grad_norm
    return getter()


def _separate_grad_norm_groups() -> tuple:
    """Megatron-core 0.19's separately clipped grad-norm groups (MTP); none before it."""

    from megatron.core.optimizer import optimizer as mcore_optimizer

    return tuple(getattr(mcore_optimizer, "SEPARATE_GRAD_NORM_GROUPS", ()))


def _local_norm_squared(optimizer, grads_for_norm) -> torch.Tensor:
    from megatron.core.optimizer import clip_grads

    if not grads_for_norm:
        return torch.zeros(1, dtype=torch.float32, device="cuda")
    dummy_overflow_buf = getattr(optimizer, "_primus_norm_overflow_buf", None)
    grad_device = grads_for_norm[0].device
    if dummy_overflow_buf is None or dummy_overflow_buf.device != grad_device:
        dummy_overflow_buf = torch.zeros(1, dtype=torch.int, device=grad_device)
        optimizer._primus_norm_overflow_buf = dummy_overflow_buf
    local_norm, _ = clip_grads.multi_tensor_applier(
        clip_grads.l2_norm_impl,
        dummy_overflow_buf,
        [grads_for_norm],
        False,
    )
    return local_norm.square()


def _get_grad_norm_tensor(optimizer) -> torch.Tensor:
    """Megatron's FP32 L2 norm path without its final host synchronization."""

    children = getattr(optimizer, "chained_optimizers", None) or [optimizer]
    prescales = [_grad_prescale(child) for child in children]
    if all(scale == 1.0 for scale in prescales):
        total_norm_squared = _local_norm_squared(optimizer, _grads_for_grad_norm(optimizer))
    else:
        total_norm_squared = sum(
            _local_norm_squared(optimizer, _grads_for_grad_norm(child)) * (scale * scale)
            for child, scale in zip(children, prescales)
            if not getattr(child, "is_stub_optimizer", False)
        )

    torch.distributed.all_reduce(
        total_norm_squared,
        op=torch.distributed.ReduceOp.SUM,
        group=optimizer.get_grad_stats_parallel_group(),
    )
    return total_norm_squared.sqrt()


def _load_extension():
    global _extension
    if _extension is not None:
        return _extension

    from torch.utils.cpp_extension import load

    source = Path(__file__).with_name("fused_adam_clip_kernel.cu")
    # No -std flag: torch adds the one its headers need, and torch 2.14's need C++20.
    _extension = load(
        name=_EXTENSION_NAME,
        sources=[str(source)],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        with_cuda=True,
        verbose=False,
    )
    return _extension


def _metadata_key(chunk_size: int, tensor_lists, writeback_by_param_ptr) -> tuple[Any, ...]:
    return (
        int(chunk_size),
        tuple(
            (tensor.data_ptr(), tensor.numel(), tensor.dtype, tensor.device)
            for tensor_list in tensor_lists
            for tensor in tensor_list
        ),
        tuple(
            (
                tensor.data_ptr(),
                (
                    writeback_by_param_ptr.get(tensor.data_ptr()).data_ptr()
                    if tensor.data_ptr() in writeback_by_param_ptr
                    else 0
                ),
            )
            for tensor in tensor_lists[1]
        ),
    )


def _build_metadata(chunk_size: int, tensor_lists, writeback_by_param_ptr=None, param_remainders=False):
    """Device metadata of one Adam launch. ``param_remainders``: TE's five lists (grad, BF16 param, exp_avg,
    exp_avg_sq, int16 remainder) instead of its four FP32-param lists."""
    num_lists = 5 if param_remainders else 4
    if len(tensor_lists) != num_lists:
        raise RuntimeError(
            "PRIMUS_FUSED_ADAM_CLIP requires TE's four-list FP32 Adam path (grad, param, exp_avg, exp_avg_sq) "
            "or its five-list BF16 param + int16 remainder path, got "
            f"{len(tensor_lists)} lists for the {'remainder' if param_remainders else 'FP32-param'} path"
        )
    if param_remainders and writeback_by_param_ptr:
        raise RuntimeError(
            "PRIMUS_FUSED_ADAM_BF16_WRITEBACK has no FP32 master to write back with param remainders"
        )
    num_tensors = len(tensor_lists[0])
    if num_tensors == 0 or any(len(tensors) != num_tensors for tensors in tensor_lists):
        raise RuntimeError("PRIMUS_FUSED_ADAM_CLIP received inconsistent empty tensor lists")

    device = tensor_lists[0][0].device
    moment_dtype = tensor_lists[2][0].dtype
    grad_dtype = tensor_lists[0][0].dtype
    if grad_dtype not in (torch.float32, torch.bfloat16):
        raise RuntimeError(f"PRIMUS_FUSED_ADAM_CLIP requires FP32 or BF16 gradients, got {grad_dtype}")
    if moment_dtype not in (torch.float32, torch.bfloat16):
        raise RuntimeError(
            "PRIMUS_FUSED_ADAM_CLIP requires FP32 or BF16 Adam moments, got " f"{moment_dtype}"
        )
    addresses = []
    sizes = []
    block_to_tensor = []
    chunk_offsets = []
    total_chunks = 0
    writeback_by_param_ptr = writeback_by_param_ptr or {}

    for tensor_idx in range(num_tensors):
        tensors = [tensor_lists[list_idx][tensor_idx] for list_idx in range(num_lists)]
        if any(tensor.device != device for tensor in tensors):
            raise RuntimeError("PRIMUS_FUSED_ADAM_CLIP requires one device per Adam call")
        if param_remainders:
            expected_dtypes = (grad_dtype, torch.bfloat16, moment_dtype, moment_dtype, torch.int16)
        else:
            expected_dtypes = (grad_dtype, torch.float32, moment_dtype, moment_dtype)
        if any(tensor.dtype != expected for tensor, expected in zip(tensors, expected_dtypes)):
            dtypes = tuple(tensor.dtype for tensor in tensors)
            raise RuntimeError(
                "PRIMUS_FUSED_ADAM_CLIP requires uniform FP32/BF16 gradients, FP32 parameters (BF16 "
                "with int16 remainders), and matching FP32 or BF16 moments; tensor "
                f"{tensor_idx} has dtypes {dtypes}"
            )
        if any(not tensor.is_contiguous() for tensor in tensors):
            raise RuntimeError("PRIMUS_FUSED_ADAM_CLIP requires contiguous optimizer tensors")
        if any(tensor.numel() != tensors[0].numel() for tensor in tensors[1:]):
            raise RuntimeError("PRIMUS_FUSED_ADAM_CLIP received mismatched tensor sizes")

        writeback = writeback_by_param_ptr.get(tensors[1].data_ptr())
        if writeback is not None:
            if writeback.device != device or writeback.dtype != torch.bfloat16:
                raise RuntimeError(
                    "PRIMUS_FUSED_ADAM_BF16_WRITEBACK requires a BF16 destination " "on the optimizer device"
                )
            if not writeback.is_contiguous() or writeback.numel() != tensors[1].numel():
                raise RuntimeError("PRIMUS_FUSED_ADAM_BF16_WRITEBACK received an incompatible destination")
        addresses.extend(tensor.data_ptr() for tensor in tensors)
        if not param_remainders:
            addresses.append(0 if writeback is None else writeback.data_ptr())
        numel = tensors[0].numel()
        sizes.append(numel)
        chunk_offsets.append(total_chunks)
        chunks = (numel + chunk_size - 1) // chunk_size
        block_to_tensor.extend([tensor_idx] * chunks)
        total_chunks += chunks

    return (
        torch.tensor(addresses, dtype=torch.int64, device=device),
        torch.tensor(sizes, dtype=torch.int64, device=device),
        torch.tensor(block_to_tensor, dtype=torch.int32, device=device),
        torch.tensor(chunk_offsets, dtype=torch.int32, device=device),
        total_chunks,
        0 if moment_dtype == torch.float32 else 1,
        0 if grad_dtype == torch.float32 else 1,
        1 if param_remainders else 0,
    )


def _copy_model_grads_to_decoupled(distributed_optimizer) -> None:
    """Attach DDP gradient-buffer shards directly to FP32 master parameters."""

    if distributed_optimizer.is_stub_optimizer:
        return
    if distributed_optimizer.ddp_config.use_megatron_fsdp:
        raise RuntimeError("PRIMUS_FUSED_ADAM_BF16_GRAD does not support Megatron FSDP")

    def attach_group_grads(model_groups, shard_main_groups):
        for model_group, shard_main_group in zip(model_groups, shard_main_groups):
            for model_param, shard_main_param in zip(model_group, shard_main_group):
                param_range = distributed_optimizer._get_model_param_range_map(model_param)["param"]
                if param_range.size != shard_main_param.nelement():
                    raise RuntimeError("Gradient shard range does not match its FP32 master")
                model_grad = model_param.main_grad
                shard_model_grad = model_grad.view(-1)[param_range.start : param_range.end]
                if shard_model_grad.dtype not in (torch.bfloat16, torch.float32):
                    raise RuntimeError(
                        "PRIMUS_FUSED_ADAM_BF16_GRAD requires BF16 or FP32 DDP gradients, "
                        f"got {shard_model_grad.dtype}"
                    )
                shard_main_param.decoupled_grad = shard_model_grad

    attach_group_grads(
        distributed_optimizer.model_float16_groups,
        distributed_optimizer.shard_fp32_from_float16_groups,
    )
    attach_group_grads(
        distributed_optimizer.model_fp32_groups,
        distributed_optimizer.shard_fp32_groups,
    )


def _get_decoupled_grads_for_grad_norm(optimizer):
    """Megatron's grad-norm filtering applied to decoupled gradient views."""

    from megatron.core import tensor_parallel
    from megatron.core.transformer.module import param_is_not_shared

    grads_for_norm = []
    for param in optimizer.get_parameters():
        grad = getattr(param, "decoupled_grad", None)
        if (
            grad is not None
            and param_is_not_shared(param)
            and tensor_parallel.param_is_not_tensor_parallel_duplicate(
                param, getattr(optimizer, "tp_group", None)
            )
        ):
            grads_for_norm.append(grad)
    return grads_for_norm


def _prepare_bf16_writeback(distributed_optimizer, fused_adam_type) -> None:
    """Map each FP32 master shard to its BF16 parameter-buffer destination."""

    if not _bf16_writeback_enabled():
        return
    if getattr(distributed_optimizer, "is_stub_optimizer", False):
        return
    if distributed_optimizer.ddp_config.use_megatron_fsdp:
        raise RuntimeError("PRIMUS_FUSED_ADAM_BF16_WRITEBACK does not support Megatron FSDP")
    if distributed_optimizer.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
        if getattr(distributed_optimizer.optimizer, "store_param_remainders", False):
            # the remainder Adam updates the BF16 params themselves
            return
        raise RuntimeError("PRIMUS_FUSED_ADAM_BF16_WRITEBACK requires separate FP32 master parameters")

    inner_optimizer = distributed_optimizer.optimizer
    if not isinstance(inner_optimizer, fused_adam_type):
        raise TypeError("PRIMUS_FUSED_ADAM_BF16_WRITEBACK requires Transformer Engine FusedAdam")

    cached = getattr(distributed_optimizer, "_primus_bf16_writeback_cache", None)
    if cached is not None:
        writeback_by_param_ptr, writeback_tensors = cached
        inner_optimizer._primus_bf16_writeback_by_param_ptr = writeback_by_param_ptr
        inner_optimizer._primus_bf16_writeback_tensors = writeback_tensors
        distributed_optimizer._primus_bf16_writeback_active = True
        return

    writeback_by_param_ptr = {}
    writeback_tensors = []
    for shard_main_group, model_group in zip(
        distributed_optimizer.shard_fp32_from_float16_groups,
        distributed_optimizer.model_float16_groups,
    ):
        for shard_main_param, model_param in zip(shard_main_group, model_group):
            # GPT-OSS uses BF16 model buffers. Fail closed instead of bypassing
            # Megatron's separate FP8 quantization path for another workload.
            if model_param.dtype != torch.bfloat16:
                raise RuntimeError(
                    "PRIMUS_FUSED_ADAM_BF16_WRITEBACK requires BF16 model parameters, "
                    f"got {model_param.dtype}"
                )
            param_range_map = distributed_optimizer._get_model_param_range_map(model_param)
            world_range = param_range_map["gbuf_world_in_bucket"]
            if world_range.size != shard_main_param.nelement():
                raise RuntimeError("BF16 writeback shard range does not match its FP32 master")
            gbuf_index, _, bucket_id = distributed_optimizer.model_param_gbuf_map[model_param]
            param_buffer = distributed_optimizer.buffers[gbuf_index].buckets[bucket_id].param_data
            shard_model_param = param_buffer.view(-1)[world_range.start : world_range.end]
            if shard_model_param.dtype != torch.bfloat16:
                raise RuntimeError("PRIMUS_FUSED_ADAM_BF16_WRITEBACK requires a BF16 parameter buffer")
            writeback_by_param_ptr[shard_main_param.data_ptr()] = shard_model_param
            writeback_tensors.append(shard_model_param)

    expected_masters = sum(len(group) for group in distributed_optimizer.shard_fp32_from_float16_groups)
    if len(writeback_by_param_ptr) != expected_masters:
        raise RuntimeError("PRIMUS_FUSED_ADAM_BF16_WRITEBACK did not map every FP32 master")

    # Retain the views until the asynchronous Adam launch has consumed them.
    distributed_optimizer._primus_bf16_writeback_cache = (
        writeback_by_param_ptr,
        writeback_tensors,
    )
    inner_optimizer._primus_bf16_writeback_by_param_ptr = writeback_by_param_ptr
    inner_optimizer._primus_bf16_writeback_tensors = writeback_tensors
    distributed_optimizer._primus_bf16_writeback_active = True


def _copy_only_fp32_model_groups(distributed_optimizer) -> None:
    """Finish the copy pass for native FP32 model parameters only."""

    for shard_main_group, model_group in zip(
        distributed_optimizer.shard_fp32_groups,
        distributed_optimizer.model_fp32_groups,
    ):
        for shard_main_param, model_param in zip(shard_main_group, model_group):
            param_range_map = distributed_optimizer._get_model_param_range_map(model_param)
            world_range = param_range_map["gbuf_world_in_bucket"]
            if world_range.size != shard_main_param.nelement():
                raise RuntimeError("FP32 model shard range does not match its main parameter")
            gbuf_index, _, bucket_id = distributed_optimizer.model_param_gbuf_map[model_param]
            param_buffer = distributed_optimizer.buffers[gbuf_index].buckets[bucket_id].param_data
            shard_model_param = param_buffer.view(-1)[world_range.start : world_range.end]
            shard_model_param.copy_(shard_main_param)


def _chained_step_with_device_clip(optimizer, fused_adam_type):
    """Run ChainedOptimizer.step while deferring clipping to each fused Adam."""

    optimizer.grad_norms_by_group = {}
    # the per-token loss's gradient scale that scale_gradients left to Adam; taken (or settled on
    # the buffers) before the gradients are prepared
    token_scale = _take_deferred_scale(optimizer)
    found_inf_flag = optimizer.prepare_grads()
    if found_inf_flag:
        return False, None, None
    if not optimizer.grads_states_parallel_group_is_shared():
        raise RuntimeError(
            "PRIMUS_FUSED_ADAM_CLIP requires chained optimizers to share "
            "their gradient-statistics process group"
        )
    has_grad_norm_group = getattr(optimizer, "has_grad_norm_group", None)
    if has_grad_norm_group is not None and any(
        has_grad_norm_group(group) for group in _separate_grad_norm_groups()
    ):
        raise RuntimeError(
            "PRIMUS_FUSED_ADAM_CLIP clips with one global norm, but Megatron clips "
            "a separate grad-norm group (MTP) with its own"
        )

    grad_norm = _get_grad_norm_tensor(optimizer)
    if token_scale != 1.0:
        grad_norm = grad_norm * token_scale
    for child_optimizer in optimizer.chained_optimizers:
        if getattr(child_optimizer, "is_stub_optimizer", False):
            continue
        if not child_optimizer.get_parameters():
            continue
        if child_optimizer.config.clip_grad <= 0.0:
            raise RuntimeError("PRIMUS_FUSED_ADAM_CLIP requires a positive clip_grad")
        if math.isfinite(getattr(child_optimizer.config, "grad_norm_skip_threshold", math.inf)):
            raise RuntimeError(
                "PRIMUS_FUSED_ADAM_CLIP keeps the grad norm on the device and cannot "
                "apply grad_norm_skip_threshold"
            )
        inner_optimizer = child_optimizer.optimizer
        if not isinstance(inner_optimizer, fused_adam_type):
            raise TypeError(
                "PRIMUS_FUSED_ADAM_CLIP requires Transformer Engine FusedAdam, got "
                f"{type(inner_optimizer).__module__}.{type(inner_optimizer).__name__}"
            )
        inner_optimizer._primus_clip_norm = grad_norm
        inner_optimizer._primus_clip_max_norm = float(child_optimizer.config.clip_grad)
        inner_optimizer._primus_grad_prescale = _grad_prescale(child_optimizer) * token_scale
        _prepare_bf16_writeback(child_optimizer, fused_adam_type)

    num_zeros_in_grad = optimizer.count_zeros() if optimizer.config.log_num_zeros_in_grad else None
    update_successful = optimizer.step_with_ready_grads()
    return update_successful, _grad_norm_to_log(grad_norm), num_zeros_in_grad


def _grad_norm_to_log(grad_norm):
    """The device norm (0-d) on a step whose log line or TensorBoard record prints it, else None.

    Megatron reads it only there, as a Python float: on those steps the host waits for the norm after
    Adam has been launched, not before it (``light_log_sync_events`` copies it without a wait; with TP or
    PP > 1 Megatron's model-parallel max reads every step's norm on the host anyway). On the other steps
    nothing would read it, and returning it would only hold the tensor. None where Megatron's args are
    not initialized."""
    try:
        from megatron.training import get_args

        args = get_args()
    except Exception:  # noqa: BLE001 - no Megatron args (a unit test, a caller outside training)
        return None
    iteration = getattr(args, "curr_iteration", None)
    if iteration is None:
        return None
    intervals = [getattr(args, "log_interval", None)]
    if getattr(args, "tensorboard_dir", None):
        intervals.append(getattr(args, "tensorboard_log_interval", None))
    # Megatron logs iteration + 1 (it counts the step once it has run)
    if any(interval and (iteration + 1) % int(interval) == 0 for interval in intervals):
        return grad_norm.reshape(())
    return None


def _deferred_passthrough_reduce_max(value, *args, **kwargs):
    """TP1/PP1 model-parallel max, kept on the device. Megatron-core 0.19 passes ``group=``."""

    return value


def _install_patch() -> None:
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
    from megatron.core.optimizer.optimizer import ChainedOptimizer, MegatronOptimizer
    from megatron.core.optimizer.optimizer_config import OptimizerConfig
    from transformer_engine.pytorch.optimizers import FusedAdam

    if is_patched(FusedAdam, _PATCH_KEY):
        log_rank_0(f"[Patch:{_PATCH_KEY}] already installed; skipping.")
        return

    extension = _load_extension()
    original_adam_init = FusedAdam.__init__
    original_adam_step = FusedAdam.step
    original_scale_loss = MegatronOptimizer.scale_loss
    original_chained_get_loss_scale = ChainedOptimizer.get_loss_scale
    grads_for_norm_name = (
        "get_grads_for_grad_norm"
        if hasattr(MegatronOptimizer, "get_grads_for_grad_norm")
        else "get_main_grads_for_grad_norm"
    )
    original_get_main_grads = getattr(MegatronOptimizer, grads_for_norm_name)
    original_copy_model_grads = DistributedOptimizer._copy_model_grads_to_main_grads
    original_copy_main_params = DistributedOptimizer._copy_main_params_to_model_params
    original_collect_grads = DistributedOptimizer._collect_main_grad_data_for_unscaling
    original_zero_grad = DistributedOptimizer.zero_grad
    original_optimizer_config_post_init = OptimizerConfig.__post_init__

    @wraps(original_optimizer_config_post_init)
    def patched_optimizer_config_post_init(self):
        original_optimizer_config_post_init(self)
        if not _mcore_master_enabled():
            return
        if not self.use_precision_aware_optimizer:
            raise RuntimeError("PRIMUS_FUSED_ADAM_MCORE_MASTER requires use_precision_aware_optimizer")
        if self.main_params_dtype != torch.float32:
            raise RuntimeError("PRIMUS_FUSED_ADAM_MCORE_MASTER requires FP32 main_params_dtype")
        # MXFP4 is provided by Primus-Turbo rather than Megatron's fp8_recipe,
        # so upstream classifies it as the generic no-FP8 path and moves master
        # ownership into TE. Keep MCore's FP32 shards and use precision-aware
        # mode only to select BF16 moments.
        self.use_precision_aware_optimizer_no_fp8_or_ds_fp8 = False

    @wraps(original_adam_init)
    def patched_adam_init(self, *args, **kwargs):
        if kwargs.get("capturable", False):
            raise RuntimeError("PRIMUS_FUSED_ADAM_CLIP preserves TE's optimized non-capturable ROCm path")
        if _bf16_grad_enabled():
            kwargs["use_decoupled_grad"] = True
        original_adam_init(self, *args, **kwargs)
        self._primus_clip_norm = None
        self._primus_clip_max_norm = 1.0
        self._primus_grad_prescale = 1.0
        self._primus_adam_metadata_cache = {}
        self._primus_bf16_writeback_by_param_ptr = {}
        self._primus_bf16_writeback_tensors = []

        def launch(
            param_remainders,
            chunk_size,
            tensor_lists,
            lr,
            beta1,
            beta2,
            epsilon,
            step,
            mode,
            bias_correction,
            weight_decay,
        ):
            writeback_by_param_ptr = {} if param_remainders else self._primus_bf16_writeback_by_param_ptr
            key = (param_remainders, _metadata_key(chunk_size, tensor_lists, writeback_by_param_ptr))
            metadata = self._primus_adam_metadata_cache.get(key)
            if metadata is None:
                metadata = _build_metadata(chunk_size, tensor_lists, writeback_by_param_ptr, param_remainders)
                self._primus_adam_metadata_cache[key] = metadata
            (
                addresses,
                sizes,
                block_to_tensor,
                chunk_offsets,
                total_chunks,
                moment_dtype,
                grad_dtype,
                param_remainder,
            ) = metadata
            if self._primus_clip_norm is None:
                raise RuntimeError("PRIMUS_FUSED_ADAM_CLIP did not receive a device gradient norm")
            extension.fused_adam_clip(
                addresses,
                sizes,
                block_to_tensor,
                chunk_offsets,
                total_chunks,
                int(chunk_size),
                float(lr),
                float(beta1),
                float(beta2),
                float(epsilon),
                int(step),
                int(mode),
                int(bias_correction),
                float(weight_decay),
                int(moment_dtype),
                int(grad_dtype),
                int(param_remainder),
                self._primus_clip_norm,
                float(self._primus_clip_max_norm),
                float(self._primus_grad_prescale),
            )

        def fused_multi_tensor_adam(chunk_size, noop_flag, tensor_lists, *hyperparameters):
            del noop_flag
            launch(False, chunk_size, tensor_lists, *hyperparameters)

        def fused_multi_tensor_adam_param_remainder(chunk_size, noop_flag, tensor_lists, *hyperparameters):
            del noop_flag
            launch(True, chunk_size, tensor_lists, *hyperparameters)

        # FusedAdam.step calls these attributes through TE's existing
        # multi_tensor_applier, so all Python-side grouping remains unchanged.
        self.multi_tensor_adam = fused_multi_tensor_adam
        self.multi_tensor_adam_param_remainder = fused_multi_tensor_adam_param_remainder

    @wraps(original_adam_step)
    def patched_adam_step(self, closure=None, grad_scaler=None):
        if grad_scaler is not None:
            raise RuntimeError("PRIMUS_FUSED_ADAM_CLIP does not currently compose with an AMP GradScaler")
        if _DEFERRED_SCALE:
            # a step that prepared no gradients through Megatron's optimizers: scale the buffers now
            _apply_deferred_scales()
        try:
            return original_adam_step(self, closure=closure, grad_scaler=None)
        finally:
            self._primus_clip_norm = None
            self._primus_clip_max_norm = 1.0
            self._primus_grad_prescale = 1.0

    @wraps(original_scale_loss)
    def patched_scale_loss(self, loss):
        if _static_bf16_loss_scale_cpu_enabled() and _uses_static_bf16_unity_scale(self):
            return loss
        return original_scale_loss(self, loss)

    @wraps(original_chained_get_loss_scale)
    def patched_chained_get_loss_scale(self):
        if _static_bf16_loss_scale_cpu_enabled() and _uses_static_bf16_unity_scale(self):
            scale = getattr(self, "_primus_cpu_loss_scale_one", None)
            if scale is None:
                scale = torch.ones(1, dtype=torch.float32, device="cpu")
                self._primus_cpu_loss_scale_one = scale
            return scale
        return original_chained_get_loss_scale(self)

    def patched_copy_main_params_to_model_params(self):
        if not getattr(self, "_primus_bf16_writeback_active", False):
            return original_copy_main_params(self)
        try:
            # The Adam kernel already wrote all BF16 destinations. Native FP32
            # model groups, if present, still use Megatron's ordinary copy.
            _copy_only_fp32_model_groups(self)
        finally:
            self._primus_bf16_writeback_active = False

    @wraps(original_get_main_grads)
    def patched_get_main_grads_for_grad_norm(self, grad_norm_group=None):
        if grad_norm_group is not None:
            return original_get_main_grads(self, grad_norm_group)
        if not _bf16_grad_enabled():
            return original_get_main_grads(self)
        return _get_decoupled_grads_for_grad_norm(self)

    @wraps(original_copy_model_grads)
    def patched_copy_model_grads_to_main_grads(self):
        if not _bf16_grad_enabled():
            return original_copy_model_grads(self)
        return _copy_model_grads_to_decoupled(self)

    @wraps(original_collect_grads)
    def patched_collect_main_grad_data_for_unscaling(self):
        if not _bf16_grad_enabled():
            return original_collect_grads(self)
        return [
            param.decoupled_grad.data
            for group in self.optimizer.param_groups
            for param in group["params"]
            if getattr(param, "decoupled_grad", None) is not None
        ]

    @wraps(original_zero_grad)
    def patched_zero_grad(self, set_to_none: bool = True):
        result = original_zero_grad(self, set_to_none=set_to_none)
        if _bf16_grad_enabled():
            for group in self.optimizer.param_groups:
                for param in group["params"]:
                    param.decoupled_grad = None
        return result

    def patched_clip_grad_norm(self, clip_grad: float) -> None:
        # Preserve Megatron's norm kernel and global SUM reduction, but retain
        # the result on device and omit clip_grad_by_total_norm_fp32's scale pass.
        grad_norm = _get_grad_norm_tensor(self)
        inner_optimizer = self.optimizer
        if not isinstance(inner_optimizer, FusedAdam):
            raise TypeError(
                "PRIMUS_FUSED_ADAM_CLIP requires Transformer Engine FusedAdam, got "
                f"{type(inner_optimizer).__module__}.{type(inner_optimizer).__name__}"
            )
        inner_optimizer._primus_clip_norm = grad_norm
        inner_optimizer._primus_clip_max_norm = float(clip_grad)
        inner_optimizer._primus_grad_prescale = _grad_prescale(self)
        # Megatron only uses this return value for logging after the update.
        return _grad_norm_to_log(grad_norm)

    @torch.no_grad()
    def patched_chained_step(self):
        """ChainedOptimizer.step with device clipping delegated to each Adam."""
        return _chained_step_with_device_clip(self, FusedAdam)

    FusedAdam.__init__ = patched_adam_init
    FusedAdam.step = patched_adam_step
    MegatronOptimizer.scale_loss = patched_scale_loss
    ChainedOptimizer.get_loss_scale = patched_chained_get_loss_scale
    OptimizerConfig.__post_init__ = patched_optimizer_config_post_init
    setattr(MegatronOptimizer, grads_for_norm_name, patched_get_main_grads_for_grad_norm)
    MegatronOptimizer.clip_grad_norm = patched_clip_grad_norm
    ChainedOptimizer.step = patched_chained_step
    DistributedOptimizer._copy_main_params_to_model_params = patched_copy_main_params_to_model_params
    DistributedOptimizer._copy_model_grads_to_main_grads = patched_copy_model_grads_to_main_grads
    DistributedOptimizer._collect_main_grad_data_for_unscaling = patched_collect_main_grad_data_for_unscaling
    DistributedOptimizer.zero_grad = patched_zero_grad

    # The existing TP1/PP1 synchronization-skip patch has already established
    # that the model-parallel reduction is a no-op. Keep a tensor statistic on
    # device instead of converting it back to a host float after Adam.
    import megatron.training.training as megatron_training

    reduce_max_stat = megatron_training.reduce_max_stat_across_model_parallel_group
    if getattr(reduce_max_stat, "__name__", "") == "_passthrough_reduce_max":
        megatron_training.reduce_max_stat_across_model_parallel_group = _deferred_passthrough_reduce_max

    if _expert_grad_scale_enabled():
        from megatron.core.distributed.distributed_data_parallel import (
            DistributedDataParallel,
        )

        original_ddp_init = DistributedDataParallel.__init__

        @wraps(original_ddp_init)
        def patched_ddp_init(self, *args, **kwargs):
            original_ddp_init(self, *args, **kwargs)
            _defer_expert_grad_scaling(self)

        DistributedDataParallel.__init__ = patched_ddp_init

    if _token_grad_scale_enabled():
        from megatron.core.distributed.distributed_data_parallel import (
            DistributedDataParallel as ddp_type,
        )

        _install_token_grad_scale(ddp_type, MegatronOptimizer, ChainedOptimizer)

    mark_patched(FusedAdam, _PATCH_KEY)
    log_rank_0(
        f"[Patch:{_PATCH_KEY}] enabled: device gradient norm and clip coefficient "
        "are consumed inside the Primus HIP Adam kernel; host item() and standalone "
        "multi_tensor_scale are disabled"
        + (
            "; FP32-master to BF16 model-buffer writeback is fused into Adam."
            if _bf16_writeback_enabled()
            else "."
        )
        + (
            "; MCore's FP32 master shards are kept under the precision-aware optimizer."
            if _mcore_master_enabled()
            else ""
        )
        + ("; BF16 DDP gradient shards are consumed directly by Adam." if _bf16_grad_enabled() else "")
        + ("; expert gradient scaling is applied inside Adam." if _expert_grad_scale_enabled() else "")
        + (
            "; the per-token loss's gradient scaling is applied inside Adam."
            if _token_grad_scale_enabled()
            else ""
        )
        + (
            "; static BF16 unity loss scale is logged from CPU without a device sync."
            if _static_bf16_loss_scale_cpu_enabled()
            else ""
        )
    )


@register_patch(
    _PATCH_KEY,
    backend="megatron",
    phase="before_train",
    description="Fuse global gradient clipping into Transformer Engine FusedAdam",
    priority=39,
    condition=lambda ctx: _enabled(),
)
def patch_te_fused_adam_clip(ctx: PatchContext) -> None:
    del ctx
    _install_patch()
