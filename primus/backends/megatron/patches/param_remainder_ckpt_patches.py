###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""FP32 master weights in the distributed optimizer's checkpoint under ``store_param_remainders``.

With ``use_precision_aware_optimizer`` (FP32 ``main_params_dtype``, BF16 params), Transformer Engine's FusedAdam
keeps each FP32 master as the BF16 param it steps plus an int16 ``master_param`` state holding the master's low
16 bits. ``DistributedOptimizer._get_main_param_and_optimizer_states`` saves that state as the "param": the
checkpoint holds remainders, which rebuild the masters only together with the BF16 weights saved with them, and
a run with FP32 masters cannot load it, nor this run one of FP32 masters (``dp_zero_gather_scatter`` gathers the
remainders into FP32 buffers, whose load then fails too). An FP32 param of a BF16 model (a router weight, a
gate) is stepped in place, and TE's ``master_param`` state of it, which the checkpoint saved, is the never
updated initial copy.

The patch saves the FP32 master rebuilt from the BF16 shard and its remainder, and an FP32 param's shard itself,
as the optimizer without the precision-aware path does; a load splits the master into the BF16 shard and its
remainder (int16 "param"s of a checkpoint the unpatched path saved load unchanged), and copies an FP32 param
into its shard. The BF16 shard written by the load is the master rounded as TE rounds it, which a checkpoint of
FP32 masters may not have stored (it rounds ties to even): the rest of a BF16 param, owned by other data-parallel
ranks, takes their value at the next parameter all-gather.
"""

import torch

from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0

_PATCH_KEY = "megatron.optimizer.param_remainder_ckpt"
PATCHED_ATTR = "_primus_param_remainder_ckpt"


def join_param_remainder(param: torch.Tensor, remainder: torch.Tensor) -> torch.Tensor:
    """FP32 masters from BF16 params and int16 remainders in TE's encoding (the param is the master rounded to
    nearest, ties away from zero, so a remainder with its top bit set marks a param rounded up)."""
    low = remainder.to(torch.int32) & 0xFFFF
    high = ((param.view(torch.int16).to(torch.int32) & 0xFFFF) - (low >> 15)) & 0xFFFF
    return ((high << 16) | low).view(torch.float32)


def split_param_remainder(master: torch.Tensor):
    """Inverse of :func:`join_param_remainder`: (BF16 params, int16 remainders) of FP32 masters."""
    bits = master.contiguous().view(torch.int32)
    low = bits & 0xFFFF
    high = ((bits >> 16) + (low >> 15)) & 0xFFFF
    as_int16 = lambda x: (x - ((x >> 15) << 16)).to(torch.int16)
    return as_int16(high).view(torch.bfloat16), as_int16(low)


def _stores_param_remainders(optimizer) -> bool:
    return (
        not getattr(optimizer, "is_stub_optimizer", False)
        and getattr(optimizer.config, "use_precision_aware_optimizer_no_fp8_or_ds_fp8", False)
        and getattr(optimizer.optimizer, "store_param_remainders", False)
    )


def _optimizer_shard(optimizer, model_param) -> torch.Tensor:
    group_index, group_order = optimizer.model_param_group_index_map[model_param]
    return optimizer.optimizer.param_groups[group_index]["params"][group_order]


def get_main_param_and_optimizer_states(optimizer, model_param, original):
    """``original`` (Megatron's method) with an FP32 "param": the rebuilt master of a BF16 shard, the shard of an
    FP32 param."""
    tensors = original(optimizer, model_param)
    if not _stores_param_remainders(optimizer):
        return tensors
    shard = _optimizer_shard(optimizer, model_param)
    if shard.dtype == torch.bfloat16 and tensors["param"].dtype == torch.int16:
        tensors["param"] = join_param_remainder(shard.detach(), tensors["param"])
    elif shard.dtype == torch.float32:
        tensors["param"] = shard.detach()
    return tensors


def set_main_param_and_optimizer_states(optimizer, model_param, tensors, original):
    """``original`` (Megatron's method) taking an FP32 "param": split into the BF16 shard and its remainder, or
    copied into an FP32 param's shard."""
    param = tensors.get("param")
    if not _stores_param_remainders(optimizer) or not isinstance(param, torch.Tensor):
        return original(optimizer, model_param, tensors)
    shard = _optimizer_shard(optimizer, model_param)
    tensors = dict(tensors)
    with torch.no_grad():
        if shard.dtype == torch.bfloat16 and param.dtype != torch.int16:
            bf16, remainder = split_param_remainder(param.to(device=shard.device, dtype=torch.float32))
            shard.copy_(bf16)
            tensors["param"] = remainder
        elif shard.dtype == torch.float32:
            shard.copy_(param)
            del tensors["param"]
    return original(optimizer, model_param, tensors)


@register_patch(
    _PATCH_KEY,
    backend="megatron",
    phase="before_train",
    description=(
        "Distributed-optimizer checkpoints hold FP32 master weights (not TE's int16 remainders) under "
        "use_precision_aware_optimizer + store_param_remainders"
    ),
    condition=lambda ctx: getattr(get_args(ctx), "use_precision_aware_optimizer", False),
)
def patch_param_remainder_ckpt(ctx: PatchContext) -> None:
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

    original_get = DistributedOptimizer._get_main_param_and_optimizer_states
    if getattr(original_get, PATCHED_ATTR, False):
        return
    original_set = DistributedOptimizer._set_main_param_and_optimizer_states

    def _get_main_param_and_optimizer_states(self, model_param):
        return get_main_param_and_optimizer_states(self, model_param, original_get)

    def _set_main_param_and_optimizer_states(self, model_param, tensors):
        return set_main_param_and_optimizer_states(self, model_param, tensors, original_set)

    setattr(_get_main_param_and_optimizer_states, PATCHED_ATTR, True)
    DistributedOptimizer._get_main_param_and_optimizer_states = _get_main_param_and_optimizer_states
    DistributedOptimizer._set_main_param_and_optimizer_states = _set_main_param_and_optimizer_states
    log_rank_0(
        f"[Patch:{_PATCH_KEY}] the distributed optimizer's checkpoint holds FP32 master weights under "
        "store_param_remainders"
    )
