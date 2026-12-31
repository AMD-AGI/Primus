###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Return at once from a synchronous broadcast or all-reduce over a single-rank process group.

Over one rank both are an identity: the source of the broadcast is the rank itself, and every reduce op but
``PREMUL_SUM`` leaves the tensor as it is. PyTorch still creates the group's NCCL communicator for them at the first
call, and on gfx1250 one RCCL communicator takes about 3.6 GiB of device memory, a single-rank one too. With tensor
parallel size 1, ``get_batch_on_this_tp_rank`` broadcasts every batch tensor over the tensor-parallel group, so a
run holds such a communicator for collectives that change nothing.

The patch wraps ``torch.distributed.broadcast`` and ``torch.distributed.all_reduce``. A call over a group of one rank
(the default group too, in a run of one rank) returns without a collective, so its communicator is never created.
Asynchronous calls, ``PREMUL_SUM`` and calls while ``torch.compile`` traces go to PyTorch as before, as do groups of
two or more ranks. Callers that bound the functions before the patch is applied keep PyTorch's.
"""

import functools

import torch

from primus.core.patches import PatchContext, register_patch
from primus.core.utils.module_utils import log_rank_0

_PATCH_KEY = "megatron.distributed.skip_single_rank_collectives"


def _single_rank(group) -> bool:
    return not torch.compiler.is_compiling() and torch.distributed.get_world_size(group) == 1


def wrap_broadcast(original):
    @functools.wraps(original)
    def broadcast(tensor, src=None, group=None, async_op=False, **kwargs):
        if not async_op and _single_rank(group):
            return None
        return original(tensor, src, group=group, async_op=async_op, **kwargs)

    broadcast._primus_single_rank = True
    return broadcast


def wrap_all_reduce(original):
    @functools.wraps(original)
    def all_reduce(tensor, op=torch.distributed.ReduceOp.SUM, group=None, async_op=False):
        if not async_op and op != torch.distributed.ReduceOp.PREMUL_SUM and _single_rank(group):
            return None
        return original(tensor, op=op, group=group, async_op=async_op)

    all_reduce._primus_single_rank = True
    return all_reduce


@register_patch(
    _PATCH_KEY,
    backend="megatron",
    phase="before_train",
    description="Return at once from synchronous broadcasts and all-reduces over single-rank process groups",
)
def patch_skip_single_rank_collectives(ctx: PatchContext) -> None:
    dist = torch.distributed
    if getattr(dist.broadcast, "_primus_single_rank", False):
        return
    dist.broadcast = wrap_broadcast(dist.broadcast)
    dist.all_reduce = wrap_all_reduce(dist.all_reduce)
    log_rank_0(
        f"[Patch:{_PATCH_KEY}] synchronous broadcasts / all-reduces over single-rank groups return at once"
    )
