###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Qwen4 context parallelism: contiguous all-gather CP shards.

Qwen4 runs CP in the all-gather layout (miles ``--allgather-cp``, as GLM-5.3 does): the packed THD
stream, padded to a multiple of ``cp_size``, is cut into ``cp_size`` contiguous slices and rank
``r`` holds slice ``r``. ``packed_seq_params.cu_seqlens_q`` keeps the global boundaries, so a
sequence may straddle ranks. Per module:

* GDN: fla's state-passing CP on the contiguous slice (conv halo and recurrent state are passed
  between neighbouring ranks inside fla).
* QSA attention: local queries attend to all-gathered K/V; the frozen indexer scores local
  queries against all-gathered compressed index keys.
* PLE: n-gram ids from all-gathered ``input_ids``; the dilated conv's look-back rows of the
  hidden streams come from the previous rank as a halo whose gradient is sent back.
* Hyper-connections, MoE, embedding and output layer are token-local.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.distributed as dist
from torch import Tensor

__all__ = [
    "cp_state",
    "gather_sequence",
    "global_positions",
    "halo_from_previous_rank",
    "local_token_offset",
]


def cp_state() -> Tuple[int, int, Optional[dist.ProcessGroup]]:
    """``(cp_size, cp_rank, cp_group)``; size 1 and no group when Megatron CP is off."""
    from megatron.core import parallel_state

    if not parallel_state.model_parallel_is_initialized():
        return 1, 0, None
    size = int(parallel_state.get_context_parallel_world_size() or 1)
    if size <= 1:
        return 1, 0, None
    return size, int(parallel_state.get_context_parallel_rank()), parallel_state.get_context_parallel_group()


def local_token_offset(local_len: int, cp_rank: int) -> int:
    return local_len * cp_rank


def check_contiguous_shard(cu_seqlens: Optional[Tensor], local_len: int, cp_size: int, cu_seqlens_host=None) -> None:
    if cu_seqlens is None:
        raise ValueError("Qwen4 context parallelism needs packed THD input (packed_seq_params)")
    total = int(cu_seqlens_host[-1]) if cu_seqlens_host is not None else int(cu_seqlens[-1])
    if local_len * cp_size != total:
        raise ValueError(
            f"Qwen4 CP expects contiguous all-gather shards (--allgather-cp): local {local_len} * cp {cp_size} "
            f"!= packed total {total}"
        )


class _AllGatherSequence(torch.autograd.Function):
    """Concatenate equal token shards; backward reduce-scatters the token axis."""

    @staticmethod
    def forward(ctx, x: Tensor, group) -> Tensor:
        ctx.group = group
        out = x.new_empty((x.shape[0] * dist.get_world_size(group), *x.shape[1:]))
        dist.all_gather_into_tensor(out, x.contiguous(), group=group)
        return out

    @staticmethod
    def backward(ctx, grad: Tensor):
        world = dist.get_world_size(ctx.group)
        out = grad.new_empty((grad.shape[0] // world, *grad.shape[1:]))
        dist.reduce_scatter_tensor(out, grad.contiguous(), op=dist.ReduceOp.SUM, group=ctx.group)
        return out, None


def gather_sequence(x: Tensor, group, *, grad: bool) -> Tensor:
    """All-gather token shards along dim 0 over ``group`` (no-op without a group)."""
    if group is None:
        return x
    if grad and x.requires_grad:
        return _AllGatherSequence.apply(x, group)
    out = x.new_empty((x.shape[0] * dist.get_world_size(group), *x.shape[1:]))
    dist.all_gather_into_tensor(out, x.contiguous(), group=group)
    return out


class _HaloFromPrevious(torch.autograd.Function):
    """Rank ``r`` receives rank ``r - 1``'s last rows (zeros on rank 0); the gradient of the
    received rows goes back to rank ``r - 1``'s tail."""

    @staticmethod
    def forward(ctx, tail: Tensor, group) -> Tensor:
        ctx.group = group
        world, rank = dist.get_world_size(group), dist.get_rank(group)
        tails = tail.new_empty((world, *tail.shape))
        dist.all_gather_into_tensor(tails, tail.contiguous(), group=group)
        return tails[rank - 1].clone() if rank > 0 else torch.zeros_like(tail)

    @staticmethod
    def backward(ctx, grad: Tensor):
        group = ctx.group
        world, rank = dist.get_world_size(group), dist.get_rank(group)
        grads = grad.new_empty((world, *grad.shape))
        dist.all_gather_into_tensor(grads, grad.contiguous(), group=group)
        return (grads[rank + 1].clone() if rank + 1 < world else torch.zeros_like(grad)), None


def halo_from_previous_rank(x: Tensor, rows: int, group) -> Tensor:
    """The ``rows`` tokens preceding this rank's contiguous shard ``x`` (dim 0)."""
    if x.shape[0] < rows:
        raise ValueError(f"CP shard of {x.shape[0]} tokens is shorter than the {rows}-token halo")
    return _HaloFromPrevious.apply(x[-rows:], group)


def global_positions(cu_seqlens: Tensor, local_len: int, cp_rank: int, cp_size: int) -> Tensor:
    """Per-sequence positions of this rank's tokens in the global packed stream."""
    from primus.backends.megatron.core.transformer.qwen4_moe.qsa_indexer import packed_positions

    start = local_token_offset(local_len, cp_rank)
    return packed_positions(cu_seqlens, local_len * cp_size, cu_seqlens.device)[start : start + local_len]
