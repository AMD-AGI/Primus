###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Skip the gradient reduce-scatter and parameter all-gather of a bucket whose data-parallel group is a single rank.

With expert parallelism over the whole data-parallel group (e.g. EP 4 on 4 GPUs) the experts' gradient buckets
reduce over a group of one. Megatron still issues the distributed optimizer's reduce-scatter for them, and RCCL runs
a one-rank reduce-scatter as a kernel that reads and rewrites the whole bucket: an identity, since the rank's shard
is the whole bucket and SUM / AVG over one rank changes nothing. For fp32 expert gradients that is a full pass over
the largest gradient buffer every step.

The patch replaces three names in ``megatron.core.distributed.param_and_grad_buffer`` for single-rank groups only:
``_coalescing_manager`` yields a handle whose ``wait()`` returns at once, and ``dist_reduce_scatter_func`` /
``dist_all_gather_func`` (the parameter all-gather shares the coalescing manager) return without a collective (an
output that does not alias the input is copied on the current stream). Everything ``start_grad_sync`` does before the
collective still runs: the gradient scaling, and the held-gradient flushes other patches put in front of it. Groups
of two or more ranks, other reduce ops and the all-reduce path are unchanged.

Opt-in (default off):

    ddp_skip_single_rank_grad_reduce: true
"""

import contextlib
import functools

import torch

from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0

_PATCH_KEY = "megatron.ddp.skip_single_rank_grad_reduce"
_IDENTITY_OPS = (torch.distributed.ReduceOp.SUM, torch.distributed.ReduceOp.AVG)


class _Done:
    """The handle of a collective that had nothing to do."""

    def wait(self):
        return None

    def is_completed(self):
        return True


def _single_rank(group) -> bool:
    return group is not None and torch.distributed.get_world_size(group) == 1


def wrap_coalescing_manager(original):
    @contextlib.contextmanager
    def _nothing_to_coalesce():
        yield _Done()

    @functools.wraps(original)
    def coalescing_manager(group=None, device=None, async_ops=False):
        if _single_rank(group):
            return _nothing_to_coalesce()
        return original(group, device=device, async_ops=async_ops)

    return coalescing_manager


def wrap_reduce_scatter(original):
    @functools.wraps(original)
    def reduce_scatter(output, input, op=torch.distributed.ReduceOp.SUM, group=None, async_op=False):
        if not _single_rank(group):
            return original(output, input, op=op, group=group, async_op=async_op)
        if op not in _IDENTITY_OPS:
            # not an identity over one rank: run it, synchronously, as no coalescing manager collects it
            original(output, input, op=op, group=group, async_op=False)
            return _Done() if async_op else None
        if output.data_ptr() != input.data_ptr():
            output.copy_(input.view_as(output))
        return _Done() if async_op else None

    return reduce_scatter


def wrap_all_gather(original):
    @functools.wraps(original)
    def all_gather(output, input, group=None, async_op=False):
        if not _single_rank(group):
            return original(output, input, group=group, async_op=async_op)
        if output.data_ptr() != input.data_ptr():
            output.copy_(input.view_as(output))
        return _Done() if async_op else None

    return all_gather


def _enabled(ctx: PatchContext) -> bool:
    return bool(getattr(get_args(ctx), "ddp_skip_single_rank_grad_reduce", False))


@register_patch(
    _PATCH_KEY,
    backend="megatron",
    phase="before_train",
    description="Skip the gradient / parameter collectives of buckets whose data-parallel group is a single rank",
    condition=_enabled,
)
def patch_skip_single_rank_grad_reduce(ctx: PatchContext) -> None:
    import megatron.core.distributed.param_and_grad_buffer as pgb

    if getattr(pgb, "_primus_skip_single_rank_grad_reduce", False):
        return
    pgb._coalescing_manager = wrap_coalescing_manager(pgb._coalescing_manager)
    pgb.dist_reduce_scatter_func = wrap_reduce_scatter(pgb.dist_reduce_scatter_func)
    pgb.dist_all_gather_func = wrap_all_gather(pgb.dist_all_gather_func)
    pgb._primus_skip_single_rank_grad_reduce = True
    log_rank_0(
        f"[Patch:{_PATCH_KEY}] gradient / parameter collectives skipped for single-rank data-parallel groups"
    )
