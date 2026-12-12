###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Deeper distributed-optimizer parameter AllGather prefetch (env-gated).

Stock Megatron (overlap_param_gather, align_param_gather=False) dispatches the
first bucket group's AllGather lazily from the first forward pre-hook (the
embedding) and waits on it immediately, then dispatches exactly one bucket
group ahead from ``_ParamAndGradBucketGroup.finish_param_sync``. The AllGather
of group k+1 therefore cannot start before compute reaches the pre-hook of
group k, so the gather chain can never build a lead over compute.

PRIMUS_PARAM_GATHER_PREFETCH=<N>|all
    After a pre-hook waits on group k, keep groups k+1..k+N dispatched.
    Unset, ``0`` or ``1`` is the stock behaviour (the patch is not installed).
    Any other value stops the run with an error. The wrapped
    ``finish_param_sync`` always calls Megatron's with
    ``skip_next_bucket_dispatch=True`` and dispatches the chain itself, so
    Megatron's "next bucket already dispatched" order warning is never raised
    while the patch is installed; groups already dispatched are skipped.

Needs the distributed optimizer with ``overlap_param_gather`` (not
Megatron-FSDP). Options that dispatch parameter gathers outside the
pre-hook chain (``ddp_param_gather_after_optimizer``,
``overlap_param_gather_with_optimizer_step``, ``early_expert_param_gather``)
are refused, and so is the direct SDMA gather (``ENABLE_SDMA_ALLGATHER=1``
without ``MEGATRON_PARAM_GATHER_BACKEND=rccl_sdma``), whose single staging
buffer per process group cannot hold two gathers in flight. With
``align_param_gather`` (virtual pipeline stages) every pre-hook skips the next
dispatch, so the switch would do nothing: the patch is
not installed and says so.

A gather whose consumer never ran (dispatched, then the
``param_gather_dispatched`` flag was reset by ``finish_grad_sync`` while the
handle is still set) is waited on and discarded before a fresh gather is
started. ``disable_forward_pre_hook(param_sync=False)`` completes every
in-flight gather first, so that hook-less forwards never race an in-place
gather that was prefetched more than one group ahead.

Numerics are unchanged: the same in-place AllGathers run on the same buffers,
in the same chain order, only dispatched earlier during the forward pass. Every
reader of a bucket still waits on that bucket's handle in its forward
pre-hook. No buffer is allocated.
"""

from __future__ import annotations

import functools
import os

from primus.backends.megatron.patches.parallelism.sdma_param_all_gather_patches import (
    _sdma_allgather_enabled,
)
from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0

PREFETCH_ENV = "PRIMUS_PARAM_GATHER_PREFETCH"
_UNLIMITED = 1 << 30


def prefetch_depth() -> int:
    """Return the configured prefetch depth (1 = stock Megatron)."""
    raw = os.getenv(PREFETCH_ENV, "").strip().lower()
    if raw in ("", "0", "1"):
        return 1
    if raw == "all":
        return _UNLIMITED
    try:
        depth = int(raw)
    except ValueError:
        depth = 0
    if depth < 1:
        raise ValueError(f"{PREFETCH_ENV} must be unset, 0, a positive integer or 'all', got {raw!r}")
    return depth


def param_gather_prefetch_enabled(ctx: PatchContext) -> bool:
    if prefetch_depth() <= 1:
        return False
    args = get_args(ctx)
    if not args.use_distributed_optimizer or not args.overlap_param_gather:
        raise ValueError(f"{PREFETCH_ENV} needs use_distributed_optimizer and overlap_param_gather")
    conflicts = {
        "use_megatron_fsdp": args.use_megatron_fsdp,
        "overlap_param_gather_with_optimizer_step": args.overlap_param_gather_with_optimizer_step,
        # Primus options that not every config defines.
        "ddp_param_gather_after_optimizer": getattr(args, "ddp_param_gather_after_optimizer", 0),
        "early_expert_param_gather": getattr(args, "early_expert_param_gather", False),
        "ENABLE_SDMA_ALLGATHER=1": _sdma_allgather_enabled(ctx),
    }
    for name, on in conflicts.items():
        if on:
            raise ValueError(
                f"{PREFETCH_ENV} is not supported with {name}, which dispatches or stages parameter gathers "
                "its own way; use one"
            )
    if args.align_param_gather:
        log_rank_0(
            f"[Patch:megatron.distributed.param_gather_prefetch] {PREFETCH_ENV} has no effect with "
            "align_param_gather (every pre-hook skips the next dispatch); not installed"
        )
        return False
    return True


def drain_stale_handle(group) -> None:
    """Wait on and drop a gather that was dispatched but never consumed.

    Unlike ``ddp_head_bucket_patches.finish_stale_gather`` this does not run
    ``_post_param_sync``: the result is discarded and gathered again at once.

    ``finish_grad_sync`` resets ``param_gather_dispatched`` without touching
    the handle, so a stale handle shows up as "not dispatched, handle set".
    Its data may predate the latest optimizer step; it is completed (so the
    in-place buffer is no longer being written) and a fresh gather follows.
    """
    if not group.param_gather_dispatched and group.param_gather_handle is not None:
        group.param_gather_handle.wait()
        group.param_gather_handle = None


def dispatch_chain(group, count: int) -> None:
    """Dispatch up to ``count`` not-yet-dispatched groups along the chain."""
    while group is not None and count > 0:
        drain_stale_handle(group)
        if not group.param_gather_dispatched and group.param_gather_handle is None:
            group.start_param_sync()
        group = group.next_param_gather_bucket_group
        count -= 1


def make_finish_param_sync(original, depth: int):
    @functools.wraps(original)
    def finish_param_sync(self, skip_next_bucket_dispatch: bool = False):
        # Stock code dispatches the next group only when it actually waits on
        # this group's handle (handle present, or created by a lazy dispatch).
        drain_stale_handle(self)
        will_wait = self.param_gather_handle is not None or not self.param_gather_dispatched
        original(self, skip_next_bucket_dispatch=True)
        if will_wait and not skip_next_bucket_dispatch:
            dispatch_chain(self.next_param_gather_bucket_group, depth)

    finish_param_sync._primus_param_gather_prefetch = True
    return finish_param_sync


def make_disable_forward_pre_hook(original):
    @functools.wraps(original)
    def disable_forward_pre_hook(self, param_sync: bool = True):
        # With param_sync, Megatron's forced sync already waits on every handle.
        # Without it, finish the gathers still in flight (as the forced sync does:
        # wait, then post-process) so that no forward runs while one writes.
        if not param_sync:
            for group in self.bucket_groups + self.expert_parallel_bucket_groups:
                if group.param_gather_handle is not None:
                    group.start_param_sync(force_sync=True)
        return original(self, param_sync=param_sync)

    disable_forward_pre_hook._primus_param_gather_prefetch = True
    return disable_forward_pre_hook


@register_patch(
    "megatron.distributed.param_gather_prefetch",
    backend="megatron",
    phase="before_train",
    description=(
        "Keep distributed-optimizer parameter AllGathers N bucket groups ahead of the forward pre-hooks "
        "(PRIMUS_PARAM_GATHER_PREFETCH)."
    ),
    condition=param_gather_prefetch_enabled,
)
def patch_param_gather_prefetch(ctx: PatchContext) -> None:
    del ctx
    import megatron.core.distributed.param_and_grad_buffer as pgb
    from megatron.core.distributed.distributed_data_parallel import (
        DistributedDataParallel as DDP,
    )

    depth = prefetch_depth()
    bucket_group = pgb._ParamAndGradBucketGroup
    if not getattr(bucket_group.finish_param_sync, "_primus_param_gather_prefetch", False):
        bucket_group.finish_param_sync = make_finish_param_sync(bucket_group.finish_param_sync, depth)
    if not getattr(DDP.disable_forward_pre_hook, "_primus_param_gather_prefetch", False):
        DDP.disable_forward_pre_hook = make_disable_forward_pre_hook(DDP.disable_forward_pre_hook)

    log_rank_0(
        "[Patch:megatron.distributed.param_gather_prefetch] installed "
        f"depth={'all' if depth >= _UNLIMITED else depth}"
    )
