###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""FSDP2's reduce-scatters on the GPUs' copy engines: an all-to-all on RCCL's zero-CTA
symmetric-memory path, then the mean of the ranks' copies.

WHY:
  FSDP2's backward reduce-scatters run as RCCL kernels beside the weight-gradient GEMMs, which
  slow down while they overlap. Capping RCCL's channels does not help, because the GEMMs lose to
  the collective's memory traffic, not to the compute units it holds. RCCL has no copy-engine
  reduce-scatter, since it has to add, but its all-to-all on symmetric memory runs on the SDMA
  engines under NCCL_CTA_POLICY=2, and a reduce-scatter is an all-to-all of the chunks followed by
  a local sum.

WHAT:
  At the root FSDP2 state's lazy init (the first forward), gives every non-root FSDP2 unit, or
  those under ``fsdp_ce_reduce_scatter_modules``, a reduce-scatter that runs ``all_to_all_single``
  from FSDP2's input into a staging buffer, then ``torch.mean`` (``torch.sum`` for SUM, and the sum
  times the factor for FSDP2's premultiplied sum, which a gradient divide factor selects) over the
  ranks' copies into FSDP2's output. The root's own reduce-scatter stays on RCCL's kernels. Only the
  staging buffer comes from the NCCL symmetric-memory pool, which is what puts RCCL on the
  copy-engine path. FSDP2's own buffers stay ordinary memory: its reduce-scatter output becomes the
  sharded gradients, and taken from the pool those would pile up there until every unit needed
  fresh symmetric segments, each registration holding file descriptors until the process limit ran
  out. One staging buffer per process group serves every call: each call waits for the previous
  one's last read of it, whichever stream either runs on, and it grows to the largest unit's
  gradients (each growth registers the larger buffer, a collective). Other ops and async calls go
  to RCCL's reduce-scatter instead, with a warning the first time each happens. The symmetric-memory pools are kept alive at exit, and the requirement checks and
  the attaching are shared with the all-gather (``distributed/ce_common.py``).

  ``fsdp_ce_reduce_scatter_debug_check_calls: n`` also runs RCCL's reduce-scatter for the process's
  first n calls (the first units of the first backward) and logs the largest relative difference.
  Each compared call syncs the host: it is for validating the path on a new system or RCCL version,
  not for timed runs.

REQUIRES:
  The same as ``distributed/ce_all_gather.py``: Linux 6.8 or newer, a torch 2.15 release or newer,
  an RCCL with copy-engine collectives, ``NCCL_CTA_POLICY=2`` and ``NCCL_CUMEM_ENABLE=1`` in every
  rank's environment before NCCL initializes, and a process-group engine whose communicator NCCL
  symmetric memory can find (``TORCH_DIST_USE_NCCL2=1`` on torch 2.15; checked at the first
  forward), on every rank; without them the patch is not applied on any rank. At least 4 hardware
  queues per GPU (``GPU_MAX_HW_QUEUES``), as for the all-gathers: with fewer the patch still
  applies, with a warning. Memory: the staging buffer, the size of the
  largest unit's gradients in the reduce dtype, and the smaller ones it outgrew, which stay in the
  symmetric-memory pool.

NUMERICS:
  The mean adds the ranks' copies in FP32 and rounds once to the reduce dtype (``fsdp.reduce_dtype``;
  BF16 in the FLUX.1 recipes), in another order than RCCL's ring, which with a BF16 reduce dtype
  also rounds after each of its steps. Gradients therefore differ from the default run in the last
  bits, by more with BF16. A premultiplied sum scales the FP32 sum before it rounds.

Settings (module config, ``primus_perf:`` section):
    fsdp_ce_reduce_scatter: false                  apply this patch
    fsdp_ce_reduce_scatter_modules: ""             comma-separated module-path prefixes, relative to
                                                   the root FSDP2 module; empty: every unit but the root
    fsdp_ce_reduce_scatter_debug_check_calls: 0    compare the first n calls with RCCL's reduce-scatter
"""
from __future__ import annotations

import logging

from primus.backends.automodel import options
from primus.backends.automodel.distributed import ce_common

logger = logging.getLogger(__name__)

_SECTION = "primus_perf"
SPEC = ce_common.CopyEngineCollective(
    tag="PrimusCEReduceScatter",
    kind="reduce-scatter",
    setting=f"{_SECTION}.fsdp_ce_reduce_scatter",
    modules_setting=f"{_SECTION}.fsdp_ce_reduce_scatter_modules",
    attached_attr="_primus_ce_reduce_scatter",
    group_attr="_reduce_scatter_process_group",
    setter="set_custom_reduce_scatter",
)
# Calls compared with RCCL's reduce-scatter so far, in this process.
_checked = [0]
# How many calls to compare (fsdp_ce_reduce_scatter_debug_check_calls), read by install().
_check_calls = [0]


def is_enabled() -> bool:
    return options.flag(SPEC.setting)


def _comm_class(check_calls: int):
    import torch
    import torch.distributed as dist
    from torch.distributed import _symmetric_memory as symm_mem
    from torch.distributed.fsdp._fully_shard._fsdp_api import ReduceScatter
    from torch.distributed.fsdp._fully_shard._fsdp_collectives import DefaultAllocMixin

    ReduceOp = dist.ReduceOp

    class CopyEngineReduceScatter(DefaultAllocMixin, ReduceScatter):
        def __init__(self, group) -> None:
            symm_mem.set_backend("NCCL")
            # The communicator must exist before the first rendezvous.
            dist.barrier(group=group)
            self._staging = None
            # Recorded after each call's last read of the staging buffer.
            self._staging_free = None

        def _staging_for(self, input_tensor, group):
            nbytes = input_tensor.numel() * input_tensor.element_size()
            if self._staging is None or self._staging.numel() < nbytes:
                with torch.cuda.use_mem_pool(symm_mem.get_mem_pool(input_tensor.device)):
                    self._staging = torch.empty(nbytes, dtype=torch.uint8, device=input_tensor.device)
                symm_mem.rendezvous(self._staging, group=group.group_name)
            return self._staging[:nbytes].view(input_tensor.dtype)

        def __call__(self, output_tensor, input_tensor, group, op, async_op=False):
            stream = torch.cuda.current_stream()
            # A premultiplied sum arrives as a ReduceOp object, which the RedOpType values do not compare
            # equal to; AVG and SUM arrive as RedOpType values, which have no .op.
            red_op = getattr(op, "op", op)
            fallback = None
            if async_op:
                fallback = ("async", "Async reduce-scatters")
            elif red_op not in (ReduceOp.AVG, ReduceOp.SUM, ReduceOp.PREMUL_SUM):
                fallback = ("op", "Reduce-scatters with ops other than AVG, SUM and a premultiplied sum")
            if fallback is not None:
                ce_common.warn_fallback(SPEC, *fallback)
                return dist.reduce_scatter_tensor(
                    output_tensor, input_tensor, group=group, op=op, async_op=async_op
                )
            if self._staging_free is not None:
                stream.wait_event(self._staging_free)
            staging = self._staging_for(input_tensor, group)
            # An outgrown buffer is freed while earlier calls on other streams may still read it.
            staging.record_stream(stream)
            dist.all_to_all_single(staging, input_tensor, group=group)
            copies = staging.view(group.size(), -1)
            if red_op == ReduceOp.AVG:
                torch.mean(copies, dim=0, out=output_tensor)
            elif red_op == ReduceOp.SUM:
                torch.sum(copies, dim=0, out=output_tensor)
            else:
                output_tensor.copy_(torch.sum(copies, dim=0, dtype=torch.float32).mul_(op.factor))
            if self._staging_free is None:
                self._staging_free = torch.cuda.Event()
            self._staging_free.record(stream)
            if _checked[0] < check_calls:
                _checked[0] += 1
                ref = torch.empty_like(output_tensor)
                dist.reduce_scatter_tensor(ref, input_tensor, group=group, op=op)
                scale = ref.float().abs().max().clamp_min(1e-30)
                err = ((output_tensor.float() - ref.float()).abs().max() / scale).item()
                logger.info(
                    "[%s] check %d (%d elements): max |diff| / max |RCCL| = %.2e",
                    SPEC.tag,
                    _checked[0],
                    input_tensor.numel(),
                    err,
                )
            return None

    return CopyEngineReduceScatter


def _attach(root_state, prefixes: list[str], ready: bool) -> None:
    ce_common.attach(SPEC, root_state, prefixes, lambda: _comm_class(_check_calls[0]), ready)


def install() -> bool:
    """Read the debug-check count, so that a malformed value fails while the trainer is built rather
    than at the first forward, then install (``ce_common.install``)."""
    _check_calls[0] = options.integer(f"{_SECTION}.fsdp_ce_reduce_scatter_debug_check_calls", 0)
    return ce_common.install(SPEC, _attach)
