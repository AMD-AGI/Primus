###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""FSDP2 parameter all-gathers on the GPU copy engines, shared by the diffusion and AutoModel backends.

Two implementations of FSDP2's custom all-gather (``FSDPModule.set_custom_all_gather``):

- ``symm``: RCCL's own copy-engine all-gather. FSDP's all-gather runs on a zero-CTA twin of the FSDP
  group (``_prepare_rccl_sdma_groups``) over symmetric-memory buffers (torch's ``SymmMemAllGather``),
  at any node count.
- ``copy``: HIP IPC copies through Primus-Turbo symmetric memory
  (``primus/backends/megatron/core/distributed/sdma_param_gather.py``), one node only. That module
  falls back to ``torch.distributed.all_gather_into_tensor`` with a warning when it cannot copy.

The code lives here rather than in ``primus.backends.diffusion.trainers.fsdp2`` so that the AutoModel
backend can use it without importing the diffusion package, which registers its backend and imports its
trainers. The diffusion trainer imports these names from here. Keep this module light: torch only, no
backend packages.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

try:
    from torch.distributed.fsdp._fully_shard._fsdp_api import AllGather
except ImportError:
    # Only the copy implementation needs this private symbol. Importing this module
    # should still succeed on a torch that does not have it.
    AllGather = None

_SDMA_PARAM_GATHER = None


def _sdma_param_gather_module():
    """Load ``sdma_param_gather.py`` by path, without importing the Megatron package."""
    global _SDMA_PARAM_GATHER
    if _SDMA_PARAM_GATHER is None:
        import importlib.util
        from pathlib import Path

        path = Path(__file__).resolve().parents[2] / "backends/megatron/core/distributed/sdma_param_gather.py"
        spec = importlib.util.spec_from_file_location("_flux_sdma_param_gather", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _SDMA_PARAM_GATHER = module
    return _SDMA_PARAM_GATHER


def _sdma_all_gather():
    """The copy-engine ``all_gather_into_tensor`` of ``sdma_param_gather.py``."""
    return _sdma_param_gather_module().all_gather_into_tensor_sdma


if AllGather is not None:

    class _CopyEngineAllGather(AllGather):
        """Parameter all-gather on the GPU copy engines.

        Copies are queued on side streams, then the FSDP all-gather stream waits
        for those streams. That wait is device-side, so the host returns before
        the copies finish and FSDP's completion event overlaps them with compute.
        """

        def allocate(self, size, *, dtype, device):
            return torch.empty(*size, dtype=dtype, device=device)

        def __call__(self, output_tensor, input_tensor, group, async_op=False):
            del async_op
            handle = _sdma_all_gather()(output_tensor, input_tensor, group=group, async_op=True)
            # Queue the stream dependency. FSDP only waits on a dist.Work, so the
            # completion event recorded on this stream is what overlaps the copies.
            handle.wait()
            return None

else:

    class _CopyEngineAllGather:  # type: ignore[no-redef]
        def __init__(self):
            raise ImportError(
                "FSDP_ALL_GATHER_IMPL=copy requires "
                "torch.distributed.fsdp._fully_shard._fsdp_api.AllGather"
            )


# FSDP all-gather group ranks -> (zero-CTA RCCL twin of that group, spans more than one node)
_RCCL_SDMA_GROUPS: dict[tuple[int, ...], tuple[dist.ProcessGroup, bool]] = {}
_RCCL_SDMA_ALL_GATHER_CLS = None


class _DefaultGroupUnbound:
    """Clear the default group's bound device inside the block, and put it back after.

    A default group created with ``init_process_group(device_id=...)`` (AutoModel does
    this, the diffusion trainer does not) has a bound device, and ``new_group`` then
    splits every new group from it. ``nccl-lazy`` accepts only a ``ProcessGroupNCCLLazy``
    parent and fails with "Expected split_from to be ProcessGroupNCCLLazy". Without a
    bound device, ``new_group`` creates the twin unsplit, as in the diffusion trainer.
    """

    def __enter__(self):
        self._group = dist.distributed_c10d._get_default_group() if dist.is_initialized() else None
        self._device = getattr(self._group, "bound_device_id", None)
        if self._device is not None:
            self._group.bound_device_id = None
        return self

    def __exit__(self, *exc):
        if self._device is not None:
            self._group.bound_device_id = self._device
        return False


def _raise_open_file_limit() -> None:
    """Raise this process's soft open-file limit to its hard limit.

    RCCL's copy-engine all-gather registers the symmetric-memory buffers with every
    peer, and its proxy passes each cuMem handle as a file descriptor. At a soft limit
    of 1024, the default in a container, the proxy fails with "Too many open files"
    and the ranks wait on each other until they time out.
    """
    try:
        import resource
    except ImportError:  # not POSIX
        return
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft == hard:
        return
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
    except (ValueError, OSError) as exc:
        import logging

        logging.getLogger(__name__).warning(
            "Could not raise the open-file limit from %s to %s (%s); the copy-engine all-gather may fail "
            "with 'Too many open files'.",
            soft,
            hard,
            exc,
        )


def _prepare_rccl_sdma_groups(fsdp_group: dist.ProcessGroup) -> None:
    """Create a zero-CTA twin of every FSDP all-gather group. Collective over all ranks.

    RCCL takes its copy-engine all-gather (hierarchical across nodes) only on a
    zero-CTA communicator over registered buffers. FSDP's own groups come from
    the device mesh, and torch's nccl2 engine creates mesh subgroup communicators
    before the group is named, so symm_mem.rendezvous cannot find them. A twin
    with the same ranks in the same order, on nccl-lazy, creates its communicator
    on first use, after it is named, and carries the zero-CTA policy itself.
    The twins are created with the default group's bound device cleared
    (``_DefaultGroupUnbound``), and the open-file limit is raised first
    (``_raise_open_file_limit``).
    """
    ranks = tuple(dist.get_process_group_ranks(fsdp_group))
    if ranks in _RCCL_SDMA_GROUPS:
        return
    import socket

    _raise_open_file_limit()
    entries: list = [None] * dist.get_world_size()
    dist.all_gather_object(entries, (ranks, socket.gethostname()))
    host_of_rank = [host for _ranks, host in entries]
    backend = "nccl-lazy" if dist.is_backend_available("nccl-lazy") else "nccl"
    with _DefaultGroupUnbound():
        for group_ranks in sorted({group_ranks for group_ranks, _host in entries}):
            options = dist.ProcessGroupNCCL.Options()
            options.config.cta_policy = dist.ProcessGroupNCCL.NCCL_CTA_POLICY_ZERO
            group = dist.new_group(
                list(group_ranks),
                backend=backend,
                pg_options=options,
                group_desc="FLUX_RCCL_SDMA_ALL_GATHER",
            )
            spans_nodes = len({host_of_rank[rank] for rank in group_ranks}) > 1
            _RCCL_SDMA_GROUPS[group_ranks] = (group, spans_nodes)


def _rccl_sdma_all_gather(group: dist.ProcessGroup):
    """SymmMemAllGather that runs on ``group`` instead of the group FSDP passes in."""
    global _RCCL_SDMA_ALL_GATHER_CLS
    if _RCCL_SDMA_ALL_GATHER_CLS is None:
        from torch.distributed.fsdp._fully_shard._fsdp_collectives import (
            SymmMemAllGather,
        )

        class _RcclSdmaAllGather(SymmMemAllGather):
            def __call__(self, output_tensor, input_tensor, group, async_op=False):
                # FSDP passes its mesh group; self._group has the same ranks in the same order.
                del group
                return super().__call__(output_tensor, input_tensor, self._group, async_op)

        _RCCL_SDMA_ALL_GATHER_CLS = _RcclSdmaAllGather
    return _RCCL_SDMA_ALL_GATHER_CLS(group, "NCCL")


def _pin_symm_mem_pools() -> None:
    """Keep torch's symmetric-memory pools alive at exit; freeing them aborts the NCCL communicator."""
    import ctypes

    from torch.distributed import _symmetric_memory as symm_mem

    for pool in list(getattr(symm_mem, "_symm_mem_pools", {}).values()):
        ctypes.pythonapi.Py_IncRef(ctypes.py_object(pool))
