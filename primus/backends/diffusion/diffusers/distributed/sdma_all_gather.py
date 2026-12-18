###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Copy-engine (SDMA) FSDP2 parameter all-gather for selected wrap units.

``primus_diffusion_parallel.all_gather_backend: rccl_sdma`` moves the parameter all-gather of the wrap units named by
``sdma_modules`` off the CUs: RCCL runs its copy-engine all-gather (zero-CTA policy, symmetric-memory buffers) instead of
the 112-CTA kernel, so the gather no longer competes with the GEMMs and the quantize kernels for compute units. The bytes
moved are the same; only the transport changes, no value is rounded differently. Units not selected, the root and the
reduce-scatter keep the RCCL kernels.

How it works (the same mechanism as the native diffusion trainer, ``trainers/fsdp2.py``, which this package may not
import, see ``tests/.../test_no_native_imports.py``):

* RCCL takes the copy-engine all-gather only on a zero-CTA communicator over registered (symmetric-memory) buffers. FSDP's
  own groups come from the device mesh and their communicators are created before the group is named, so
  ``symm_mem.rendezvous`` cannot find them. For every FSDP all-gather group a *twin* with the same ranks in the same
  order is created on ``nccl-lazy`` with the zero-CTA policy in its own options; the twin creates its communicator on
  first use, after it is named.
* Each selected unit gets ``FSDPModule.set_custom_all_gather(SymmMemAllGather)`` bound to the twin (the all-gather
  buffers then come from torch's symmetric-memory pool).
* The symmetric-memory pools are pinned at interpreter exit: tearing a pool down while RCCL still holds registrations
  on it aborts the process.

Runtime settings RCCL needs for this path are *not* read here (no environment variables in the package), and nothing here
checks that they match the YAML keys. They are set by the launch command, as for the native path: ``FSDP_ALL_GATHER_BACKEND=rccl_sdma`` in the launcher environment makes the
launcher's hook ``runner/helpers/hooks/06_enable_sdma_all_gather.sh`` export ``NCCL_CUMEM_ENABLE=1``,
``NCCL_LOCAL_REGISTER=0``, ``TORCH_NCCL_USE_TENSOR_REGISTER_ALLOCATOR_HOOK=true``, ``NCCL_CTA_POLICY=2`` and the
``LD_PRELOAD`` interposer it builds with gcc; ``NCCL_CROSS_NIC=2``, ``NCCL_SYM_GIN_KERNELS_ENABLE=0``,
``NCCL_DMABUF_ENABLE=1`` and ``NCCL_HIER_CE_COLL_NUM_CTX=1`` come from the run command (``examples/mlperf/flux1/
config_common.sh`` sets them for the native path).

``sharding: zero1_flat`` takes the same two keys (``attach_flat`` below): there is no FSDP unit, so ``sdma_modules`` selects
**flat buckets** (a bucket is selected when every parameter in it lies under one of the prefixes). A selected bucket's
resident bf16 ``param_buf`` is allocated from torch's symmetric-memory pool and rendezvoused once at build, and its
all-gather runs in place (the input is the rank's chunk of the output) on the zero-CTA twin of the data-parallel group,
which RCCL serves with the copy engines. The pool follows ``primus/backends/megatron/core/distributed/
rccl_sdma_param_gather.py`` (read only; the Megatron backend is not imported). The reduce-scatter keeps the RCCL kernels.

Import-light: no torch at module level (``options.declare`` has to run when the FSDP module is imported).
"""

from __future__ import annotations

import logging
from typing import Any, Iterable, List, Sequence, Tuple

from primus.backends.diffusion.diffusers import options

_LOG = logging.getLogger(__name__)

options.declare("primus_diffusion_parallel", "all_gather_backend", "sdma_modules")

ALL_GATHER_BACKENDS = ("nccl", "rccl_sdma")
BACKEND_KEY = "primus_diffusion_parallel.all_gather_backend"
MODULES_KEY = "primus_diffusion_parallel.sdma_modules"
#: group_desc of the zero-CTA twin groups (shows in RCCL / torch logs)
GROUP_DESC = "DIFFUSERS_RCCL_SDMA_ALL_GATHER"

# FSDP all-gather group ranks -> (zero-CTA twin of that group, spans more than one node)
_TWIN_GROUPS: dict = {}
_ALL_GATHER_CLS = None
_PIN_REGISTERED = False


def all_gather_backend_from_options() -> str:
    """``primus_diffusion_parallel.all_gather_backend``: ``nccl`` (default: the RCCL kernel all-gather FSDP2 uses) or
    ``rccl_sdma`` (copy-engine all-gather of ``sdma_modules``). Raises on any other value."""
    value = options.get(BACKEND_KEY)
    if value is None or (isinstance(value, str) and not value.strip()):
        return "nccl"
    text = str(value).strip().lower()
    if text not in ALL_GATHER_BACKENDS:
        raise ValueError(f"{BACKEND_KEY} must be one of {ALL_GATHER_BACKENDS}, got {value!r}")
    return text


def sdma_modules_from_options() -> Tuple[str, ...]:
    """``primus_diffusion_parallel.sdma_modules``: module-path prefixes (relative to the model, e.g.
    ``single_transformer_blocks``) of the wrap units that take the copy-engine gather; a list or a comma-separated
    string. Empty when unset."""
    value = options.get(MODULES_KEY)
    if value is None:
        return ()
    items = value.split(",") if isinstance(value, str) else list(value)
    names = tuple(str(item).strip() for item in items if str(item).strip())
    return names


def validate_options(backend: str, modules: Sequence[str]) -> None:
    """The composition rules of the two keys, raised at setup: ``sdma_modules`` needs ``rccl_sdma`` (a silent no-op
    would read as a measured result), and ``rccl_sdma`` needs a non-empty ``sdma_modules`` (no implicit 'every unit':
    which units take the copy engines is a measured choice, not a default)."""
    if backend not in ALL_GATHER_BACKENDS:
        raise ValueError(f"{BACKEND_KEY} must be one of {ALL_GATHER_BACKENDS}, got {backend!r}")
    if backend == "nccl" and modules:
        raise ValueError(
            f"{MODULES_KEY} is set ({list(modules)}) but {BACKEND_KEY} is nccl: it would be ignored; set "
            f"{BACKEND_KEY}: rccl_sdma or remove {MODULES_KEY}"
        )
    if backend == "rccl_sdma" and not modules:
        raise ValueError(
            f"{BACKEND_KEY}: rccl_sdma needs {MODULES_KEY}: the module-path prefixes of the wrap units that take the "
            "copy-engine all-gather (e.g. [single_transformer_blocks])"
        )


def select_units(named_units: Iterable[Tuple[str, Any]], prefixes: Sequence[str]) -> List[Tuple[str, Any]]:
    """The ``(name, module)`` pairs whose dotted name equals a prefix or lies below it, in the order given. Raises when
    nothing matches (a misspelt prefix would otherwise leave every gather on the kernels while the run reads as SDMA)
    or when a prefix matches no unit (a partial typo)."""
    units = list(named_units)
    selected = [(n, m) for n, m in units if any(n == p or n.startswith(p + ".") for p in prefixes)]
    unmatched = [p for p in prefixes if not any(n == p or n.startswith(p + ".") for n, _m in units)]
    if unmatched:
        known = sorted({n.split(".")[0] for n, _m in units})
        raise ValueError(
            f"{MODULES_KEY}: {unmatched} matches no FSDP wrap unit; the units' top-level names are {known}"
        )
    return selected


def _under(name: str, prefix: str) -> bool:
    return name == prefix or name.startswith(prefix + ".")


def select_buckets(buckets: Iterable[Tuple[int, Sequence[str]]], prefixes: Sequence[str]) -> List[int]:
    """The indices of the flat buckets that take the copy-engine gather: ``buckets`` are ``(index, parameter names)``
    and a bucket is selected when **every** parameter name equals a prefix or lies below it. Raises when nothing is
    selected (a misspelt prefix would otherwise leave every gather on the kernels while the run reads as SDMA), when a
    prefix matches no parameter (a partial typo), and when a bucket holds parameters under a prefix and others outside
    it (the whole bucket is one gather: lower ``flat_bucket_size_mb`` so the selected modules fill buckets of their own).
    """
    named = [(index, list(names)) for index, names in buckets]
    unmatched = [p for p in prefixes if not any(_under(n, p) for _i, names in named for n in names)]
    if unmatched:
        known = sorted({n.split(".")[0] for _i, names in named for n in names})
        raise ValueError(
            f"{MODULES_KEY}: {unmatched} matches no parameter of any flat bucket; the top-level names are {known}"
        )
    selected, mixed = [], []
    for index, names in named:
        hits = [any(_under(n, p) for p in prefixes) for n in names]
        if all(hits):
            selected.append(index)
        elif any(hits):
            mixed.append(index)
    if mixed:
        raise ValueError(
            f"{MODULES_KEY}: flat bucket(s) {mixed} hold parameters under {list(prefixes)} and others outside it, "
            "and a bucket is gathered as one buffer; lower primus_diffusion_parallel.flat_bucket_size_mb until every "
            "selected module is in buckets of its own"
        )
    if not selected:
        raise ValueError(f"{MODULES_KEY}: {list(prefixes)} selects no flat bucket")
    return selected


def require_runtime(flat: bool = False) -> None:
    """Raise ``RuntimeError`` when this torch lacks a piece of the path (the refusal names it). ``flat`` checks what
    ``sharding: zero1_flat`` uses (the symmetric-memory pool) instead of the FSDP2 custom all-gather."""
    import torch
    import torch.distributed as dist

    missing = []
    if getattr(getattr(dist, "ProcessGroupNCCL", None), "NCCL_CTA_POLICY_ZERO", None) is None:
        missing.append("torch.distributed.ProcessGroupNCCL.NCCL_CTA_POLICY_ZERO")
    if flat:
        from torch.distributed import _symmetric_memory as symm_mem

        for name in ("set_backend", "get_mem_pool", "rendezvous"):
            if not hasattr(symm_mem, name):
                missing.append(f"torch.distributed._symmetric_memory.{name}")
        for name in ("MemPool", "use_mem_pool"):
            if not hasattr(torch.cuda, name):
                missing.append(f"torch.cuda.{name}")
    else:
        try:
            from torch.distributed.fsdp._fully_shard._fsdp_collectives import (  # noqa: F401
                SymmMemAllGather,
            )
        except ImportError:
            missing.append("torch.distributed.fsdp._fully_shard._fsdp_collectives.SymmMemAllGather")
        from torch.distributed.fsdp import FSDPModule

        if not hasattr(FSDPModule, "set_custom_all_gather"):
            missing.append("FSDPModule.set_custom_all_gather")
    try:  # ``pin_symm_mem_pools`` reads it; without it the pin would do nothing and the abort at exit would return
        from torch.distributed import _symmetric_memory as symm_mem

        pools_missing = not hasattr(symm_mem, "_symm_mem_pools")
    except ImportError:
        pools_missing = True
    if pools_missing:
        missing.append("torch.distributed._symmetric_memory._symm_mem_pools")
    if missing:
        raise RuntimeError(
            f"{BACKEND_KEY}: rccl_sdma needs {', '.join(missing)}, which torch {torch.__version__} does not provide"
        )


#: soft open-file limit below which the copy-engine path is warned about: the container default of 1024 made the twin group's
#: first barrier fail with ``ncclOsSocketTryAccept: Accept failed: Too many open files`` (cuMem handles are shared as file
#: descriptors between the ranks); native's launch raises the limit to the hard limit
NOFILE_WARN = 65536


def open_file_limit_warning() -> Any:
    """The warning text when this process's soft ``RLIMIT_NOFILE`` is below :data:`NOFILE_WARN`, else ``None``."""
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft == resource.RLIM_INFINITY or soft >= NOFILE_WARN:
        return None
    return (
        f"{BACKEND_KEY}: rccl_sdma with a soft open-file limit of {soft} (hard {hard}): the copy-engine path shares "
        f"cuMem handles between the ranks as file descriptors and fails with 'Accept failed: Too many open files' "
        f'when the limit is low; raise it in the launch command, e.g. ulimit -n "$(ulimit -Hn)"'
    )


def prepare_groups(fsdp_group: Any) -> Tuple[Any, bool]:
    """The zero-CTA twin of ``fsdp_group`` (created on first use for every distinct FSDP all-gather group) and whether
    the group spans more than one node. Collective over all ranks: every rank must call it in the same order.
    """
    import socket

    import torch.distributed as dist

    ranks = tuple(dist.get_process_group_ranks(fsdp_group))
    if ranks in _TWIN_GROUPS:
        return _TWIN_GROUPS[ranks]
    entries: list = [None] * dist.get_world_size()
    dist.all_gather_object(entries, (ranks, socket.gethostname()))
    host_of_rank = [host for _ranks, host in entries]
    backend = "nccl-lazy" if dist.is_backend_available("nccl-lazy") else "nccl"
    for group_ranks in sorted({group_ranks for group_ranks, _host in entries}):
        pg_options = dist.ProcessGroupNCCL.Options()
        pg_options.config.cta_policy = dist.ProcessGroupNCCL.NCCL_CTA_POLICY_ZERO
        group = dist.new_group(
            list(group_ranks),
            backend=backend,
            pg_options=pg_options,
            group_desc=GROUP_DESC,
        )
        spans_nodes = len({host_of_rank[rank] for rank in group_ranks}) > 1
        _TWIN_GROUPS[group_ranks] = (group, spans_nodes)
    return _TWIN_GROUPS[ranks]


def _all_gather_class() -> Any:
    """``SymmMemAllGather`` that runs on the twin group instead of the group FSDP passes in."""
    global _ALL_GATHER_CLS
    if _ALL_GATHER_CLS is None:
        from torch.distributed.fsdp._fully_shard._fsdp_collectives import (
            SymmMemAllGather,
        )

        class _RcclSdmaAllGather(SymmMemAllGather):
            def __call__(self, output_tensor, input_tensor, group, async_op=False):
                # FSDP passes its mesh group; self._group has the same ranks in the same order.
                del group
                return super().__call__(output_tensor, input_tensor, self._group, async_op)

        _ALL_GATHER_CLS = _RcclSdmaAllGather
    return _ALL_GATHER_CLS


def pin_symm_mem_pools() -> None:
    """Keep the symmetric-memory pools alive through interpreter shutdown (see the module docstring)."""
    import ctypes

    from torch.distributed import _symmetric_memory as symm_mem

    for pool in list(getattr(symm_mem, "_symm_mem_pools", {}).values()):
        ctypes.pythonapi.Py_IncRef(ctypes.py_object(pool))


def attach(units: Sequence[Tuple[str, Any]]) -> int:
    """Give every ``(name, FSDPModule)`` of ``units`` the copy-engine all-gather. Collective over all ranks (it creates
    the twin groups). Returns the number of modules attached; raises ``ValueError`` when a unit cannot take it (more
    than one parameter group), never skips one silently."""
    import atexit

    import torch.distributed as dist

    global _PIN_REGISTERED
    require_runtime()
    warning = open_file_limit_warning()
    if warning:
        _LOG.warning(warning)
        if dist.get_rank() == 0:
            _log_rank_0("warning: " + warning)
    attached = 0
    for name, module in units:
        state = module._get_fsdp_state()
        groups = getattr(state, "_fsdp_param_groups", None) or []
        # set_custom_all_gather rejects modules whose parameters span more than one group
        if len(groups) != 1:
            raise ValueError(
                f"{MODULES_KEY}: {name or '<root>'} ({type(module).__name__}) has {len(groups)} FSDP parameter groups; "
                "the copy-engine all-gather needs exactly one"
            )
        group, _spans_nodes = prepare_groups(groups[0]._all_gather_process_group)
        module.set_custom_all_gather(_all_gather_class()(group, "NCCL"))
        attached += 1
        if not _PIN_REGISTERED:
            atexit.register(pin_symm_mem_pools)
            _PIN_REGISTERED = True
    if attached and dist.get_rank() == 0:
        _LOG.info("FSDP2/SDMA: copy-engine all-gather (symm) attached to %d modules", attached)
        _log_rank_0(f"FSDP2/SDMA: copy-engine all-gather (symm) attached to {attached} modules")
    return attached


# ------------------------------------------------------------------------------------------ zero1_flat buckets
def open_pool(group: Any) -> None:
    """Select the symmetric-memory backend and create the twin's communicator now: the pool's buffers are rendezvoused
    against it, and a rendezvous that runs before the first collective would see an empty communicator. Collective.
    """
    import torch.distributed as dist
    from torch.distributed import _symmetric_memory as symm_mem

    symm_mem.set_backend("NCCL")
    dist.barrier(group=group)


def alloc_symm_buffer(numel: int, dtype: Any, device: Any) -> Any:
    """A zeroed ``numel``-element buffer from torch's symmetric-memory pool of ``device`` (RCCL registers it for the
    copy-engine all-gather). The pool serves only these allocations (``use_on_oom=False``, ``no_split=True``: one segment
    per buffer), so allocate them once, early, in the same order on every rank."""
    import torch
    from torch.distributed import _symmetric_memory as symm_mem

    pool = symm_mem.get_mem_pool(device)
    try:
        with torch.cuda.use_mem_pool(pool):
            return torch.zeros(numel, dtype=dtype, device=device)
    except RuntimeError as exc:
        raise RuntimeError(
            f"{BACKEND_KEY}: rccl_sdma could not allocate a {numel * torch.empty((), dtype=dtype).element_size()} byte "
            f"buffer from the symmetric-memory pool of {device}: {exc}"
        ) from exc


#: HIP/CUDA stream priority of the stream the flat manager launches its copy-engine gathers in (lower is higher; the
#: priority FSDP2 gives its all-gather stream)
GATHER_STREAM_PRIORITY = -1


def gather_stream() -> Any:
    """A new high-priority stream for the flat manager's copy-engine gathers, ``None`` without a GPU. Launched from the
    compute stream, RCCL's copy-engine gather serialises with the compute kernels queued behind it (MEASURED with two
    hardware queues; the trace shows the gather's batch memory operations on the compute stream; with four queues the
    launch from the compute stream overlaps too); launched from a stream of its own it overlaps, as FSDP2's gathers do
    from its all-gather stream."""
    import torch

    return torch.cuda.Stream(priority=GATHER_STREAM_PRIORITY) if torch.cuda.is_available() else None


def rendezvous_buffer(tensor: Any, group: Any) -> Any:
    """Register a pool-backed buffer with the twin group (a collective; once per buffer) and return the handle, which
    the caller keeps alive for as long as the buffer is used."""
    from torch.distributed import _symmetric_memory as symm_mem

    return symm_mem.rendezvous(tensor, group=group.group_name)


class FlatSdma:
    """What ``apply_flat`` hands the flat manager when ``all_gather_backend`` is ``rccl_sdma``: the ``sdma_modules``
    prefixes, the zero-CTA twin of the data-parallel group (``prepare_groups``) and the allocator of the symmetric
    buffers. The manager asks it which buckets are selected, takes their ``param_buf`` from it and attaches at the end
    of its build."""

    def __init__(self, prefixes: Sequence[str], groups: Tuple[Any, bool]):
        self.prefixes = tuple(prefixes)
        self.groups = groups

    def select(self, named_buckets: Iterable[Tuple[int, Sequence[str]]]) -> List[int]:
        return select_buckets(named_buckets, self.prefixes)

    def alloc(self, numel: int, dtype: Any, device: Any) -> Any:
        return alloc_symm_buffer(numel, dtype, device)

    def attach(self, flat: Any, bucket_ids: Iterable[int]) -> int:
        return attach_flat(flat, self.groups, bucket_ids)


def prepare_flat(dp_group: Any, prefixes: Sequence[str]) -> FlatSdma:
    """The flat-bucket twin of the FSDP attach, up to the allocation: check the runtime, create the twin of the
    data-parallel group and open the pool. Collective over all ranks (call it in the same place on every rank).
    """
    import torch.distributed as dist

    require_runtime(flat=True)
    warning = open_file_limit_warning()
    if warning:
        _LOG.warning(warning)
        if dist.get_rank() == 0:
            _log_rank_0("warning: " + warning)
    groups = prepare_groups(dp_group)
    open_pool(groups[0])
    return FlatSdma(prefixes, groups)


def attach_flat(flat: Any, groups: Tuple[Any, bool], bucket_ids: Iterable[int]) -> int:
    """Give the buckets ``bucket_ids`` of ``flat`` (a ``FlatDataParallel`` whose ``param_buf`` for these buckets came
    from the symmetric pool) the copy-engine all-gather: rendezvous each buffer once with the twin group of ``groups``
    (what ``prepare_groups`` returned) and tell the manager to gather them on it, in place. Collective. Returns the
    number of buckets attached; raises when there is none, never skips one silently."""
    import atexit

    import torch.distributed as dist

    global _PIN_REGISTERED
    group, _spans_nodes = groups
    ids = sorted({int(i) for i in bucket_ids})
    if not ids:
        raise ValueError(f"{MODULES_KEY}: no flat bucket to attach the copy-engine all-gather to")
    handles = [rendezvous_buffer(flat.buckets[i].param_buf, group) for i in ids]
    flat.use_sdma_gather(group, ids, handles, gather_stream())
    if not _PIN_REGISTERED:
        atexit.register(pin_symm_mem_pools)
        _PIN_REGISTERED = True
    gib = (
        sum(flat.buckets[i].param_buf.numel() * flat.buckets[i].param_buf.element_size() for i in ids) / 2**30
    )
    message = (
        f"zero1_flat/SDMA: copy-engine all-gather (symm) attached to {len(ids)} of {len(flat.buckets)} buckets "
        f"({gib:.2f} GiB of symmetric param buffers on the zero-CTA twin group {group.group_name}); every bucket "
        "gathers in place"
    )
    if dist.get_rank() == 0:
        _LOG.info(message)
        _log_rank_0(message)
    return len(ids)


def _log_rank_0(message: str) -> None:
    """Rank-0 line in the run log (never fails the run); same logger the other distributed hooks use."""
    try:
        from primus.core.utils.module_utils import log_rank_0

        log_rank_0(f"[Primus:Diffusion] {message}")
    except Exception:  # logging must never fail a training step
        _LOG.debug("rank-0 log line not written", exc_info=True)
