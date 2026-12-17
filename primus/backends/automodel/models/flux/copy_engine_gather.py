###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""FSDP2 weight all-gathers of FLUX on the GPU copy engines.

WHY:
  RCCL's all-gather kernel runs on compute units, so each block's weight
  all-gather slows the MX GEMMs it overlaps with. The in-tree diffusion trainer
  moves these all-gathers onto the copy engines through FSDP2's custom
  all-gather hook; AutoModel's FSDP2 path does not.

WHAT (NO AutoModel fork):
  With ``primus_perf.flux_fsdp_copy_engine_gather`` set to ``copy`` or ``symm``,
  the FLUX sidecar calls ``install`` after upstream has applied ``fully_shard``.
  AutoModel shards each child of every ``ModuleList`` (19 dual-stream and 38
  single-stream blocks) and then the root, 58 FSDP modules. ``install`` gives
  each of them the in-tree implementation, shared through
  ``primus.core.utils.fsdp_copy_engine_gather``:

  - ``copy``: HIP IPC copies through Primus-Turbo symmetric memory, one node only;
  - ``symm`` (also ``true``): RCCL's copy-engine all-gather on a zero-CTA twin of
    the FSDP group, at any node count. It needs RCCL's cuMem path
    (``NCCL_CUMEM_ENABLE=1``) in the launch environment.

  ``primus_perf.flux_fsdp_copy_engine_gather_modules`` (comma-separated module
  path prefixes, such as ``single_transformer_blocks``) limits it to some
  modules, like the in-tree ``FSDP_SDMA_MODULES``; empty means every module.
  Modules whose parameters span more than one FSDP group are skipped, as
  ``set_custom_all_gather`` rejects them.

  Rank 0 logs one line, ``[PrimusFluxCopyEngineGather] installed on <n> of <m>
  FSDP modules (<impl>)``, with ``; not on <k>: <reasons>`` when some are
  skipped. The copy implementation falls back to RCCL's kernels with a Python
  warning when it cannot copy; every rank that sees a new fallback reason logs a
  line starting ``[PrimusFluxCopyEngineGather] FALLBACK``. Nothing predicts a
  fallback at install: the gather reports its reasons at its first call, and the
  ``symm`` implementation needs no Primus-Turbo module at all.

  The ``symm`` implementation gathers into a shared ring of symmetric buffers, and a slot may be reused
  only after FSDP has copied out of it. ``install`` sizes the ring from the explicit prefetch upstream
  chained: the forward prefetch depth, and, when the backward gathers again
  (``fsdp.reshard_after_forward`` true or unset), the backward prefetch depth if that is deeper; the ring
  has that depth plus 2 slots, and at least 3. With ``reshard_after_forward: false`` the backward gathers
  nothing and only the forward prefetch counts.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple

from primus.backends.automodel import options

logger = logging.getLogger(__name__)

KEY = "primus_perf.flux_fsdp_copy_engine_gather"
MODULES_KEY = "primus_perf.flux_fsdp_copy_engine_gather_modules"
LOG_PREFIX = "[PrimusFluxCopyEngineGather]"
FALLBACK_MARK = f"{LOG_PREFIX} FALLBACK"
IMPLS = ("copy", "symm")
# ``true`` selects the in-tree default (FSDP_ALL_GATHER_IMPL=symm).
_DEFAULT_IMPL = "symm"
_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})
# Names listed per skip reason in the install line before it says how many more.
_NAMES_SHOWN = 8

_reported_fallbacks: set = set()
_pools_pinned = False
_hosts: Optional[List[str]] = None


def configured_impl() -> Optional[str]:
    """``copy`` or ``symm`` when the key is on, else None. Raises on any other value."""
    value = options.get(KEY)
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, bool):
        return _DEFAULT_IMPL if value else None
    text = str(value).strip().lower()
    if text in IMPLS:
        return text
    if text in _TRUE:
        return _DEFAULT_IMPL
    if text in _FALSE:
        return None
    raise ValueError(f"{KEY} must be copy, symm, true or false, got {value!r}")


def configured_prefixes() -> Tuple[str, ...]:
    return tuple(p.strip() for p in options.string(MODULES_KEY, "").split(",") if p.strip())


def _is_fsdp_module(module) -> bool:
    return callable(getattr(module, "set_custom_all_gather", None)) and callable(
        getattr(module, "_get_fsdp_state", None)
    )


def _selected(name: str, prefixes: Sequence[str]) -> bool:
    return not prefixes or any(name == p or name.startswith(p + ".") for p in prefixes)


def _param_groups(state) -> list:
    """The FSDP state's parameter groups: a list on current torch, one optional group on older torch."""
    groups = getattr(state, "_fsdp_param_groups", None)
    if groups is None:
        group = getattr(state, "_fsdp_param_group", None)
        groups = [] if group is None else [group]
    return list(groups)


def _rank() -> int:
    import torch.distributed as dist

    return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0


def _host_of_rank() -> List[str]:
    """Every rank's host name. Collective over all ranks, once per process."""
    global _hosts
    if _hosts is None:
        import socket

        import torch.distributed as dist

        hosts: list = [None] * dist.get_world_size()
        dist.all_gather_object(hosts, socket.gethostname())
        _hosts = hosts
    return _hosts


def _copy_spans_nodes(group) -> bool:
    import torch.distributed as dist

    hosts = _host_of_rank()
    return len({hosts[rank] for rank in dist.get_process_group_ranks(group)}) > 1


def _log_fallback(reason: str) -> None:
    logger.warning("%s: plain all-gather on RCCL kernels, not the copy engines: %s", FALLBACK_MARK, reason)


def report_new_fallbacks(reasons) -> None:
    """Log each fallback reason of ``sdma_param_gather`` not logged yet. Cheap when nothing is new."""
    if len(reasons) == len(_reported_fallbacks):
        return
    for reason in sorted(set(reasons) - _reported_fallbacks):
        _reported_fallbacks.add(reason)
        _log_fallback(reason)


def _copy_all_gather():
    """The in-tree copy implementation, logging any fallback of ``sdma_param_gather`` with FALLBACK_MARK."""
    from primus.core.utils import fsdp_copy_engine_gather as common

    class _ReportingCopyEngineAllGather(common._CopyEngineAllGather):
        def __call__(self, output_tensor, input_tensor, group, async_op=False):
            result = super().__call__(output_tensor, input_tensor, group, async_op)
            report_new_fallbacks(common._sdma_param_gather_module()._FALLBACK_REASONS_WARNED)
            return result

    return _ReportingCopyEngineAllGather()


def _symm_all_gather(group):
    """The in-tree RCCL implementation on the zero-CTA twin of ``group``; collective on first use."""
    import torch.distributed as dist

    from primus.core.utils import fsdp_copy_engine_gather as common

    common._prepare_rccl_sdma_groups(group)
    twin, _spans_nodes = common._RCCL_SDMA_GROUPS[tuple(dist.get_process_group_ranks(group))]
    return common._rccl_sdma_all_gather(twin)


def _pin_pools_at_exit() -> None:
    global _pools_pinned
    if _pools_pinned:
        return
    import atexit

    from primus.core.utils import fsdp_copy_engine_gather as common

    atexit.register(common._pin_symm_mem_pools)
    _pools_pinned = True


def _names(names: List[str]) -> str:
    shown = ", ".join(names[:_NAMES_SHOWN])
    return shown if len(names) <= _NAMES_SHOWN else f"{shown} and {len(names) - _NAMES_SHOWN} more"


def regathers_in_backward(reshard_after_forward) -> bool:
    """Whether FSDP2 all-gathers a block's weights again in the backward, from ``fsdp.reshard_after_forward``.

    ``False`` keeps the gathered weights through the backward (ZeRO-2), so the backward gathers nothing.
    ``True``, an int, or ``None`` (AutoModel's per-layer heuristic, which reshards all but the last
    layer) re-gather. No per-module signal is read from FSDP2's own state, because that is a private,
    version-dependent attribute: an unknown value is treated as re-gathering, which only enlarges the ring.
    """
    return reshard_after_forward is None or bool(reshard_after_forward)


def _prefetch_depth(modules, backward: bool) -> int:
    """The deepest explicit prefetch set on any of the FSDP ``modules``: forward always, and the backward's
    too when ``backward`` says the backward gathers. 0 when none is set, or when torch does not record it."""
    attrs = ["_states_to_forward_prefetch"]
    if backward:
        attrs.append("_states_to_backward_prefetch")
    depths = (
        len(getattr(module._get_fsdp_state(), attr, None) or ()) for module in modules for attr in attrs
    )
    return max(depths, default=0)


def _reserve_ring_for_prefetch(modules, backward: bool = True) -> None:
    """Size the shared symmetric-buffer ring for the explicit prefetch upstream's parallelize chained.

    ``install`` runs after it, and before any all-gather, so the chain is set and the ring is still empty.
    ``backward`` is whether the backward gathers again (``regathers_in_backward``); when it does, its
    prefetch can have as many gathers in flight as the forward's, so the deeper of the two sets the ring.
    """
    from primus.core.utils import fsdp_copy_engine_gather as common

    depth = _prefetch_depth(modules, backward)
    size = common.reserve_symm_ring_depth(depth)
    if size > common._SYMM_RING_MIN:
        logger.info(
            "%s symmetric-buffer ring of %d slots, for explicit prefetch depth %d",
            LOG_PREFIX,
            size,
            depth,
        )


def install_line(impl: str, installed: int, total: int, skipped: Dict[str, List[str]]) -> str:
    line = f"{LOG_PREFIX} installed on {installed} of {total} FSDP modules ({impl})"
    count = sum(len(names) for names in skipped.values())
    if count:
        reasons = ", ".join(f"{reason} ({_names(names)})" for reason, names in skipped.items())
        line += f"; not on {count}: {reasons}"
    return line


def install(
    model, impl: str, prefixes: Sequence[str] = (), reshard_after_forward=None
) -> Tuple[int, int, Dict[str, List[str]]]:
    """Give every selected FSDP module of ``model`` the copy-engine all-gather ``impl``.

    Collective: every rank must call it on the same model, as FSDP itself requires. Returns the
    number installed, the number of FSDP modules, and the skipped module names by reason.
    ``reshard_after_forward`` is the FSDP setting the model was sharded with; it decides whether the
    ``symm`` ring also covers the backward prefetch (see ``regathers_in_backward``).
    """
    if impl not in IMPLS:
        raise ValueError(f"{KEY} must be one of {IMPLS}, got {impl!r}")
    modules = [(name, module) for name, module in model.named_modules() if _is_fsdp_module(module)]
    skipped: Dict[str, List[str]] = {}
    targets = []
    for name, module in modules:
        label = name or "<root>"
        if not _selected(name, prefixes):
            skipped.setdefault(f"not in {MODULES_KEY}", []).append(label)
            continue
        groups = _param_groups(module._get_fsdp_state())
        if len(groups) != 1:
            reason = "no parameter group" if not groups else "more than one parameter group"
            skipped.setdefault(reason, []).append(label)
            continue
        targets.append((label, module, groups[0]._all_gather_process_group))

    if impl == "symm" and targets:
        _reserve_ring_for_prefetch(
            [module for _, module in modules], regathers_in_backward(reshard_after_forward)
        )

    installed = 0
    for label, module, group in targets:
        if impl == "copy":
            if _copy_spans_nodes(group):
                raise ValueError(
                    f"{KEY}=copy uses HIP IPC, which cannot reach GPUs on other nodes, but the FSDP "
                    f"all-gather group of {label} spans nodes; use {KEY}=symm"
                )
            comm = _copy_all_gather()
        else:
            comm = _symm_all_gather(group)
        try:
            module.set_custom_all_gather(comm)
        except (AttributeError, ValueError, AssertionError) as error:
            skipped.setdefault(f"set_custom_all_gather failed: {error}", []).append(label)
            continue
        installed += 1
    if installed:
        _pin_pools_at_exit()
    if _rank() == 0:
        logger.info(install_line(impl, installed, len(modules), skipped))
    return installed, len(modules), skipped
