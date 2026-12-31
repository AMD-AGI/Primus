###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""What the copy-engine all-gather and reduce-scatter (``distributed/ce_*.py``) share: their
requirements, the checks that decline them, and how they attach to FSDP2's units.

``install`` checks this process's requirements once per collective, then patches
``FSDPState._lazy_init`` so that the root FSDP2 state attaches the collective at its lazy init (the
first forward). It patches even when a requirement is missing, so that the rank still votes in
``attach``. ``attach`` gives the root's other units one comm per process group on every rank, or
none on any: it reads FSDP2's private internals, builds the comms and rendezvouses NCCL symmetric
memory on each group, and the ranks vote (an all-reduce over the default process group) before
building the comms and again after the rendezvous. A missing requirement on any rank, an error
reading the internals, a unit without the comm setter, or a group that cannot rendezvous leaves
every unit on RCCL's kernels, with a warning.
"""
from __future__ import annotations

import atexit
import ctypes
import dataclasses
import functools
import logging
import os
import platform
import re
from typing import Any, Callable

from primus.backends.automodel import options

logger = logging.getLogger(__name__)

# Environment variables, not primus_perf settings: RCCL reads them when it initializes, and Primus's
# runner exports them for FSDP_ALL_GATHER_BACKEND=rccl_sdma. install() checks them.
REQUIRED_ENV = {"NCCL_CTA_POLICY": "2", "NCCL_CUMEM_ENABLE": "1"}
MIN_KERNEL = (6, 8)
MIN_TORCH = (2, 15)
MIN_HW_QUEUES = 4
# Whether this process met the requirements, by the attached_attr of each installed collective.
_installed: dict[str, bool] = {}
# The checks' buffers stay allocated: the pool would otherwise hand their blocks out again.
_check_buffers: list = []
# The fallbacks to RCCL's kernels already warned about, as (tag, reason).
_fallbacks_warned: set[tuple[str, str]] = set()


@dataclasses.dataclass(frozen=True)
class CopyEngineCollective:
    """One copy-engine collective, as ``install`` and ``attach`` handle it."""

    tag: str  # log prefix, e.g. "PrimusCEAllGather"
    kind: str  # "all-gather" or "reduce-scatter", in messages
    setting: str  # the setting that turns it on, e.g. "primus_perf.fsdp_ce_all_gather"
    modules_setting: str  # the setting with the module-path prefixes
    attached_attr: str  # set on the root FSDPState once it has been handled
    group_attr: str  # the FSDP2 parameter group's process group that the collective serves
    setter: str  # the FSDP2 module method that installs a custom comm


def version(numbers: tuple[int, ...]) -> str:
    return ".".join(map(str, numbers))


def kernel_supported() -> bool:
    """Whether the Linux kernel is new enough for RCCL's copy-engine path (its cuMem path hangs on older)."""
    m = re.match(r"(\d+)\.(\d+)", platform.release())
    return bool(m) and (int(m.group(1)), int(m.group(2))) >= MIN_KERNEL


def torch_supported() -> bool:
    """Whether torch is a ``MIN_TORCH`` release or newer. On 2.14, FSDP2's backward all-gathers hang
    in the rendezvous, and a 2.15 pre-release (``2.15.0a0+git...``) may predate the fix, so it does not
    count; a pre-release of a later version does."""
    import torch
    from torch.torch_version import TorchVersion

    return TorchVersion(torch.__version__) >= MIN_TORCH


def mismatched_env() -> list[str]:
    """``REQUIRED_ENV`` entries this process lacks or has set otherwise, as ``NAME=value-it-has``."""
    return [f"{k}={os.environ.get(k)}" for k, v in REQUIRED_ENV.items() if os.environ.get(k) != v]


def hw_queues_below_minimum() -> int | None:
    """``GPU_MAX_HW_QUEUES`` when this process has it set below ``MIN_HW_QUEUES``, else None.

    Unset here means HIP's default, 4; Primus's launcher exports 2 when the launch environment
    leaves it unset.
    """
    try:
        queues = int(os.environ.get("GPU_MAX_HW_QUEUES", ""))
    except ValueError:
        return None
    return queues if queues < MIN_HW_QUEUES else None


def warn_fallback(spec: CopyEngineCollective, reason: str, what: str) -> None:
    """Warn, the first time for each ``reason``, that ``what`` run as RCCL's kernels."""
    if (spec.tag, reason) not in _fallbacks_warned:
        _fallbacks_warned.add((spec.tag, reason))
        logger.warning("[%s] %s use RCCL's %s, not the copy engines.", spec.tag, what, spec.kind)


def warn_without_fsdp2(spec: CopyEngineCollective) -> None:
    logger.warning(
        "[%s] %s needs FSDP2, and this run shards with DDP or Megatron-FSDP; not applied.",
        spec.tag,
        spec.setting,
    )


def warn_with_pipeline_parallel(spec: CopyEngineCollective) -> None:
    logger.warning(
        "[%s] %s does not support pipeline parallelism (fsdp.pp_size above 1): its ranks vote at the first "
        "forward, which pipeline stages reach at different times; not applied.",
        spec.tag,
        spec.setting,
    )


def pin_symm_mem_pools() -> None:
    """Keep the symmetric-memory pools alive at exit: destroying them after the communicators aborts."""
    from torch.distributed import _symmetric_memory as symm_mem

    pools = getattr(symm_mem, "_symm_mem_pools", None)
    if pools is None:
        logger.warning(
            "[PrimusCECollectives] torch has no _symm_mem_pools to keep alive at exit; if the process aborts "
            "when it exits, this is why."
        )
        return
    for pool in list(pools.values()):
        ctypes.pythonapi.Py_IncRef(ctypes.py_object(pool))


@functools.cache
def _register_pool_pinning() -> None:
    atexit.register(pin_symm_mem_pools)


def all_ranks(ok: bool) -> bool:
    """Whether ``ok`` holds on every rank: an all-reduce over the default process group.

    Every rank of the job must call it at the same point. Pipeline stages reach their first forward at
    different times, so the patches decline under pipeline parallelism.
    """
    import torch
    import torch.distributed as dist

    flag = torch.tensor(
        [int(ok)], dtype=torch.int32, device=torch.device("cuda", torch.cuda.current_device())
    )
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item())


def rendezvous_error(group) -> str | None:
    """Why a buffer from the NCCL symmetric-memory pool cannot be rendezvoused on ``group``, or None.

    Call after ``symm_mem.set_backend("NCCL")`` and a collective on ``group``, on every rank (the comms
    of both collectives run both when built). A communicator the engine never published fails the
    lookup on every rank alike, before exchanging anything; a rank that failed after its peers had
    started exchanging would leave them waiting, which no vote afterwards can undo.
    """
    import torch
    from torch.distributed import _symmetric_memory as symm_mem

    device = torch.device("cuda", torch.cuda.current_device())
    with torch.cuda.use_mem_pool(symm_mem.get_mem_pool(device)):
        buf = torch.empty(group.size(), dtype=torch.uint8, device=device)
    try:
        symm_mem.rendezvous(buf, group=group.group_name)
    except Exception as exc:  # noqa: BLE001 - every rank must reach the vote that follows
        return (str(exc).strip().splitlines() or [type(exc).__name__])[0]
    _check_buffers.append(buf)
    return None


def legacy_engine_hint(group) -> str:
    """What to change when ``group`` runs on torch's legacy ProcessGroupNCCL, for the decline message."""
    import torch

    try:
        engine = type(group._get_backend(torch.device("cuda"))).__name__
    except (AttributeError, RuntimeError):
        return ""
    if engine != "ProcessGroupNCCL":
        return ""
    return (
        " The group runs on torch's legacy ProcessGroupNCCL, which publishes no communicator to NCCL"
        " symmetric memory on ROCm in torch 2.15; TORCH_DIST_USE_NCCL2=1 selects torch's nccl2 engine,"
        " which does."
    )


def module_prefixes(value: str) -> list[str]:
    """The module-path prefixes of a comma-separated ``*_modules`` setting."""
    return [p.strip() for p in value.split(",") if p.strip()]


def _units(spec: CopyEngineCollective, root_state, prefixes: list[str]):
    """The root's other units to attach, as (name, module, group); the names of those without exactly
    one parameter group; and the prefixes that match no unit."""
    root_module = root_state._modules[0]
    names = {module: name for name, module in root_module.named_modules()}
    units, not_single_group, matched = [], [], set()
    for state in root_state._state_ctx.all_states:
        if state is root_state:
            continue
        module = state._modules[0]
        name = names.get(module, type(module).__name__)
        hits = [p for p in prefixes if name == p or name.startswith(p + ".")]
        if prefixes and not hits:
            continue
        matched.update(hits)
        groups = state._fsdp_param_groups
        if len(groups) != 1:
            not_single_group.append(name)
            continue
        if not callable(getattr(module, spec.setter, None)):
            raise AttributeError(f"FSDP2 unit {name!r} has no {spec.setter}()")
        units.append((name, module, getattr(groups[0], spec.group_attr)))
    return units, not_single_group, [p for p in prefixes if p not in matched]


def _warn_setup_error(spec: CopyEngineCollective, exc: Exception) -> None:
    logger.warning(
        "[%s] could not set up the copy-engine %s (%s: %s); not applied.",
        spec.tag,
        f"{spec.kind}s",
        type(exc).__name__,
        exc,
    )


def attach(
    spec: CopyEngineCollective,
    root_state,
    prefixes: list[str],
    comm_factory: Callable[[], Callable[[Any], Any]],
    ready: bool,
) -> None:
    """Give the root's other FSDP2 units (those under ``prefixes``, if any) ``comm_factory()(group)``,
    one comm per process group, on every rank or on none.

    ``ready``: whether this process meets the requirements ``install`` checks. Every rank votes on
    whether it is ready and has read its units, then builds its comms and rendezvouses each group,
    and votes again; units get their comm only when both votes pass.
    """
    units, not_single_group, unmatched = [], [], []
    if ready:
        try:
            units, not_single_group, unmatched = _units(spec, root_state, prefixes)
            make_comm = comm_factory()
        except Exception as exc:  # noqa: BLE001 - FSDP2's private internals change between versions
            _warn_setup_error(spec, exc)
            ready = False
    if not all_ranks(ready):
        if ready:
            logger.warning(
                "[%s] another rank cannot use the copy-engine %s; not applied.", spec.tag, f"{spec.kind}s"
            )
        return
    rendezvoused = True
    try:
        comms = {}
        for _, _, group in units:
            if group not in comms:
                comms[group] = make_comm(group)
        errors = [(group, rendezvous_error(group)) for group in comms]
        for group, error in errors:
            if error:
                logger.warning(
                    "[%s] NCCL symmetric memory cannot rendezvous on group %s (%s); not applied.%s",
                    spec.tag,
                    group.group_name,
                    error,
                    legacy_engine_hint(group),
                )
                rendezvoused = False
                break
    except Exception as exc:  # noqa: BLE001 - every rank must reach the vote that follows
        _warn_setup_error(spec, exc)
        rendezvoused = False
    if not all_ranks(rendezvoused):
        if rendezvoused:
            logger.warning(
                "[%s] NCCL symmetric memory cannot rendezvous on another rank; not applied.", spec.tag
            )
        return
    for _, module, group in units:
        getattr(module, spec.setter)(comms[group])
    if unmatched:
        logger.warning(
            "[%s] %s: %s matches no FSDP2 unit.",
            spec.tag,
            spec.modules_setting,
            ", ".join(unmatched),
        )
    if not units:
        logger.warning(
            "[%s] the copy-engine %s attached to no FSDP2 unit; every %s stays on RCCL's kernels.",
            spec.tag,
            spec.kind,
            spec.kind,
        )
        return
    logger.info(
        "[%s] copy-engine %s for %d FSDP2 units (%s ... %s)%s.",
        spec.tag,
        spec.kind,
        len(units),
        units[0][0],
        units[-1][0],
        f"; skipped {len(not_single_group)} without exactly one parameter group" if not_single_group else "",
    )


def _requirements_met(spec: CopyEngineCollective) -> bool:
    """Whether this process meets the requirements; warns about the first one it lacks."""
    if not kernel_supported():
        logger.warning(
            "[%s] Linux %s: RCCL's copy-engine path needs kernel %s or newer; not applied.",
            spec.tag,
            platform.release(),
            version(MIN_KERNEL),
        )
        return False
    if not torch_supported():
        import torch

        logger.warning(
            "[%s] torch %s: needs a torch %s release or newer (a %s pre-release may lack the fix for"
            " FSDP2's rendezvous hang); not applied.",
            spec.tag,
            torch.__version__,
            version(MIN_TORCH),
            version(MIN_TORCH),
        )
        return False
    wrong = mismatched_env()
    if wrong:
        logger.warning(
            "[%s] needs %s at process start (have %s); not applied.",
            spec.tag,
            " ".join(f"{k}={v}" for k, v in REQUIRED_ENV.items()),
            " ".join(wrong),
        )
        return False
    return True


def install(spec: CopyEngineCollective, attach_fn: Callable[[Any, list[str], bool], None]) -> bool:
    """Check this process's requirements, then patch ``FSDPState._lazy_init`` so that the root FSDP2
    state runs ``attach_fn(root_state, prefixes, ready)`` at its lazy init. Patches even when a
    requirement is missing, with a warning, so that this rank still votes in ``attach`` and no rank
    attaches without the others. Returns whether the requirements are met."""
    if spec.attached_attr in _installed:
        return _installed[spec.attached_attr]
    ready = _requirements_met(spec)
    queues = hw_queues_below_minimum()
    if ready and queues is not None:
        logger.warning(
            "[%s] GPU_MAX_HW_QUEUES=%d: with fewer than %d hardware queues the %s can share one with the "
            "compute stream, which then waits behind them; launch with GPU_MAX_HW_QUEUES=%d or more.",
            spec.tag,
            queues,
            MIN_HW_QUEUES,
            f"{spec.kind}s",
            MIN_HW_QUEUES,
        )

    from torch.distributed.fsdp._fully_shard._fsdp_state import FSDPState

    prefixes = module_prefixes(options.string(spec.modules_setting, ""))
    orig = FSDPState._lazy_init

    def _lazy_init(self) -> None:
        orig(self)
        if self._is_root and not getattr(self, spec.attached_attr, False):
            setattr(self, spec.attached_attr, True)
            attach_fn(self, prefixes, ready)

    FSDPState._lazy_init = _lazy_init
    _installed[spec.attached_attr] = ready
    if ready:
        _register_pool_pinning()
        logger.info(
            "[%s] RCCL's copy engines set up for FSDP2's %s%s; units attach at the first forward if every"
            " rank can.",
            spec.tag,
            f"{spec.kind}s",
            f" under {', '.join(prefixes)}" if prefixes else "",
        )
    return ready
