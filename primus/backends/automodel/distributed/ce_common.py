###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""What the copy-engine all-gather and reduce-scatter (``distributed/ce_*.py``) share: their
requirements, the checks that decline them, and how they attach to FSDP2's units.

``install`` checks the requirements once per collective and process, then patches
``FSDPState._lazy_init`` so that the root FSDP2 state attaches the collective at its lazy init (the
first forward). ``attach`` gives the root's other units one comm per process group, or none: it
reads FSDP2's private internals, and any error there, a unit without the comm setter, or a group
whose NCCL symmetric memory cannot rendezvous leaves every unit on RCCL's kernels, with a warning.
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
# The attached_attr of every collective installed in this process.
_installed: set[str] = set()
# The checks' buffers stay allocated: the pool would otherwise hand their blocks out again.
_check_buffers: list = []


@dataclasses.dataclass(frozen=True)
class CopyEngineCollective:
    """One copy-engine collective, as ``install`` and ``attach`` handle it."""

    tag: str  # log prefix, e.g. "PrimusCEAllGather"
    kind: str  # "all-gather" or "reduce-scatter", in messages
    modules_setting: (
        str  # the setting with the module-path prefixes, e.g. "primus_perf.fsdp_ce_all_gather_modules"
    )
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
    """Whether torch is new enough: on 2.14, FSDP2's backward all-gathers hang in the rendezvous."""
    import torch
    from torch.torch_version import TorchVersion

    return TorchVersion(torch.__version__) >= MIN_TORCH


def mismatched_env() -> list[str]:
    """``REQUIRED_ENV`` entries this process lacks or has set otherwise, as ``NAME=value-it-has``."""
    return [f"{k}={os.environ.get(k)}" for k, v in REQUIRED_ENV.items() if os.environ.get(k) != v]


def few_hw_queues() -> int | None:
    """``GPU_MAX_HW_QUEUES`` when it is set below ``MIN_HW_QUEUES``, else None (unset: HIP's default, 4)."""
    try:
        queues = int(os.environ.get("GPU_MAX_HW_QUEUES", ""))
    except ValueError:
        return None
    return queues if queues < MIN_HW_QUEUES else None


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


def rendezvous_error(group) -> str | None:
    """Why a buffer from the NCCL symmetric-memory pool cannot be rendezvoused on ``group``, or None.

    Call after ``symm_mem.set_backend("NCCL")`` and a collective on ``group``, on every rank (the comms
    of both collectives run both when built): a communicator the engine never published fails the
    lookup on every rank alike, before exchanging anything.
    """
    import torch
    from torch.distributed import _symmetric_memory as symm_mem

    device = torch.device("cuda", torch.cuda.current_device())
    with torch.cuda.use_mem_pool(symm_mem.get_mem_pool(device)):
        buf = torch.empty(group.size(), dtype=torch.uint8, device=device)
    try:
        symm_mem.rendezvous(buf, group=group.group_name)
    except RuntimeError as exc:
        return str(exc).strip().splitlines()[0]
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
    units, uneven, matched = [], [], set()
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
            uneven.append(name)
            continue
        if not callable(getattr(module, spec.setter, None)):
            raise AttributeError(f"FSDP2 unit {name!r} has no {spec.setter}()")
        units.append((name, module, getattr(groups[0], spec.group_attr)))
    return units, uneven, [p for p in prefixes if p not in matched]


def attach(
    spec: CopyEngineCollective,
    root_state,
    prefixes: list[str],
    comm_factory: Callable[[], Callable[[Any], Any]],
) -> None:
    """Give the root's other FSDP2 units (those under ``prefixes``, if any) ``comm_factory()(group)``,
    one comm per process group, or none.

    Units get their comm only after every unit has been read, every comm built and every group has
    rendezvoused NCCL symmetric memory, so a failure at any of those steps attaches nothing.
    """
    try:
        units, uneven, unmatched = _units(spec, root_state, prefixes)
        make_comm = comm_factory()
        comms = {}
        for _, _, group in units:
            if group not in comms:
                comms[group] = make_comm(group)
        for group in comms:
            error = rendezvous_error(group)
            if error:
                logger.warning(
                    "[%s] NCCL symmetric memory cannot rendezvous on group %s (%s); not applied.%s",
                    spec.tag,
                    group.group_name,
                    error,
                    legacy_engine_hint(group),
                )
                return
    except Exception as exc:  # noqa: BLE001 - FSDP2's private internals, read here, change between versions
        logger.warning(
            "[%s] could not set up the copy-engine %s (%s: %s); not applied.",
            spec.tag,
            f"{spec.kind}s",
            type(exc).__name__,
            exc,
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
        f"; skipped {len(uneven)} without exactly one parameter group" if uneven else "",
    )


def install(spec: CopyEngineCollective, attach_fn: Callable[[Any, list[str]], None]) -> bool:
    """Check the requirements, then patch ``FSDPState._lazy_init`` so that the root FSDP2 state runs
    ``attach_fn(root_state, prefixes)`` at its lazy init. False, with a warning, when one is missing."""
    if spec.attached_attr in _installed:
        return True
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
            "[%s] torch %s: needs torch %s or newer; not applied.",
            spec.tag,
            torch.__version__,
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
    queues = few_hw_queues()
    if queues is not None:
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
            attach_fn(self, prefixes)

    FSDPState._lazy_init = _lazy_init
    _register_pool_pinning()
    _installed.add(spec.attached_attr)
    logger.info(
        "[%s] RCCL's copy engines set up for FSDP2's %s%s; units attach at the first forward.",
        spec.tag,
        f"{spec.kind}s",
        f" under {', '.join(prefixes)}" if prefixes else "",
    )
    return True
