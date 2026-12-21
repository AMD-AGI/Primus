###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""FSDP2's all-gathers on the GPUs' copy engines (RCCL's zero-CTA symmetric-memory path).

WHY:
  FSDP2's forward all-gathers run as RCCL kernels beside the GEMMs, and the two contend for HBM
  bandwidth, so the GEMMs around each all-gather slow down. RCCL's copy-engine collectives
  move the data with the SDMA engines instead, leaving the compute units and most of the memory
  bandwidth to the GEMMs.

WHAT:
  At the root FSDP2 state's lazy init (the first forward), gives every non-root FSDP2 unit, or
  those under ``fsdp_ce_all_gather_modules``, torch's ``SymmMemAllGather``: its all-gather output
  comes from the NCCL symmetric-memory pool, so RCCL takes the copy-engine path. Reduce-scatters
  and every other collective keep RCCL's kernels. The symmetric-memory pools are kept alive at
  exit, because destroying them after the communicators aborts the process.

REQUIRES:
  Linux >= 6.8 (RCCL's cuMem path hangs on older kernels), torch >= 2.15 (on 2.14, FSDP2's
  backward all-gathers hang in the symmetric-memory rendezvous), an RCCL with copy-engine
  collectives, and ``NCCL_CTA_POLICY=2`` and ``NCCL_CUMEM_ENABLE=1`` in every rank's environment
  before NCCL initializes (Primus's runner exports them with ``FSDP_ALL_GATHER_BACKEND=rccl_sdma``);
  without them the patch is not applied. RCCL's copy-engine path segfaults when it is called on
  the default stream; FSDP2 issues its all-gathers on its own stream. NCCL symmetric memory must
  also find the group's communicator: torch's nccl2 engine publishes it, but the legacy
  ProcessGroupNCCL does not on ROCm in torch 2.15, so there ``TORCH_DIST_USE_NCCL2=1`` is needed
  (the Primus images set 0). One rendezvous at the first forward checks, and the patch is not
  applied when it fails. HIP needs at least 4 hardware queues per GPU (``GPU_MAX_HW_QUEUES``:
  HIP's default; Primus's launcher sets 2). With fewer, the all-gathers' stream can share a queue
  with the compute stream, whose kernels then wait behind the copy engines' waits for the other
  ranks; the patch still applies, with a warning.

NUMERICS:
  An all-gather copies bytes, so results are unchanged bit for bit.

Settings (module config, ``primus_perf:`` section):
    fsdp_ce_all_gather: false             apply this patch
    fsdp_ce_all_gather_modules: ""        comma-separated module-path prefixes, relative to the
                                          root FSDP2 module; empty: every unit but the root
"""
from __future__ import annotations

import atexit
import ctypes
import logging
import os
import platform
import re

from primus.backends.automodel import options

logger = logging.getLogger(__name__)

_SECTION = "primus_perf"
_ATTACHED_ATTR = "_primus_ce_all_gather"
# Read once at install; set by the runner before NCCL initializes, not settings.
REQUIRED_ENV = {"NCCL_CTA_POLICY": "2", "NCCL_CUMEM_ENABLE": "1"}
MIN_TORCH = (2, 15)
MIN_HW_QUEUES = 4
_installed = False
# The checks' buffers stay allocated: the pool would otherwise hand their blocks out again.
_check_buffers: list = []


def is_enabled() -> bool:
    return options.flag(f"{_SECTION}.fsdp_ce_all_gather")


def kernel_supported() -> bool:
    """Whether the Linux kernel is new enough for RCCL's copy-engine path."""
    m = re.match(r"(\d+)\.(\d+)", platform.release())
    return bool(m) and (int(m.group(1)), int(m.group(2))) >= (6, 8)


def torch_supported() -> bool:
    """Whether torch is new enough: on 2.14, FSDP2's backward all-gathers hang in the rendezvous."""
    import torch
    from torch.torch_version import TorchVersion

    return TorchVersion(torch.__version__) >= MIN_TORCH


def missing_env() -> list[str]:
    """``REQUIRED_ENV`` entries this process does not have, as ``NAME=value-it-has``."""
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

    for pool in list(getattr(symm_mem, "_symm_mem_pools", {}).values()):
        ctypes.pythonapi.Py_IncRef(ctypes.py_object(pool))


def rendezvous_error(group) -> str | None:
    """Why a buffer from the NCCL symmetric-memory pool cannot be rendezvoused on ``group``, or None.

    Call after ``symm_mem.set_backend("NCCL")`` and a collective on ``group``, on every rank: a
    communicator the engine never published fails the lookup on every rank alike, before
    exchanging anything.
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


def _attach(root_state, prefixes: list[str]) -> None:
    from torch.distributed.fsdp._fully_shard._fsdp_collectives import SymmMemAllGather

    root_module = root_state._modules[0]
    names = {module: name for name, module in root_module.named_modules()}
    comms, units, skipped = {}, [], []
    for state in root_state._state_ctx.all_states:
        if state is root_state:
            continue
        module = state._modules[0]
        name = names.get(module, type(module).__name__)
        if prefixes and not any(name == p or name.startswith(p + ".") for p in prefixes):
            continue
        groups = state._fsdp_param_groups
        if len(groups) != 1:
            skipped.append(name)
            continue
        group = groups[0]._all_gather_process_group
        if group not in comms:
            comms[group] = SymmMemAllGather(group, "NCCL")
        units.append((name, module, group))
    for group in comms:
        error = rendezvous_error(group)
        if error:
            logger.warning(
                "[PrimusCEAllGather] NCCL symmetric memory cannot rendezvous on group %s (%s); not applied.%s",
                group.group_name,
                error,
                legacy_engine_hint(group),
            )
            return
    for _, module, group in units:
        module.set_custom_all_gather(comms[group])
    attached = [name for name, _, _ in units]
    logger.info(
        "[PrimusCEAllGather] copy-engine all-gather for %d FSDP2 units (%s ... %s)%s.",
        len(attached),
        attached[0] if attached else "-",
        attached[-1] if attached else "-",
        f"; skipped {len(skipped)} with several parameter groups" if skipped else "",
    )


def install() -> bool:
    global _installed
    if _installed:
        return True
    if not kernel_supported():
        logger.warning(
            "[PrimusCEAllGather] Linux %s: RCCL's copy-engine path needs kernel 6.8 or newer; not applied.",
            platform.release(),
        )
        return False
    if not torch_supported():
        import torch

        logger.warning(
            "[PrimusCEAllGather] torch %s: needs torch %s or newer; not applied.",
            torch.__version__,
            ".".join(map(str, MIN_TORCH)),
        )
        return False
    wrong = missing_env()
    if wrong:
        logger.warning(
            "[PrimusCEAllGather] needs %s at process start (have %s); not applied.",
            " ".join(f"{k}={v}" for k, v in REQUIRED_ENV.items()),
            " ".join(wrong),
        )
        return False
    queues = few_hw_queues()
    if queues is not None:
        logger.warning(
            "[PrimusCEAllGather] GPU_MAX_HW_QUEUES=%d: with fewer than %d hardware queues the all-gathers can "
            "share one with the compute stream, which then waits behind them; launch with GPU_MAX_HW_QUEUES=%d.",
            queues,
            MIN_HW_QUEUES,
            MIN_HW_QUEUES,
        )

    from torch.distributed.fsdp._fully_shard._fsdp_state import FSDPState

    prefixes = module_prefixes(options.string(f"{_SECTION}.fsdp_ce_all_gather_modules", ""))
    orig = FSDPState._lazy_init

    def _lazy_init(self) -> None:
        orig(self)
        if self._is_root and not getattr(self, _ATTACHED_ATTR, False):
            setattr(self, _ATTACHED_ATTR, True)
            _attach(self, prefixes)

    FSDPState._lazy_init = _lazy_init
    atexit.register(pin_symm_mem_pools)
    _installed = True
    logger.info(
        "[PrimusCEAllGather] FSDP2 all-gathers will use RCCL's copy engines%s.",
        f" for units under {', '.join(prefixes)}" if prefixes else "",
    )
    return True
