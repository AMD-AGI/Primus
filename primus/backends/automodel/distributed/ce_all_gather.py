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
  exit, because destroying them after the communicators aborts the process. The requirement
  checks and the attaching are shared with the reduce-scatter (``distributed/ce_common.py``).

REQUIRES:
  Linux 6.8 or newer (RCCL's cuMem path hangs on older kernels), torch 2.15 or newer (on 2.14,
  FSDP2's backward all-gathers hang in the symmetric-memory rendezvous), an RCCL with copy-engine
  collectives, and ``NCCL_CTA_POLICY=2`` and ``NCCL_CUMEM_ENABLE=1`` in every rank's environment
  before NCCL initializes (Primus's runner exports them with ``FSDP_ALL_GATHER_BACKEND=rccl_sdma``);
  without them the patch is not applied. RCCL's copy-engine path segfaults when it is called on
  the default stream; FSDP2 issues its all-gathers on its own stream. NCCL symmetric memory must
  also find the group's communicator: torch's nccl2 engine publishes it, but the legacy
  ProcessGroupNCCL does not on ROCm in torch 2.15, so there ``TORCH_DIST_USE_NCCL2=1`` is needed
  (the Primus images set 0). One rendezvous at the first forward checks, and the patch is not
  applied when it fails. HIP needs at least 4 hardware queues per GPU (``GPU_MAX_HW_QUEUES``:
  HIP's default; Primus's launcher sets 2 when it is unset). With fewer, the all-gathers' stream
  can share a queue with the compute stream, whose kernels then wait behind the copy engines'
  waits for the other ranks; the patch still applies, with a warning.

NUMERICS:
  An all-gather copies bytes, so results are unchanged bit for bit.

Settings (module config, ``primus_perf:`` section):
    fsdp_ce_all_gather: false             apply this patch
    fsdp_ce_all_gather_modules: ""        comma-separated module-path prefixes, relative to the
                                          root FSDP2 module; empty: every unit but the root
"""
from __future__ import annotations

from primus.backends.automodel import options
from primus.backends.automodel.distributed import ce_common

_SECTION = "primus_perf"
SPEC = ce_common.CopyEngineCollective(
    tag="PrimusCEAllGather",
    kind="all-gather",
    modules_setting=f"{_SECTION}.fsdp_ce_all_gather_modules",
    attached_attr="_primus_ce_all_gather",
    group_attr="_all_gather_process_group",
    setter="set_custom_all_gather",
)


def is_enabled() -> bool:
    return options.flag(f"{_SECTION}.fsdp_ce_all_gather")


def _comm_factory():
    from torch.distributed.fsdp._fully_shard._fsdp_collectives import SymmMemAllGather

    return lambda group: SymmMemAllGather(group, "NCCL")


def _attach(root_state, prefixes: list[str]) -> None:
    ce_common.attach(SPEC, root_state, prefixes, _comm_factory)


def install() -> bool:
    return ce_common.install(SPEC, _attach)
