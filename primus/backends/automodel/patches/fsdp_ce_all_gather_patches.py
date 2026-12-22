###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Register FSDP2 all-gathers on RCCL's copy engines.

Gated on ``primus_perf.fsdp_ce_all_gather`` for runs that shard with FSDP2; on DDP or
Megatron-FSDP the setting warns and is not applied. See ``distributed/ce_all_gather.py``.
"""

from primus.backends.automodel import options
from primus.backends.automodel.patches._conditions import shards_with_fsdp2
from primus.core.patches import PatchContext, register_patch

options.declare("primus_perf", "fsdp_ce_all_gather", "fsdp_ce_all_gather_modules")


def _enabled(ctx: PatchContext) -> bool:
    from primus.backends.automodel.distributed import ce_all_gather, ce_common

    if not ce_all_gather.is_enabled():
        return False
    if not shards_with_fsdp2(ctx):
        ce_common.warn_without_fsdp2(ce_all_gather.SPEC)
        return False
    return True


@register_patch(
    "automodel.distributed.fsdp_ce_all_gather",
    backend="automodel",
    phase="before_train",
    description="FSDP2 all-gathers on RCCL's copy engines (primus_perf.fsdp_ce_all_gather)",
    condition=_enabled,
    priority=80,
)
def apply(ctx: PatchContext) -> None:
    from primus.backends.automodel.distributed import ce_all_gather

    ce_all_gather.install()
