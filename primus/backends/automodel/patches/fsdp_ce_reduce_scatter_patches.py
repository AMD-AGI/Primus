###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Register FSDP2 reduce-scatters on RCCL's copy engines.

Gated on ``primus_perf.fsdp_ce_reduce_scatter`` for runs that shard with FSDP2 without pipeline
parallelism; on DDP or Megatron-FSDP, or with ``fsdp.pp_size`` above 1, the setting warns and is not
applied. See ``distributed/ce_reduce_scatter.py``.
"""

from primus.backends.automodel import options
from primus.backends.automodel.patches._conditions import (
    pipeline_parallel,
    shards_with_fsdp2,
)
from primus.core.patches import PatchContext, register_patch

options.declare(
    "primus_perf",
    "fsdp_ce_reduce_scatter",
    "fsdp_ce_reduce_scatter_modules",
    "fsdp_ce_reduce_scatter_debug_check_calls",
)


def _enabled(ctx: PatchContext) -> bool:
    from primus.backends.automodel.distributed import ce_common, ce_reduce_scatter

    if not ce_reduce_scatter.is_enabled():
        return False
    if not shards_with_fsdp2(ctx):
        ce_common.warn_without_fsdp2(ce_reduce_scatter.SPEC)
        return False
    if pipeline_parallel(ctx):
        ce_common.warn_with_pipeline_parallel(ce_reduce_scatter.SPEC)
        return False
    return True


@register_patch(
    "automodel.distributed.fsdp_ce_reduce_scatter",
    backend="automodel",
    phase="before_train",
    description="FSDP2 reduce-scatters on RCCL's copy engines (primus_perf.fsdp_ce_reduce_scatter)",
    condition=_enabled,
    priority=80,
)
def apply(ctx: PatchContext) -> None:
    from primus.backends.automodel.distributed import ce_reduce_scatter

    ce_reduce_scatter.install()
