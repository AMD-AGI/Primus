###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Register the xAttention attention override.

Gated on ``primus_turbo.attention_backend: xattention``. ``primus_turbo.fp8_attention``
then selects xAttention's fp8 kernels, and the Primus-Turbo FP8 override (30) steps
aside. The non-deterministic override (31) claims the same diffusers registry entries:
the registry lets the first one in and refuses the others, so this patch runs before
it and asking for xAttention is what decides the kernel when both are set.

Like every before_train patch it runs before the transformer is built, so the
override is in place for its first forward.
"""

from primus.backends.automodel import options
from primus.core.patches import PatchContext, get_param, register_patch

options.declare("primus_turbo", "attention_backend", "xattention_fp8_ds_headroom")


def _enabled(ctx: PatchContext) -> bool:
    from primus.backends.automodel.attention import xattention

    return xattention.is_enabled()


@register_patch(
    "automodel.attention.xattention",
    backend="automodel",
    phase="before_train",
    description="Override diffusers attention with xAttention's kernels "
    "(primus_turbo.attention_backend: xattention)",
    condition=_enabled,
    # Before the non-deterministic override (31), which it excludes; the FP8 one (30) steps aside.
    priority=29,
)
def apply(ctx: PatchContext) -> None:
    from primus.backends.automodel.attention import xattention

    xattention.install(get_param(ctx, "model.attention_backend"))
