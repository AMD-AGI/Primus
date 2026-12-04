###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Register the xAttention attention override.

Gated on ``primus_xattention.enabled``. Runs before the Primus-Turbo FP8 (30) and
non-deterministic (31) overrides, which claim the same diffusers registry entries:
the registry lets the first one in and refuses the others, so asking for xAttention
is what decides the kernel when more than one is set.

Like every before_train patch it runs before the transformer is built, so the
override is in place for its first forward.
"""

from primus.backends.automodel import options
from primus.core.patches import PatchContext, get_param, register_patch

options.declare("primus_xattention", "enabled", "precision", "fp8_ds_headroom")


def _enabled(ctx: PatchContext) -> bool:
    from primus.backends.automodel.attention import xattention

    return xattention.is_enabled()


@register_patch(
    "automodel.attention.xattention",
    backend="automodel",
    phase="before_train",
    description="Override diffusers attention with xAttention's kernels (primus_xattention.enabled)",
    condition=_enabled,
    # Before the Primus-Turbo FP8 (30) and non-deterministic (31) overrides, which it excludes.
    priority=29,
)
def apply(ctx: PatchContext) -> None:
    from primus.backends.automodel.attention import xattention

    xattention.install(get_param(ctx, "model.attention_backend"))
