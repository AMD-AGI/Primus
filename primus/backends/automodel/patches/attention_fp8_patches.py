###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Register the Primus-Turbo FP8 attention override.

Gated on ``primus_turbo.fp8_attention``. Runs before the non-deterministic override
because the two claim the same diffusers registry entries and only one can be
active: whichever installs first owns them, and the registry refuses the second
rather than layering it on top. Ordering it by priority here makes the winner a
stated decision rather than a consequence of module discovery order.

FP8 wins because it replaces the bf16 kernel outright, whereas the
non-deterministic override is a refinement of the kernel FP8 is replacing.
Composing the two -- passing ``deterministic=False`` through the FP8 kernel, which
its signature does accept -- is a reasonable follow-up, but it is a behaviour
change worth landing on its own evidence.

With ``primus_turbo.attention_backend: xattention`` this override steps aside:
``fp8_attention`` then selects xAttention's fp8 kernels (``attention_xattention_patches``),
and when that override cannot be installed the run keeps the original kernels rather
than switching to this one.

Like every before_train patch it runs before the transformer is built, so the
override is in place for its first forward.
"""

from primus.backends.automodel import options
from primus.core.patches import PatchContext, get_param, register_patch

options.declare("primus_turbo", "fp8_attention")


def _enabled(ctx: PatchContext) -> bool:
    from primus.backends.automodel.attention import fp8, xattention

    return fp8.is_enabled() and not xattention.is_enabled()


@register_patch(
    "automodel.attention.fp8",
    backend="automodel",
    phase="before_train",
    description="Override diffusers attention with Primus-Turbo FP8 flash attention "
    "(primus_turbo.fp8_attention)",
    condition=_enabled,
    # Before the non-deterministic override (31), which it excludes.
    priority=30,
)
def apply(ctx: PatchContext) -> None:
    from primus.backends.automodel.attention import fp8

    fp8.install(get_param(ctx, "model.attention_backend"))
