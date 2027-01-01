###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Primus-Turbo's FlyDSL kernel modules of the Muse Spark regions, on the architectures that have them."""

import importlib

from primus.core.utils.gpu_arch import is_gfx950, is_gfx1250
from primus.core.utils.module_utils import warning_rank_0
from primus.core.utils.turbo_capability import turbo_has


def flydsl_kernels(module: str, gfx950_feature: str):
    """``primus_turbo.flydsl.<module>``, or None where it does not run: on gfx1250 when it imports; on
    gfx950 when this Primus-Turbo has ``gfx950_feature`` for gfx950 (``primus_turbo.capabilities``,
    AMD-AGI/Primus-Turbo#983; an older build's module is gfx1250's only) and it imports. A gfx950 fallback
    is logged: the callers ask once per process."""
    if is_gfx950():
        if not turbo_has(gfx950_feature, "gfx950"):
            warning_rank_0(
                f"this Primus-Turbo has no {gfx950_feature} for gfx950 (AMD-AGI/Primus-Turbo#983); "
                "the compiled backward runs"
            )
            return None
    elif not is_gfx1250():
        return None
    try:
        return importlib.import_module(f"primus_turbo.flydsl.{module}")
    except ImportError as exc:
        if is_gfx950():
            warning_rank_0(
                f"primus_turbo.flydsl.{module} does not import ({exc}); the compiled backward runs"
            )
        return None
