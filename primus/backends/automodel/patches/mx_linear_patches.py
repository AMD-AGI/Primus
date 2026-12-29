###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Register the Primus-Turbo MX linear swap.

Gated on ``primus_turbo.mx_linear``, and conditioned on ``_common.is_active`` rather than on the setting
alone: only one precision can own AutoModel's swap symbol, so the selector decides and a losing request is
logged instead of silently dropped. The MX linear outranks the FP8 and MXFP4 swaps, so asking for it
alongside either gives the MX linear, and it ranks below the TE MXFP4 swap.

The patch only rebinds the swap symbol. The settings are checked by the swap itself, which runs while
AutoModel builds the model: a patch that raises is logged and the run goes on in bf16, a swap that raises
stops the run.

Shares a priority with the FP8 swap and the two MXFP4 swaps because the four are mutually exclusive by
construction -- at most one can be active, so their relative order never comes up.
"""

from primus.backends.automodel import options
from primus.core.patches import PatchContext, get_param, register_patch

options.declare(
    "primus_turbo",
    "mx_linear",
    "mx_forward",
    "mx_backward",
    "mx_scale_rounding_mode",
    "mx_gemm_backend",
    "mx_keep_bf16",
)


def _active(ctx: PatchContext) -> bool:
    # _mx_common, not mx_linear: the latter needs torch to define MXLinear, and a patch condition should be
    # answerable without importing a kernel stack.
    from primus.backends.automodel.quantization import _common, _mx_common

    return _common.is_active(_mx_common.BACKEND_NAME)


@register_patch(
    "automodel.quantization.mx_linear",
    backend="automodel",
    phase="before_train",
    description="Swap nn.Linear for the MX linear, MXFP8 forward and MXFP4 backward (primus_turbo.mx_linear)",
    condition=_active,
    priority=20,
)
def apply(ctx: PatchContext) -> None:
    from primus.backends.automodel.quantization import mx_linear

    mx_linear.install(get_param(ctx, "model"))
