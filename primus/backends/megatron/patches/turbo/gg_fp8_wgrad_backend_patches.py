###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The FP8 tensorwise expert wgrad of Primus-Turbo's grouped GEMM on hipBLASLt.

``turbo_gg_fp8_wgrad_backend: hipblaslt`` replaces the variable-K wgrad that Turbo's
tensorwise ``grouped_gemm_fp8`` backward runs at beta=0 (``inplace_add_to_out`` off,
i.e. ``turbo_grouped_gemm_wgrad_accum_fusion: false``) with
:func:`turbo_fp8_wgrad_hipblaslt.wgrad_hipblaslt`: K-contiguous FP8 copies of the
expert input and the output gradient, then one hipBLASLt FP8 GEMM per expert. Turbo's
own hipBLASLt / CK variable-K backends decline these inputs (padded pitch, ``m_real`` /
``n_real``). The beta=1 wgrad, and every other granularity, keep Turbo's backend.

``default`` (the default) leaves Turbo untouched.
"""

import functools
import importlib

from primus.backends.megatron.patches.turbo.utils import is_primus_turbo_can_patch
from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0

_WRAPPED_ATTR = "_primus_fp8_wgrad_hipblaslt"
BACKENDS = ("default", "hipblaslt")


def takes_call(trans_a, trans_b, trans_c, granularity, inplace_add_to_out, tensorwise):
    """Whether a variable-K call is the tensorwise beta=0 wgrad this path replaces."""
    return trans_a and not trans_b and trans_c and not inplace_add_to_out and granularity == tensorwise


def wrap_variable_k(fn, wgrad, tensorwise):
    @functools.wraps(fn)
    def variable_k(
        a,
        b,
        a_scales,
        b_scales,
        group_lens,
        group_offs,
        trans_a,
        trans_b,
        trans_c,
        out_dtype,
        granularity,
        num_cu,
        default_backend,
        inplace_add_to_out=False,
        out=None,
        m_real=None,
        n_real=None,
    ):
        if not takes_call(trans_a, trans_b, trans_c, granularity, inplace_add_to_out, tensorwise):
            return fn(
                a,
                b,
                a_scales,
                b_scales,
                group_lens,
                group_offs,
                trans_a,
                trans_b,
                trans_c,
                out_dtype,
                granularity,
                num_cu,
                default_backend,
                inplace_add_to_out=inplace_add_to_out,
                out=out,
                m_real=m_real,
                n_real=n_real,
            )
        # trans_c: C[g] = b_g^T a_g, [m_real or b's pitch, n_real or a's pitch]
        rows = b.shape[1] if m_real is None else m_real
        cols = a.shape[1] if n_real is None else n_real
        return wgrad(b, a, b_scales, a_scales, group_lens, group_offs, rows, cols, out_dtype)

    setattr(variable_k, _WRAPPED_ATTR, True)
    return variable_k


def _backend(ctx: PatchContext) -> str:
    return getattr(get_args(ctx), "turbo_gg_fp8_wgrad_backend", "default") or "default"


def _is_enabled(ctx: PatchContext) -> bool:
    args = get_args(ctx)
    return (
        _backend(ctx) != "default"
        and bool(getattr(args, "use_turbo_grouped_gemm", False))
        and is_primus_turbo_can_patch(ctx)
    )


@register_patch(
    "megatron.turbo.gg_fp8_wgrad_backend",
    backend="megatron",
    phase="before_train",
    description="FP8 tensorwise expert wgrad of Turbo's grouped GEMM on hipBLASLt GEMMs (beta=0)",
    condition=_is_enabled,
)
def patch_gg_fp8_wgrad_backend(ctx: PatchContext):
    backend = _backend(ctx)
    assert backend in BACKENDS, f"turbo_gg_fp8_wgrad_backend must be one of {BACKENDS}, got {backend!r}"
    from primus_turbo.pytorch.core.low_precision import ScalingGranularity

    # The module, not the function primus_turbo.pytorch.ops re-exports under the same name.
    ops = importlib.import_module("primus_turbo.pytorch.ops.grouped_gemm_fp8")

    from primus.backends.megatron.core.extensions.turbo_fp8_wgrad_hipblaslt import (
        wgrad_hipblaslt,
    )

    fn = ops._grouped_gemm_fp8_variable_k_impl_wrapper
    if getattr(fn, _WRAPPED_ATTR, False):
        return
    ops._grouped_gemm_fp8_variable_k_impl_wrapper = wrap_variable_k(
        fn, wgrad_hipblaslt, ScalingGranularity.TENSORWISE.value
    )
    log_rank_0("[Patch:megatron.turbo.gg_fp8_wgrad_backend] tensorwise beta=0 expert wgrad on hipBLASLt")
