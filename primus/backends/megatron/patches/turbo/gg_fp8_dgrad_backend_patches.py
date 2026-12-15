###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The FP8 tensorwise expert dgrad of Primus-Turbo's grouped GEMM on hipBLASLt.

``turbo_gg_fp8_dgrad_backend: hipblaslt`` replaces the dgrad call (``trans_b=False``)
of Turbo's tensorwise grouped GEMM with
:func:`turbo_fp8_dgrad_hipblaslt.dgrad_hipblaslt` for the shapes in
``HIPBLASLT_DGRAD_SHAPES``: one hipBLASLt FP8 GEMM per expert on a transposed copy of the
FP8 weight, cached per weight tensor. One MI325X, four ragged experts, 131k rows, HYBRID
(E5M2 gradient):

- fc1 (contraction pitch 5760, output 2880): 3.61 ms against Triton's 3.88 ms (0.93),
  plus a 0.33 ms weight copy once per step, shared by the micro-batches (0.95 with 5).
- fc2 (pitch 2944, output 2880): 2.01 against 2.13 ms (0.94; 0.96 with its 0.17 ms copy
  over 5 micro-batches): under the 5 % bar, kept on Triton.

The forward calls stay on Triton: per-expert hipBLASLt at its default solution is
0.97-1.04 of Triton with B3's gfx942 tiles.

``default`` (the default) leaves Turbo untouched.
"""

import functools
import importlib

from primus.backends.megatron.patches.turbo.utils import is_primus_turbo_can_patch
from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0

_WRAPPED_ATTR = "_primus_fp8_dgrad_hipblaslt"
BACKENDS = ("default", "hipblaslt")
# (contraction pitch of the dgrad, output columns) taken by hipBLASLt.
HIPBLASLT_DGRAD_SHAPES = {(5760, 2880)}
# Modules that bound Turbo's grouped_gemm_fp8_impl by name.
_IMPL_USERS = (
    "primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_fp8_impl",
    "primus_turbo.pytorch.ops.grouped_gemm_fp8",
    "primus_turbo.pytorch.ops.grouped_mlp_fp8",
)


def takes_call(a, b, trans_a, trans_b, granularity, tensorwise, n_out, extra):
    """Whether a grouped_gemm_fp8_impl call is a tensorwise dgrad at a shape this path takes."""
    return (
        not trans_a
        and not trans_b
        and granularity == tensorwise
        and a.dim() == 2
        and b.dim() == 3
        and a.dtype.itemsize == 1
        and extra.get("group_offs_out") is None
        and not extra.get("b_k_blocked", False)
        and (a.shape[1], n_out) in HIPBLASLT_DGRAD_SHAPES
    )


def wrap_impl(fn, dgrad, tensorwise):
    @functools.wraps(fn)
    def grouped_gemm_fp8_impl(
        a,
        b,
        a_scales,
        b_scales,
        group_lens,
        group_offs,
        trans_a,
        trans_b,
        out_dtype,
        granularity,
        num_cu,
        default_backend,
        **kwargs,
    ):
        n_out = kwargs.get("n_real") or b.shape[-1]
        if not takes_call(a, b, trans_a, trans_b, granularity, tensorwise, n_out, kwargs):
            return fn(
                a,
                b,
                a_scales,
                b_scales,
                group_lens,
                group_offs,
                trans_a,
                trans_b,
                out_dtype,
                granularity,
                num_cu,
                default_backend,
                **kwargs,
            )
        return dgrad(a, b, a_scales, b_scales, group_lens, n_out, out_dtype)

    setattr(grouped_gemm_fp8_impl, _WRAPPED_ATTR, True)
    return grouped_gemm_fp8_impl


def _backend(ctx: PatchContext) -> str:
    return getattr(get_args(ctx), "turbo_gg_fp8_dgrad_backend", "default") or "default"


def _is_enabled(ctx: PatchContext) -> bool:
    args = get_args(ctx)
    return (
        _backend(ctx) != "default"
        and bool(getattr(args, "use_turbo_grouped_gemm", False))
        and is_primus_turbo_can_patch(ctx)
    )


def install(dgrad, tensorwise):
    """Wrap Turbo's grouped_gemm_fp8_impl in every module that imported it; idempotent."""
    for name in _IMPL_USERS:
        mod = importlib.import_module(name)
        fn = getattr(mod, "grouped_gemm_fp8_impl", None)
        if fn is not None and not getattr(fn, _WRAPPED_ATTR, False):
            mod.grouped_gemm_fp8_impl = wrap_impl(fn, dgrad, tensorwise)


@register_patch(
    "megatron.turbo.gg_fp8_dgrad_backend",
    backend="megatron",
    phase="before_train",
    description="FP8 tensorwise expert dgrad of Turbo's grouped GEMM on hipBLASLt GEMMs",
    condition=_is_enabled,
)
def patch_gg_fp8_dgrad_backend(ctx: PatchContext):
    backend = _backend(ctx)
    assert backend in BACKENDS, f"turbo_gg_fp8_dgrad_backend must be one of {BACKENDS}, got {backend!r}"
    import primus_turbo.pytorch  # noqa: F401  (import order: avoids a circular import in Turbo)
    from primus_turbo.pytorch.core.low_precision import ScalingGranularity

    from primus.backends.megatron.core.extensions.turbo_fp8_dgrad_hipblaslt import (
        dgrad_hipblaslt,
    )

    install(dgrad_hipblaslt, ScalingGranularity.TENSORWISE.value)
    log_rank_0(
        f"[Patch:megatron.turbo.gg_fp8_dgrad_backend] tensorwise expert dgrad on hipBLASLt for {HIPBLASLT_DGRAD_SHAPES}"
    )
