###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Turbo's gfx942 GQA head-dim-64 BF16-atomic attention backward without layout copies.

``turbo_attn_bwd_no_contiguous: true`` replaces Primus-Turbo's
``_gfx942_gqa_hd64_bf16_atomic_backward`` (``attention_aiter_impl``), which makes q, k, v, out and dout
contiguous and copies dq, dk and dv back around aiter's ``fmha_v3_bwd`` on every call. Under Primus's
SBHD layout q, out, dout and dq are strided views of one layout, which ``fmha_v3_bwd`` reads and writes
directly. Only k and v are still made contiguous (an eighth of q's size with 8 KV groups); dk and dv
are passed in their own strides. Same kernels, same arithmetic: dk/dv are bitwise equal, dq differs
only in the order of its BF16 atomic adds, which already varies run to run.

A call whose q, out, dout and dq strides differ, or whose dk and dv strides differ, keeps Turbo's
function. Turbo selects this backward only on gfx942, so the patch is inert elsewhere.
"""

from primus.backends.megatron.patches.turbo.utils import is_primus_turbo_can_patch
from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0, warning_rank_0

_LOG_PREFIX = "[Patch:megatron.turbo.attn_bwd_no_contiguous]"
_TURBO_MODULE = "primus_turbo.pytorch.kernels.attention.attention_aiter_impl"
_TURBO_FUNCTION = "_gfx942_gqa_hd64_bf16_atomic_backward"
_ORIGINAL_ATTR = "_primus_original"


def strided_call_fits(dout, q, out, dq, dk, dv) -> bool:
    """Whether fmha_v3_bwd can take q, out, dout, dq in place (one shared layout, unit last stride)
    and dk, dv in place (one shared layout, unit last stride)."""
    return (
        q.stride(-1) == 1
        and dk.stride(-1) == 1
        and q.stride() == out.stride() == dout.stride() == dq.stride()
        and dk.stride() == dv.stride()
    )


def make_backward(original):
    """The replacement for Turbo's backward; ``original`` runs the calls it does not take."""

    def _gfx942_gqa_hd64_bf16_atomic_backward_no_contiguous(
        dout, q, k, v, out, softmax_lse, dq, dk, dv, softmax_scale, causal, how_v3_bf16_cvt, rng_state
    ):
        if not strided_call_fits(dout, q, out, dq, dk, dv):
            return original(
                dout, q, k, v, out, softmax_lse, dq, dk, dv, softmax_scale, causal, how_v3_bf16_cvt, rng_state
            )
        from aiter.ops.mha import fmha_v3_bwd

        dq.zero_()  # the kernel accumulates into dq
        fmha_v3_bwd(
            dout,
            q,
            k.contiguous(),
            v.contiguous(),
            out,
            softmax_lse,
            0.0,
            softmax_scale,
            causal,
            -1,
            0 if causal else -1,
            False,
            False,
            how_v3_bf16_cvt,
            dq,
            dk,
            dv,
            None,
            rng_state,
            None,
        )

    setattr(_gfx942_gqa_hd64_bf16_atomic_backward_no_contiguous, _ORIGINAL_ATTR, original)
    return _gfx942_gqa_hd64_bf16_atomic_backward_no_contiguous


def install(module) -> bool:
    """Swap the module's backward for the copy-free one, once. False when the module has no such function."""
    current = getattr(module, _TURBO_FUNCTION, None)
    if current is None:
        return False
    if not hasattr(current, _ORIGINAL_ATTR):
        setattr(module, _TURBO_FUNCTION, make_backward(current))
    return True


def _enabled(ctx: PatchContext) -> bool:
    args = get_args(ctx)
    return (
        bool(getattr(args, "turbo_attn_bwd_no_contiguous", False))
        and bool(getattr(args, "use_turbo_attention", False))
        and is_primus_turbo_can_patch(ctx)
    )


@register_patch(
    "megatron.turbo.attn_bwd_no_contiguous",
    backend="megatron",
    phase="before_train",
    description="Run Turbo's gfx942 GQA hd64 BF16 attention backward on strided q/out/dout/dq/dk/dv",
    condition=_enabled,
)
def patch_attn_bwd_no_contiguous(_ctx: PatchContext):
    import importlib

    try:
        module = importlib.import_module(_TURBO_MODULE)
    except ImportError as exc:
        warning_rank_0(f"{_LOG_PREFIX} {_TURBO_MODULE} not importable ({exc}); not installed.")
        return
    if install(module):
        log_rank_0(f"{_LOG_PREFIX} {_TURBO_FUNCTION} runs without the q/out/dout/dq/dk/dv layout copies.")
    else:
        warning_rank_0(f"{_LOG_PREFIX} the installed Primus-Turbo has no {_TURBO_FUNCTION}; not installed.")
