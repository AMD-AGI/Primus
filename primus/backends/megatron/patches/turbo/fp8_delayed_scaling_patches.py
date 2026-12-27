###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``turbo_fp8_delayed_scaling``: the Turbo dense linears cast x, the weight and dY to FP8 with
scales from the previous step(s) (``core/extensions/turbo_fp8_delayed.py``). This patch checks the
configuration and wraps ``train_step`` to update every scale once, before the step's first forward.

Off by default; when the option is off nothing here is installed.
"""

from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import error_rank_0, log_rank_0

_PATCH_KEY = "megatron.turbo.fp8_delayed_scaling"


def _history_len(args):
    """turbo_fp8_amax_history_len as an int in 1..16, else None (a non-integer, a bool or out of range)."""
    v = getattr(args, "turbo_fp8_amax_history_len", 1)
    if isinstance(v, bool) or not isinstance(v, int):
        return None
    return v if 1 <= v <= 16 else None


def validate_turbo_fp8_delayed_scaling(args):
    if not getattr(args, "turbo_fp8_delayed_scaling", False):
        return
    problems = [
        text
        for bad, text in (
            (not getattr(args, "enable_primus_turbo", False), "enable_primus_turbo"),
            (not getattr(args, "use_turbo_gemm", False), "use_turbo_gemm (the Turbo dense linears)"),
            (not getattr(args, "fp8", None), "fp8"),
            (getattr(args, "fp8_recipe", None) != "tensorwise", "fp8_recipe: tensorwise"),
            (_history_len(args) is None, "turbo_fp8_amax_history_len an integer in 1..16"),
        )
        if bad
    ]
    if problems:
        raise ValueError("turbo_fp8_delayed_scaling requires: " + "; ".join(problems) + ".")


@register_patch(
    _PATCH_KEY,
    backend="megatron",
    phase="before_train",
    description="Update the delayed FP8 scales of the Turbo dense linears before each train_step",
    condition=lambda ctx: bool(getattr(get_args(ctx), "turbo_fp8_delayed_scaling", False)),
)
def patch_turbo_fp8_delayed_scaling(ctx: PatchContext):
    args = get_args(ctx)
    try:
        validate_turbo_fp8_delayed_scaling(args)
    except Exception as exc:
        error_rank_0(f"[Patch:{_PATCH_KEY}] FATAL: {exc}")
        raise SystemExit(f"[{_PATCH_KEY}] {exc}") from exc

    import megatron.training.training as megatron_training

    from primus.backends.megatron.core.extensions import turbo_fp8_delayed
    from primus.backends.megatron.patches._patch_guard import is_patched, mark_patched

    turbo_fp8_delayed.set_history_len(_history_len(args))  # each training's own length
    if is_patched(megatron_training, _PATCH_KEY):
        return
    original = megatron_training.train_step

    def train_step(*a, **kw):
        if getattr(megatron_training.get_args(), "turbo_fp8_delayed_scaling", False):
            turbo_fp8_delayed.update_scales()
        return original(*a, **kw)

    megatron_training.train_step = train_step
    mark_patched(megatron_training, _PATCH_KEY)
    log_rank_0(
        f"[Patch:{_PATCH_KEY}] Turbo dense linears: delayed-scale FP8 tensorwise casts "
        f"(amax history {args.turbo_fp8_amax_history_len}); scales update before each train_step."
    )
