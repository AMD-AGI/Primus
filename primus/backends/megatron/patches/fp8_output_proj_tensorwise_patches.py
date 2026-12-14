###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Run the GPT output layer (LM head) in FP8 under the tensorwise recipe.

Megatron builds its LM head as ``TELMHeadColumnParallelLinear`` (a TE linear run under the FP8
context) only when ``is_mxfp8_output_proj_active(config)`` holds, which asks for
``fp8_output_proj`` and ``fp8_recipe='mxfp8'``; otherwise the head is the BF16
``tensor_parallel.ColumnParallelLinear``. With ``fp8_output_proj_tensorwise`` this patch makes
the predicate also true for ``fp8`` with ``fp8_recipe='tensorwise'``, so the head's forward, dgrad
and wgrad GEMMs run in FP8 with per-tensor current scaling (TE's ``Float8CurrentScaling``, through
Primus's FP8 context when that patch is on). The rest of the class is Megatron's: same parameter
(``output_layer.weight``), no extra state in the checkpoint, ``main_grad`` accumulation as TE's
other linears. ``fp8_output_proj`` itself stays off: Megatron's config check ties it to mxfp8.

The class refuses, when the model is built, what it does not implement: tied embedding and
output weights (``skip_weight_param_allocation``) and ``defer_embedding_wgrad_compute``.
"""

from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0

_PATCH_KEY = "megatron.fp8_output_proj_tensorwise"


def _is_tensorwise(config) -> bool:
    recipe = getattr(config, "fp8_recipe", None)
    return str(getattr(recipe, "value", recipe)).lower() == "tensorwise"


def make_predicate(original):
    """``is_mxfp8_output_proj_active`` that is also true for fp8 + tensorwise."""

    def is_fp8_output_proj_active(config) -> bool:
        if original(config):
            return True
        from megatron.core.extensions.transformer_engine import HAVE_TE

        return bool(HAVE_TE and getattr(config, "fp8", None) and _is_tensorwise(config))

    is_fp8_output_proj_active._primus_fp8_output_proj_tensorwise = True
    return is_fp8_output_proj_active


@register_patch(
    _PATCH_KEY,
    backend="megatron",
    phase="before_train",
    description="Build the GPT LM head as TELMHeadColumnParallelLinear (FP8) for fp8_recipe tensorwise",
    condition=lambda ctx: bool(getattr(get_args(ctx), "fp8_output_proj_tensorwise", False)),
)
def patch_fp8_output_proj_tensorwise(ctx: PatchContext) -> None:
    args = get_args(ctx)
    if not getattr(args, "fp8", None) or not _is_tensorwise(args):
        raise ValueError(
            "fp8_output_proj_tensorwise needs fp8 (e4m3 or hybrid) and fp8_recipe: tensorwise, got "
            f"fp8={getattr(args, 'fp8', None)!r}, fp8_recipe={getattr(args, 'fp8_recipe', None)!r}"
        )

    from megatron.core import fp8_utils

    from primus.backends.megatron.patches._rebind import rebind_everywhere

    current = fp8_utils.is_mxfp8_output_proj_active
    if getattr(current, "_primus_fp8_output_proj_tensorwise", False):
        return
    # gpt_model.py imports the predicate by name; TELMHeadColumnParallelLinear reads the module's.
    rebound = rebind_everywhere(fp8_utils, "is_mxfp8_output_proj_active", make_predicate(current))
    log_rank_0(
        f"[Patch:{_PATCH_KEY}] GPT output layer runs as TELMHeadColumnParallelLinear in FP8 tensorwise "
        f"(predicate rebound in {rebound})"
    )
