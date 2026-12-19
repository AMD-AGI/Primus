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
and wgrad GEMMs run in FP8 with per-tensor current scaling (TE's ``Float8CurrentScaling``, which
Megatron's and Primus's ``get_fp8_context`` select for the tensorwise recipe on TE 2.2 or later).
The rest of the class is Megatron's: same parameter (``output_layer.weight``), no extra state in the
checkpoint, ``main_grad`` accumulation as TE's other linears. ``fp8_output_proj`` itself stays off:
Megatron's config check ties it to mxfp8.

The predicate has two readers at the pinned Megatron: ``GPTModel.__init__`` (which head class to
build) and ``TELMHeadColumnParallelLinear.__init__`` (its own check). Their messages and the NVTX
range still say MXFP8.

The patch refuses at start what would leave the head in BF16 or fail later with Megatron's
MXFP8-worded errors: a model other than ``model_type: gpt`` (Primus's own models and the hybrid
model build their head as a plain ``ColumnParallelLinear``), tied embedding and output weights
(on every pipeline stage), ``defer_embedding_wgrad_compute``, ``mtp_detach_heads``, the chunked
linear cross-entropy (``enable_fused_linear_ce`` or ``FUSED_LINEAR_CE=1``, which multiplies by the
head's weight without calling the head), ``first_last_layers_bf16`` (the head would still run in
FP8: TE's head takes the FP8 context with no layer number), and a Megatron, TE or TE version without
the pieces it needs. ``run_patches`` logs an ``Exception`` from a patch and goes on, which would
train with the BF16 head; like ``mla_rope_qk_norm_patches``, a refusal is raised as ``SystemExit``.
"""

import os

from primus.backends.megatron.patches._rebind import rebind_everywhere
from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0

_PATCH_KEY = "megatron.fp8_output_proj_tensorwise"
_OPTION = "fp8_output_proj_tensorwise"


def _is_tensorwise(config) -> bool:
    """``fp8_recipe`` is tensorwise: the string, the ``Fp8Recipe`` enum, or the enum's ``str``."""
    recipe = getattr(config, "fp8_recipe", None)
    return str(getattr(recipe, "value", recipe)).lower().rsplit(".", 1)[-1] == "tensorwise"


def _is_on(args) -> bool:
    """The option is on: ``True``, or a ``"true"`` / ``"1"`` string from an override."""
    value = getattr(args, _OPTION, False)
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return value is True


def make_predicate(original):
    """``is_mxfp8_output_proj_active`` that is also true for fp8 + tensorwise."""

    def is_fp8_output_proj_active(config) -> bool:
        if original(config):
            return True
        from megatron.core.extensions.transformer_engine import HAVE_TE

        return bool(HAVE_TE and getattr(config, "fp8", None) and _is_tensorwise(config))

    is_fp8_output_proj_active._primus_fp8_output_proj_tensorwise = True
    return is_fp8_output_proj_active


def check_args(args) -> None:
    """Refuse, at start, the configurations where the head would not run FP8 tensorwise."""
    if not getattr(args, "fp8", None) or not _is_tensorwise(args):
        raise ValueError(
            f"{_OPTION} needs fp8 and fp8_recipe: tensorwise, got "
            f"fp8={getattr(args, 'fp8', None)!r}, fp8_recipe={getattr(args, 'fp8_recipe', None)!r}"
        )
    model_type = getattr(args, "model_type", None) or "gpt"
    if model_type != "gpt":
        raise ValueError(
            f"{_OPTION} builds Megatron GPTModel's LM head in FP8; model_type {model_type!r} builds its own "
            "BF16 head, so the option would do nothing. Set it to false."
        )
    if not getattr(args, "untie_embeddings_and_output_weights", False):
        raise ValueError(
            f"{_OPTION} needs untie_embeddings_and_output_weights: true (the FP8 head owns its weight)."
        )
    for unsupported in ("defer_embedding_wgrad_compute", "mtp_detach_heads"):
        if getattr(args, unsupported, False):
            raise ValueError(f"{_OPTION} does not support {unsupported}; set it to false.")
    if getattr(args, "first_last_layers_bf16", False):
        raise ValueError(
            f"{_OPTION} runs the LM head in FP8 even with first_last_layers_bf16 (the head is not one of "
            "the layers it keeps in BF16); set one of them to false."
        )
    if getattr(args, "enable_fused_linear_ce", False) or os.environ.get("FUSED_LINEAR_CE", "0") == "1":
        raise ValueError(
            f"{_OPTION} and the chunked linear cross-entropy (enable_fused_linear_ce / FUSED_LINEAR_CE=1) "
            "exclude each other: the chunked loss multiplies by the head's weight in BF16 and never runs "
            "the FP8 head."
        )


def check_environment() -> None:
    """Refuse a Megatron without the predicate and a TE that cannot run the tensorwise head."""
    from megatron.core import fp8_utils
    from megatron.core.extensions.transformer_engine import HAVE_TE
    from megatron.core.utils import is_te_min_version

    if not hasattr(fp8_utils, "is_mxfp8_output_proj_active"):
        raise RuntimeError(
            f"{_OPTION} needs a Megatron-LM with megatron.core.fp8_utils.is_mxfp8_output_proj_active "
            "(TELMHeadColumnParallelLinear); the one in use predates it."
        )
    if not HAVE_TE or not is_te_min_version("2.2.0.dev0"):
        raise RuntimeError(
            f"{_OPTION} needs Transformer Engine 2.2 or later (tensorwise current scaling); "
            "the head would otherwise stay BF16."
        )


@register_patch(
    _PATCH_KEY,
    backend="megatron",
    phase="before_train",
    description="Build the GPT LM head as TELMHeadColumnParallelLinear (FP8) for fp8_recipe tensorwise",
    condition=lambda ctx: _is_on(get_args(ctx)),
)
def patch_fp8_output_proj_tensorwise(ctx: PatchContext) -> None:
    try:
        check_args(get_args(ctx))
        check_environment()
    except Exception as exc:
        # SystemExit (a BaseException) is not swallowed by run_patches, so the run stops here.
        log_rank_0(f"[Patch:{_PATCH_KEY}] FATAL: {exc}")
        raise SystemExit(f"[{_PATCH_KEY}] {exc}") from exc

    from megatron.core import fp8_utils

    current = fp8_utils.is_mxfp8_output_proj_active
    if getattr(current, "_primus_fp8_output_proj_tensorwise", False):
        return
    # gpt_model.py imports the predicate by name; TELMHeadColumnParallelLinear reads the module's.
    rebound = rebind_everywhere(fp8_utils, "is_mxfp8_output_proj_active", make_predicate(current))
    log_rank_0(
        f"[Patch:{_PATCH_KEY}] GPT output layer runs as TELMHeadColumnParallelLinear in FP8 tensorwise "
        f"(predicate rebound in {rebound})"
    )
