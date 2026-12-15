###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``turbo_fp8_output_layer``: GPTModel builds its output layer as
``PrimusTurboOutputLayer``, so the logits, input-gradient and weight-gradient GEMMs run on
Primus-Turbo inside the model's FP8 context (``gemm_fp8`` with ``fp8_recipe: tensorwise``)
instead of Megatron's BF16 ``ColumnParallelLinear``. The logits stay BF16.

Off by default; when the option is off nothing here is installed. A numerics change: the loss is
not bit-identical to the BF16 output layer's.
"""

import os
import sys

from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import error_rank_0, log_rank_0

_PATCH_KEY = "megatron.turbo.fp8_output_layer"
_GPT_MODEL = "megatron.core.models.gpt.gpt_model"
# The two names GPTModel.__init__ picks its output layer by, and where their originals are kept.
_NAMES = ("TELMHeadColumnParallelLinear", "is_mxfp8_output_proj_active")
_ORIGINALS = "_primus_turbo_fp8_output_layer_originals"
# Pipeline schedules whose split weight-gradient op takes the linears off the FP8 GEMMs.
_SPLIT_WGRAD_SCHEDULES = ("zero-bubble", "zero-bubble-heuristic", "zbv-formatted", "v-half", "v-min")


def _installed() -> bool:
    gpt_model = sys.modules.get(_GPT_MODEL)
    return gpt_model is not None and hasattr(gpt_model, _ORIGINALS)


def _needs_patch(ctx: PatchContext) -> bool:
    """Run when the option is set, or when an earlier training of this process installed it
    (the originals are then restored)."""
    return bool(getattr(get_args(ctx), "turbo_fp8_output_layer", False)) or _installed()


def validate_turbo_fp8_output_layer(args):
    if not getattr(args, "turbo_fp8_output_layer", False):
        return
    # Megatron replaces the YAML's model_type string by a ModelType enum when it builds the model.
    model_type = getattr(args, "model_type", "gpt")
    problems = [
        text
        for bad, text in (
            (not getattr(args, "enable_primus_turbo", False), "enable_primus_turbo"),
            (not getattr(args, "fp8", None), "fp8 (the layer runs FP8 GEMMs)"),
            (getattr(args, "fp8_recipe", None) != "tensorwise", "fp8_recipe: tensorwise"),
            (
                isinstance(model_type, str) and model_type != "gpt",
                "model_type: gpt (only GPTModel builds its output layer through the rebound names)",
            ),
            (getattr(args, "tensor_model_parallel_size", 1) != 1, "tensor parallel size 1"),
            (
                not getattr(args, "untie_embeddings_and_output_weights", False),
                "an output weight of its own (untie_embeddings_and_output_weights)",
            ),
            (
                getattr(args, "defer_output_wgrad_compute", False),
                "no defer_output_wgrad_compute (it defers ColumnParallelLinear's BF16 weight gradient)",
            ),
            (
                getattr(args, "fp8_output_proj", False),
                "no fp8_output_proj (Megatron's TE MXFP8 output layer)",
            ),
            (
                getattr(args, "fp8_output_proj_tensorwise", False),
                "no fp8_output_proj_tensorwise (the TE FP8 output layer; both rebind GPTModel's output layer)",
            ),
            (getattr(args, "defer_embedding_wgrad_compute", False), "no defer_embedding_wgrad_compute"),
            (
                getattr(args, "first_last_layers_bf16", False),
                "no first_last_layers_bf16 (the output layer would run FP8 regardless)",
            ),
            (
                bool(getattr(args, "mtp_num_layers", None)),
                "no multi-token prediction (its heads pass the output weight at run time)",
            ),
            (
                (
                    getattr(args, "patch_primus_pipeline", False)
                    and getattr(args, "pp_algorithm", None) in _SPLIT_WGRAD_SCHEDULES
                )
                or (getattr(args, "patch_zero_bubble", False) and getattr(args, "enable_zero_bubble", False)),
                "no zero-bubble or V pipeline schedule (their split weight-gradient op is not FP8)",
            ),
            (
                bool(getattr(args, "enable_fused_linear_ce", False))
                or os.environ.get("FUSED_LINEAR_CE", "0") == "1",
                "no fused linear cross-entropy (it reads the output weight without the output layer's forward)",
            ),
        )
        if bad
    ]
    if problems:
        raise ValueError("turbo_fp8_output_layer requires: " + "; ".join(problems) + ".")


@register_patch(
    _PATCH_KEY,
    backend="megatron",
    phase="before_train",
    description="Build GPTModel's output layer on the Primus-Turbo GEMMs inside the FP8 context",
    condition=_needs_patch,
)
def patch_turbo_fp8_output_layer(ctx: PatchContext):
    # run_patches logs an exception from a patch and goes on: a refused configuration, or a
    # Megatron-LM or Primus-Turbo this cannot install on, must stop the run instead of training
    # silently with the BF16 output layer.
    try:
        _install(get_args(ctx))
    except Exception as exc:
        error_rank_0(f"[Patch:{_PATCH_KEY}] FATAL: {exc}")
        raise SystemExit(f"[{_PATCH_KEY}] {exc}") from exc


def _install(args):
    validate_turbo_fp8_output_layer(args)
    from megatron.core.models.gpt import gpt_model

    if not getattr(args, "turbo_fp8_output_layer", False):
        # A later training of this process with the option off: give GPTModel its own names back.
        originals = gpt_model.__dict__.pop(_ORIGINALS, None)
        if originals is not None:
            for name, value in zip(_NAMES, originals):
                setattr(gpt_model, name, value)
        return

    # GPTModel.__init__ picks ``TELMHeadColumnParallelLinear if is_mxfp8_output_proj_active(config)
    # else tensor_parallel.ColumnParallelLinear``; both names are gpt_model's own, so this changes
    # GPTModel's output layer and nothing else (fp8_output_proj is refused above). A Megatron-LM
    # without them cannot take the patch.
    missing = [name for name in _NAMES if not hasattr(gpt_model, name)]
    if missing:
        raise RuntimeError(
            "turbo_fp8_output_layer: this Megatron-LM's gpt_model has no " + ", ".join(missing) + "."
        )
    from primus.backends.megatron.core.extensions.primus_turbo import (
        PrimusTurboOutputLayer,
    )

    if not hasattr(gpt_model, _ORIGINALS):
        setattr(gpt_model, _ORIGINALS, tuple(getattr(gpt_model, name) for name in _NAMES))
    gpt_model.TELMHeadColumnParallelLinear = PrimusTurboOutputLayer
    gpt_model.is_mxfp8_output_proj_active = lambda config: True
    log_rank_0(f"[Patch:{_PATCH_KEY}] GPTModel output layer -> {PrimusTurboOutputLayer.__name__}")
