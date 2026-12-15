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

from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import error_rank_0, log_rank_0

_PATCH_KEY = "megatron.turbo.fp8_output_layer"


def validate_turbo_fp8_output_layer(args):
    if not getattr(args, "turbo_fp8_output_layer", False):
        return
    problems = [
        text
        for bad, text in (
            (not getattr(args, "enable_primus_turbo", False), "enable_primus_turbo"),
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
    condition=lambda ctx: bool(getattr(get_args(ctx), "turbo_fp8_output_layer", False)),
)
def patch_turbo_fp8_output_layer(ctx: PatchContext):
    # run_patches logs an exception from a patch and goes on; a refused configuration must stop.
    try:
        validate_turbo_fp8_output_layer(get_args(ctx))
    except ValueError as exc:
        error_rank_0(f"[Patch:{_PATCH_KEY}] FATAL: {exc}")
        raise SystemExit(f"[{_PATCH_KEY}] {exc}") from exc

    from megatron.core.models.gpt import gpt_model

    from primus.backends.megatron.core.extensions.primus_turbo import (
        PrimusTurboOutputLayer,
    )

    # GPTModel.__init__ picks ``TELMHeadColumnParallelLinear if is_mxfp8_output_proj_active(config)
    # else tensor_parallel.ColumnParallelLinear``; both names are gpt_model's own, so this changes
    # GPTModel's output layer and nothing else (fp8_output_proj is refused above).
    gpt_model.TELMHeadColumnParallelLinear = PrimusTurboOutputLayer
    gpt_model.is_mxfp8_output_proj_active = lambda config: True
    log_rank_0(f"[Patch:{_PATCH_KEY}] GPTModel output layer -> {PrimusTurboOutputLayer.__name__}")
