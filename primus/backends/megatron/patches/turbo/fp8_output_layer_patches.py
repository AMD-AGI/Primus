###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``turbo_fp8_output_layer``: GPTModel builds its output layer as
``PrimusTurboOutputLayer``, so the logits, input-gradient and weight-gradient GEMMs run on
Primus-Turbo inside the model's FP8 context (``gemm_fp8`` with ``fp8_recipe: tensorwise``)
instead of Megatron's BF16 ``ColumnParallelLinear``. The logits stay BF16.

``turbo_fp8_output_layer_fwd_only`` installs the same layer with only its logits GEMM in FP8: the
input and weight gradients are Megatron's BF16 ``ColumnParallelLinear`` backward on the saved BF16
input and weight. It implies ``turbo_fp8_output_layer`` for the forward, with the same checks.

``turbo_fp8_output_layer_bwd_rowwise`` (requires ``turbo_fp8_output_layer_fwd_only``) moves that
layer's input gradient to Turbo's rowwise FP8 GEMM (the logits gradient cast per token, the weight per
column of the hidden size); the logits and the BF16 weight gradient are unchanged.
``turbo_fp8_output_layer_bwd_impl`` (``turbo_ck`` by default) moves that dgrad, or the dgrad and the
wgrad (``hipblaslt_topout``), to hipBLASLt's scaled GEMM with the label entry kept exact.
``turbo_fp8_output_layer_ce_fused_topout`` (with ``hipblaslt_topout``) has the cross entropy's backward
write that route's FP8 logits gradient directly (``core/extensions/ce_fused_topout.py``), bitwise the same.

Off by default; when both options are off nothing here is installed. A numerics change: the loss is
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


def enabled(args) -> bool:
    """``turbo_fp8_output_layer``, or ``turbo_fp8_output_layer_fwd_only`` which implies it."""
    return bool(
        getattr(args, "turbo_fp8_output_layer", False)
        or getattr(args, "turbo_fp8_output_layer_fwd_only", False)
    )


def _needs_patch(ctx: PatchContext) -> bool:
    """Run when the option is set, or when an earlier training of this process installed it
    (the originals are then restored)."""
    return enabled(get_args(ctx)) or _installed()


def validate_turbo_fp8_output_layer(args):
    if getattr(args, "turbo_fp8_output_layer_bwd_rowwise", False) and not getattr(
        args, "turbo_fp8_output_layer_fwd_only", False
    ):
        raise ValueError("turbo_fp8_output_layer_bwd_rowwise requires turbo_fp8_output_layer_fwd_only.")
    impl = getattr(args, "turbo_fp8_output_layer_bwd_impl", None) or "turbo_ck"
    if impl not in ("turbo_ck", "hipblaslt_topout", "dgrad_hipblaslt_topout"):
        raise ValueError(f"turbo_fp8_output_layer_bwd_impl: unknown value {impl!r}.")
    if getattr(args, "turbo_fp8_output_layer_ce_fused_topout", False):
        needs = [
            text
            for bad, text in (
                (
                    not (
                        getattr(args, "turbo_fp8_output_layer_bwd_rowwise", False)
                        and impl == "hipblaslt_topout"
                    ),
                    "turbo_fp8_output_layer_bwd_impl: hipblaslt_topout (with turbo_fp8_output_layer_bwd_rowwise)",
                ),
                (
                    not getattr(args, "cross_entropy_loss_fusion", False)
                    or getattr(args, "cross_entropy_fusion_impl", None) != "te",
                    "cross_entropy_loss_fusion with cross_entropy_fusion_impl: te",
                ),
                (getattr(args, "use_turbo_cross_entropy", False), "no use_turbo_cross_entropy"),
                # the fused backward is softmax - onehot; a smoothed target would fall back to TE's every call
                ((getattr(args, "label_smoothing", 0.0) or 0.0) > 0, "no label_smoothing"),
            )
            if bad
        ]
        if needs:
            raise ValueError("turbo_fp8_output_layer_ce_fused_topout requires: " + "; ".join(needs) + ".")
    if not enabled(args):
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

    if not enabled(args):
        # A later training of this process with the option off: give GPTModel its own names back.
        originals = gpt_model.__dict__.pop(_ORIGINALS, None)
        if originals is not None:
            for name, value in zip(_NAMES, originals):
                setattr(gpt_model, name, value)
        # and TunableOp off, if PRIMUS_OUT_TUNED_GEMMS turned it on (it is process-wide)
        unpin = getattr(
            sys.modules.get("primus.backends.megatron.core.extensions.primus_turbo"),
            "unpin_tuned_gemms",
            None,
        )
        if unpin is not None:
            unpin()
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
    log_rank_0(
        f"[Patch:{_PATCH_KEY}] GPTModel output layer -> {PrimusTurboOutputLayer.__name__}"
        + (" (FP8 forward, BF16 backward)" if getattr(args, "turbo_fp8_output_layer_fwd_only", False) else "")
        + (" with a rowwise FP8 dgrad" if getattr(args, "turbo_fp8_output_layer_bwd_rowwise", False) else "")
    )


def _ce_fused_topout_on(ctx: PatchContext) -> bool:
    return bool(getattr(get_args(ctx), "turbo_fp8_output_layer_ce_fused_topout", False))


@register_patch(
    "megatron.turbo.fp8_output_layer_ce_fused_topout",
    backend="megatron",
    phase="before_train",
    description="Cross-entropy backward writing the FP8 output layer's top-out logits gradient",
    condition=_ce_fused_topout_on,
    # After the TE cross-entropy patches (overwrite_input 50, deferred 60): it wraps what they installed.
    priority=70,
)
def patch_ce_fused_topout(ctx: PatchContext):
    try:
        validate_turbo_fp8_output_layer(get_args(ctx))
        import megatron.core.extensions.transformer_engine as te_ext
        from megatron.core.models.common.language_module import language_module

        from primus.backends.megatron.core.extensions.ce_fused_topout import (
            make_ce_fused_topout_cross_entropy,
        )

        original = te_ext.te_parallel_cross_entropy
        if original is None:
            raise RuntimeError("Megatron has no TE cross entropy (te_parallel_cross_entropy is None).")
    except Exception as exc:
        error_rank_0(f"[Patch:megatron.turbo.fp8_output_layer_ce_fused_topout] FATAL: {exc}")
        raise SystemExit(f"[megatron.turbo.fp8_output_layer_ce_fused_topout] {exc}") from exc
    if getattr(original, "_primus_ce_fused_topout", False):
        return
    wrapped = make_ce_fused_topout_cross_entropy(original)
    te_ext.te_parallel_cross_entropy = wrapped
    language_module.te_parallel_cross_entropy = wrapped
    log_rank_0(
        "[Patch:megatron.turbo.fp8_output_layer_ce_fused_topout] the cross entropy after the FP8 output layer "
        "writes its e4m3 top-out gradient and transpose directly (checked bitwise on the first call)"
    )
