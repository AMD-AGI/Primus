###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Ergo hooks for the shared builder (``MODEL_FAMILIES["ergo"]`` in ``registry.py``)."""

from functools import partial

from primus.backends.megatron.core.models.builder import (
    build_model,
    family_model_provider,
)

__all__ = ["ergo_builder", "model_provider", "check_builder_args", "ergo_model_kwargs"]


def check_builder_args(args):
    """Refuse the GPT builder options Ergo does not support, instead of ignoring them.

    ``swiglu`` is not checked: ``ErgoTransformerConfig`` always sets Ergo's non-gated ReLU^2
    (the checkpoint's config.json names no ``hidden_act``, so the presets keep Megatron's
    default spelling, ``swiglu: true``, which the Ergo config replaces). ``squared_relu`` is
    refused with ``swiglu`` by Megatron itself."""
    problems = []
    if getattr(args, "spec", None) is not None:
        problems.append(f"spec={args.spec!r} (the Ergo layer spec is always used)")
    if getattr(args, "use_rope_scaling", False):
        problems.append("use_rope_scaling=True (Ergo has no RoPE scaling)")
    if getattr(args, "rotary_seq_len_interpolation_factor", None) not in (None, 1):
        problems.append("rotary_seq_len_interpolation_factor (Ergo has no RoPE scaling)")
    if getattr(args, "multi_latent_attention", False):
        problems.append("multi_latent_attention=True")
    if problems:
        raise ValueError("Ergo does not support: " + "; ".join(problems))


def ergo_model_kwargs(args) -> dict:
    return {
        "position_embedding_type": args.position_embedding_type,
        "rotary_percent": args.rotary_percent,
        "rotary_base": args.rotary_base,
    }


ergo_builder = partial(build_model, "ergo")
model_provider = family_model_provider(ergo_builder)
