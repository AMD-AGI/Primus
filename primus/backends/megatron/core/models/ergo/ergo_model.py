###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Ergo text model: Megatron ``GPTModel`` with an fp32 embedding table and float64 RoPE angles.

* The word-embedding table stays fp32 through the bf16 cast (HF keeps ``embed_tokens`` fp32);
  its fp32 output starts the fp32 residual stream (``fp32_residual_connection``).
* The rotary embedding computes its angles in float64 (:class:`ErgoRotaryEmbedding`); the
  attention applies them in fp32 after the QK norms, and not at all on the global layers.

The decoder layers come from ``ergo_layer_specs``; the final norm is the fp32 weighted RMSNorm.
"""

from megatron.core.models.gpt.gpt_model import GPTModel

from primus.backends.megatron.core.transformer.ergo.attention import ErgoRotaryEmbedding
from primus.backends.megatron.core.transformer.ergo.norms import (
    keep_params_fp32,
    mark_fp32_params,
)
from primus.core.utils.module_utils import log_rank_0

__all__ = ["ErgoModel", "built_module_summary"]


def built_module_summary(model) -> str:
    """The classes of the built Ergo pieces, e.g. for the trainer test's log check."""
    parts = {}
    emb = getattr(getattr(model, "embedding", None), "word_embeddings", None)
    if emb is not None:
        parts["embedding_dtype"] = str(emb.weight.dtype).replace("torch.", "")
    layers = getattr(getattr(model, "decoder", None), "layers", None) or []
    for layer in list(layers)[:2]:
        mlp = getattr(layer, "mlp", None)
        parts[f"layer{layer.layer_number}"] = "/".join(
            type(m).__name__
            for m in (layer.self_attention, mlp, getattr(mlp, "experts", None), layer.mlp_bda)
            if m is not None
        )
    return " ".join(f"{k}={v}" for k, v in parts.items())


class ErgoModel(GPTModel):
    """GPTModel with Ergo's fp32 embedding and float64 RoPE angles."""

    def __init__(self, config, *args, **kwargs):
        kwargs.setdefault("position_embedding_type", "rope")
        super().__init__(config, *args, **kwargs)
        if self.pre_process and getattr(config, "ergo_keep_fp32_params", True):
            keep_params_fp32(self.embedding.word_embeddings, ("weight",))
        rope = getattr(self, "rotary_pos_emb", None)
        if rope is not None and type(rope).__name__ == "RotaryEmbedding":
            rope.__class__ = ErgoRotaryEmbedding
        mark_fp32_params(self)
        log_rank_0(f"[Primus:ergo] built modules: {built_module_summary(self)}")
