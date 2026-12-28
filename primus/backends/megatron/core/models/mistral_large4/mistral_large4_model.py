###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Mistral Large 4 (``mistral_large4_text``) language model.

A :class:`LanguageModule` like Primus's GLM-5.3 / DeepSeek-V4 models: word embedding (rope
is applied inside the attention from the block's YaRN + LeRoPE table, so the embedding has
no position term), the Mistral Large 4 decoder block, a vocab-parallel output layer (untied in the release),
and the final logit softcap ``cap * tanh(logits / cap)`` applied (with autograd) before the
loss. The vision tower, projector and DSpark MTP head of the release are not built.
"""

import math
import numbers
from typing import Optional

import torch
from megatron.core import tensor_parallel
from megatron.core.models.common.embeddings.language_model_embedding import (
    LanguageModelEmbedding,
)
from megatron.core.models.common.language_module.language_module import LanguageModule
from megatron.core.transformer.enums import ModelType
from torch import Tensor

from primus.backends.megatron.core.models.mistral_large4.mistral_large4_block import (
    MistralLarge4TransformerBlock,
)

__all__ = ["MistralLarge4Model", "softcap"]


def softcap(logits: Tensor, cap: Optional[float]) -> Tensor:
    """``cap * tanh(logits / cap)`` (differentiable); identity when ``cap`` is None (the config
    refuses a cap <= 0 and warns when it is unset). Computed in
    fp32 (bf16 resolution near the cap is ~0.125) and returned in fp32 for the cross-entropy, which
    upcasts the logits to fp32 anyway. Autograd keeps the fp32 tanh output for the backward (one
    fp32 [s, b, V/tp] tensor). ``MistralLarge4Model.forward`` casts the result back to the logits'
    dtype when it returns logits instead of a loss. A cap that is not a finite real number > 0
    (also a bool or a string) raises ValueError."""
    if cap is None:
        return logits
    if isinstance(cap, bool) or not isinstance(cap, numbers.Real) or not (math.isfinite(cap) and cap > 0):
        # cap 0 would zero the logits, a negative cap would not bound them: refused here too
        raise ValueError(f"softcap: cap must be a finite number > 0 or None, not {cap!r}")
    return torch.tanh(logits.float() / cap) * cap


# GPTModel's defaults for the arguments this model does not take (and, for position_embedding_type,
# the rope value a GPT provider passes for a rope model): a generic provider passes them
_GPT_DEFAULTS = {
    "position_embedding_type": "rope",
    "rotary_percent": 1.0,
    "rotary_base": 10000,
    "rope_scaling": False,
    "rope_scaling_factor": 8.0,
    "scatter_embedding_sequence_parallel": True,
    "seq_len_interpolation_factor": None,
    "mtp_block_spec": None,
}
_NO_DEFAULT = object()


class MistralLarge4Model(LanguageModule):
    """Mistral Large 4 text decoder (see the module docstring)."""

    def __init__(
        self,
        config,
        transformer_layer_spec,
        vocab_size: int,
        max_sequence_length: int,
        pre_process: bool = True,
        post_process: bool = True,
        fp16_lm_cross_entropy: bool = False,
        parallel_output: bool = True,
        share_embeddings_and_output_weights: bool = False,
        pg_collection=None,
        vp_stage: Optional[int] = None,
        **unsupported,
    ) -> None:
        # GPTModel-style arguments this model does not take (rope settings live in the config,
        # there is no MTP block): accepted when None, equal to GPTModel's own default (what a
        # generic caller passes), or position_embedding_type 'yarn' (this model's rope); any other
        # value is refused rather than dropped
        given = sorted(
            k
            for k, v in unsupported.items()
            if v is not None
            and _GPT_DEFAULTS.get(k, _NO_DEFAULT) != v
            and not (k == "position_embedding_type" and v == "yarn")
        )
        if given:
            raise TypeError(f"MistralLarge4Model does not take {given}")
        if getattr(config, "defer_embedding_wgrad_compute", False):
            # GPTModel hands its output layer the activation / grad buffers this flag needs; this
            # model's output layer has none (Megatron's ColumnParallelLinear would append to None)
            raise NotImplementedError("Mistral Large 4: defer_embedding_wgrad_compute is not supported")
        if fp16_lm_cross_entropy:
            # the loss path takes the logits as compute_language_model_loss gets them (fp32 from
            # softcap when a cap is set); the fp16 cross-entropy path is neither wired nor tested
            raise NotImplementedError("Mistral Large 4: fp16_lm_cross_entropy is not supported")
        if int(getattr(config, "mtp_num_layers", 0) or 0):
            # refused before any module or process-group setup, as the checks above
            raise NotImplementedError("Mistral Large 4: the DSpark draft head (MTP) is not ported yet")
        super().__init__(config=config, pg_collection=pg_collection)
        self.transformer_layer_spec = transformer_layer_spec
        self.vocab_size = vocab_size
        self.max_sequence_length = max_sequence_length
        self.pre_process = pre_process
        self.post_process = post_process
        self.fp16_lm_cross_entropy = fp16_lm_cross_entropy
        self.parallel_output = parallel_output
        self.share_embeddings_and_output_weights = share_embeddings_and_output_weights
        self.vp_stage = vp_stage
        self.model_type = ModelType.encoder_or_decoder
        self.position_embedding_type = "none"

        if self.pre_process:
            self.embedding = LanguageModelEmbedding(
                config=self.config,
                vocab_size=self.vocab_size,
                max_sequence_length=self.max_sequence_length,
                position_embedding_type=self.position_embedding_type,
                tp_group=self.pg_collection.tp,
            )
        self.decoder = MistralLarge4TransformerBlock(
            config=self.config,
            spec=transformer_layer_spec,
            pre_process=self.pre_process,
            post_process=self.post_process,
            pg_collection=self.pg_collection,
            vp_stage=vp_stage,
        )
        if self.post_process:
            self.output_layer = tensor_parallel.ColumnParallelLinear(
                self.config.hidden_size,
                self.vocab_size,
                config=self.config,
                init_method=self.config.init_method,
                bias=False,
                skip_bias_add=False,
                gather_output=not self.parallel_output,
                skip_weight_param_allocation=self.pre_process and self.share_embeddings_and_output_weights,
                tp_group=self.pg_collection.tp,
            )
        if self.pre_process or self.post_process:
            self.setup_embeddings_and_output_layer()

    def set_input_tensor(self, input_tensor: Tensor) -> None:
        if not isinstance(input_tensor, list):
            input_tensor = [input_tensor]
        assert len(input_tensor) == 1, "input_tensor should only be length 1 for decoder-only models"
        self.decoder.set_input_tensor(input_tensor[0])

    def forward(
        self,
        input_ids: Optional[Tensor],
        position_ids: Optional[Tensor],
        attention_mask: Optional[Tensor],
        *,
        decoder_input: Optional[Tensor] = None,
        labels: Optional[Tensor] = None,
        # passed by pretrain_gpt / the SFT forward step; as in GPTModel, the loss mask is applied by
        # the caller's loss function, not here
        loss_mask: Optional[Tensor] = None,
        runtime_gather_output: Optional[bool] = None,
        packed_seq_params=None,
        padding_mask: Optional[Tensor] = None,
        **kwargs,
    ):
        # the parameters after attention_mask are keyword-only: GPTModel's positional order differs
        # (inference_context, packed_seq_params), so a positional call cannot bind them wrongly
        given = sorted(k for k, v in kwargs.items() if v is not None)
        if given:
            # e.g. inference_context / inference_params: there is no KV-cache inference path, and a
            # forward without the cache would decode wrongly instead of failing
            raise NotImplementedError(f"MistralLarge4Model.forward does not support {given}")
        if decoder_input is None and self.pre_process:
            decoder_input = self.embedding(input_ids=input_ids, position_ids=None)
        hidden_states = self.decoder(
            hidden_states=decoder_input,
            attention_mask=attention_mask,
            packed_seq_params=packed_seq_params,
            padding_mask=padding_mask,
            position_ids=position_ids,  # checked against the block's own rope / SSMax positions
        )
        if not self.post_process:
            return hidden_states
        output_weight = (
            self.shared_embedding_or_output_weight() if self.share_embeddings_and_output_weights else None
        )
        logits, _ = self.output_layer(
            hidden_states, weight=output_weight, runtime_gather_output=runtime_gather_output
        )
        dtype = logits.dtype
        logits = softcap(logits, self.config.final_logit_softcapping)
        if labels is None:
            # returned logits keep the compute dtype, as GPTModel's do (fp32 only for the loss)
            return logits.to(dtype).transpose(0, 1).contiguous()
        return self.compute_language_model_loss(labels, logits)
