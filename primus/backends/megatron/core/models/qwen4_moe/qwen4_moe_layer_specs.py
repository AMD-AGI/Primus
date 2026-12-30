###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Qwen4-MoE runtime decoder spec: one :class:`Qwen4MoeLayer` per local layer, each with the
upstream ``MoELayer`` (softmax top-k router, grouped experts, gated shared expert)."""

from __future__ import annotations

import logging
from typing import Optional

from megatron.core.models.gpt.moe_module_specs import get_moe_module_spec_for_backend
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_block import get_num_layers_to_build
from megatron.core.transformer.transformer_layer import get_transformer_layer_offset

from primus.backends.megatron.core.models.qwen4_moe.build_context import resolve_qwen4_moe_provider
from primus.backends.megatron.core.models.qwen4_moe.qwen4_moe_block import (
    Qwen4MoeLayer,
    Qwen4MoeLayerSubmodules,
    Qwen4MoeTransformerBlock,
    Qwen4MoeTransformerBlockSubmodules,
)

logger = logging.getLogger(__name__)

__all__ = ["get_qwen4_moe_runtime_decoder_spec"]


def get_qwen4_moe_runtime_decoder_spec(
    config, *, vp_stage: Optional[int] = None, pp_rank: Optional[int] = None
) -> ModuleSpec:
    if not int(config.num_moe_experts or 0):
        raise ValueError("Qwen4-MoE needs num_experts > 0")
    provider = resolve_qwen4_moe_provider(config)
    moe_spec = get_moe_module_spec_for_backend(
        backend=provider,
        num_experts=config.num_moe_experts,
        moe_grouped_gemm=config.moe_grouped_gemm,
        use_te_activation_func=False,
    )
    num_layers = int(config.num_layers)
    local_count = int(get_num_layers_to_build(config, vp_stage=vp_stage, pp_rank=pp_rank))
    offset = int(get_transformer_layer_offset(config, vp_stage=vp_stage, pp_rank=pp_rank))
    start = max(0, offset)
    end = min(num_layers, start + max(0, local_count))
    layer_specs = [
        ModuleSpec(module=Qwen4MoeLayer, params={"layer_idx": i}, submodules=Qwen4MoeLayerSubmodules(mlp=moe_spec))
        for i in range(start, end)
    ]
    logger.info(
        "[Primus:Qwen4-MoE] provider=%s layers [%d, %d) attention=%s ple=%s",
        type(provider).__name__,
        start,
        end,
        "".join("L" if config.is_linear_attention_layer(i) else "F" for i in range(start, end)),
        [i for i in config.ple_layer_indices if start <= i < end],
    )
    return ModuleSpec(
        module=Qwen4MoeTransformerBlock,
        submodules=Qwen4MoeTransformerBlockSubmodules(layer_specs=layer_specs),
    )
