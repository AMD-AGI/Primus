###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Ergo layer specs (TE backend).

Every decoder layer is Megatron's ``TransformerLayer`` with:

* ``input_layernorm`` / ``pre_mlp_layernorm``: :class:`ErgoBranchRMSNorm` (fp32 norm of the fp32
  residual, cast to the branch dtype); ``linear_qkv`` is a plain column-parallel linear;
* ``self_attention``: :class:`ErgoSelfAttention` with weighted QK RMSNorm and fp32 interleaved RoPE
  (none on the global layers);
* ``self_attn_bda`` / ``mlp_bda``: :class:`ErgoGatedResidual` (post-norm + learned residual gate);
* ``mlp``: a dense non-gated ReLU^2 MLP (width ``ergo_dense_ffn_hidden_size``) on the first
  ``ergo_first_k_dense_layers`` layers, else an MoE layer with :class:`ErgoTopKRouter`, the provider's
  experts (Primus-Turbo grouped GEMM, TE grouped GEMM or sequential) with the per-expert output norm,
  and the shared expert with its output norm.

The per-layer choice uses the global layer number, so PP / VPP stages build their own layers.
"""

import copy
from functools import partial
from typing import Optional

from megatron.core.transformer.attention import SelfAttentionSubmodules
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.mlp import MLP, MLPSubmodules
from megatron.core.transformer.moe.moe_layer import MoELayer, MoESubmodules
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_block import (
    TransformerBlockSubmodules,
    get_num_layers_to_build,
)
from megatron.core.transformer.transformer_layer import (
    TransformerLayer,
    TransformerLayerSubmodules,
    get_transformer_layer_offset,
)

from primus.backends.megatron.core.models.muse_spark.muse_spark_layer_specs import (
    _expert_module_and_submodules,
    _spec_provider,
)
from primus.backends.megatron.core.transformer.ergo.attention import ErgoSelfAttention
from primus.backends.megatron.core.transformer.ergo.moe import (
    ErgoSharedExpertMLP,
    ergo_expert_cls,
)
from primus.backends.megatron.core.transformer.ergo.norms import (
    ErgoBranchRMSNorm,
    ErgoGatedResidual,
    ErgoRMSNorm,
)
from primus.backends.megatron.core.transformer.ergo.router import ErgoTopKRouter

__all__ = ["ErgoTransformerLayer", "get_ergo_layer_spec", "get_ergo_decoder_block_spec"]


class ErgoTransformerLayer(TransformerLayer):
    """Megatron's ``TransformerLayer`` for the Ergo decoder (its own class, for the logs)."""


def _linears(backend):
    return MLPSubmodules(
        linear_fc1=backend.column_parallel_linear(),
        linear_fc2=backend.row_parallel_linear(),
        activation_func=None,
    )


def _shared_experts_builder(*, config, pg_collection, gate, submodules, name=None):
    return ErgoSharedExpertMLP(config, submodules, gate, pg_collection=pg_collection, name=name)


def get_ergo_moe_spec(backend, grouped_gemm: bool):
    base_cls, expert_submodule = _expert_module_and_submodules(backend, grouped_gemm)
    if expert_submodule is not None and hasattr(expert_submodule, "activation_func"):
        expert_submodule.activation_func = None  # config.activation_func (ReLU^2), not a TE op
    return partial(
        MoELayer,
        submodules=MoESubmodules(
            router=ErgoTopKRouter,
            experts=ModuleSpec(module=ergo_expert_cls(base_cls), submodules=expert_submodule),
            shared_experts=partial(_shared_experts_builder, submodules=_linears(backend)),
        ),
    )


def _dense_mlp_builder(*, config, pg_collection, is_mtp_layer, submodules, name=None):
    """The dense ReLU^2 MLP of the leading layers. Megatron's MLP sizes ``linear_fc2`` from
    ``config.ffn_hidden_size`` (the routed expert width in Ergo's presets, as in config.json),
    so it gets a copy of the config with the dense width."""
    dense_config = copy.copy(config)
    dense_config.ffn_hidden_size = int(config.ergo_dense_ffn_hidden_size)
    return MLP.as_mlp_submodule(
        submodules=submodules,
        config=dense_config,
        pg_collection=pg_collection,
        is_mtp_layer=is_mtp_layer,
        ffn_hidden_size=dense_config.ffn_hidden_size,
        name=name,
    )


def get_ergo_dense_mlp_spec(backend, config):
    return partial(_dense_mlp_builder, submodules=_linears(backend))


def get_ergo_layer_spec(config, dense: bool) -> ModuleSpec:
    backend = _spec_provider()
    mlp = (
        get_ergo_dense_mlp_spec(backend, config)
        if dense
        else get_ergo_moe_spec(backend, bool(getattr(config, "moe_grouped_gemm", False)))
    )
    return ModuleSpec(
        module=ErgoTransformerLayer,
        submodules=TransformerLayerSubmodules(
            input_layernorm=ErgoBranchRMSNorm,
            self_attention=ModuleSpec(
                module=ErgoSelfAttention,
                params={"attn_mask_type": AttnMaskType.causal},
                submodules=SelfAttentionSubmodules(
                    linear_qkv=backend.column_parallel_linear(),
                    core_attention=backend.core_attention(),
                    linear_proj=backend.row_parallel_linear(),
                    q_layernorm=ErgoRMSNorm,
                    k_layernorm=ErgoRMSNorm,
                ),
            ),
            self_attn_bda=ModuleSpec(module=ErgoGatedResidual, params={"config": config}),
            pre_mlp_layernorm=ErgoBranchRMSNorm,
            mlp=mlp,
            mlp_bda=ModuleSpec(module=ErgoGatedResidual, params={"config": config}),
        ),
    )


def get_ergo_decoder_block_spec(
    config, vp_stage: Optional[int] = None, pp_rank: Optional[int] = None
) -> TransformerBlockSubmodules:
    n = get_num_layers_to_build(config, vp_stage=vp_stage, pp_rank=pp_rank)
    offset = get_transformer_layer_offset(config, vp_stage=vp_stage, pp_rank=pp_rank)
    first_dense = int(config.ergo_first_k_dense_layers)
    if not config.num_moe_experts:
        first_dense = config.num_layers  # a dense-only proxy: every layer is the dense MLP
    specs = [get_ergo_layer_spec(config, dense=(offset + i) < first_dense) for i in range(n)]
    return TransformerBlockSubmodules(layer_specs=specs, layer_norm=ErgoBranchRMSNorm)
