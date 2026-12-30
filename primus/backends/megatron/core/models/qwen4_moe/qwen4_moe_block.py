###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Qwen4-MoE decoder layer and block (HF ``Qwen4MoeTextDecoderLayer`` / ``Qwen4MoeTextModel``).

Layer, on the wide stream set ``X`` ``[s, b, n * h]``::

    X += ple(X, input_ids)                        # PLE layers only
    x, inject = attn_hyper_connection(X)          # hc_norm is the pre-attention norm
    X = X + inject * attn(x)                      # GDN or QSA full attention
    x, inject = mlp_hyper_connection(X)
    X = X + inject * moe(x)

Block: ``X = repeat(embeddings, n)`` on the first PP stage, the layers, then the read-only
``hyper_connection_mixer`` (no final norm) on the last. Between PP stages ``X`` travels as
``[n * s, b, h]``, the GLM-5.3 / DeepSeek-V4 carrier, so the stock P2P path only needs the
first-dim scale of the shared PP shape patch (``config.hc_mult``).
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union

import torch
from megatron.core import tensor_parallel
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_block import TransformerBlock
from megatron.core.transformer.transformer_layer import TransformerLayer
from megatron.core.utils import make_viewless_tensor
from torch import Tensor, nn

from primus.backends.megatron.core.transformer.qwen4_moe.attention import Qwen4Attention
from primus.backends.megatron.core.transformer.qwen4_moe.context_parallel import (
    check_contiguous_shard,
    cp_state,
    global_positions,
)
from primus.backends.megatron.core.transformer.qwen4_moe.gdn import Qwen4GatedDeltaNet
from primus.backends.megatron.core.transformer.qwen4_moe.hyper_connection import Qwen4HyperConnection
from primus.backends.megatron.core.transformer.qwen4_moe.ple import Qwen4PLE
from primus.backends.megatron.core.transformer.qwen4_moe.qsa_indexer import packed_positions
from primus.backends.megatron.core.transformer.qwen4_moe.rope import rope_inv_freq

__all__ = [
    "Qwen4MoeLayer",
    "Qwen4MoeLayerSubmodules",
    "Qwen4MoeTransformerBlock",
    "Qwen4MoeTransformerBlockSubmodules",
]


@dataclass
class Qwen4MoeLayerSubmodules:
    mlp: Union[ModuleSpec, type] = IdentityOp
    # Read by TransformerLayer.sharded_state_dict when saving checkpoints.
    sharded_state_dict_keys_map: Dict[str, str] = field(default_factory=dict)


@dataclass
class Qwen4MoeTransformerBlockSubmodules:
    layer_specs: Optional[List[ModuleSpec]] = None


def _tp_group(pg_collection):
    if pg_collection is not None and getattr(pg_collection, "tp", None) is not None:
        return pg_collection.tp
    from megatron.core import parallel_state

    return parallel_state.get_tensor_model_parallel_group()


class Qwen4MoeLayer(TransformerLayer):
    """One Qwen4 decoder layer. ``TransformerLayer.__init__`` is bypassed (as for GLM-5.3):
    there is no BDA, and the residual is the hyper-connection stream set."""

    def __init__(
        self,
        config,
        submodules: Qwen4MoeLayerSubmodules,
        layer_number: int = 1,
        *,
        layer_idx: int,
        pg_collection=None,
        vp_stage: Optional[int] = None,
        **_unused,
    ) -> None:
        MegatronModule.__init__(self, config=config)
        self.submodules_config = submodules
        self.layer_idx = int(layer_idx)
        self.layer_number = self.layer_idx + 1
        self.pg_collection = pg_collection
        self.tp_group = _tp_group(pg_collection)
        self.vp_stage = vp_stage
        self.is_linear_attention = bool(config.is_linear_attention_layer(self.layer_idx))

        self.ple = (
            Qwen4PLE(config, self.layer_idx, tp_group=self.tp_group)
            if self.layer_idx in config.ple_layer_indices
            else None
        )
        self.attn_hyper_connection = Qwen4HyperConnection(config)
        if self.is_linear_attention:
            self.linear_attn = Qwen4GatedDeltaNet(config, self.layer_number, tp_group=self.tp_group)
            self.self_attn = None
        else:
            self.self_attn = Qwen4Attention(config, self.layer_number, tp_group=self.tp_group)
            self.linear_attn = None
        self.mlp_hyper_connection = Qwen4HyperConnection(config)

        mlp_kwargs = {}
        if isinstance(submodules.mlp, ModuleSpec) and submodules.mlp.module is MoELayer:
            mlp_kwargs["pg_collection"] = pg_collection
        if isinstance(submodules.mlp, (ModuleSpec, type)):
            self.mlp = build_module(submodules.mlp, config=config, **mlp_kwargs)
        else:
            # Megatron >= 0.19 returns MLP builders (functools.partial) instead of ModuleSpecs.
            self.mlp = submodules.mlp(config=config, pg_collection=pg_collection, layer_number=self.layer_number)
        if hasattr(self.mlp, "set_layer_number"):
            self.mlp.set_layer_number(self.layer_number)
        self.is_moe_layer = isinstance(self.mlp, MoELayer)

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
        packed_seq_params=None,
        *,
        positions: Tensor,
        inv_freq: Tensor,
        input_ids: Optional[Tensor] = None,
        **kwargs,
    ):
        """``hidden_states``: wide stream set ``[s, b, n * h]``. Returns ``(streams, None)``."""
        x = hidden_states
        if self.ple is not None:
            if input_ids is None:
                raise RuntimeError(f"layer {self.layer_idx} carries the PLE but received no input_ids")
            cu = packed_seq_params.cu_seqlens_q if packed_seq_params is not None else None
            x = x + self.ple(x, input_ids, cu, getattr(packed_seq_params, "cu_seqlens_host", None))

        a, inject = self.attn_hyper_connection(x)
        if self.is_linear_attention:
            out = self.linear_attn(a, packed_seq_params=packed_seq_params)
        else:
            out = self.self_attn(a, positions, inv_freq, packed_seq_params=packed_seq_params)
        x = self.attn_hyper_connection.combine(x, out, inject)

        m, inject = self.mlp_hyper_connection(x)
        out, bias = self.mlp(m)
        if bias is not None:
            out = out + bias
        x = self.mlp_hyper_connection.combine(x, out, inject)
        return x, None


class Qwen4MoeTransformerBlock(TransformerBlock):
    """Qwen4 decoder: stream expand / layers / hyper-connection mixer."""

    def __init__(
        self,
        config,
        spec=None,
        post_layer_norm: bool = True,
        pre_process: bool = True,
        post_process: bool = True,
        pg_collection=None,
        vp_stage=None,
        submodules: Optional[Qwen4MoeTransformerBlockSubmodules] = None,
    ) -> None:
        MegatronModule.__init__(self, config=config)
        self.spec = spec
        self.submodules = submodules
        self.post_layer_norm = post_layer_norm
        self.pre_process = pre_process
        self.post_process = post_process
        self.vp_stage = vp_stage
        self.pg_collection = pg_collection
        self.tp_group = _tp_group(pg_collection)
        self.input_tensor = None
        self.n = int(config.hc_count)
        self.offload_context, self.group_prefetch_offload_commit_async = nullcontext(), None

        layer_specs = submodules.layer_specs if submodules is not None else None
        assert layer_specs is not None, "Qwen4MoeTransformerBlock requires submodules.layer_specs."
        self.layers = nn.ModuleList(
            [build_module(spec, config=config, pg_collection=pg_collection, vp_stage=vp_stage) for spec in layer_specs]
        )
        self.global_layer_indices = [int(layer.layer_idx) for layer in self.layers]
        ple_layers = set(config.ple_layer_indices)
        if ple_layers and not pre_process and ple_layers & set(self.global_layer_indices):
            raise ValueError("Qwen4 PLE layers must sit on the first PP stage, where input_ids are available")

        self.hyper_connection_mixer = (
            Qwen4HyperConnection(config, use_combine=False) if self.post_process else None
        )
        rotary_dim = int(int(config.kv_channels) * float(config.partial_rotary_factor))
        device = torch.cuda.current_device() if torch.cuda.is_available() else None
        self.register_buffer(
            "inv_freq", rope_inv_freq(rotary_dim, float(config.rope_theta), device=device), persistent=False
        )

    def set_input_tensor(self, input_tensor: Tensor):
        self.input_tensor = input_tensor

    @property
    def num_layers_per_pipeline_rank(self) -> int:
        return len(self.layers)

    def _lift(self, hidden_states: Tensor) -> Tensor:
        n = self.n
        if self.pre_process:
            return hidden_states.repeat(1, 1, n)
        ns, b, h = hidden_states.shape
        assert ns % n == 0, f"PP carrier first dim {ns} is not a multiple of hc_count={n}"
        return hidden_states.view(n, ns // n, b, h).permute(1, 2, 0, 3).reshape(ns // n, b, n * h)

    def _lower(self, streams: Tensor) -> Tensor:
        s, b, w = streams.shape
        n = self.n
        return streams.view(s, b, n, w // n).permute(2, 0, 1, 3).reshape(n * s, b, w // n)

    def _recompute_local(self) -> Optional[set]:
        cfg = self.config
        if not self.training or getattr(cfg, "recompute_granularity", None) != "full":
            return None
        n_local = len(self.layers)
        num = int(getattr(cfg, "recompute_num_layers", 0) or 0)
        if n_local == 0 or num <= 0:
            return None
        method = getattr(cfg, "recompute_method", None) or "block"
        if method == "block":
            return set(range(min(num, n_local)))
        if method == "uniform":
            return set(range(n_local))
        raise ValueError(f"Invalid recompute_method for Qwen4: {method!r}")

    def _positions(self, x: Tensor, packed_seq_params) -> Tensor:
        s = x.shape[0]
        if self.config.sequence_parallel:
            s *= self.tp_group.size()
        cu = packed_seq_params.cu_seqlens_q if packed_seq_params is not None else None
        cp_size, cp_rank, _ = cp_state()
        if cp_size > 1:
            check_contiguous_shard(cu, s, cp_size, getattr(packed_seq_params, "cu_seqlens_host", None))
            return global_positions(cu, s, cp_rank, cp_size)
        return packed_positions(cu, s, x.device)

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
        inference_context=None,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        rotary_pos_cos_sin=None,
        packed_seq_params=None,
        sequence_len_offset=None,
        input_ids: Optional[Tensor] = None,
        **kwargs,
    ) -> Tensor:
        if not self.pre_process:
            hidden_states = self.input_tensor
        assert hidden_states is not None, "Qwen4MoeTransformerBlock received no hidden_states"

        x = self._lift(hidden_states)
        positions = self._positions(x, packed_seq_params)
        layer_kwargs = dict(
            attention_mask=attention_mask,
            packed_seq_params=packed_seq_params,
            positions=positions,
            inv_freq=self.inv_freq,
            input_ids=input_ids,
        )
        recompute = self._recompute_local()
        for local_idx, layer in enumerate(self.layers):
            if recompute is not None and local_idx in recompute:

                def _run(h, _layer=layer):
                    out, _ = _layer(h, **layer_kwargs)
                    return out

                x = tensor_parallel.checkpoint(_run, self.config.distribute_saved_activations, x)
            else:
                x, _ = layer(x, **layer_kwargs)

        if self.post_process:
            out, _ = self.hyper_connection_mixer(x)
        else:
            out = self._lower(x)
        return make_viewless_tensor(inp=out, requires_grad=out.requires_grad, keep_graph=True)
