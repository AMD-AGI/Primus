###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Load a HuggingFace Qwen4-MoE (``qwen4_moe``) checkpoint into Primus.

Online, per rank (GLM-5.3 pattern): every rank reads only the slices its local parameters
need, so any TP / EP / PP layout works. HF prefix ``model.language_model.`` (release) or
``model.`` (text-only export). Name mapping, Primus -> HF::

    embedding.word_embeddings / output_layer      embed_tokens / lm_head
    decoder.hyper_connection_mixer.<p>            hyper_connection_mixer.<p'>
    layers.i.{attn,mlp}_hyper_connection.<p>      layers.i.{attn,mlp}_hyper_connection.<p'>
        hc_norm_weight -> hc_norm.weight, input_mix_weight_{down,up} / block_inject_weight -> <name>.weight
    layers.i.ple.{key,value}_proj.weight          same
    layers.i.ple.norm_{key,query,conv}_weight     ple.norm_{key,query,conv}.weight
    layers.i.ple.conv1d_weight                    ple.conv1d.weight
    layers.i.linear_attn.in_proj.weight           per rank [in_proj_qkv: q_r, k_r, v_r | in_proj_z_r | in_proj_b_r | in_proj_a_r]
    layers.i.linear_attn.conv1d.weight            per rank [conv1d: q_r, k_r, v_r]
    layers.i.linear_attn.{A_log,dt_bias}          TP-sliced
    layers.i.linear_attn.{norm,out_proj}.weight   same
    layers.i.self_attn.linear_qkv.weight          per rank [q_proj_r | k_proj_r | v_proj_r]
    layers.i.self_attn.{q,k}_layernorm_weight     self_attn.{q,k}_norm.weight
    layers.i.self_attn.indexer.index_qk_proj.weight  same
    layers.i.self_attn.indexer.{q,k}_layernorm_weight  self_attn.indexer.{q,k}_layernorm.weight
    layers.i.self_attn.o_proj.weight              same
    layers.i.mlp.router.weight                    mlp.gate.weight
    layers.i.mlp.shared_experts.linear_fc1/2      mlp.shared_expert.[gate_proj; up_proj] / down_proj
    layers.i.mlp.shared_experts.gate_weight       mlp.shared_expert_gate.weight
    layers.i.mlp.experts.linear_fc1.weight<j>     mlp.experts.gate_up_proj[e]  (e = ep_rank * local + j; rows [gate; up])
    layers.i.mlp.experts.linear_fc2.weight<j>     mlp.experts.down_proj[e]

The n-gram table is not a parameter; ``Qwen4FrozenNGramEmbedding`` reads it lazily.
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional

import torch
from megatron.core import parallel_state

__all__ = ["load_qwen4_moe_hf_checkpoint", "qwen4_hf_name"]

_HF_PREFIXES = ("model.language_model.", "model.")

_HC_PARAM = {
    "hc_norm_weight": "hc_norm.weight",
    "input_mix_weight_down": "input_mix_weight_down.weight",
    "input_mix_weight_up": "input_mix_weight_up.weight",
    "block_inject_weight": "block_inject_weight.weight",
}
_PLE_PARAM = {
    "key_proj.weight": "key_proj.weight",
    "value_proj.weight": "value_proj.weight",
    "norm_key_weight": "norm_key.weight",
    "norm_query_weight": "norm_query.weight",
    "norm_conv_weight": "norm_conv.weight",
    "conv1d_weight": "conv1d.weight",
}
_ATTN_PARAM = {
    "q_layernorm_weight": "q_norm.weight",
    "k_layernorm_weight": "k_norm.weight",
    "o_proj.weight": "o_proj.weight",
    "indexer.index_qk_proj.weight": "indexer.index_qk_proj.weight",
    "indexer.q_layernorm_weight": "indexer.q_layernorm.weight",
    "indexer.k_layernorm_weight": "indexer.k_layernorm.weight",
}
_GDN_PARAM = {
    "A_log": "A_log",
    "dt_bias": "dt_bias",
    "norm.weight": "norm.weight",
    "out_proj.weight": "out_proj.weight",
}
_MLP_PARAM = {
    "router.weight": "gate.weight",
    "shared_experts.linear_fc2.weight": "shared_expert.down_proj.weight",
    "shared_experts.gate_weight": "shared_expert_gate.weight",
}
_EXPERT_RE = re.compile(
    r"experts\.(?:linear_fc(?P<fc>[12])\.weight(?P<j>\d+)|local_experts\.(?P<j2>\d+)\.linear_fc(?P<fc2>[12])\.weight)"
)


def qwen4_hf_name(pname: str) -> Optional[str]:
    """HF suffix (under the text prefix) of a 1:1-mapped non-expert parameter, else ``None``.

    ``pname`` is relative to the model (``decoder.layers.<global i>.`` for layers)."""
    if pname == "embedding.word_embeddings.weight":
        return "embed_tokens.weight"
    m = re.fullmatch(r"decoder\.hyper_connection_mixer\.(\w+)", pname)
    if m:
        return f"hyper_connection_mixer.{_HC_PARAM[m.group(1)]}"
    m = re.fullmatch(r"decoder\.layers\.(\d+)\.(.+)", pname)
    if not m:
        return None
    i, sub = m.group(1), m.group(2)
    layer = f"layers.{i}."
    head, _, rest = sub.partition(".")
    if head in ("attn_hyper_connection", "mlp_hyper_connection"):
        return layer + f"{head}.{_HC_PARAM[rest]}"
    if head == "ple" and rest in _PLE_PARAM:
        return layer + f"ple.{_PLE_PARAM[rest]}"
    if head == "self_attn" and rest in _ATTN_PARAM:
        return layer + f"self_attn.{_ATTN_PARAM[rest]}"
    if head == "linear_attn" and rest in _GDN_PARAM:
        return layer + f"linear_attn.{_GDN_PARAM[rest]}"
    if head == "mlp" and rest in _MLP_PARAM:
        return layer + f"mlp.{_MLP_PARAM[rest]}"
    return None


class _HFReader:
    def __init__(self, path: str) -> None:
        from safetensors import safe_open

        self._safe_open = safe_open
        self.path = path
        with open(os.path.join(path, "model.safetensors.index.json")) as f:
            self.weight_map: Dict[str, str] = json.load(f)["weight_map"]
        self._handles = {}
        found = [p for p in _HF_PREFIXES if f"{p}embed_tokens.weight" in self.weight_map]
        if not found:
            raise KeyError(f"Qwen4 HF loader: no embed_tokens.weight under any of {_HF_PREFIXES} in {path}")
        self.prefix = found[0]

    def _handle(self, key: str):
        fname = self.weight_map[key]
        h = self._handles.get(fname)
        if h is None:
            h = self._safe_open(os.path.join(self.path, fname), framework="pt", device="cpu")
            self._handles[fname] = h
        return h

    def get(self, key: str) -> torch.Tensor:
        return self._handle(key).get_tensor(key)

    def get_row(self, key: str, index: int) -> torch.Tensor:
        return self._handle(key).get_slice(key)[index]

    def has(self, key: str) -> bool:
        return key in self.weight_map


def _unwrap(module):
    while hasattr(module, "module"):
        module = module.module
    return module


def _shard(t: torch.Tensor, rank: int, world: int, dim: int = 0) -> torch.Tensor:
    size = t.shape[dim]
    if size % world:
        raise ValueError(f"cannot split dim {dim} of size {size} {world} ways")
    return t.narrow(dim, rank * (size // world), size // world)


def _slice_to(full: torch.Tensor, shape: torch.Size, rank: int, world: int, name: str) -> torch.Tensor:
    if tuple(full.shape) == tuple(shape):
        return full
    if full.numel() == int(torch.Size(shape).numel()):
        return full.reshape(shape)
    if full.dim() != len(shape):
        raise ValueError(f"{name}: cannot map HF shape {tuple(full.shape)} onto {tuple(shape)}")
    diff = [d for d in range(full.dim()) if full.shape[d] != shape[d]]
    if len(diff) != 1 or full.shape[diff[0]] != shape[diff[0]] * world:
        raise ValueError(f"{name}: HF shape {tuple(full.shape)} is not a {world}-way shard of {tuple(shape)}")
    d = diff[0]
    return full.narrow(d, rank * shape[d], shape[d])


def gdn_in_proj_local(reader, hf_attn: str, cfg, rank: int, world: int) -> torch.Tensor:
    kd = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    vd = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    qkv = reader.get(hf_attn + "in_proj_qkv.weight")
    q, k, v = torch.split(qkv, [kd, kd, vd], dim=0)
    parts = [q, k, v, reader.get(hf_attn + "in_proj_z.weight"), reader.get(hf_attn + "in_proj_b.weight"),
             reader.get(hf_attn + "in_proj_a.weight")]
    return torch.cat([_shard(p, rank, world) for p in parts], dim=0)


def gdn_conv_local(reader, hf_attn: str, cfg, rank: int, world: int) -> torch.Tensor:
    kd = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    vd = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    q, k, v = torch.split(reader.get(hf_attn + "conv1d.weight"), [kd, kd, vd], dim=0)
    return torch.cat([_shard(p, rank, world) for p in (q, k, v)], dim=0)


def attn_qkv_local(reader, hf_attn: str, rank: int, world: int) -> torch.Tensor:
    parts = [reader.get(hf_attn + f"{p}_proj.weight") for p in ("q", "k", "v")]
    return torch.cat([_shard(p, rank, world) for p in parts], dim=0)


@torch.no_grad()
def load_qwen4_moe_hf_checkpoint(model_chunks, hf_path: str) -> int:
    """Copy HF weights into every local parameter. Returns the number of tensors loaded."""
    reader = _HFReader(hf_path)
    tp_rank = parallel_state.get_tensor_model_parallel_rank()
    tp_world = parallel_state.get_tensor_model_parallel_world_size()
    ep_rank = parallel_state.get_expert_model_parallel_rank()
    etp_rank = parallel_state.get_expert_tensor_parallel_rank()
    etp_world = parallel_state.get_expert_tensor_parallel_world_size()
    pre = reader.prefix

    loaded = 0
    for chunk in model_chunks:
        model = _unwrap(chunk)
        cfg = model.config
        params = dict(model.named_parameters())
        done = set()

        def _put(name: str, value: torch.Tensor) -> None:
            nonlocal loaded
            p = params[name]
            if tuple(value.shape) != tuple(p.shape):
                raise ValueError(f"{name}: HF-derived shape {tuple(value.shape)} != local {tuple(p.shape)}")
            p.data.copy_(value.to(device=p.device, dtype=p.dtype))
            done.add(name)
            loaded += 1

        if getattr(model, "pre_process", False):
            _copy_vocab(params["embedding.word_embeddings.weight"], reader.get(pre + "embed_tokens.weight"), tp_rank)
            done.add("embedding.word_embeddings.weight")
            loaded += 1
        if getattr(model, "post_process", False) and "output_layer.weight" in params:
            _copy_vocab(params["output_layer.weight"], reader.get("lm_head.weight"), tp_rank)
            done.add("output_layer.weight")
            loaded += 1

        layer_global = {f"decoder.layers.{j}.": layer for j, layer in enumerate(model.decoder.layers)}
        for name, p in params.items():
            if name in done:
                continue
            m = re.match(r"decoder\.layers\.(\d+)\.(.+)", name)
            layer, sub = None, None
            global_name = name
            if m:
                layer = layer_global[f"decoder.layers.{m.group(1)}."]
                sub = m.group(2)
                global_name = f"decoder.layers.{layer.layer_idx}.{sub}"
                hf_layer = f"{pre}layers.{layer.layer_idx}."

            hf = qwen4_hf_name(global_name)
            if hf is not None:
                _put(name, _slice_to(reader.get(pre + hf), p.shape, tp_rank, tp_world, name))
                continue
            if layer is None:
                raise KeyError(f"Qwen4 HF loader: no mapping for parameter {name}")

            if sub == "linear_attn.in_proj.weight":
                _put(name, gdn_in_proj_local(reader, hf_layer + "linear_attn.", cfg, tp_rank, tp_world))
            elif sub == "linear_attn.conv1d.weight":
                _put(name, gdn_conv_local(reader, hf_layer + "linear_attn.", cfg, tp_rank, tp_world))
            elif sub == "self_attn.linear_qkv.weight":
                _put(name, attn_qkv_local(reader, hf_layer + "self_attn.", tp_rank, tp_world))
            elif sub == "mlp.shared_experts.linear_fc1.weight":
                se = hf_layer + "mlp.shared_expert."
                gate, up = reader.get(se + "gate_proj.weight"), reader.get(se + "up_proj.weight")
                _put(name, torch.cat([_shard(gate, tp_rank, tp_world), _shard(up, tp_rank, tp_world)], dim=0))
            elif re.fullmatch(r"mlp\.experts\.linear_fc[12]\.weights", sub) and f"{name[:-1]}0" in params:
                # Primus-Turbo packs local experts into `weights`; the `weight<j>` views load it.
                done.add(name)
            else:
                em = _EXPERT_RE.fullmatch(sub[len("mlp."):]) if sub.startswith("mlp.") else None
                if em is None:
                    raise KeyError(f"Qwen4 HF loader: no mapping for parameter {name}")
                fc = em.group("fc") or em.group("fc2")
                j = int(em.group("j") if em.group("j") is not None else em.group("j2"))
                e = ep_rank * layer.mlp.num_local_experts + j
                ex = hf_layer + "mlp.experts."
                if fc == "1":
                    gate, up = reader.get_row(ex + "gate_up_proj", e).chunk(2, dim=0)
                    w = torch.cat([_shard(gate, etp_rank, etp_world), _shard(up, etp_rank, etp_world)], dim=0)
                else:
                    w = _shard(reader.get_row(ex + "down_proj", e), etp_rank, etp_world, dim=1)
                _put(name, w)

        for layer in model.decoder.layers:
            if layer.ple is not None:
                layer.ple.ple_embedding.load_table()
    return loaded


def _copy_vocab(param: torch.Tensor, full: torch.Tensor, tp_rank: int) -> None:
    rows = param.shape[0]
    start = tp_rank * rows
    shard = full[start : start + rows]
    param.data.zero_()
    param.data[: shard.shape[0]].copy_(shard.to(device=param.device, dtype=param.dtype))
