###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

# Adapted from Hugging Face diffusers (scripts/convert_flux_to_diffusers.py)
# (Apache License 2.0), https://github.com/huggingface/diffusers
# Modified by Advanced Micro Devices, Inc.
#
# Copyright The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Weight conversion between the native (BFL-port) Flux layout and the stock diffusers layout.

Pure tensor operations; the native model is never imported here. The key mapping follows diffusers'
``scripts/convert_flux_to_diffusers.py`` (Apache-2.0, (c) The HuggingFace Team), restricted to the layout the
native MLPerf Flux uses.

Native -> diffusers:

* ``img_attn.qkv`` / ``txt_attn.qkv`` (fused, split in 3 along dim 0) -> ``attn.to_{q,k,v}`` / ``attn.add_{q,k,v}_proj``
* single block ``linear1`` (fused ``[q, k, v, mlp]``, split ``[h, h, h, mlp]``) -> ``attn.to_{q,k,v}`` + ``proj_mlp``
* ``final_layer.adaLN_modulation.1``: native chunks ``(shift, scale)``, diffusers ``AdaLayerNormContinuous`` chunks
  ``(scale, shift)``, so the two halves are swapped
* everything else is a rename (QK-norm weights; a BFL-style ``.scale`` spelling is accepted on input).

The reverse direction concatenates (and swaps back). Both directions raise on unknown keys. Splits are cloned so the
result never shares storage with its input (safetensors refuses shared storage).
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

import torch

Tensor = torch.Tensor

# {i} = block index, {s} = weight|bias. (native, diffusers)
_RENAMES: List[Tuple[str, str]] = [
    ("img_in.{s}", "x_embedder.{s}"),
    ("txt_in.{s}", "context_embedder.{s}"),
    ("time_in.in_layer.{s}", "time_text_embed.timestep_embedder.linear_1.{s}"),
    ("time_in.out_layer.{s}", "time_text_embed.timestep_embedder.linear_2.{s}"),
    ("vector_in.in_layer.{s}", "time_text_embed.text_embedder.linear_1.{s}"),
    ("vector_in.out_layer.{s}", "time_text_embed.text_embedder.linear_2.{s}"),
    ("guidance_in.in_layer.{s}", "time_text_embed.guidance_embedder.linear_1.{s}"),
    ("guidance_in.out_layer.{s}", "time_text_embed.guidance_embedder.linear_2.{s}"),
    ("final_layer.linear.{s}", "proj_out.{s}"),
    ("double_blocks.{i}.img_mod.lin.{s}", "transformer_blocks.{i}.norm1.linear.{s}"),
    ("double_blocks.{i}.txt_mod.lin.{s}", "transformer_blocks.{i}.norm1_context.linear.{s}"),
    ("double_blocks.{i}.img_attn.norm.query_norm.weight", "transformer_blocks.{i}.attn.norm_q.weight"),
    ("double_blocks.{i}.img_attn.norm.key_norm.weight", "transformer_blocks.{i}.attn.norm_k.weight"),
    ("double_blocks.{i}.txt_attn.norm.query_norm.weight", "transformer_blocks.{i}.attn.norm_added_q.weight"),
    ("double_blocks.{i}.txt_attn.norm.key_norm.weight", "transformer_blocks.{i}.attn.norm_added_k.weight"),
    ("double_blocks.{i}.img_attn.proj.{s}", "transformer_blocks.{i}.attn.to_out.0.{s}"),
    ("double_blocks.{i}.txt_attn.proj.{s}", "transformer_blocks.{i}.attn.to_add_out.{s}"),
    ("double_blocks.{i}.img_mlp.0.{s}", "transformer_blocks.{i}.ff.net.0.proj.{s}"),
    ("double_blocks.{i}.img_mlp.2.{s}", "transformer_blocks.{i}.ff.net.2.{s}"),
    ("double_blocks.{i}.txt_mlp.0.{s}", "transformer_blocks.{i}.ff_context.net.0.proj.{s}"),
    ("double_blocks.{i}.txt_mlp.2.{s}", "transformer_blocks.{i}.ff_context.net.2.{s}"),
    ("single_blocks.{i}.modulation.lin.{s}", "single_transformer_blocks.{i}.norm.linear.{s}"),
    ("single_blocks.{i}.norm.query_norm.weight", "single_transformer_blocks.{i}.attn.norm_q.weight"),
    ("single_blocks.{i}.norm.key_norm.weight", "single_transformer_blocks.{i}.attn.norm_k.weight"),
    ("single_blocks.{i}.linear2.{s}", "single_transformer_blocks.{i}.proj_out.{s}"),
]

# fused native key -> diffusers keys of its parts, in row order
_FUSED: List[Tuple[str, List[str]]] = [
    (
        "double_blocks.{i}.img_attn.qkv.{s}",
        [f"transformer_blocks.{{i}}.attn.to_{p}.{{s}}" for p in "qkv"],
    ),
    (
        "double_blocks.{i}.txt_attn.qkv.{s}",
        [f"transformer_blocks.{{i}}.attn.add_{p}_proj.{{s}}" for p in "qkv"],
    ),
    (
        "single_blocks.{i}.linear1.{s}",
        [f"single_transformer_blocks.{{i}}.attn.to_{p}.{{s}}" for p in "qkv"]
        + ["single_transformer_blocks.{i}.proj_mlp.{s}"],
    ),
]
_FINAL = ("final_layer.adaLN_modulation.1.{s}", "norm_out.linear.{s}")  # halves swapped


def _rx(fmt: str) -> "re.Pattern[str]":
    pat = re.escape(fmt).replace(r"\{i\}", r"(?P<i>\d+)").replace(r"\{s\}", r"(?P<s>weight|bias)")
    return re.compile(f"^{pat}$")


def _fill(fmt: str, m: "re.Match[str]") -> str:
    return fmt.format(i=m.groupdict().get("i"), s=m.groupdict().get("s"))


_N2D = [(_rx(n), d) for n, d in _RENAMES]
_D2N = [(_rx(d), n) for n, d in _RENAMES]
_N2D_FUSED = [(_rx(n), parts) for n, parts in _FUSED]
# (diffusers part regex, native fused fmt, part index, part count); grouped on the way back
_D2N_FUSED = [(_rx(p), n, i, len(parts)) for n, parts in _FUSED for i, p in enumerate(parts)]
_N2D_FINAL, _D2N_FINAL = _rx(_FINAL[0]), _rx(_FINAL[1])
# the BFL checkpoint spelling of the QK-norm weight
_SCALE_SPELLING = re.compile(r"(query_norm|key_norm)\.scale$")


def _swap_halves(t: Tensor) -> Tensor:
    a, b = t.chunk(2, dim=0)
    return torch.cat([b, a], dim=0)


def convert_native_tensor(key: str, tensor: Tensor, hidden_size: int) -> List[Tuple[str, Tensor]]:
    """One native entry -> the ``(diffusers key, tensor)`` entries it becomes (1, or 3-4 cloned parts when split)."""
    key = _SCALE_SPELLING.sub(r"\1.weight", key)
    for pat, parts in _N2D_FUSED:
        m = pat.match(key)
        if m:
            sizes = [hidden_size] * 3
            if len(parts) == 4:  # single block linear1: q, k, v, mlp
                mlp = tensor.shape[0] - 3 * hidden_size
                if mlp <= 0:
                    raise ValueError(f"{key}: {tensor.shape[0]} rows is not 3 x {hidden_size} + mlp")
                sizes.append(mlp)
            elif tensor.shape[0] != 3 * hidden_size:
                raise ValueError(f"{key}: expected {3 * hidden_size} rows, got shape {tuple(tensor.shape)}")
            return [(_fill(p, m), t.clone()) for p, t in zip(parts, tensor.split(sizes, dim=0))]
    m = _N2D_FINAL.match(key)
    if m:
        return [(_fill(_FINAL[1], m), _swap_halves(tensor).clone())]
    for pat, dst in _N2D:
        m = pat.match(key)
        if m:
            return [(_fill(dst, m), tensor)]
    raise KeyError(f"unknown native Flux key: {key}")


# wrapper prefixes of a state dict taken from a compiled / activation-checkpointed / wrapped native model
_WRAPPERS = re.compile(r"_orig_mod\.|_checkpoint_wrapped_module\.")


def _clean_key(key: str) -> str:
    key = _WRAPPERS.sub("", key)
    return key[len("model.") :] if key.startswith("model.") else key


def native_to_diffusers(state: Dict[str, Tensor], hidden_size: int | None = None) -> Dict[str, Tensor]:
    """Native Flux state dict -> stock ``FluxTransformer2DModel`` state dict. ``_orig_mod.``,
    ``_checkpoint_wrapped_module.`` and a leading ``model.`` are stripped from the keys first."""
    state = {_clean_key(k): v for k, v in state.items()}
    if hidden_size is None:
        hidden_size = state["img_in.weight"].shape[0]
    out: Dict[str, Tensor] = {}
    for key, tensor in state.items():
        for k, t in convert_native_tensor(key, tensor, hidden_size):
            if k in out:
                raise KeyError(f"duplicate diffusers key {k} (from native {key})")
            out[k] = t
    return out


def diffusers_to_native(state: Dict[str, Tensor]) -> Dict[str, Tensor]:
    """Stock ``FluxTransformer2DModel`` state dict -> native Flux state dict (fused weights). Key order is not the native
    one: renamed keys keep the input order and the fused ``qkv`` / ``linear1`` entries come last."""
    out: Dict[str, Tensor] = {}
    pending: Dict[str, Dict[int, Tensor]] = {}  # native fused key -> {part index: tensor}
    counts: Dict[str, int] = {}
    for key, tensor in state.items():
        for pat, native_fmt, idx, count in _D2N_FUSED:
            m = pat.match(key)
            if m:
                nkey = _fill(native_fmt, m)
                pending.setdefault(nkey, {})[idx] = tensor
                counts[nkey] = count
                break
        else:
            m = _D2N_FINAL.match(key)
            if m:
                out[_fill(_FINAL[0], m)] = _swap_halves(tensor).clone()
                continue
            for pat, native_fmt in _D2N:
                m = pat.match(key)
                if m:
                    out[_fill(native_fmt, m)] = tensor
                    break
            else:
                raise KeyError(f"unknown diffusers Flux key: {key}")
    for nkey, parts in pending.items():
        if sorted(parts) != list(range(counts[nkey])):
            raise KeyError(f"{nkey}: have parts {sorted(parts)} of {counts[nkey]}")
        out[nkey] = torch.cat([parts[i] for i in range(counts[nkey])], dim=0)
    return out
