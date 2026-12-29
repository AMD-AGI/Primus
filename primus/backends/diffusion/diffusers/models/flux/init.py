###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

# Adapted from TorchTitan (Meta Platforms, Inc. and affiliates), experiments/flux (model/model.py ``init_weights``
# and model/layers.py ``init_weights``), BSD 3-Clause License, https://github.com/pytorch/torchtitan
# TorchTitan's own comment on these rules reads "Adapted from DiT weight initialization".
# Modified by Advanced Micro Devices, Inc.: the rules are re-expressed for the diffusers layout and drawn on the
# native fused shapes (see below); the ``guidance_in`` rule is a Primus extension that is not in TorchTitan.
#
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# BSD 3-Clause License
#
# (c) Meta Platforms, Inc. and affiliates.
#
# Redistribution and use in source and binary forms, with or without modification,
# are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,this list
# of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice, this
# list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its contributors may
# be used to endorse or promote products derived from this software without specific
# prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS “AS IS” AND ANY
# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES
# OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT
# SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
# INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED
# TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR
# BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
# ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH
# DAMAGE.

"""TorchTitan Flux initialization, written to reproduce the native ``Flux.init_weights`` bit for bit: the same rules, drawn
in the same order on the same shapes. The unit tests check the rules (zeros, ones, bounds), not equality with the native
model's draws.

The native init draws xavier-uniform on the **fused** shapes (``qkv`` is ``[3h, h]``, a single block's ``linear1`` is
``[3h + mlp, h]``), so the unfused diffusers layout cannot draw per tensor and still match: the draws are
generated in the native order on the native fused shapes, then split by ``convert.convert_native_tensor`` and copied
into the parameters. One fused tensor is alive at a time.

RNG contract (same as ``registrations/flux.py:_build_flux_dit``): seed the generator of the device the tensors are
generated on, then draw. Generating on CPU reproduces a native CPU init; generating on a CUDA device reproduces a native
init on a CUDA device (``torch.cuda.manual_seed``). The two streams differ from each other, as they do in the native path.

Init rules (native ``init_weights``): xavier-uniform for ``img_in``, ``txt_in``, the MLP/qkv/proj/linear1/linear2
weights; normal(std 0.02) for the three embedder MLPs; zeros for all biases, modulation layers (``img_mod``,
``txt_mod``, ``modulation``, ``adaLN_modulation``) and ``final_layer.linear``; ones for the QK-norm weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Tuple

import torch
from torch import nn

Tensor = torch.Tensor


@dataclass(frozen=True)
class FluxInitSpec:
    """The shape facts the init needs (native ``FluxParams`` names in the comments)."""

    hidden: int  # hidden_size
    in_channels: int  # in_channels
    out_channels: int  # out_channels (patch size 1)
    context_dim: int  # context_in_dim
    pooled_dim: int  # vec_in_dim
    depth: int  # double blocks
    depth_single: int  # single blocks
    head_dim: int
    guidance_embed: bool
    mlp_ratio: float = 4.0

    @classmethod
    def from_config(cls, cfg) -> "FluxInitSpec":
        if getattr(cfg, "patch_size", 1) != 1:
            raise ValueError("Flux native init assumes patch_size 1")
        return cls(
            hidden=cfg.num_attention_heads * cfg.attention_head_dim,
            in_channels=cfg.in_channels,
            out_channels=cfg.out_channels or cfg.in_channels,
            context_dim=cfg.joint_attention_dim,
            pooled_dim=cfg.pooled_projection_dim,
            depth=cfg.num_layers,
            depth_single=cfg.num_single_layers,
            head_dim=cfg.attention_head_dim,
            guidance_embed=bool(cfg.guidance_embeds),
        )


def _xavier(shape, device) -> Tensor:
    t = torch.empty(shape, device=device, dtype=torch.float32)
    nn.init.xavier_uniform_(t)
    return t


def _normal(shape, device, std: float = 0.02) -> Tensor:
    t = torch.empty(shape, device=device, dtype=torch.float32)
    nn.init.normal_(t, std=std)
    return t


def _zeros(shape, device) -> Tensor:
    return torch.zeros(shape, device=device, dtype=torch.float32)


def native_init_tensors(spec: FluxInitSpec, device) -> Iterator[Tuple[str, Tensor]]:
    """``(native key, tensor)`` for every native parameter, drawn in ``Flux.init_weights`` order on fused shapes.

    Lazy: the generator order is the RNG order, so consume it in order and fully."""
    h = spec.hidden
    mlp = int(h * spec.mlp_ratio)

    def linear(name, out_f, in_f, weight):
        yield f"{name}.weight", weight((out_f, in_f), device)
        yield f"{name}.bias", _zeros((out_f,), device)

    yield from linear("img_in", h, spec.in_channels, _xavier)
    yield from linear("txt_in", h, spec.context_dim, _xavier)
    for name, in_dim in (("time_in", 256), ("vector_in", spec.pooled_dim)):
        yield from linear(f"{name}.in_layer", h, in_dim, _normal)
        yield from linear(f"{name}.out_layer", h, h, _normal)
    if spec.guidance_embed:
        yield from linear("guidance_in.in_layer", h, 256, _normal)
        yield from linear("guidance_in.out_layer", h, h, _normal)
    ones = lambda: torch.ones(spec.head_dim, device=device, dtype=torch.float32)  # noqa: E731
    for i in range(spec.depth_single):
        p = f"single_blocks.{i}"
        yield from linear(f"{p}.linear1", 3 * h + mlp, h, _xavier)
        yield from linear(f"{p}.linear2", h, h + mlp, _xavier)
        yield f"{p}.norm.query_norm.weight", ones()
        yield f"{p}.norm.key_norm.weight", ones()
        yield from linear(f"{p}.modulation.lin", 3 * h, h, lambda s, d: _zeros(s, d))
    for i in range(spec.depth):
        p = f"double_blocks.{i}"
        for mlp_name in ("img_mlp", "txt_mlp"):
            yield from linear(f"{p}.{mlp_name}.0", mlp, h, _xavier)
            yield from linear(f"{p}.{mlp_name}.2", h, mlp, _xavier)
        for stream in ("img", "txt"):  # native order: img_attn, img_mod, txt_attn, txt_mod
            yield from linear(f"{p}.{stream}_attn.qkv", 3 * h, h, _xavier)
            yield from linear(f"{p}.{stream}_attn.proj", h, h, _xavier)
            yield f"{p}.{stream}_attn.norm.query_norm.weight", ones()
            yield f"{p}.{stream}_attn.norm.key_norm.weight", ones()
            yield from linear(f"{p}.{stream}_mod.lin", 6 * h, h, lambda s, d: _zeros(s, d))
    yield from linear("final_layer.adaLN_modulation.1", 2 * h, h, lambda s, d: _zeros(s, d))
    yield from linear("final_layer.linear", spec.out_channels, h, lambda s, d: _zeros(s, d))


@torch.no_grad()
def init_torchtitan(model: nn.Module, seed: int | None = None) -> None:
    """Initialize a diffusers-layout Flux ``model`` exactly as the native TorchTitan init would initialize the
    corresponding native model. ``seed`` seeds the generator of the parameters' device first (``None``: use the
    current RNG state). The model must be materialized (not on the meta device)."""
    from primus.backends.diffusion.diffusers.models.flux.convert import (
        convert_native_tensor,
    )

    spec = FluxInitSpec.from_config(model.config)
    params = dict(model.named_parameters())
    device = next(iter(params.values())).device
    if device.type == "meta":
        raise ValueError("init_torchtitan needs a materialized model (got the meta device)")
    if seed is not None:
        if device.type == "cuda":
            torch.cuda.manual_seed(seed)
        else:
            torch.manual_seed(seed)
    seen = set()
    for native_key, tensor in native_init_tensors(spec, device):
        for key, part in convert_native_tensor(native_key, tensor, spec.hidden):
            params[key].copy_(part)
            seen.add(key)
    missing = sorted(set(params) - seen)
    if missing:
        raise RuntimeError(f"native init did not cover parameters: {missing[:5]} ...")
