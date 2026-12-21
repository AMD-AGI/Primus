###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Wan conditioning: precomputed VAE latents and UMT5 text embeddings -> ``(latents, conditioning)``.

The batch (from the data source) holds ``latents`` ``[B, 16, F, H, W]`` and ``text_embeds``
``[B, L, 4096]`` (optionally ``text_mask`` ``[B, L]`` and ``image_embeds``). Latents are taken as model-space
(already normalized when the dataset was encoded, as the Wan encoded datasets are) unless ``normalize`` is
set, in which case ``normalize_fn`` (the model's ``normalize_latents``: per-channel Wan 2.1 VAE mean/std) is applied.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import torch

from primus.backends.diffusion.diffusers.interface import ConditioningAdapter

# Wan 2.1 VAE (16 channels) latent statistics, as in the diffusers WanPipeline.
LATENTS_MEAN = [-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
                0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921]  # fmt: skip
LATENTS_STD = [2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
               3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160]  # fmt: skip


def wan_latent_stats(channels: int, like: torch.Tensor):
    """Per-channel (mean, std) as ``[1, C, 1, 1, 1]`` fp32 tensors on ``like``'s device; Wan 2.1 VAE only."""
    if channels != len(LATENTS_MEAN):
        raise ValueError(
            f"no latent statistics for {channels}-channel latents (Wan 2.1 VAE has {len(LATENTS_MEAN)}); "
            "encode the dataset normalized or add the statistics"
        )
    mean = torch.tensor(LATENTS_MEAN, device=like.device, dtype=torch.float32).view(1, -1, 1, 1, 1)
    std = torch.tensor(LATENTS_STD, device=like.device, dtype=torch.float32).view(1, -1, 1, 1, 1)
    return mean, std


class WanConditioningAdapter(ConditioningAdapter):
    def __init__(self, text_len: int = 512, text_dim: int = 4096, normalize_fn=None):
        self.text_len = text_len
        self.text_dim = text_dim
        self.normalize_fn = normalize_fn  # the model's normalize_latents, or None for model-space latents

    def adapt(self, batch: Mapping[str, Any]):
        latents = batch["latents"]
        if self.normalize_fn is not None:
            latents = self.normalize_fn(latents)
        text = batch["text_embeds"]
        if text.shape[-1] != self.text_dim:
            raise ValueError(f"text embedding width {text.shape[-1]} != text_dim {self.text_dim}")
        if text.shape[1] > self.text_len:
            raise ValueError(f"text length {text.shape[1]} exceeds text_len {self.text_len}")
        mask: Optional[torch.Tensor] = batch.get("text_mask")
        if mask is not None:
            text = text * mask.unsqueeze(-1).to(text.dtype)  # zero the padding tokens
        pad = self.text_len - text.shape[1]
        if pad:  # Wan pads the prompt embeddings with zeros to 512 tokens and attends to all of them
            text = torch.nn.functional.pad(text, (0, 0, 0, pad))
        cond = {"encoder_hidden_states": text}
        if batch.get("image_embeds") is not None:
            cond["encoder_hidden_states_image"] = batch["image_embeds"]
        return latents, cond
