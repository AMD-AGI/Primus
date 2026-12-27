###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Mochi-1 conditioning: VAE latents and T5 prompt embeddings -> ``(latents, conditioning)``.

The batch holds ``latents`` ``[B, 12, F, H, W]`` (or ``[B, 12, H, W]``, one frame), ``prompt_embeds``
``[B, L, text_embed_dim]`` (T5-XXL, 4096) and optionally ``prompt_attention_mask`` ``[B, L]`` (alias ``text_mask``;
absent means every token is valid). The stock transformer requires a boolean mask, so it is always provided.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Optional

import torch

from primus.backends.diffusion.diffusers.interface import ConditioningAdapter


class MochiConditioningAdapter(ConditioningAdapter):
    def __init__(
        self,
        in_channels: int,
        text_dim: int,
        normalize_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ):
        self.in_channels = in_channels
        self.text_dim = text_dim
        self.normalize_fn = normalize_fn  # the model's normalize_latents, or None for model-space latents

    def adapt(self, batch: Mapping[str, Any]):
        latents = batch["latents"]
        if latents.ndim == 4:  # [B, C, H, W] image latents: one frame
            latents = latents.unsqueeze(2)
        if latents.ndim != 5 or latents.shape[1] != self.in_channels:
            raise ValueError(
                f"Mochi latents must be [B, {self.in_channels}, F, H, W], got {tuple(latents.shape)}"
            )
        text = batch["prompt_embeds"]
        if text.ndim != 3 or text.shape[-1] != self.text_dim:
            raise ValueError(f"prompt_embeds must be [B, L, {self.text_dim}], got {tuple(text.shape)}")
        mask = batch.get("prompt_attention_mask", batch.get("text_mask"))
        mask = (
            torch.ones(text.shape[:2], dtype=torch.bool, device=text.device) if mask is None else mask.bool()
        )
        if mask.shape != text.shape[:2]:
            raise ValueError(
                f"prompt mask {tuple(mask.shape)} does not match the prompt {tuple(text.shape[:2])}"
            )
        if self.normalize_fn is not None:
            latents = self.normalize_fn(latents)
        return latents, {"encoder_hidden_states": text, "encoder_attention_mask": mask}
