###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Qwen-Image conditioning: VAE latents and Qwen2.5-VL prompt embeddings -> ``(packed latents, conditioning)``.

The batch (from the data source) holds ``latents`` ``[B, 16, 1, H, W]`` (or ``[B, 16, H, W]``) from the
Qwen-Image VAE, ``prompt_embeds`` ``[B, L, 3584]`` and optionally ``prompt_embeds_mask`` ``[B, L]`` (alias
``text_mask``). An absent or all-ones mask is passed as ``None`` (the pipeline's behavior), which keeps
unmasked attention and so the flash backends usable; without a mask, zero-padded prompts attend to the padding
(supply the mask for padded batches). The latents are packed into ``[B, (H/2)*(W/2), 64]`` as the diffusers pipeline does, and
normalized first when ``normalize_fn`` is given (a raw-posterior dataset).
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Optional

import torch

from primus.backends.diffusion.diffusers.interface import ConditioningAdapter


class QwenImageConditioningAdapter(ConditioningAdapter):
    #: a video-latent model (Nucleus) sets this: ``[B, C, F, H, W]`` with F > 1 is packed frame-major and ``img_shapes`` carries ``F``
    allow_frames = False

    def __init__(
        self,
        pack_fn: Callable[[torch.Tensor], torch.Tensor],
        text_dim: int = 3584,
        normalize_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ):
        self.pack_fn = pack_fn  # the model's pack_latents
        self.normalize_fn = normalize_fn  # the model's normalize_latents, or None for model-space latents
        self.text_dim = text_dim

    def adapt(self, batch: Mapping[str, Any]):
        latents = batch["latents"]
        if latents.dim() == 4:  # [B, C, H, W] image latents
            latents = latents.unsqueeze(2)
        if self.normalize_fn is not None:
            latents = self.normalize_fn(latents)
        bsz, _, frames, height, width = latents.shape
        if frames != 1 and not self.allow_frames:
            raise ValueError(f"Qwen-Image latents have one frame, got {frames}")
        text = batch["prompt_embeds"]
        if text.shape[-1] != self.text_dim:
            raise ValueError(f"prompt embedding width {text.shape[-1]} != text_dim {self.text_dim}")
        mask = batch.get("prompt_embeds_mask", batch.get("text_mask"))
        if mask is not None and bool(mask.all()):
            mask = None  # as the pipeline does: no mask keeps the unmasked flash attention path
        cond = {
            "encoder_hidden_states": text,
            "encoder_hidden_states_mask": mask,  # None when every token is valid
            "img_shapes": [[(frames, height // 2, width // 2)]] * bsz,
        }
        return self.pack_fn(latents), cond
