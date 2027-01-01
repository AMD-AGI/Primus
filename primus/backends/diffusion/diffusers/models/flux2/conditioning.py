###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""FLUX.2 conditioning: VAE latents and text-encoder embeddings -> ``(packed latents, conditioning)``.

The batch holds ``latents`` ``[B, C, H, W]`` (or ``[B, C, 1, H, W]`` as the in-tree data sources emit; T > 1 is
refused) and ``prompt_embeds`` ``[B, L, joint_attention_dim]`` (Mistral for FLUX.2 dev, Qwen3 for Klein; the encoder
runs outside this path). ``C`` is ``in_channels`` (the model-space layout: 2x2-patchified and batch-norm normalized,
``H x W`` is the token grid). The batch-norm statistics live in the VAE, not in the transformer, so no normalization
happens here: a dataset must hold normalized, patchified latents (a raw-posterior dataset is not supported yet).
The VAE layout (``in_channels // 4`` channels, ``H`` and ``W`` even, patchified here) is refused for training data,
because a VAE-layout tensor has not been batch-norm normalized; only the ``synthetic_latents`` source (random values,
no statistics to apply) builds the adapter with ``vae_layout=True``.

The text is passed whole: ``Flux2Transformer2DModel.forward`` has no text mask, and the stock pipeline always passes the
encoder's own 512 rows (``max_sequence_length``), whose padding rows are not zero. A batch whose text mask has zero rows
masked out (a data source that zero-padded short prompts) is refused; a cache must hold the full 512 encoder rows of every
prompt. Masked-out rows that are not zero (an online encoder that pads with non-zero values and returns its tokenizer
mask) are the stock conditioning and pass. The refusal only sees padding inside a batch: a batch of one, or prompts of
equal length, never show it, so a text length other than 512 is warned about once (outside ``synthetic_latents``).

``conditioning`` carries what ``Flux2Transformer2DModel.forward`` reads: ``encoder_hidden_states``, ``img_ids``
``[B, N, 4]`` (t, h, w, l = 0, row, col, 0) and ``txt_ids`` ``[B, L, 4]`` (0, 0, 0, token), both 3-D as the pipeline
builds them (the diffusers context-parallel plan splits them along dim 1).
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Mapping

import torch

from primus.backends.diffusion.diffusers.interface import ConditioningAdapter

_LOG = logging.getLogger(__name__)

#: ``max_sequence_length`` of the stock ``Flux2Pipeline``: it always passes this many encoder rows
MAX_SEQUENCE_LENGTH = 512


def flux2_ids(batch: int, height: int, width: int, text_len: int, device=None):
    """``(img_ids [B, h*w, 4], txt_ids [B, L, 4])`` as ``Flux2Pipeline._prepare_latent_ids`` / ``_prepare_text_ids``."""
    rows = torch.arange(height, device=device).repeat_interleave(width)
    cols = torch.arange(width, device=device).repeat(height)
    zeros = torch.zeros_like(rows)
    img = torch.stack([zeros, rows, cols, zeros], dim=-1)
    tok = torch.arange(text_len, device=device)
    z = torch.zeros_like(tok)
    txt = torch.stack([z, z, z, tok], dim=-1)
    return (
        img.unsqueeze(0).expand(batch, -1, -1).contiguous(),
        txt.unsqueeze(0).expand(batch, -1, -1).contiguous(),
    )


class Flux2ConditioningAdapter(ConditioningAdapter):
    def __init__(
        self,
        pack_fn: Callable[[torch.Tensor], torch.Tensor],
        in_channels: int,
        text_dim: int,
        vae_layout: bool = False,
    ):
        self.pack_fn = pack_fn  # the model's pack_latents
        self.in_channels = in_channels
        self.text_dim = text_dim
        self.vae_layout = vae_layout  # accept ``in_channels // 4`` channels (synthetic latents only)
        self._warned_text_len = False

    def adapt(self, batch: Mapping[str, Any]):
        latents = batch["latents"]
        if latents.ndim == 5:  # the in-tree sources emit [B, C, T, H, W]; an image has T == 1
            if latents.shape[2] != 1:
                raise ValueError(
                    f"FLUX.2 is text-to-image: latents [B, C, T, H, W] need T == 1, got T={latents.shape[2]}"
                )
            latents = latents[:, :, 0]
        if latents.ndim != 4:
            raise ValueError(f"FLUX.2 latents must be [B, C, H, W], got {tuple(latents.shape)}")
        channels = latents.shape[1]
        if channels == self.in_channels // 4 and not self.vae_layout:
            raise ValueError(
                f"latent channels {channels} are the VAE layout (in_channels // 4): it is not batch-norm normalized, "
                f"so a dataset must hold patchified, normalized latents with in_channels={self.in_channels} channels "
                "(only the synthetic_latents source accepts the VAE layout)"
            )
        if channels not in (self.in_channels, self.in_channels // 4):
            raise ValueError(
                f"latent channels {channels} are not in_channels={self.in_channels} (model space)"
                + (f" or in_channels // 4 = {self.in_channels // 4} (VAE layout)" if self.vae_layout else "")
            )
        text = batch["prompt_embeds"]
        if text.ndim != 3 or text.shape[-1] != self.text_dim:
            raise ValueError(f"prompt_embeds must be [B, L, {self.text_dim}], got {tuple(text.shape)}")
        mask = batch.get("prompt_embeds_mask", batch.get("text_mask"))
        if mask is not None and not bool(mask.all()):
            # padding = masked-out rows that are all zero (a data source's zero padding); an encoder that pads with
            # non-zero rows and returns its tokenizer mask is the stock conditioning
            padding = (mask == 0) & ~text.ne(0).any(dim=-1)
            if bool(padding.any()):
                raise ValueError(
                    f"the text mask has padding ({int(padding.sum())} of {mask.numel()} rows are zero padding of short "
                    "prompts), but FLUX.2 attends to every text row and takes no mask: the stock pipeline always "
                    "passes the encoder's own 512 rows, whose padding rows are not zero, so a trimmed prompt would "
                    "train on another conditioning than inference uses and a sample's prediction would depend on the "
                    "other prompts of its batch; cache every prompt with the encoder's full 512 rows"
                )
        if text.shape[1] != MAX_SEQUENCE_LENGTH and not self.vae_layout and not self._warned_text_len:
            self._warned_text_len = True  # the refusal above sees padding only inside a batch
            _LOG.warning(
                "FLUX.2 text length is %d rows, not the pipeline's max_sequence_length %d: a batch of one, or prompts "
                "of equal length, show no padding to refuse, so trimmed prompts would train on another conditioning "
                "than inference uses; cache every prompt with the encoder's full %d rows",
                text.shape[1],
                MAX_SEQUENCE_LENGTH,
                MAX_SEQUENCE_LENGTH,
            )
        packed = self.pack_fn(latents)
        height, width = latents.shape[-2:]
        if channels != self.in_channels:  # patchified: the token grid is half the VAE grid
            height, width = height // 2, width // 2
        img_ids, txt_ids = flux2_ids(latents.shape[0], height, width, text.shape[1], device=latents.device)
        return packed, {"encoder_hidden_states": text, "img_ids": img_ids, "txt_ids": txt_ids}
