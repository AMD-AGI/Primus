###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Tiny random-init stock diffusers transformers with the Primus hooks.

CPU-sized (a few thousand parameters) so every change can test against them without GPUs or
real checkpoints. Requires diffusers; import inside tests after ``pytest.importorskip``.

Models:  ``TinyWan`` (video, 5-D latents) and ``TinyQwenImage`` (packed image latents with
joint text attention). Both implement ``PrimusDiffusionModel``; they are NOT registered by
default, the ``registered_tiny_models`` pytest fixture registers them for a test.
"""

from __future__ import annotations

import torch
from diffusers import QwenImageTransformer2DModel, WanTransformer3DModel

from primus.backends.diffusion.diffusers.interface import (
    Capabilities,
    PrimusDiffusionModel,
    QuantFilters,
)


class TinyWan(PrimusDiffusionModel, WanTransformer3DModel):
    """Wan-style DiT. conditioning: ``{"encoder_hidden_states": [B, L, text_dim]}``."""

    GRAD_FREE_PREFIXES = ()

    capabilities = Capabilities(cp=True, fp8=True, mx=True, lora=True)

    def predict(self, latents, timestep, conditioning, guidance=None):
        return self(
            hidden_states=latents,
            timestep=timestep * 1000,  # Wan's network takes 0..1000; the contract passes [0, 1]
            encoder_hidden_states=conditioning["encoder_hidden_states"],
            return_dict=False,
        )[0]

    def fsdp_wrap_units(self):
        return list(self.blocks)

    def quant_filters(self):
        return QuantFilters(include=("blocks.*",), exclude=("*.norm*",))


class TinyQwenImage(PrimusDiffusionModel, QwenImageTransformer2DModel):
    """Qwen-Image-style DiT. conditioning: ``encoder_hidden_states`` [B, L, D],
    ``encoder_hidden_states_mask`` [B, L], ``img_shapes`` list of (frames, h, w) per sample."""

    capabilities = Capabilities(cp=True, fp8=True, lora=True)

    #: The last block's text stream is computed but its output is dropped by stock diffusers, so
    #: these parameters get no gradient. Equivalence tests must not treat that as a bug.
    GRAD_FREE_PREFIXES = ("transformer_blocks.1.attn.to_add_out", "transformer_blocks.1.txt_mlp")

    def predict(self, latents, timestep, conditioning, guidance=None):
        return self(
            hidden_states=latents,
            timestep=timestep,
            encoder_hidden_states=conditioning["encoder_hidden_states"],
            encoder_hidden_states_mask=conditioning.get("encoder_hidden_states_mask"),
            img_shapes=conditioning["img_shapes"],
            return_dict=False,
        )[0]

    def fsdp_wrap_units(self):
        return list(self.transformer_blocks)


WAN_CONFIG = dict(
    patch_size=(1, 2, 2),
    num_attention_heads=2,
    attention_head_dim=16,
    in_channels=4,
    out_channels=4,
    text_dim=16,
    freq_dim=16,
    ffn_dim=32,
    num_layers=2,
)
QWEN_CONFIG = dict(
    patch_size=2,
    in_channels=16,
    out_channels=4,
    num_layers=2,
    attention_head_dim=16,
    num_attention_heads=2,
    joint_attention_dim=16,
    axes_dims_rope=(4, 6, 6),
)


def tiny_wan(seed: int = 0) -> TinyWan:
    torch.manual_seed(seed)
    return TinyWan(**WAN_CONFIG)


def tiny_qwen_image(seed: int = 0) -> TinyQwenImage:
    torch.manual_seed(seed)
    return TinyQwenImage(**QWEN_CONFIG)


def wan_batch(batch_size: int = 2, seed: int = 0):
    """``(latents [B,4,2,4,4], timestep [B] in [0,1], conditioning)`` for ``TinyWan.predict``."""
    g = torch.Generator().manual_seed(seed)
    latents = torch.randn(batch_size, 4, 2, 4, 4, generator=g)
    timestep = torch.rand(batch_size, generator=g)
    cond = {"encoder_hidden_states": torch.randn(batch_size, 5, 16, generator=g)}
    return latents, timestep, cond


def qwen_batch(batch_size: int = 2, seed: int = 0):
    """``(latents [B,16,16], timestep [B], conditioning)`` for ``TinyQwenImage.predict``
    (a 4x4 patch grid of 2x2 patches, packed to 16 tokens of 16 channels)."""
    g = torch.Generator().manual_seed(seed)
    latents = torch.randn(batch_size, 16, 16, generator=g)
    timestep = torch.rand(batch_size, generator=g)
    cond = {
        "encoder_hidden_states": torch.randn(batch_size, 6, 16, generator=g),
        "encoder_hidden_states_mask": torch.ones(batch_size, 6, dtype=torch.long),
        "img_shapes": [(1, 4, 4)] * batch_size,
    }
    return latents, timestep, cond
