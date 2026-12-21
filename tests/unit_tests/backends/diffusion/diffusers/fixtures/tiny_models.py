###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Tiny random-init Wan and Qwen-Image transformers: the REAL Primus classes built from tiny configs.

CPU-sized (a few thousand parameters) so every PR can test against them without GPUs or
real checkpoints. Requires diffusers; test modules that import it carry a ``# requires-diffusers`` line (see conftest.py).

Models:  ``TinyWan`` (video, 5-D latents) and ``TinyQwenImage`` (packed image latents with joint text
attention) are empty subclasses of ``PrimusWanTransformer`` / ``PrimusQwenImageTransformer``, so every hook
(predict, normalize/pack/unpack, conditioning_adapter, fsdp_wrap_units, quant_filters, flops_per_sample, capabilities)
is the production one. The subclasses exist to carry test-only attributes and a separate registry name: the
``registered_tiny_models`` pytest fixture registers them as ``tiny-wan`` / ``tiny-qwen-image``.
"""

from __future__ import annotations

import torch
from diffusers import (  # noqa: F401  (re-exported for tests)
    QwenImageTransformer2DModel,
    WanTransformer3DModel,
)

from primus.backends.diffusion.diffusers.models.qwen_image.model import (
    PrimusQwenImageTransformer,
)
from primus.backends.diffusion.diffusers.models.wan.model import PrimusWanTransformer


class TinyWan(PrimusWanTransformer):
    """The REAL ``PrimusWanTransformer`` (all hooks inherited); built from ``WAN_CONFIG``. Only test-only
    attributes live here."""

    GRAD_FREE_PREFIXES = ()


class TinyQwenImage(PrimusQwenImageTransformer):
    """The REAL ``PrimusQwenImageTransformer`` (all hooks inherited); built from ``QWEN_CONFIG``. Only test-only
    attributes live here. Note the real class does not offer ``cp`` (see its capabilities comment)."""

    @property
    def GRAD_FREE_PREFIXES(self):
        """The last block's text stream is computed but its output is dropped by stock diffusers, so these
        parameters get no gradient (derived from ``num_layers``, not hard-coded). Equivalence tests must not treat
        that as a bug."""
        return self.grad_free_prefixes()


WAN_CONFIG = dict(
    patch_size=(1, 2, 2),
    num_attention_heads=2,
    attention_head_dim=16,
    in_channels=4,
    out_channels=4,
    text_dim=24,
    freq_dim=16,
    ffn_dim=48,
    num_layers=2,
)
QWEN_CONFIG = dict(
    patch_size=2,
    in_channels=16,
    out_channels=4,
    num_layers=2,
    attention_head_dim=16,
    num_attention_heads=2,
    joint_attention_dim=24,
    axes_dims_rope=(4, 6, 6),
)

#: Tiny Flux: hidden 32 (2 heads x 16), axes_dim 4+6+6 = 16, 1 double + 1 single block. The model class itself is
#: ``PrimusFluxTransformer`` (``diffusers/models/flux``), so tests build it from this config.
FLUX_CONFIG = dict(
    in_channels=16,
    num_layers=1,
    num_single_layers=1,
    attention_head_dim=16,
    num_attention_heads=2,
    joint_attention_dim=32,
    pooled_projection_dim=16,
    axes_dims_rope=(4, 6, 6),
    guidance_embeds=False,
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
    cond = {"encoder_hidden_states": torch.randn(batch_size, 5, WAN_CONFIG["text_dim"], generator=g)}
    return latents, timestep, cond


def qwen_batch(batch_size: int = 2, seed: int = 0):
    """``(latents [B,16,16], timestep [B], conditioning)`` for ``TinyQwenImage.predict``
    (a 4x4 patch grid of 2x2 patches, packed to 16 tokens of 16 channels)."""
    g = torch.Generator().manual_seed(seed)
    latents = torch.randn(batch_size, 16, 16, generator=g)
    timestep = torch.rand(batch_size, generator=g)
    cond = {
        "encoder_hidden_states": torch.randn(batch_size, 6, QWEN_CONFIG["joint_attention_dim"], generator=g),
        "encoder_hidden_states_mask": torch.ones(batch_size, 6, dtype=torch.long),
        "img_shapes": [(1, 4, 4)] * batch_size,
    }
    return latents, timestep, cond


def flux_batch(batch_size: int = 2, seed: int = 0, dtype=torch.float32):
    """``(latents [B,16,16], timestep [B] in [0,1], conditioning)`` for ``PrimusFluxTransformer.predict`` built from
    ``FLUX_CONFIG`` (a 4x4 token grid, 6 text tokens, pooled CLIP-style vector)."""
    g = torch.Generator().manual_seed(seed)
    latents = torch.randn(batch_size, 16, 16, generator=g).to(dtype)
    timestep = torch.rand(batch_size, generator=g).to(dtype)
    cond = {
        "encoder_hidden_states": torch.randn(batch_size, 6, 32, generator=g).to(dtype),
        "pooled_projections": torch.randn(batch_size, 16, generator=g).to(dtype),
    }
    return latents, timestep, cond
