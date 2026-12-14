###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``flux_online``: raw images encoded on the fly by frozen FLUX.1 encoders (T5-XXL, CLIP-L, the Flux VAE).

The machinery is the generic :class:`OnlineEncodingSource` (frozen roles, prefetch thread, own CUDA stream, exact resume);
only the batch contract differs: the ``flux_precomputed`` one, ``{requires_posterior_sampling, latents (packed normalized
mean), conditioning, mean, logvar}``, so the ``flux_mlperf`` objective is unchanged. The encoders are the in-tree
``primus_diffusion_data.online: {route: flux, ...}`` route (:mod:`..data.encoders`) or ``reader`` / ``vae`` /
``text_encoder`` callables; a VAE must offer ``posterior(pixels) -> (mean, logvar)`` and a text encoder
``encode_flux(prompts) -> (t5, pooled)``. ``primus_diffusion_data.prompt_dropout`` is not implemented here and is
refused when set (use ``flux_precomputed``).
"""

from __future__ import annotations

from typing import Any, List, Mapping, Optional

import torch

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.data.config import SECTION, DataConfig
from primus.backends.diffusion.diffusers.data.encoders import build_parts
from primus.backends.diffusion.diffusers.data.online import OnlineEncodingSource
from primus.backends.diffusion.diffusers.data.register import _adapter
from primus.backends.diffusion.diffusers.trainer.data_source import (
    dp_slice,
    register_data_source,
)


class FluxOnlineSource(OnlineEncodingSource):
    def _encode(
        self, pixels: torch.Tensor, prompts: List[str], indices: List[int], samples: list
    ) -> Mapping[str, Any]:
        if not (hasattr(self.vae, "posterior") and hasattr(self.text_encoder, "encode_flux")):
            raise ValueError(
                "flux_online needs a VAE with posterior(pixels) -> (mean, logvar) and a text encoder with "
                "encode_flux(prompts) -> (t5, pooled): use primus_diffusion_data.online.route: flux"
            )
        if pixels.ndim == 5:  # reader frames == 1: [B, 3, 1, H, W] -> [B, 3, H, W]
            pixels = pixels[:, :, 0]
        mean, logvar = self.vae.posterior(pixels)
        t5, clip = self.text_encoder.encode_flux(prompts)
        if self.device is not None:
            t5, clip = t5.to(self.device), clip.to(self.device)
        raw = {"t5_encodings": t5, "clip_encodings": clip, "mean": mean, "logvar": logvar}
        if self.adapter is not None:
            latents, conditioning = self.adapter.adapt(raw)
        else:
            latents, conditioning = mean, {"encoder_hidden_states": t5, "pooled_projections": clip}
        return {
            "requires_posterior_sampling": True,
            "latents": latents,
            "conditioning": conditioning,
            "mean": mean,
            "logvar": logvar,
        }


def build_flux_online(model: Any = None, config: Optional[Mapping[str, Any]] = None) -> FluxOnlineSource:
    config = config or {}
    cfg = DataConfig.from_options()
    dropout = options.number(f"{SECTION}.prompt_dropout", 0.0) or 0.0
    if dropout > 0:
        raise ValueError(
            f"{SECTION}.prompt_dropout is not supported by flux_online (it would be dropped silently): "
            "use flux_precomputed, or leave it unset"
        )
    device = config.get("device")  # the trainer's device (a gloo run on a GPU node is on the CPU)
    if device is None:
        device = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
    dp_rank, dp_size = dp_slice(config)
    reader, vae, text_encoder = build_parts(cfg, config, device, route="flux")
    return FluxOnlineSource(
        reader, vae, text_encoder, cfg, dp_rank, dp_size, adapter=_adapter(model, cfg), device=device
    )


register_data_source("flux_online", build_flux_online)
