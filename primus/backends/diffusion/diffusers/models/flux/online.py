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
``encode_flux(prompts) -> (t5, pooled)``.

Prompt dropout (``primus_diffusion_data.prompt_dropout`` > 0) is the one of ``flux_precomputed``: a sample's T5 and CLIP
encodings are replaced by the empty-prompt encodings (``empty_encodings_path``: ``t5_empty.npy``, ``clip_empty.npy``) with
that probability, and the draws of a batch come from a generator seeded by ``(training.seed, dp_rank, epoch, step)``
(``flux.data.dropout_mask``), so a resumed run drops the same samples. The seed and the rate are part of the resume
fingerprint; a run without dropout keeps its old fingerprint. The encoders still run on every sample of the batch (the
dropped rows are replaced after the encode), and a dropped sample keeps its image and its latents.
"""

from __future__ import annotations

from typing import Any, List, Mapping, Optional, Tuple

import numpy as np
import torch

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.data.config import SECTION, DataConfig
from primus.backends.diffusion.diffusers.data.encoders import build_parts
from primus.backends.diffusion.diffusers.data.online import OnlineEncodingSource
from primus.backends.diffusion.diffusers.data.register import _adapter
from primus.backends.diffusion.diffusers.data.source import fingerprint_of
from primus.backends.diffusion.diffusers.models.flux.data import (
    _Rows,
    _TaggingPlan,
    dropout_mask,
    load_empty_encodings,
)
from primus.backends.diffusion.diffusers.trainer.data_source import (
    dp_slice,
    register_data_source,
)


class FluxOnlineSource(OnlineEncodingSource):
    """``dropout`` / ``empty_encodings`` / ``dropout_seed``: see the module docstring (``empty_encodings`` is
    ``(t5_empty, clip_empty)``, as ``load_empty_encodings`` returns them)."""

    def __init__(
        self,
        *args: Any,
        dropout: float = 0.0,
        empty_encodings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        dropout_seed: int = 0,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        if dropout > 0 and empty_encodings is None:
            raise ValueError(
                "prompt dropout needs the empty encodings (primus_diffusion_data.empty_encodings_path)"
            )
        self.dropout, self.empty, self.dropout_seed = dropout, empty_encodings, int(dropout_seed)
        if dropout > 0:
            self.plan = _TaggingPlan(self.plan)  # every batch carries the (epoch, step) that seeds its draws
            self.fingerprint = fingerprint_of(
                np.zeros(0),
                extra=repr((self.fingerprint, "flux_online_prompt_dropout", dropout, self.dropout_seed)),
            )

    def _drop_prompts(self, t5: torch.Tensor, clip: torch.Tensor, indices: List[int]):
        """The T5 and CLIP encodings with the dropped samples' rows replaced by the empty-prompt ones."""
        for name, empty, got in (("t5", self.empty[0], t5), ("clip", self.empty[1], clip)):
            if tuple(empty.shape) != tuple(got.shape[1:]):
                raise ValueError(
                    f"prompt dropout: the empty encoding for {name} is {tuple(empty.shape)}, the samples are "
                    f"{tuple(got.shape[1:])}: regenerate the empty encodings to match"
                )
        rows = indices if isinstance(indices, _Rows) else _Rows(indices)
        drop = dropout_mask(self.dropout_seed, self.dp_rank, rows.epoch, rows.step, len(rows), self.dropout)

        def replace(got: torch.Tensor, empty: torch.Tensor) -> torch.Tensor:
            mask = drop.to(got.device).view(-1, *([1] * (got.ndim - 1)))
            return torch.where(
                mask, empty.to(device=got.device, dtype=got.dtype), got
            )  # no host read of the mask

        return replace(t5, self.empty[0]), replace(clip, self.empty[1])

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
        if self.dropout > 0:
            t5, clip = self._drop_prompts(t5, clip, indices)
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
    if not 0.0 <= dropout < 1.0:
        raise ValueError(f"{SECTION}.prompt_dropout must be in [0, 1), got {dropout}")
    empty = None
    if dropout > 0:
        empty_path = options.get(f"{SECTION}.empty_encodings_path")
        if not empty_path:
            raise ValueError(f"{SECTION}.prompt_dropout > 0 needs {SECTION}.empty_encodings_path")
        empty = load_empty_encodings(empty_path)
    device = config.get("device")  # the trainer's device (a gloo run on a GPU node is on the CPU)
    if device is None:
        device = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
    dp_rank, dp_size = dp_slice(config)
    reader, vae, text_encoder = build_parts(cfg, config, device, route="flux")
    return FluxOnlineSource(
        reader,
        vae,
        text_encoder,
        cfg,
        dp_rank,
        dp_size,
        adapter=_adapter(model, cfg),
        device=device,
        dropout=dropout,
        empty_encodings=empty,
        dropout_seed=int(
            config.get("training_seed", 0)
        ),  # the trainer passes training.seed next to dp_rank / dp_size
    )


register_data_source("flux_online", build_flux_online)
