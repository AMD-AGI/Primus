###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Flux conditioning: precomputed T5 / CLIP encodings and the VAE posterior -> ``(latents, conditioning)``.

The raw batch (from the ``flux_precomputed`` source, see ``data.py``) holds ``t5_encodings`` ``[B, L, 4096]``,
``clip_encodings`` ``[B, 768]``, and the posterior ``mean`` / ``logvar`` ``[B, 16, H, W]``.

* ``conditioning``: ``encoder_hidden_states`` (T5) and ``pooled_projections`` (CLIP), the keys ``predict`` reads.
* ``latents``: the **posterior mean** in model space and packed, ``pack(normalize(mean))`` ``[B, (H/2)*(W/2), 64]``.
  It is a deterministic stand-in for objectives and evaluations that do not sample. Native trains on a *sample*
  ``mean + exp(0.5 * logvar) * eps`` (fresh noise every step), so a Flux objective that follows native takes
  ``mean`` / ``logvar`` from the batch (the source keeps them there, untouched, next to ``latents``) and draws
  ``eps`` itself, with its own generator.
"""

from __future__ import annotations

from typing import Any, Mapping

from primus.backends.diffusion.diffusers.interface import ConditioningAdapter


class FluxConditioningAdapter(ConditioningAdapter):
    def __init__(self, normalize_fn, pack_fn, text_dim: int = 4096, pooled_dim: int = 768):
        self.normalize_fn, self.pack_fn = (
            normalize_fn,
            pack_fn,
        )  # the model's normalize_latents / pack_latents
        self.text_dim, self.pooled_dim = text_dim, pooled_dim

    def adapt(self, batch: Mapping[str, Any]):
        t5, clip = batch["t5_encodings"], batch["clip_encodings"]
        if t5.ndim != 3 or t5.shape[-1] != self.text_dim:
            raise ValueError(f"t5_encodings must be [B, L, {self.text_dim}], got {tuple(t5.shape)}")
        if clip.ndim != 2 or clip.shape[-1] != self.pooled_dim:
            raise ValueError(f"clip_encodings must be [B, {self.pooled_dim}], got {tuple(clip.shape)}")
        latents = self.pack_fn(self.normalize_fn(batch["mean"]))
        return latents, {"encoder_hidden_states": t5, "pooled_projections": clip}
