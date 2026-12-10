###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Nucleus-Image (the diffusers MoE class) on the diffusers path, the model of expert parallelism (``distributed/ep.py``).

A subclass of ``NucleusMoEImageTransformer2DModel`` with the Primus hooks; the diffusers forward is untouched. ``predict``
takes the contract's ``timestep`` in ``[0, 1]``, which is what the diffusers Nucleus pipeline feeds the transformer (the
timestep embedder scales by 1000 itself). Latents are packed 2x2 into tokens as the pipeline does; the adapter is
Qwen-Image's (same VAE layout) with the flat ``img_shapes`` the Nucleus pipeline uses.

**Random init and expert init.** ``load`` builds a reduced model from ``model.config.arch`` (constructor overrides) with a
required ``seed`` (every rank draws the same weights), or loads a diffusers-format checkpoint. diffusers creates the packed
expert weights (``SwiGLUExperts.gate_up_proj`` / ``down_proj``) with ``torch.empty`` and never initialises them, so a random
init model would hold garbage that differs per rank; ``init_experts`` draws them from ``N(0, 0.02)`` under the seed.

No weights, no licence question: the reduced configs here are random-init. ``flops_per_sample`` is not defined.
"""

from __future__ import annotations

import torch
from diffusers import NucleusMoEImageTransformer2DModel
from diffusers.models.transformers.transformer_nucleusmoe_image import (
    NucleusMoELayer,
    SwiGLUExperts,
)

from primus.backends.diffusion.diffusers.interface import (
    Capabilities,
    PrimusDiffusionModel,
)
from primus.backends.diffusion.diffusers.models._subfolder import resolve_subfolder
from primus.backends.diffusion.diffusers.models.qwen_image.conditioning import (
    QwenImageConditioningAdapter,
)
from primus.backends.diffusion.diffusers.registry import register_model

EXPERT_INIT_STD = 0.02


class NucleusConditioningAdapter(QwenImageConditioningAdapter):
    """Qwen-Image's adapter with the flat ``img_shapes`` ``[(1, H/2, W/2)] * B`` of the Nucleus pipeline."""

    def adapt(self, batch):
        latents, cond = super().adapt(batch)
        cond["img_shapes"] = [shape[0] for shape in cond["img_shapes"]]
        return latents, cond


@register_model(NucleusMoEImageTransformer2DModel, name="nucleus_moe")
class PrimusNucleusMoEImageTransformer(PrimusDiffusionModel, NucleusMoEImageTransformer2DModel):
    INTERFACE_VERSION = 1
    capabilities = Capabilities(ep=True)

    def predict(self, latents, timestep, conditioning, guidance=None):
        """``latents`` packed ``[B, N, 4*C]``; ``timestep`` ``[B]`` in [0, 1]; ``conditioning`` from the adapter."""
        return self(
            hidden_states=latents,
            timestep=timestep,
            encoder_hidden_states=conditioning["encoder_hidden_states"],
            encoder_hidden_states_mask=conditioning.get("encoder_hidden_states_mask"),
            img_shapes=conditioning["img_shapes"],
            return_dict=False,
        )[0]

    # ---- latents ---------------------------------------------------------------------------------
    def pack_latents(self, latents):
        """``[B, C, 1, H, W]`` -> ``[B, (H/2)*(W/2), 4*C]`` (the pipeline's ``_pack_latents``)."""
        bsz, ch, _, height, width = latents.shape
        if height % 2 or width % 2:
            raise ValueError(f"latent height and width must be even to pack, got {height}x{width}")
        x = latents.reshape(bsz, ch, height // 2, 2, width // 2, 2).permute(0, 2, 4, 1, 3, 5)
        return x.reshape(bsz, (height // 2) * (width // 2), ch * 4)

    def unpack_latents(self, latents, conditioning):
        """Inverse of :meth:`pack_latents`; the grid comes from ``conditioning["img_shapes"]``."""
        bsz, _, packed = latents.shape
        _, h2, w2 = conditioning["img_shapes"][0]
        x = latents.reshape(bsz, h2, w2, packed // 4, 2, 2).permute(0, 3, 1, 4, 2, 5)
        return x.reshape(bsz, packed // 4, 1, h2 * 2, w2 * 2)

    def conditioning_adapter(self, normalize_latents: bool = False) -> NucleusConditioningAdapter:
        """Encoded datasets hold model-space latents (no normalisation statistics are known for this model)."""
        if normalize_latents:
            raise ValueError("Nucleus-Image has no latent normalisation statistics on this path")
        return NucleusConditioningAdapter(pack_fn=self.pack_latents, text_dim=self.config.joint_attention_dim)

    # ---- hooks -----------------------------------------------------------------------------------
    def fsdp_wrap_units(self):
        return list(self.transformer_blocks)

    def ep_plan(self):
        """The MoE layers (``img_mlp`` of every block the dense/MoE strategy made a MoE block), found by type so an
        activation-checkpoint wrapper around a block does not hide them."""
        return [m for m in self.modules() if isinstance(m, NucleusMoELayer)]

    def init_experts(self, seed=None) -> None:
        """Draw every packed expert weight from ``N(0, 0.02)`` (diffusers leaves them as ``torch.empty``). ``seed`` seeds the
        CPU generator first (``None``: the current state); call before any expert-parallel sharding."""
        if seed is not None:
            torch.manual_seed(int(seed))
        with torch.no_grad():
            for module in self.modules():
                if isinstance(module, SwiGLUExperts):
                    for param in (module.gate_up_proj, module.down_proj):
                        param.normal_(0.0, EXPERT_INIT_STD)

    @classmethod
    def load(cls, config, torch_dtype=None) -> "PrimusNucleusMoEImageTransformer":
        """Build the model from ``model.config``.

        * ``load_from_pretrained_path`` set: ``from_pretrained`` on a diffusers-format directory or hub id (``arch`` and
          ``seed`` are rejected: the weights come from the checkpoint).
        * otherwise a random-init model: ``arch`` (diffusers constructor overrides; the stock defaults are the 24-layer,
          128-expert model) and ``seed`` (required: every rank must draw the same weights, the experts included).
        """
        path = config.get("load_from_pretrained_path")
        if path:
            given = [k for k in ("arch", "seed") if k in config]
            if given:
                raise ValueError(
                    f"model.config {given} apply to random init, but load_from_pretrained_path is set: remove them"
                )
            subfolder = resolve_subfolder(path, config.get("subfolder"))
            kwargs = {"torch_dtype": torch_dtype} if torch_dtype is not None else {}
            return cls.from_pretrained(path, subfolder=subfolder, **kwargs)
        seed = config.get("seed")
        if seed is None:
            raise ValueError(
                "model.config.seed is required for a random-init Nucleus-Image model (every rank must draw the same "
                "weights, the experts included)"
            )
        torch.manual_seed(int(seed))
        model = cls(**dict(config.get("arch") or {}))
        if model.proj_out.out_features != model.img_in.in_features:
            raise ValueError(
                f"model.config.arch: the prediction is {model.proj_out.out_features} wide per token "
                f"(patch_size^2 x out_channels = {model.config.patch_size}^2 x {model.out_channels}) but the packed latents "
                f"are in_channels = {model.img_in.in_features}: the flow-matching target would not match (set out_channels "
                f"to in_channels / patch_size^2 = {model.img_in.in_features // model.config.patch_size ** 2})"
            )
        model.init_experts()
        if torch_dtype is not None:
            model = model.to(torch_dtype)
        return model
