###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Mochi-1 on the diffusers path: a subclass of ``MochiTransformer3DModel`` with the Primus hooks.

Parameter names and forward math are the stock diffusers ones, so a checkpoint saved by this path loads in stock
diffusers.

**Timestep and output sign.** The stock transformer is trained and sampled with the reversed convention: it takes
``1000 * (1 - sigma)`` (``sigma = 1`` is noise) and predicts ``x0 - noise``. The contract of this path is ``sigma`` in
``[0, 1]`` and a ``noise - x0`` velocity, so ``predict`` feeds ``1000 * (1 - sigma)`` and returns the negated output.
At equal sigma the per-sample loss of the generic flow-matching objective is then the native Mochi loss
(``mse(out, x0 - noise)``); the native port draws sigma from a shifted logit-normal, which this path does not by default.
The timestep is passed in float32 (the pipeline rounds it to the latent dtype).

Latents are ``[B, 12, F, H, W]`` and are used unpacked. Mochi has no stock ``_cp_plan``, so ``cp`` is not declared in v1.
Normalizing a raw VAE posterior is ``(x - mean) * scaling_factor / std``, as the pipeline's decode step inverts it
(``x * std / scaling_factor + mean``); ``vae_scaling_factor`` is read from ``vae/config.json`` next to the transformer
in a pipeline directory (``load``) and is 1.0 otherwise (a bare transformer directory, random init, a missing file).

**FP8 is not declared.** The block-linear swap (``quant_filters``) is CPU-tested with a fake backend only, so ``fp8`` is
left out of ``capabilities`` until a gradient check against the real Primus-Turbo FP8 linear passes; a ``linear: fp8`` or
``attention.backend: fp8`` request fails at config validation. Attention could not run FP8 anyway:
``MochiAttnProcessor2_0`` calls ``F.scaled_dot_product_attention`` directly and has no ``_attention_backend``, so
diffusers' ``set_attention_backend`` would silently change nothing. ``set_attention_backend`` therefore raises for every
backend but ``native`` (a Turbo attention request then fails at setup).

**Zero gradients.** The last block drops its text output (``context_pre_only``), so the text query of its attention
(``attn1.add_q_proj``, ``attn1.norm_added_q``) gets a gradient of exactly zero. :meth:`grad_zero_prefixes` declares
those two parameters; there is nothing to declare as gradient-free.

**Attention backend default.** The class sets ``attention_dispatch = False``, so with ``primus_diffusion_attention.backend``
unset the run records ``sdpa`` for Mochi (``attention.turbo.configured_backend(model)``), whatever the default backend of
the other models is. An explicit ``backend: flash`` or ``fp8`` is not silenced: it fails at setup in
``set_attention_backend`` above.
"""

from __future__ import annotations

import torch
from diffusers import AutoencoderKLMochi, MochiTransformer3DModel

from primus.backends.diffusion.diffusers.interface import (
    Capabilities,
    PrimusDiffusionModel,
    QuantFilters,
)
from primus.backends.diffusion.diffusers.metrics import flops as flops_lib
from primus.backends.diffusion.diffusers.models._loading import load_pretrained_strict
from primus.backends.diffusion.diffusers.models._subfolder import resolve_subfolder
from primus.backends.diffusion.diffusers.models.mochi.conditioning import (
    MochiConditioningAdapter,
)
from primus.backends.diffusion.diffusers.registry import register_model

#: Scale between the contract's sigma in [0, 1] and the stock model's timestep input.
NUM_TRAIN_TIMESTEPS = 1000

# Channel-wise mean and std of the Mochi VAE posterior (the statistics of the Mochi VAE config and of the native
# Mochi implementation), applied as ``(x - mean) / std`` to reach model space.
LATENTS_MEAN = [-0.06730895953510081, -0.038011381506090416, -0.07477820912866141, -0.05565264470995561,
                0.012767231469026969, -0.04703542746246419, 0.043896967884726704, -0.09346305707025976,
                -0.09918314763016893, -0.008729793427399178, -0.011931556316503654, -0.0321993391887285]  # fmt: skip
LATENTS_STD = [0.9263795028493863, 0.9248894543193766, 0.9393059390890617, 0.959253732819592,
               0.8244560132752793, 0.917259975397747, 0.9294154431013696, 1.3720942357788521,
               0.881393668867029, 0.9168315692124348, 0.9185249279345552, 0.9274757570805041]  # fmt: skip


def read_vae_scaling_factor(path, subfolder) -> float:
    """``scaling_factor`` of the VAE next to the transformer (``<path>/vae/config.json``, local or hub); 1.0 (the
    diffusers default) for a bare transformer directory or when the pipeline has no readable VAE config."""
    if subfolder != "transformer":
        return 1.0
    try:
        config = AutoencoderKLMochi.load_config(path, subfolder="vae")
    except OSError:  # EnvironmentError: no vae/config.json, or the repo is unreachable
        return 1.0
    return float(config.get("scaling_factor", 1.0))


def _stats(channels: int, like: torch.Tensor):
    if channels != len(LATENTS_MEAN):
        raise ValueError(f"no latent statistics for {channels}-channel latents (the Mochi VAE has 12)")
    shape = (1, -1, 1, 1, 1)
    mean = torch.tensor(LATENTS_MEAN, device=like.device, dtype=torch.float32).view(shape)
    std = torch.tensor(LATENTS_STD, device=like.device, dtype=torch.float32).view(shape)
    return mean, std


@register_model(MochiTransformer3DModel, name="mochi")
class PrimusMochiTransformer(PrimusDiffusionModel, MochiTransformer3DModel):
    INTERFACE_VERSION = 1
    # Declare only what is tested. No ``cp``: the stock class has no ``_cp_plan`` (forward hooks would be needed).
    # ``lora``: PEFT on the diffusers linears (CPU-tested). ``fp8`` is not declared: the block-linear swap
    # (``quant_filters``) is CPU-tested with a fake backend only, no gradient check against the real Primus-Turbo FP8
    # linear has been run, and attention could not run FP8 anyway (see ``set_attention_backend``).
    capabilities = Capabilities(
        lora=True,
    )
    # No ``primus_diffusion_validation.decode`` family: ``wan`` loads ``WanPipeline`` and its 16-channel VAE, Mochi-1's
    # latents have 12 channels and its own VAE.
    validation_decode_families = ()
    # The attention processor calls torch SDPA directly: with the backend key unset the run uses sdpa.
    attention_dispatch = False
    # ``scaling_factor`` of the VAE config; set by ``load`` from a pipeline directory.
    vae_scaling_factor = 1.0

    def set_attention_backend(self, backend: str) -> None:
        """Refuse any attention backend but the native SDPA: the Mochi processor does not dispatch on a backend, so
        accepting one (Turbo, FP8, flash) would report it while running BF16 SDPA."""
        if str(backend).lower() != "native":
            raise ValueError(
                f"Mochi-1 cannot use the attention backend {backend!r}: its attention processor calls "
                "torch scaled_dot_product_attention directly and ignores backend selection, so the request would "
                "silently do nothing. Set primus_diffusion_attention.backend to sdpa (or leave it unset)."
            )
        super().set_attention_backend(backend)

    def predict(self, latents, timestep, conditioning, guidance=None):
        """``latents`` ``[B, C, F, H, W]``; ``timestep`` ``[B]`` in [0, 1] (1 = noise); returns ``noise - x0``."""
        out = self(
            hidden_states=latents,
            encoder_hidden_states=conditioning["encoder_hidden_states"],
            timestep=(1.0 - timestep.float()) * NUM_TRAIN_TIMESTEPS,
            encoder_attention_mask=conditioning["encoder_attention_mask"],
            return_dict=False,
        )[0]
        return -out

    # ---- latents ---------------------------------------------------------------------------------
    def normalize_latents(self, latents):
        """Raw VAE posterior ``[B, 12, F, H, W]`` -> ``(x - mean) * scaling_factor / std`` per channel."""
        mean, std = _stats(latents.shape[1], latents)
        return ((latents.float() - mean) * self.vae_scaling_factor / std).to(latents.dtype)

    def denormalize_latents(self, latents):
        mean, std = _stats(latents.shape[1], latents)
        return (latents.float() * std / self.vae_scaling_factor + mean).to(latents.dtype)

    def conditioning_adapter(self, normalize_latents: bool = False) -> MochiConditioningAdapter:
        """Encoded datasets hold model-space latents; ``normalize_latents=True`` for a raw-posterior dataset."""
        c = self.config
        return MochiConditioningAdapter(
            c.in_channels, c.text_embed_dim, self.normalize_latents if normalize_latents else None
        )

    # ---- hooks -----------------------------------------------------------------------------------
    def fsdp_wrap_units(self):
        return list(self.transformer_blocks)

    def grad_zero_prefixes(self):
        """Modules of the last block that are in the graph but get a gradient of exactly zero by construction (a
        zero tensor, not ``None``). The last block is built with ``context_pre_only=True``: its text output is dropped,
        so the joint attention gives the text query a zero gradient, which flows back through ``add_q_proj`` and
        ``norm_added_q``. Declared like ``PrimusQwenImageTransformer.grad_zero_prefixes``; unlike it, Mochi-1 has no
        parameter without a gradient (the pre-only block has no ``to_add_out`` or ``ff_context``), so there is no
        ``grad_free_prefixes``. These modules still run their backward, so the FLOPs count keeps them."""
        last = f"transformer_blocks.{self.config.num_layers - 1}.attn1"
        return (f"{last}.add_q_proj", f"{last}.norm_added_q")

    def quant_filters(self) -> QuantFilters:
        # block linears only; the modulation linears (``norm1.linear``, ``norm1_context.linear``) and norms stay high precision
        return QuantFilters(include=("transformer_blocks.*",), exclude=("*norm*",))

    def flops_per_sample(self, latents, conditioning):
        """Training FLOPs of one sample (analytic, conventions as ``PrimusQwenImageTransformer``): linears 3x forward
        (image tokens ``N = F * H/p * W/p`` for the image stream and the patch-embedding convolution, text length ``L``
        for the text stream, 1 for modulation), plus 3x one joint attention per block over ``N + L`` tokens. Not
        counted: the text pooler's attention matmuls, activation-checkpoint recompute."""
        c = self.config
        _, _, frames, height, width = latents.shape
        img = frames * (height // c.patch_size) * (width // c.patch_size)
        txt = conditioning["encoder_hidden_states"].shape[1]
        rules = [  # first match wins; unlisted linears see the image tokens
            ("time_embed.timestep_embedder.*", 1),
            # the pooler's query is one pooled token: only to_kv sees the text, to_q / to_out run once
            ("time_embed.pooler.to_kv", txt),
            ("time_embed.pooler.*", 1),
            ("time_embed.caption_proj", txt),
            ("transformer_blocks.*.norm1.*", 1),  # modulation: one position per sample
            ("transformer_blocks.*.norm1_context.*", 1),
            ("transformer_blocks.*.attn1.add_*", txt),  # the text stream
            ("transformer_blocks.*.attn1.to_add_out", txt),
            ("transformer_blocks.*.ff_context.*", txt),
            ("norm_out.*", 1),
        ]
        layers = flops_lib.matmul_flops(self, rules, default_tokens=img, training=True)
        joint = flops_lib.attention_flops(img + txt, img + txt, c.num_attention_heads, c.attention_head_dim)
        return layers + flops_lib.training_flops(c.num_layers * joint)

    # ---- construction ----------------------------------------------------------------------------
    @classmethod
    def load(cls, config, torch_dtype=None) -> "PrimusMochiTransformer":
        """Build the model from ``model.config``: ``load_from_pretrained_path`` (diffusers-format directory or hub id;
        ``subfolder`` as :func:`resolve_subfolder`; a checkpoint whose keys differ from the model's, missing or unexpected,
        is refused, see :func:`load_pretrained_strict`), or ``arch`` (a mapping of diffusers constructor arguments; ``{}``
        is the stock Mochi-1 shape) for a random-init model with an optional ``seed``."""
        path = config.get("load_from_pretrained_path")
        if path:
            given = [k for k in ("arch", "seed") if k in config]
            if given:
                raise ValueError(
                    f"model.config {given} apply to random init, but load_from_pretrained_path is set: remove them"
                )
            subfolder = resolve_subfolder(path, config.get("subfolder"))
            kwargs = {"torch_dtype": torch_dtype} if torch_dtype is not None else {}
            model = load_pretrained_strict(cls, path, subfolder=subfolder, **kwargs)
            model.vae_scaling_factor = read_vae_scaling_factor(path, subfolder)
            return model
        if "arch" not in config:
            raise ValueError(
                "model.config needs load_from_pretrained_path, or `arch` for a random-init model"
            )
        seed = config.get("seed")
        with torch.random.fork_rng(devices=[]):
            if seed is not None:
                torch.manual_seed(int(seed))
            model = cls(**dict(config["arch"] or {}))
        return model.to(torch_dtype) if torch_dtype is not None else model
