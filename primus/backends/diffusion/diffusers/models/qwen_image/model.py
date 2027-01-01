###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Qwen-Image on the diffusers path: a subclass of ``QwenImageTransformer2DModel`` with the Primus hooks.

``predict`` takes the contract's ``timestep`` in ``[0, 1]``, which is what the diffusers Qwen-Image pipeline
feeds the transformer (it divides its 0..1000 scheduler timestep by 1000), so no scaling happens here.
Latents are packed 2x2 into tokens (``pack_latents``) and normalized per channel with the Qwen-Image VAE
statistics (``normalize_latents``), exactly as ``QwenImagePipeline`` does.

The timestep is cast to the activation dtype inside the stock forward, as in bf16 inference.
Only the plain text-to-image checkpoint is supported; Edit and Layered variants are rejected in ``load``.

Stock diffusers computes the last block's text stream but drops its output, so ``transformer_blocks[-1]``'s
``attn.to_add_out`` and ``txt_mlp`` get no gradient. That is expected, not a bug. The text query of that block's
attention (``attn.add_q_proj``, ``attn.norm_added_q``) is in the graph but gets a gradient of exactly zero, because the
dropped text rows carry no gradient: :meth:`grad_zero_prefixes` declares those.
"""

from __future__ import annotations

import torch
from diffusers import QwenImageTransformer2DModel

from primus.backends.diffusion.diffusers.interface import (
    Capabilities,
    PrimusDiffusionModel,
    QuantFilters,
)
from primus.backends.diffusion.diffusers.metrics import flops as flops_lib
from primus.backends.diffusion.diffusers.models._loading import load_pretrained_strict
from primus.backends.diffusion.diffusers.models._subfolder import resolve_subfolder
from primus.backends.diffusion.diffusers.models.qwen_image.conditioning import (
    QwenImageConditioningAdapter,
)
from primus.backends.diffusion.diffusers.registry import register_model

# Qwen-Image VAE (16 channels) latent statistics, from AutoencoderKLQwenImage's config.
LATENTS_MEAN = [-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
                0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921]  # fmt: skip
LATENTS_STD = [2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
               3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160]  # fmt: skip


def _stats(channels: int, like: torch.Tensor):
    if channels != len(LATENTS_MEAN):
        raise ValueError(f"no latent statistics for {channels}-channel latents (Qwen-Image VAE has 16)")
    shape = (1, -1, 1, 1, 1)
    mean = torch.tensor(LATENTS_MEAN, device=like.device, dtype=torch.float32).view(shape)
    std = torch.tensor(LATENTS_STD, device=like.device, dtype=torch.float32).view(shape)
    return mean, std


@register_model(QwenImageTransformer2DModel, name="qwen_image")
class PrimusQwenImageTransformer(PrimusDiffusionModel, QwenImageTransformer2DModel):
    INTERFACE_VERSION = 1
    # cp: diffusers' stock ``_cp_plan`` splits the packed image tokens and the text tokens evenly. The default
    # 1328x1328 (83x83 = 6889 packed tokens) does not divide, so the model refuses it with a readable error under CP
    # (image tokens are never padded). A prompt mask is accepted under Ulysses only (text padded to the CP degree with
    # mask zeros), and refused under ring; the adapter passes ``None`` for an all-ones
    # mask, and under Ulysses a text length that does not divide is then padded under a mask built in
    # ``_check_cp_inputs``.
    capabilities = Capabilities(
        cp=True,
        tp=True,
        fp8=True,
        lora=True,
        varlen=True,
    )
    # TP: no setup refusal. Fixed-length (all-ones mask) text reaches attention with ``attn_mask=None`` and runs the
    # head-sharded Turbo kernel; a real prompt mask runs torch SDPA on every peer, as without TP.
    # No ``primus_diffusion_validation.decode`` family: ``flux`` decodes FLUX.1's 16-channel VAE latents and ``wan`` the Wan
    # pipeline; Qwen-Image's packed latents need its own pipeline's decode, which this path does not wire. A ``decode``
    # request is refused at the start of the run (``ValidationSampler._check_decode``), not at the first sample.
    validation_decode_families = ()

    def predict(self, latents, timestep, conditioning, guidance=None):
        """``latents`` packed ``[B, N, 4*C]``; ``timestep`` ``[B]`` in [0, 1]; ``conditioning`` from the adapter.
        Only the plain text-to-image configuration is supported (see :meth:`load`)."""
        conditioning = self._check_cp_inputs(latents, conditioning)
        return self(
            hidden_states=latents,
            timestep=timestep,
            encoder_hidden_states=conditioning["encoder_hidden_states"],
            encoder_hidden_states_mask=conditioning.get("encoder_hidden_states_mask"),
            img_shapes=conditioning["img_shapes"],
            return_dict=False,
        )[0]

    def _check_cp_inputs(self, latents, conditioning):
        """Under CP: refuse what cannot split, and return the conditioning to run with.

        Ulysses (ring_degree 1) lets a prompt mask through: diffusers 0.43 all-gathers the per-rank KV mask over the
        Ulysses group, so the joint mask is right over the gathered sequence (CPU-checked in
        ``attention/test_cp_equivalence.py``). A masked call runs on torch SDPA whichever
        ``primus_diffusion_attention.backend`` is set (the Turbo kernels take no mask, so the override hands such a call
        to diffusers' native backend). Ring has no mask path and refuses it. With a mask, a text length that does not divide by the CP degree is zero-padded (mask zeros) to the next multiple, which leaves the attention result unchanged. Without a mask (the
        adapter drops an all-ones mask) a text length that does not divide is padded the same way, under a mask built here
        (ones over the prompt, zeros over the padding); a length that divides keeps the unmasked kernel."""
        from primus.backends.diffusion.diffusers.attention.cp import (
            ContextParallelUnsupported,
            active_cp_degree,
            active_ring_degree,
            require_even_split,
        )

        degree = active_cp_degree(self)
        if degree == 1:
            return conditioning
        mask = conditioning.get("encoder_hidden_states_mask")
        text = conditioning["encoder_hidden_states"]
        if mask is None and active_ring_degree(self) == 1 and text.shape[1] % degree:
            # every prompt of the batch has the same length and it does not split: pad it, and mask the padding
            mask = torch.ones(text.shape[:2], dtype=torch.long, device=text.device)
        if mask is not None:
            if active_ring_degree(self) > 1:
                raise ContextParallelUnsupported(
                    "Qwen-Image ring context parallelism has no masked attention path (diffusers' ring loop takes no "
                    "mask): pass no mask (an all-ones mask is dropped by the conditioning adapter), use Ulysses only "
                    "(ring_degree 1), or train without context parallelism"
                )
            pad = -text.shape[1] % degree
            if pad:
                text = torch.nn.functional.pad(text, (0, 0, 0, pad))
                mask = torch.nn.functional.pad(mask, (0, pad))
                conditioning = {
                    **conditioning,
                    "encoder_hidden_states": text,
                    "encoder_hidden_states_mask": mask,
                }
        require_even_split(self, image_tokens=latents.shape[1], text_tokens=text.shape[1])
        return conditioning

    # ---- latents ---------------------------------------------------------------------------------
    def normalize_latents(self, latents):
        """Raw VAE posterior ``[B, 16, F, H, W]`` -> ``(x - mean) / std`` per channel."""
        mean, std = _stats(latents.shape[1], latents)
        return ((latents.float() - mean) / std).to(latents.dtype)

    def denormalize_latents(self, latents):
        mean, std = _stats(latents.shape[1], latents)
        return (latents.float() * std + mean).to(latents.dtype)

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
        shape = conditioning["img_shapes"][0]
        _, h2, w2 = shape[0] if isinstance(shape[0], (tuple, list)) else shape  # nested or flat form
        x = latents.reshape(bsz, h2, w2, packed // 4, 2, 2).permute(0, 3, 1, 4, 2, 5)
        return x.reshape(bsz, packed // 4, 1, h2 * 2, w2 * 2)

    # ---- hooks -----------------------------------------------------------------------------------
    def fsdp_wrap_units(self):
        return list(self.transformer_blocks)

    def tp_plan(self):
        """the diffusers 0.43.0 ``_tp_plan`` read as data (``read_diffusers_tp_plan``): both streams' attention
        (``to_q/k/v``, ``add_q/k/v_proj`` column-parallel, ``to_out.0`` / ``to_add_out`` row-parallel) and both FFNs.
        AdaLN modulation (``img_mod`` / ``txt_mod``), the embedders and ``proj_out`` stay replicated. See
        :meth:`tp_head_plan` for the per-head QK norms."""
        from primus.backends.diffusion.diffusers.distributed.tp_packed import (
            read_diffusers_tp_plan,
        )

        return read_diffusers_tp_plan(self)[0]

    def tp_head_plan(self):
        """Head-sharded attention. The QK norms are per head (``RMSNorm(head_dim)``, replicated weight): each rank
        applies them to its own heads, so their weight gradients are partial sums over ``tp`` (summed by
        ``sync_tp_replicated_grads``, not averaged). ``attn.heads`` stays the full count: the stock processor derives
        ``head_dim = inner_dim // attn.heads`` and unflattens the local projection with it."""
        from primus.backends.diffusion.diffusers.interface import TpHeadPlan

        attention = [f"transformer_blocks.{i}.attn" for i in range(len(self.transformer_blocks))]
        norms = [
            f"{a}.{leaf}" for a in attention for leaf in ("norm_q", "norm_k", "norm_added_q", "norm_added_k")
        ]
        return TpHeadPlan(
            heads=self.config.num_attention_heads,
            attention=attention,
            rewrite_heads=False,
            partial_grad_norms=norms,
        )

    def grad_free_prefixes(self):
        """Modules of the last block whose output stock diffusers drops: no gradient reaches them."""
        last = f"transformer_blocks.{self.config.num_layers - 1}"
        return (f"{last}.attn.to_add_out", f"{last}.txt_mlp")

    def grad_zero_prefixes(self):
        """Modules of the last block that are in the graph but get a gradient of exactly zero by construction (a
        zero tensor, not ``None``): the joint attention drops the text output rows, so the text query's gradient is
        zero and flows back through ``add_q_proj`` and ``norm_added_q``. Declared apart from
        :meth:`grad_free_prefixes` because these modules still run their backward (the FLOPs count keeps them at 3x)
        and sit in the graph (DDP needs no ``find_unused_parameters`` for them)."""
        last = f"transformer_blocks.{self.config.num_layers - 1}"
        return (f"{last}.attn.add_q_proj", f"{last}.attn.norm_added_q")

    def _flops_rules(self, latents, conditioning, txt=None):
        img = latents.shape[1]
        txt = conditioning["encoder_hidden_states"].shape[1] if txt is None else txt
        rules = [  # first match wins; unlisted linears see the image tokens
            ("time_text_embed", 1),
            ("txt_in", txt),
            ("transformer_blocks.*.img_mod", 1),  # modulation: one position per sample
            ("transformer_blocks.*.txt_mod", 1),
            ("transformer_blocks.*.attn.add_*", txt),  # the text stream
            ("transformer_blocks.*.attn.to_add_out", txt),
            ("transformer_blocks.*.txt_mlp", txt),
            ("norm_out", 1),
        ]
        return rules, img, txt

    def flops_per_sample(self, latents, conditioning):
        """Training FLOPs of one sample, for MFU (analytic; conventions as ``PrimusFluxTransformer``).

        * Linear layers: 2*in*out per position, 3x for training (forward + backward), 2x for a frozen weight.
          Positions: the packed image tokens ``N`` for the image stream (``img_in``, ``img_mlp``, ``attn.to_q/k/v``,
          ``to_out``, ``proj_out``), the text length ``L`` for the text stream (``txt_in``, ``txt_mlp``,
          ``attn.add_*``, ``to_add_out``), 1 for the timestep embedder and the modulation linears. LoRA adapters
          follow the layer they wrap.
        * Attention matmuls: one joint attention per block over ``N + L`` tokens (``4*(N+L)^2*heads*head_dim``), 3x for
          training. Full attention, no softmax/RoPE. The text is at its padded length (the mask does not shrink the
          work), except with packed text (``primus_diffusion_varlen``): then every text position (``L`` above and
          in the joint attention) is each sample's real length (the ``text_packing`` of the conditioning), the mean
          over the batch: what the samples cost run alone, not the padded rows.
        * The last block's ``attn.to_add_out`` and ``txt_mlp`` run forward but their output is dropped by stock
          diffusers (see the module docstring): no backward reaches them, so they are counted at 1x.
        * Not counted: activation-checkpoint recompute. The activation gradient of the first layers (``img_in``,
          ``txt_in``, timestep embedder: their inputs are data) is counted as if it ran (see ``matmul_flops``).
        """
        padded = conditioning["encoder_hidden_states"].shape[1]
        return flops_lib.per_sample_over_text_rows(
            lambda txt: self._flops_at(latents, conditioning, txt), conditioning, padded
        )

    def _flops_at(self, latents, conditioning, txt):
        """:meth:`flops_per_sample` of one sample whose text has ``txt`` positions."""
        rules, img, txt = self._flops_rules(latents, conditioning, txt)
        c = self.config
        layers = flops_lib.matmul_flops(
            self, rules, default_tokens=img, training=True, forward_only=self.grad_free_prefixes()
        )
        joint = flops_lib.attention_flops(img + txt, img + txt, c.num_attention_heads, c.attention_head_dim)
        return layers + flops_lib.training_flops(c.num_layers * joint)

    def quant_filters(self) -> QuantFilters:
        # block linears only; modulation (img_mod/txt_mod) and norms stay in high precision
        return QuantFilters(include=("transformer_blocks.*",), exclude=("*norm*", "*_mod*"))

    def conditioning_adapter(self, normalize_latents: bool = False) -> QwenImageConditioningAdapter:
        """Encoded datasets hold model-space latents; ``normalize_latents=True`` for a raw-posterior dataset."""
        return QwenImageConditioningAdapter(
            pack_fn=self.pack_latents,
            text_dim=self.config.joint_attention_dim,
            normalize_fn=self.normalize_latents if normalize_latents else None,
        )

    @classmethod
    def load(cls, config, torch_dtype=None) -> "PrimusQwenImageTransformer":
        """``from_pretrained`` on a diffusers-format directory or hub id; ``subfolder``: see
        :func:`resolve_subfolder` (an explicit value, ``''`` for none, wins). A checkpoint whose keys differ from
        the model's (missing or unexpected) is refused, see :func:`load_pretrained_strict`."""
        path = config.get("load_from_pretrained_path")
        if not path:
            raise ValueError("model.config.load_from_pretrained_path is required")
        subfolder = resolve_subfolder(path, config.get("subfolder"))
        kwargs = {"torch_dtype": torch_dtype} if torch_dtype is not None else {}
        model = load_pretrained_strict(cls, path, subfolder=subfolder, **kwargs)
        cfg = model.config
        unsupported = [
            flag
            for flag in ("guidance_embeds", "use_additional_t_cond", "use_layer3d_rope", "zero_cond_t")
            if getattr(cfg, flag, False)
        ]
        if unsupported:  # Edit/Layered variants need reference-image streams the adapter does not build
            raise ValueError(f"Qwen-Image variant not supported on this path yet: {', '.join(unsupported)}")
        return model
