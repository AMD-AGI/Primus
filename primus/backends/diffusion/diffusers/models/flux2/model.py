###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""FLUX.2 (dev and Klein) on the diffusers path: a subclass of ``Flux2Transformer2DModel`` with the Primus hooks.

One class serves both families: Klein is the same transformer with a smaller config (and ``guidance_embeds: false``);
the config of the checkpoint decides. Parameter names and forward math are the stock diffusers ones, so a checkpoint
saved by this path loads in stock diffusers.

``predict`` takes ``timestep`` in ``[0, 1]`` and passes it on unscaled: the stock forward multiplies by 1000 itself
(``guidance`` likewise). A model with ``guidance_embeds`` needs ``guidance``; one without ignores it.

Latents are 2x2-patchified, batch-norm normalized VAE latents packed to ``[B, N, in_channels]``; the statistics live
in the VAE (see ``conditioning.py``). Only text-to-image is supported: the reference-image KV-cache arguments of the
stock forward (``kv_cache``, ``num_ref_tokens``) are not exposed by ``predict``.

Context parallelism uses the stock diffusers ``_cp_plan`` (it splits hidden states, text states and both id tensors
along dim 1, so the image and text lengths must divide by the CP degree; ids must be 3-D). With the blocks in fp32
under bf16 autocast and the native sdpa backend, diffusers' native attention backward re-runs
``scaled_dot_product_attention`` on the saved q, k, v, which the fp32 QK-norm weights leave a mix of float and
bfloat16, so that backward has to run inside the same autocast. The engine's backward does (``train_batch``, also with
``compute_log_probs`` inside its loss function), so the combination is not refused at build time. A caller whose backward
runs outside autocast must use the Primus-Turbo flash backend (``primus_diffusion_attention.backend: flash``): the one
case still refused is the backward of ``DiffusersEngine.compute_log_probs`` with gradients when it starts outside
autocast (a hook on the result calls :meth:`check_backward_outside_autocast`; the autocast state at the call does not
matter); any other loop of your own is not checked.
"""

from __future__ import annotations

import math

import torch
from diffusers import Flux2Transformer2DModel

from primus.backends.diffusion.diffusers.interface import (
    Capabilities,
    PrimusDiffusionModel,
    QuantFilters,
)
from primus.backends.diffusion.diffusers.metrics import flops as flops_lib
from primus.backends.diffusion.diffusers.models._loading import load_pretrained_strict
from primus.backends.diffusion.diffusers.models._subfolder import resolve_subfolder
from primus.backends.diffusion.diffusers.models.flux2.conditioning import (
    Flux2ConditioningAdapter,
    flux2_ids,
)
from primus.backends.diffusion.diffusers.registry import register_model


@register_model(Flux2Transformer2DModel, name="flux2")
class PrimusFlux2Transformer(PrimusDiffusionModel, Flux2Transformer2DModel):
    INTERFACE_VERSION = 1
    # Declare only what is tested. ``cp``: the stock ``_cp_plan``; gloo CPU Ulysses 2 / 4 equivalence against one
    # process (output and parameter gradients, ``test_cp_flux2.py``); Ulysses 2 on two GPUs matched one GPU on a tiny
    # model; the trainer's backward runs inside autocast, so fp32 blocks with native sdpa train under bf16 autocast
    # (only the backward of ``compute_log_probs`` that starts outside autocast is refused, ``check_backward_outside_autocast``); ring,
    # Ulysses 4 on GPUs and full-size runs are not validated. ``lora``: PEFT on the diffusers linears (CPU-tested).
    # ``fp8``: the block-linear swap (``quant_filters``) is CPU-tested with a fake backend, and the gradient and loss
    # check against the real Primus-Turbo FP8 linear passed on a tiny Klein-config model on GPUs. That check did not
    # run FP8 attention, so ``primus_diffusion_attention.backend: fp8`` is refused for this model
    # (:meth:`_refuse_fp8_attention`) although the ``fp8`` flag is declared. ``mx`` with ``mx_formats=("mxfp8",)``: MXFP8
    # linears only. The same check through the real MXFP8 linear passed on that model; no check has run MXFP6 or MXFP4 on
    # it, so a recipe that runs a GEMM in either is refused (``linear: mxfp4``, ``linear: mxfp6``, the MXFP4 backward of an
    # MXFP6 linear, a group). ``tp``, ``pp``, ``varlen``: not declared.
    capabilities = Capabilities(
        cp=True,
        fp8=True,
        mx=True,
        mx_formats=("mxfp8",),
        lora=True,
    )
    # No ``primus_diffusion_validation.decode`` family: ``flux`` is the FLUX.1 pipeline's decode (a 16-channel VAE on
    # unpacked latents), while FLUX.2's latents are patchified 4x wider with the batch-norm statistics kept in the VAE.
    validation_decode_families = ()

    @staticmethod
    def _refuse_fp8_attention() -> None:
        """Refuse ``primus_diffusion_attention.backend: fp8``: the ``fp8`` capability covers the FP8 linears, and no
        gradient or loss check has run FP8 attention on FLUX.2 (the check that declared the capability ran the linears
        only). Until one does, the request fails at setup instead of training on an unchecked kernel."""
        from primus.backends.diffusion.diffusers.attention import (
            turbo as attention_turbo,
        )

        if attention_turbo.configured_backend() == "fp8":
            raise ValueError(
                "FLUX.2 does not support primus_diffusion_attention.backend: fp8: the FP8 linears (linear: fp8) are "
                "checked for this model, FP8 attention is not, and no gradient or loss check covers it yet. Use "
                "primus_diffusion_attention.backend: flash or sdpa (the linears can stay FP8)."
            )

    def set_attention_backend(self, backend, *args, **kwargs):
        """Refuse the FP8 attention backend (the attention build hook selects it through ``set_attention_backend``, with
        the diffusers name of the Turbo entry), then let diffusers select the backend."""
        self._refuse_fp8_attention()
        return super().set_attention_backend(backend, *args, **kwargs)

    def check_backward_outside_autocast(self, ulysses_degree, ring_degree=1, autocast_dtype=None):
        """Refuse a backward outside autocast for context parallelism with fp32 block parameters, bf16 autocast and the
        native sdpa backend: diffusers' native attention backward re-runs SDPA on the saved q, k, v, which are a mix of
        float and bfloat16 there. The blocks run in fp32 unless the wrap units are gathered in bf16 under FSDP2
        (``primus_diffusion_parallel.bf16_all_gather``: ``blocks`` or true) or the model was loaded in bf16.
        """
        from primus.backends.diffusion.diffusers.attention import (
            turbo as attention_turbo,
        )

        if autocast_dtype != torch.bfloat16 or attention_turbo.installed_backend(self) != "sdpa":
            return
        if not self._blocks_run_in_fp32():
            return
        raise ValueError(
            "FLUX.2 with context parallelism (sp_size > 1), fp32 block parameters, bf16 autocast and "
            "primus_diffusion_attention.backend: sdpa fails in a backward that runs outside autocast (diffusers' "
            "native attention backward rejects mixed float and bfloat16 q, k, v), and the backward of "
            "compute_log_probs started outside autocast. Call compute_log_probs and run its backward inside "
            "torch.autocast (train_batch does), use primus_diffusion_attention.backend: flash, gather the blocks "
            "in bf16 (primus_diffusion_parallel.bf16_all_gather: blocks) or load the model in bf16"
        )

    def _blocks_run_in_fp32(self) -> bool:
        from primus.backends.diffusion.diffusers.distributed import ddp, fsdp

        if (
            ddp.sharding_from_options() in ddp.FSDP_SHARDINGS
            and fsdp.bf16_gather_mode_from_options() != "off"
        ):
            return False  # FSDP2 gathers the wrap units (the blocks) in bf16
        blocks = (*self.transformer_blocks, *self.single_transformer_blocks)
        return any(p.dtype == torch.float32 for block in blocks for p in block.parameters())

    # ---- forward ---------------------------------------------------------------------------------
    def predict(self, latents, timestep, conditioning, guidance=None):
        """``latents`` packed ``[B, N, in_channels]``; ``timestep`` ``[B]`` in [0, 1]. Returns the velocity ``[B, N, C]``."""
        if guidance is None and self.config.guidance_embeds:
            raise ValueError("this FLUX.2 variant has a guidance embedder: pass `guidance`")
        txt = conditioning["encoder_hidden_states"]
        img_ids, txt_ids = conditioning.get("img_ids"), conditioning.get("txt_ids")
        if img_ids is None or txt_ids is None:
            h, w = self._grid(latents.shape[1], conditioning)
            img_ids, txt_ids = flux2_ids(latents.shape[0], h, w, txt.shape[1], device=latents.device)
        return self(
            hidden_states=latents,
            timestep=timestep,
            guidance=guidance if self.config.guidance_embeds else None,
            encoder_hidden_states=txt,
            img_ids=img_ids,
            txt_ids=txt_ids,
            return_dict=False,
        )[0]

    @staticmethod
    def _grid(tokens: int, conditioning):
        hw = conditioning.get("packed_hw")
        if hw is None:
            side = math.isqrt(tokens)
            if side * side != tokens:
                raise ValueError(
                    f"{tokens} image tokens are not a square grid: pass conditioning['packed_hw'] or img_ids"
                )
            return side, side
        hw = (int(hw[0]), int(hw[1]))
        if hw[0] * hw[1] != tokens:
            raise ValueError(f"packed_hw {hw} does not match {tokens} image tokens")
        return hw

    # ---- latents ---------------------------------------------------------------------------------
    def pack_latents(self, latents):
        """``[B, C, H, W]`` -> ``[B, N, in_channels]``. A VAE-layout input (``C == in_channels // 4``, even ``H`` and ``W``)
        is 2x2-patchified first (the pipeline's ``_patchify_latents``); a model-space input (``C == in_channels``) is
        only flattened (``_pack_latents``). The batch-norm normalization is not applied (statistics are in the VAE).
        """
        bsz, ch, height, width = latents.shape
        in_ch = self.config.in_channels
        if ch * 4 == in_ch:
            if height % 2 or width % 2:
                raise ValueError(f"latent height and width must be even to patchify, got {height}x{width}")
            latents = latents.reshape(bsz, ch, height // 2, 2, width // 2, 2).permute(0, 1, 3, 5, 2, 4)
            latents = latents.reshape(bsz, ch * 4, height // 2, width // 2)
        elif ch != in_ch:
            raise ValueError(f"latent channels {ch} fit neither in_channels={in_ch} nor in_channels // 4")
        return latents.flatten(2).permute(0, 2, 1)

    def unpack_latents(self, latents, conditioning):
        """``[B, N, C]`` -> ``[B, C, h, w]`` (patchified token grid); the grid comes from ``img_ids`` / ``packed_hw`` or
        is square. :meth:`unpatchify_latents` goes on to the VAE layout."""
        bsz, tokens, ch = latents.shape
        img_ids = conditioning.get("img_ids")
        if conditioning.get("packed_hw") is None and img_ids is not None:
            ids = img_ids[0] if img_ids.ndim == 3 else img_ids
            h, w = int(ids[:, 1].max()) + 1, int(ids[:, 2].max()) + 1
        else:
            h, w = self._grid(tokens, conditioning)
        return latents.permute(0, 2, 1).reshape(bsz, ch, h, w)

    @staticmethod
    def unpatchify_latents(latents):
        """``[B, 4*C, h, w]`` -> ``[B, C, 2h, 2w]`` (the pipeline's ``_unpatchify_latents``)."""
        bsz, ch, height, width = latents.shape
        latents = latents.reshape(bsz, ch // 4, 2, 2, height, width).permute(0, 1, 4, 2, 5, 3)
        return latents.reshape(bsz, ch // 4, height * 2, width * 2)

    def conditioning_adapter(self, vae_layout: bool = False) -> Flux2ConditioningAdapter:
        """``vae_layout=True`` also accepts ``in_channels // 4`` channels (what ``synthetic_latents`` asks for)."""
        c = self.config
        return Flux2ConditioningAdapter(self.pack_latents, c.in_channels, c.joint_attention_dim, vae_layout)

    # ---- hooks -----------------------------------------------------------------------------------
    def fsdp_wrap_units(self):
        return list(self.transformer_blocks) + list(self.single_transformer_blocks)

    def quant_filters(self) -> QuantFilters:
        # Block linears only. Excluded: embedders and ``proj_out`` (not under a block), and the shared modulation
        # linears (``double_stream_modulation_*``, ``single_stream_modulation``, ``norm_out``: not under a block).
        return QuantFilters(
            include=("transformer_blocks.*", "single_transformer_blocks.*"),
            exclude=("*norm*", "*modulation*"),
        )

    def flops_per_sample(self, latents, conditioning):
        """Training FLOPs of one sample (analytic, conventions as ``PrimusFluxTransformer``): linears 3x forward at
        their token count, plus 3x one joint attention per block over ``N + L`` tokens. Single-stream blocks run on
        the joint sequence. Not counted: activation-checkpoint recompute."""
        c = self.config
        img = latents.shape[1]
        txt = conditioning["encoder_hidden_states"].shape[1]
        rules = [  # first match wins; unlisted linears see the image tokens
            ("time_guidance_embed.*", 1),
            ("double_stream_modulation_*", 1),  # modulation: one position per sample
            ("single_stream_modulation.*", 1),
            ("norm_out.*", 1),
            ("context_embedder", txt),
            ("transformer_blocks.*.attn.add_*", txt),  # the text stream of a double block
            ("transformer_blocks.*.attn.to_add_out", txt),
            ("transformer_blocks.*.ff_context.*", txt),
            ("single_transformer_blocks.*", img + txt),  # one joint sequence
        ]
        layers = flops_lib.matmul_flops(self, rules, default_tokens=img, training=True)
        joint = flops_lib.attention_flops(img + txt, img + txt, c.num_attention_heads, c.attention_head_dim)
        return layers + flops_lib.training_flops((c.num_layers + c.num_single_layers) * joint)

    # ---- construction ----------------------------------------------------------------------------
    @classmethod
    def load(cls, config, torch_dtype=None) -> "PrimusFlux2Transformer":
        """Build the model from ``model.config``.

        * ``load_from_pretrained_path``: ``from_pretrained`` on a diffusers-format directory or hub id (``subfolder``:
          see :func:`resolve_subfolder`). ``arch`` and ``seed`` are rejected (the weights come from the checkpoint). A
          checkpoint whose keys differ from the model's (missing or unexpected) is refused, see
          :func:`load_pretrained_strict`.
        * otherwise ``arch`` (a mapping of diffusers constructor arguments; ``{}`` is the stock FLUX.2 dev shape) builds a
          random-init model, with an optional ``seed`` for the draw. Klein shapes are not preset here: read them from
          the released ``transformer/config.json`` and pass them as ``arch``.
        """
        cls._refuse_fp8_attention()  # before any weights are read
        path = config.get("load_from_pretrained_path")
        if path:
            given = [k for k in ("arch", "seed") if k in config]
            if given:
                raise ValueError(
                    f"model.config {given} apply to random init, but load_from_pretrained_path is set: remove them"
                )
            subfolder = resolve_subfolder(path, config.get("subfolder"))
            kwargs = {"torch_dtype": torch_dtype} if torch_dtype is not None else {}
            return load_pretrained_strict(cls, path, subfolder=subfolder, **kwargs)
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
