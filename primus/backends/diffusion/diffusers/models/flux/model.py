###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Flux on the diffusers path: a subclass of ``FluxTransformer2DModel`` with the Primus hooks (unfused layout).

Parameter names, shapes and forward math are the stock diffusers ones, so a checkpoint saved by this path loads in stock
diffusers. Differences from the native (MLPerf, BFL-port) Flux are handled outside the forward:

* **Weights**: native fuses ``qkv`` and a single block's ``[q, k, v, mlp]``; ``convert.py`` converts both ways.
* **Init**: ``init_weights`` follows the native TorchTitan init, the same rules drawn in the native order on the native
  fused shapes (see ``init.py``; the unit tests check the rules, not equality with the native model); diffusers has none.
* **QK-norm epsilon**: native uses ``nn.RMSNorm(eps=None)``; aten then takes the epsilon of its *computation* dtype,
  float32 for bf16/fp16/fp32 inputs, i.e. 1.19e-7 (not ``finfo(bf16).eps`` = 0.0078 as the ``nn.RMSNorm`` docstring
  suggests; native's ``fused_norm_rope.default_eps`` documents the same, and a test pins it). Diffusers hard-codes 1e-6.
  ``set_qk_norm_eps(None)`` switches every QK norm to the native behaviour. It is a runtime setting of the modules, not a
  field of the diffusers config, so ``save_pretrained`` output stays stock; the value is written to a sidecar file
  (``primus_flux.json``) next to it and read back by ``load`` (stock diffusers ignores the file).

``predict`` takes ``timestep`` in ``[0, 1]`` and passes it on unscaled: the stock forward multiplies by 1000 itself,
exactly as the native ``timestep_embedding(time_factor=1000)`` does.

Conditioning keys read by ``predict``: ``encoder_hidden_states`` (T5, ``[B, L, joint_attention_dim]``),
``pooled_projections`` (CLIP, ``[B, pooled_projection_dim]``); optional ``img_ids`` / ``txt_ids`` (2-D ``[N, 3]`` /
``[L, 3]``) and ``packed_hw`` (the ``(h, w)`` token grid; a square grid is assumed when neither is given).
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, Mapping, Optional, Tuple

import torch
from diffusers import FluxTransformer2DModel
from diffusers.models.transformers.transformer_flux import FluxSingleTransformerBlock

from primus.backends.diffusion.diffusers.interface import (
    Capabilities,
    PrimusDiffusionModel,
    QuantFilters,
)
from primus.backends.diffusion.diffusers.metrics import flops as flops_lib
from primus.backends.diffusion.diffusers.models._loading import load_pretrained_strict
from primus.backends.diffusion.diffusers.models._subfolder import resolve_subfolder
from primus.backends.diffusion.diffusers.models.flux import (
    fused_linear1,
    fused_ops,
    fused_qkv,
    split_proj_out,
)
from primus.backends.diffusion.diffusers.models.flux.init import init_torchtitan
from primus.backends.diffusion.diffusers.registry import register_model

# Flux VAE latent normalization (native ``FluxFlowMatchTrainPipelineConfig``): ``(x - shift) * scale``.
#: sidecar next to ``save_pretrained`` output holding the Primus-only runtime settings (the QK-norm epsilon)
SIDECAR = "primus_flux.json"

AUTOENCODER_SHIFT = 0.1159
AUTOENCODER_SCALE = 0.3611

#: ``variant`` -> constructor overrides of the stock defaults (the stock defaults are the full-size dev shape).
VARIANTS = {
    "schnell": dict(guidance_embeds=False),
    "dev": dict(guidance_embeds=True),
}


class _ContiguousOutputSingleBlock(FluxSingleTransformerBlock):
    """Stock single block whose outputs are fresh contiguous tensors (see ``prepare_for_compile``). ``clone`` with
    ``contiguous_format`` also normalises a size-1 batch dimension, where ``.contiguous()`` would be a no-op and leave
    the slice's batch stride (``(txt + img) * D``) in place."""

    def forward(self, *args, **kwargs):
        encoder_hidden_states, hidden_states = super().forward(*args, **kwargs)
        return (
            encoder_hidden_states.clone(memory_format=torch.contiguous_format),
            hidden_states.clone(memory_format=torch.contiguous_format),
        )


def flux_ids(
    height: int, width: int, text_len: int, device, dtype=torch.float32
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(img_ids [h*w, 3], txt_ids [L, 3])``: image ids are ``(0, row, col)``, text ids zeros (2-D, as diffusers wants)."""
    img = torch.zeros(height, width, 3, device=device, dtype=dtype)
    img[:, :, 1] = torch.arange(height, device=device, dtype=dtype).unsqueeze(1)
    img[:, :, 2] = torch.arange(width, device=device, dtype=dtype).unsqueeze(0)
    return img.reshape(height * width, 3), torch.zeros(text_len, 3, device=device, dtype=dtype)


@register_model(FluxTransformer2DModel, name="flux")
class PrimusFluxTransformer(PrimusDiffusionModel, FluxTransformer2DModel):
    INTERFACE_VERSION = 1
    #: the projection-fusion build hook (``distributed/projection_fusion.py``) fuses this model on this key
    projection_fusion_key = fused_qkv.KEY
    # Declare only what is tested. ``cp``: diffusers' stock ``_cp_plan`` splits the image tokens and the text tokens
    # (and their ids) evenly over the context-parallel ranks and gathers the output of ``proj_out``; Ulysses and ring,
    # CPU-tested against one process (``tests/.../flux/test_cp_flux.py``), not yet checked against one GPU. ``fp8`` / ``mx``: the
    # 418 unfused block linears swap to the Turbo FP8 / MXFP8 / MXFP4 linears (CPU-tested with a fake Turbo; the GPU
    # numerics check is open). ``lora``: PEFT on the
    # unfused diffusers linears (CPU-tested: adapter-only training, diffusers-format adapter export loaded by a stock
    # ``FluxTransformer2DModel``, FSDP2, adapter-off reference; ``tests/.../flux/test_flux_lora.py``).
    capabilities = Capabilities(
        cp=True,
        tp=True,
        fp8=True,
        mx=True,
        lora=True,
        varlen=False,  # processor level only: no data source carries a T5 mask (see varlen.md)
    )

    def tp_plan(self):
        """the diffusers 0.43.0 ``_tp_plan`` read as data (``read_diffusers_tp_plan``): double blocks' attention
        and both FFNs, single blocks' ``to_q/k/v`` and ``proj_mlp`` column-parallel. The single-block ``proj_out`` (packed
        ``[attention | mlp]`` input) is handled by :meth:`tp_head_plan` (``TpPackedRowLinear``)."""
        from primus.backends.diffusion.diffusers.distributed.tp_packed import (
            read_diffusers_tp_plan,
        )

        return read_diffusers_tp_plan(self)[0]

    def tp_head_plan(self):
        """Head-sharded attention of every double and single block; per-head QK norms with partial weight gradients (see
        ``PrimusQwenImageTransformer.tp_head_plan``); ``attn.heads`` unchanged (the processor reads ``attn.head_dim``).
        """
        from primus.backends.diffusion.diffusers.distributed.tp_packed import (
            read_diffusers_tp_plan,
        )
        from primus.backends.diffusion.diffusers.interface import TpHeadPlan

        double = [f"transformer_blocks.{i}.attn" for i in range(len(self.transformer_blocks))]
        single = [f"single_transformer_blocks.{i}.attn" for i in range(len(self.single_transformer_blocks))]
        norms = [
            f"{a}.{leaf}" for a in double for leaf in ("norm_q", "norm_k", "norm_added_q", "norm_added_k")
        ]
        norms += [f"{a}.{leaf}" for a in single for leaf in ("norm_q", "norm_k")]
        return TpHeadPlan(
            heads=self.config.num_attention_heads,
            attention=double + single,
            rewrite_heads=False,
            partial_grad_norms=norms,
            packed_rowwise=read_diffusers_tp_plan(self)[1],
        )

    def cp_plan(self):
        """The stock diffusers plan, unfused layout only: ``fuse_qkv_projections`` is refused under context parallelism.
        This is a conservative plan default (the stock plan is written for the unfused layout), not a known breakage: a fused
        QKV projection is per-token, so CP would probably work. The refusal only fires when fusion happens before the CP hook.
        """
        from primus.backends.diffusion.diffusers.attention.cp import (
            ContextParallelUnsupported,
        )

        if any(getattr(m, "fused_projections", False) for m in self.modules()):
            raise ContextParallelUnsupported(
                "Flux context parallelism is supported on the unfused attention layout only; "
                "the attention projections were fused (fuse_qkv_projections)"
            )
        return super().cp_plan()

    # ---- forward ---------------------------------------------------------------------------------
    def predict(self, latents, timestep, conditioning, guidance=None):
        """``latents`` packed ``[B, N, in_channels]``; ``timestep`` ``[B]`` in [0, 1]. Returns the velocity ``[B, N, C]``."""
        if guidance is None and self.config.guidance_embeds:
            raise ValueError("this Flux variant has a guidance embedder: pass `guidance`")
        txt = conditioning["encoder_hidden_states"]
        img_ids, txt_ids = self._ids(latents, conditioning, txt.shape[1])
        from primus.backends.diffusion.diffusers.attention.cp import require_even_split

        require_even_split(self, image_tokens=latents.shape[1], text_tokens=txt.shape[1])
        out = self(
            hidden_states=latents,
            timestep=timestep,
            guidance=guidance if self.config.guidance_embeds else None,
            pooled_projections=conditioning["pooled_projections"],
            encoder_hidden_states=txt,
            img_ids=img_ids,
            txt_ids=txt_ids,
            return_dict=False,
        )[0]
        if getattr(self, "_primus_report_fused_calls", False):
            self._primus_report_fused_calls = False
            fused_ops.report_calls()
        return out

    def _ids(self, latents, conditioning, text_len: int):
        img_ids, txt_ids = conditioning.get("img_ids"), conditioning.get("txt_ids")
        if img_ids is not None and txt_ids is not None:
            return (img_ids[0] if img_ids.ndim == 3 else img_ids), (
                txt_ids[0] if txt_ids.ndim == 3 else txt_ids
            )
        hw = self._grid(latents.shape[1], conditioning)
        # Built once per (grid, text length, device). Note for the torch.compile work: this dict lookup and the
        # `.item()`-free key are a graph break / guard source if `predict` is compiled whole; compile per block instead
        # or pass `img_ids` / `txt_ids` in the conditioning.
        cache = self.__dict__.setdefault("_ids_cache", {})
        key = (hw, text_len, latents.device)
        if key not in cache:
            if len(cache) >= 8:
                cache.clear()
            cache[key] = flux_ids(*hw, text_len, latents.device)
        return cache[key]

    @staticmethod
    def _grid(tokens: int, conditioning) -> Tuple[int, int]:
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
    def normalize_latents(self, latents):
        """Raw VAE posterior sample -> model space: ``(x - 0.1159) * 0.3611`` (native op order, in the input dtype)."""
        return (latents - AUTOENCODER_SHIFT) * AUTOENCODER_SCALE

    def denormalize_latents(self, latents):
        return latents / AUTOENCODER_SCALE + AUTOENCODER_SHIFT

    def conditioning_adapter(self):
        """T5 / CLIP encodings -> ``encoder_hidden_states`` / ``pooled_projections``; latents = packed, normalized
        posterior mean (see ``conditioning.py``; the sampled-latent path takes ``mean`` / ``logvar`` from the batch).
        """
        from primus.backends.diffusion.diffusers.models.flux.conditioning import (
            FluxConditioningAdapter,
        )

        c = self.config
        return FluxConditioningAdapter(
            self.normalize_latents, self.pack_latents, c.joint_attention_dim, c.pooled_projection_dim
        )

    def pack_latents(self, latents):
        """``[B, C, H, W]`` -> ``[B, (H/2)*(W/2), 4*C]`` (the Flux pipeline's ``_pack_latents``)."""
        bsz, ch, height, width = latents.shape
        if height % 2 or width % 2:
            raise ValueError(f"latent height and width must be even to pack, got {height}x{width}")
        x = latents.reshape(bsz, ch, height // 2, 2, width // 2, 2).permute(0, 2, 4, 1, 3, 5)
        return x.reshape(bsz, (height // 2) * (width // 2), ch * 4)

    def unpack_latents(self, latents, conditioning):
        """Inverse of :meth:`pack_latents`; the token grid comes from ``packed_hw`` / ``img_ids`` or is square."""
        bsz, tokens, packed = latents.shape
        img_ids = conditioning.get("img_ids")
        if conditioning.get("packed_hw") is None and img_ids is not None:
            ids = img_ids[0] if img_ids.ndim == 3 else img_ids
            h2, w2 = int(ids[:, 1].max()) + 1, int(ids[:, 2].max()) + 1
        else:
            h2, w2 = self._grid(tokens, conditioning)
        x = latents.reshape(bsz, h2, w2, packed // 4, 2, 2).permute(0, 3, 1, 4, 2, 5)
        return x.reshape(bsz, packed // 4, h2 * 2, w2 * 2)

    # ---- hooks -----------------------------------------------------------------------------------
    def fsdp_wrap_units(self):
        return list(self.transformer_blocks) + list(self.single_transformer_blocks)

    def prepare_for_compile(self) -> None:
        """Called by the compile hook before the blocks are compiled. Stock diffusers' single block returns slices of its
        joint (text + image) tensor, so the first single block sees the contiguous output of the last double block
        (batch stride ``img * D``) and every later one sees a slice (stride ``(txt + img) * D``). Dynamo guards strides
        (``dynamic=False``), so that was a second cache entry per mode for the single-block frame. The blocks are
        switched to :class:`_ContiguousOutputSingleBlock` (same parameters and maths; the copy is part of the compiled
        graph), so every single block sees the same strides. A forward hook would not do: dynamo compiles it as its own
        frame, one more graph per mode. Idempotent.

        The swap has to happen before activation checkpointing and FSDP wrap the blocks (the ``compile_prepare`` hook,
        order 290): a checkpoint wrapper is looked through (``_checkpoint_wrapped_module``) but ``fully_shard``
        changes the block's class, so afterwards the block is no longer a stock one. A block that is neither swapped nor a stock
        single block therefore raises here instead of being skipped (the compile hook at order 500 calls
        this again, which then only verifies)."""
        for i, block in enumerate(self.single_transformer_blocks):
            inner = getattr(block, "_checkpoint_wrapped_module", block)
            if isinstance(inner, _ContiguousOutputSingleBlock):
                continue  # already swapped (also when wrapped afterwards)
            if getattr(inner, fused_ops._FLAG, False):
                # a block with a fused forward (``primus_diffusion_flux.fused_gelu`` / ``fused_ln_modulate_bwd``): that
                # forward replaces the class's and clones the outputs itself when asked
                setattr(inner, fused_ops.CLONE_FLAG, True)
                continue
            if type(inner) is not FluxSingleTransformerBlock:
                raise RuntimeError(
                    f"prepare_for_compile: single_transformer_blocks[{i}] is a {type(inner).__name__}, not a stock "
                    "FluxSingleTransformerBlock, and it is not yet swapped to _ContiguousOutputSingleBlock; the "
                    "swap must run before FSDP wraps the blocks (hook 'compile_prepare', order 290; fully_shard "
                    "changes the block class and forcing the class afterwards would drop its FSDPModule base), "
                    "otherwise compile sees two stride layouts and recompiles (9 graphs instead of 6)"
                )
            inner.__class__ = _ContiguousOutputSingleBlock

    def quant_filters(self) -> QuantFilters:
        # Block linears only. Excluded: the embedders and the final ``proj_out`` (not under a block), the adaLN
        # modulation linears (``*.norm1.linear``, ``*.norm1_context.linear``, ``*.norm.linear``; all match ``*norm*``).
        # In the unfused layout this is 19 * 12 + 38 * 5 = 418 linears whose weights are exactly the 228 fused
        # linears native quantizes (qkv and proj and MLP of both double streams; linear1 and linear2 of single blocks).
        return QuantFilters(
            include=("transformer_blocks.*", "single_transformer_blocks.*"), exclude=("*norm*",)
        )

    def precision_groups(self):
        """Named groups of linears (FQN globs) for ``primus_diffusion_precision.groups``; see ``quant.py``."""
        from primus.backends.diffusion.diffusers.models.flux import quant

        return quant.PRECISION_GROUPS

    def flops_per_sample(self, latents, conditioning):
        """Training FLOPs of one sample: linears (3x forward) + 3x the joint attention of every block. The text is at
        its padded width, except with packed text (``primus_diffusion_varlen``): then each sample's real length (the
        ``text_packing`` of the conditioning), the mean over the batch."""
        padded = conditioning["encoder_hidden_states"].shape[1]
        return flops_lib.per_sample_over_text_rows(
            lambda txt: self._flops_at(latents, txt), conditioning, padded
        )

    def _flops_at(self, latents, txt):
        """:meth:`flops_per_sample` of one sample whose text has ``txt`` positions."""
        c = self.config
        img = latents.shape[1]
        rules = [  # first match wins; unlisted linears see the image tokens
            ("time_text_embed.*", 1),  # one position per sample
            ("transformer_blocks.*.norm1.*", 1),  # modulation: one position per sample
            ("transformer_blocks.*.norm1_context.*", 1),
            ("single_transformer_blocks.*.norm.*", 1),
            ("norm_out.*", 1),
            ("context_embedder", txt),
            ("transformer_blocks.*.attn.add_*", txt),  # the text stream of a double block
            ("transformer_blocks.*.attn.to_add_out", txt),
            ("transformer_blocks.*.ff_context.*", txt),
            ("transformer_blocks.*.attn.to_added_qkv", txt),  # fused text-stream q/k/v (fused_qkv)
            ("single_transformer_blocks.*", img + txt),  # one joint sequence
        ]
        layers = flops_lib.matmul_flops(self, rules, default_tokens=img, training=True)
        joint = flops_lib.attention_flops(img + txt, img + txt, c.num_attention_heads, c.attention_head_dim)
        return layers + flops_lib.training_flops((c.num_layers + c.num_single_layers) * joint)

    # ---- construction ----------------------------------------------------------------------------
    def set_qk_norm_eps(self, eps: Optional[float]) -> None:
        """Set the epsilon of every QK RMSNorm. ``None`` is the native/TorchTitan behaviour: aten uses the epsilon of
        its fp32 computation dtype (1.19e-7) for bf16, fp16 and fp32 inputs."""
        norms = [m for m in self.modules() if isinstance(m, torch.nn.RMSNorm)]
        expected = 4 * self.config.num_layers + 2 * self.config.num_single_layers
        if len(norms) != expected:
            raise RuntimeError(f"expected {expected} QK norms, found {len(norms)}")
        for m in norms:
            m.eps = eps

    def qk_norm_eps(self) -> Optional[float]:
        """The QK-norm epsilon in effect (``None`` = native behaviour)."""
        return self.transformer_blocks[0].attn.norm_q.eps

    def copy_runtime_settings(self, other: "PrimusFluxTransformer") -> None:
        """Copy the settings that live outside the diffusers config onto ``other`` (a model rebuilt from this one's
        config, e.g. by the export path)."""
        other.set_qk_norm_eps(self.qk_norm_eps())

    def save_pretrained(self, save_directory, *args, **kwargs):
        """Stock ``save_pretrained`` plus the ``primus_flux.json`` sidecar (QK-norm epsilon). A model with fused
        q/k/v projections (``primus_diffusion_flux.fused_qkv``) or a split ``proj_out`` (``fused_single_mlp`` on the MXFP6
        forward) is saved through an unfused meta copy, so the files carry the stock diffusers names."""
        if self.has_stock_layout_changes():
            state = self.state_dict()  # a fresh dict: stock_state_dict consumes it
            if any(fused_qkv._is_dtensor(t) for t in state.values()):
                raise ValueError(
                    "a sharded (DTensor) model with fused or split parameters cannot be saved directly: use "
                    "DiffusersEngine.save_pretrained"
                )
            state = {k: v.detach().cpu() for k, v in state.items()}
            with torch.device("meta"):
                plain = type(self).from_config(self.config)
            self.copy_runtime_settings(plain)
            plain.load_state_dict(self.stock_state_dict(state), assign=True)
            return plain.save_pretrained(
                save_directory, *args, **kwargs
            )  # unfused: no recursion; writes the sidecar
        out = super().save_pretrained(save_directory, *args, **kwargs)
        if kwargs.get("is_main_process", True):
            with open(os.path.join(save_directory, SIDECAR), "w") as f:
                json.dump({"qk_norm_eps": self.qk_norm_eps()}, f)
        return out

    # ---- fused projections and Turbo ops ---------------------------------------------------------
    def fuse_qkv_for_training(self) -> int:
        """Fuse every attention's ``to_q/to_k/to_v`` into ``to_qkv`` and a double block's text ``add_q/k/v_proj`` into
        ``to_added_qkv``, deleting the originals (``primus_diffusion_flux.fused_qkv``; ``models/flux/fused_qkv.py``).
        Run before quantization, LoRA, AC, FSDP and the optimizer. Idempotent; refuses a partially fused model. Returns
        the attentions fused."""
        from primus.backends.diffusion.diffusers import options

        if options.get("primus_diffusion_precision.groups"):
            raise ValueError(
                f"{fused_qkv.KEY} is not supported with primus_diffusion_precision.groups: the groups name the stock "
                "to_q / to_k / to_v / add_*_proj linears, which fusing replaces (use the uniform `linear` mode)"
            )
        from primus.backends.diffusion.diffusers.quantization import precision as prec

        # ``linear: mxfp6`` is allowed: its scales are per 32-element block along the contraction dimension, so
        # concatenating the three projections along the output dimension keeps every block and the scale granularity; only
        # the quantized linear count changes (the quantization hook, order 200, runs after this one, order 150, and converts
        # the concatenated ``to_qkv`` / ``to_added_qkv``). Another quantized precision is refused.
        if prec.Precision.from_options().modes_in_use() not in ((), ("mxfp6",)):
            raise ValueError(
                f"{fused_qkv.KEY} is not supported with a quantized precision (primus_diffusion_precision) other than "
                "linear: mxfp6: fusing q/k/v changes the tensorwise scale granularity and the quantized linear count, "
                "which no test covers yet"
            )
        count = fused_qkv.fuse_model(self)
        self._primus_fused_qkv = True
        fused_qkv.log(f"fused qkv: {count} attentions (to_qkv, and to_added_qkv in the double blocks)")
        return count

    def use_fused_ops(
        self,
        gelu: bool = False,
        adaln: bool = False,
        adaln_dual: bool = False,
        qk_norm_rope: bool = False,
        ln_modulate_bwd: bool = False,
    ) -> dict:
        """Bind Primus-Turbo's fused FLUX ops to the blocks (``primus_diffusion_flux.fused_gelu`` / ``fused_adaln`` /
        ``fused_adaln_dual`` / ``fused_ln_modulate_bwd``; ``models/flux/fused_ops.py``) and, with ``qk_norm_rope``
        (``primus_diffusion_flux.fused_qk_norm_rope``; needs the fused projections), the fused q/k RMSNorm + RoPE
        attention processor (``models/flux/fused_qk_norm_rope.py``). Run before quantization, LoRA, AC and FSDP. Raises
        ``ValueError`` for what cannot be honoured. Returns ``{what: count}``."""
        counts = fused_ops.enable(
            self,
            gelu=gelu,
            adaln=adaln,
            dual=adaln_dual,
            qk_norm_rope=qk_norm_rope,
            ln_modulate_bwd=ln_modulate_bwd,
        )
        self._primus_report_fused_calls = bool(
            counts
        )  # logged once after the first forward (see ``report_calls``)
        return counts

    def export_splits(self):
        """``{fused name: [(stock name, row offset, rows), ...]}`` while the projections are fused, else ``None``: the q/k/v
        projections (``fused_qkv``) and, with ``fused_linear1``, each single block's ``linear1`` (its rows are the stock ``to_q`` /
        ``to_k`` / ``to_v`` and ``proj_mlp``)."""
        if not getattr(self, "_primus_fused_qkv", False):
            return None
        table = fused_qkv.split_table(self)
        if getattr(self, fused_linear1.MODEL_FLAG, False):
            table.update(fused_linear1.split_table(self))
        return table

    def export_merges(self):
        """``{stock name: (dim, [(live name, offset, size), ...])}`` while the single blocks' ``proj_out`` is split into two
        parameters (``primus_diffusion_flux.fused_single_mlp`` on the MXFP6 forward), else ``None``: the stock tensor is the
        live ones concatenated along ``dim`` (the reverse of :meth:`export_splits`; ``models/flux/split_proj_out.py``). The
        A6W4 forward (``mxfp6_fprop_weight: mxfp4``) keeps ``proj_out`` whole, so there is nothing to merge.
        """
        if not getattr(self, "_primus_split_proj_out", False):
            return None
        return split_proj_out.merge_table(self)

    def has_stock_layout_changes(self) -> bool:
        """Whether the live parameters differ from the stock diffusers ones (fused q/k/v, a fused ``linear1``, a split
        ``proj_out``): exports and ``save_pretrained`` then go through :meth:`stock_state_dict`."""
        return bool(
            getattr(self, "_primus_fused_qkv", False)
            or getattr(self, fused_linear1.MODEL_FLAG, False)
            or getattr(self, "_primus_split_proj_out", False)
        )

    def stock_state_dict(self, state: Mapping[str, Any]) -> dict:
        """``state`` (a mutable state dict of this model, full tensors) with the fused entries split back and the split
        entries merged back to the stock diffusers names (cloned row blocks / concatenated column blocks); every other
        entry is passed through uncopied under its clean name. This **consumes and empties** ``state`` (each fused or
        split tensor is popped before it is converted). Nothing fused or split: returns a copy of ``state`` and leaves
        it intact."""
        from primus.backends.diffusion.diffusers.export.exporter import merge_pieces
        from primus.backends.diffusion.diffusers.export.names import clean_name

        splits, merges = self.export_splits(), self.export_merges()
        if not splits and not merges:
            return dict(state)
        splits, merges = splits or {}, merges or {}
        merge_of = {live: stock for stock, (_, pieces) in merges.items() for live, _, _ in pieces}
        out, pending = {}, {}
        for key in list(state):
            name = clean_name(key)
            value = state.pop(key)
            if name in merge_of:
                stock = merge_of[name]
                pending.setdefault(stock, {})[name] = value
                dim, pieces = merges[stock]
                if len(pending[stock]) == len(pieces):
                    out[stock] = merge_pieces(pending.pop(stock), dim, pieces)
                continue
            pieces = splits.get(name)
            if pieces is None:
                out[name] = value
            else:
                out.update(fused_qkv.split_rows(value.detach(), pieces))
                del value
        if pending:
            raise ValueError(f"cannot write the stock names of {sorted(pending)}: a split part is missing")
        return out

    def runtime_state(self) -> Mapping[str, Any]:
        state = dict(super().runtime_state())
        if getattr(self, "_primus_fused_qkv", False):
            state["flux_fused_qkv"] = (
                True  # recorded only when fused: unfused checkpoints stay byte-identical
            )
        if getattr(self, "_primus_split_proj_out", False):
            state["flux_split_proj_out"] = True  # likewise
        if getattr(self, "_primus_fused_linear1", False):
            state["flux_fused_linear1"] = (
                True  # likewise (to_qkv and proj_mlp are one linear1, proj_out is whole)
            )
        return state

    def check_resume_state(self, saved) -> None:
        super().check_resume_state(saved)
        saved = dict(saved or {})  # a missing record means unfused / unsplit
        was = bool(saved.get("flux_fused_qkv", False))
        now = bool(getattr(self, "_primus_fused_qkv", False))
        if was != now:
            raise ValueError(
                f"the checkpoint was written with primus_diffusion_flux.fused_qkv={str(was).lower()}, this run has "
                f"{str(now).lower()}: set it to match (resume needs the same parameter names)"
            )
        was = bool(saved.get("flux_fused_linear1", False))
        now = bool(getattr(self, "_primus_fused_linear1", False))
        if was != now:
            raise ValueError(
                f"the checkpoint was written with primus_diffusion_flux.fused_linear1={str(was).lower()}, this run has "
                f"{str(now).lower()}: set it to match (the key holds each single block's to_qkv and proj_mlp as one linear1 "
                "parameter and keeps proj_out whole, so resume needs the same parameter names)"
            )
        was = bool(saved.get("flux_split_proj_out", False))
        now = bool(getattr(self, "_primus_split_proj_out", False))
        if was != now:
            raise ValueError(
                f"the checkpoint holds each single block's proj_out {'split into proj_out_attn and proj_out_mlp' if was else 'whole'}"
                f", this run has it {'split' if now else 'whole'}: resume needs the same parameter names. The split is made by "
                "primus_diffusion_flux.fused_single_mlp on the MXFP6 forward; with the key off, or with the A6W4 forward "
                "(primus_diffusion_precision.mxfp6_fprop_weight: mxfp4), proj_out stays whole"
            )

    def init_weights(self, seed: Optional[int] = None) -> None:
        """TorchTitan init, in the rules and draw order of the native ``Flux.init_weights`` (see ``init.py``)."""
        init_torchtitan(self, seed)

    @classmethod
    def load(cls, config, torch_dtype=None, device=None) -> "PrimusFluxTransformer":
        """Build the model from ``model.config``.

        * ``load_from_pretrained_path`` set: ``from_pretrained`` on a diffusers-format directory or hub id
          (``subfolder``: see :func:`resolve_subfolder`). ``init`` and ``seed`` are rejected here (the weights come from
          the checkpoint). A checkpoint whose keys differ from the model's (missing or unexpected) is refused, see
          :func:`load_pretrained_strict`.
        * otherwise a random-init model: ``variant`` (``schnell`` | ``dev``, default ``schnell``), optional ``arch``
          (diffusers constructor overrides, e.g. a tiny config), ``init`` (``torchtitan`` | ``default``; default
          ``torchtitan``), ``seed`` (``torchtitan``: every rank must draw the same weights; defaults to ``training.seed`` when
          unset, which also reproduces a native run; without either it is an error) and ``init_device`` (``cuda`` |
          ``cpu``; default: ``device``, the device the trainer runs on, when the caller passes one, else the current
          CUDA device when available, else CPU). The model is built and initialized on ``init_device`` so the draw
          uses that device's generator exactly as native does (CUDA and CPU streams differ). A full-size model needs
          48 GB in fp32 on that device (see the README for the host-memory cost of ``cpu``). ``device`` is ignored
          with ``load_from_pretrained_path`` (the weights are read to the host and the engine moves them).

        ``qk_norm_eps``: absent keeps the stock 1e-6 (or the ``primus_flux.json`` sidecar of a checkpoint saved by this
          path); ``null`` is the native/TorchTitan behaviour (aten's fp32-compute eps 1.19e-7); a number sets that value.
        """
        path = config.get("load_from_pretrained_path")
        if path:
            given = [k for k in ("init", "seed", "variant", "arch", "init_device") if k in config]
            if given:
                raise ValueError(
                    f"model.config {given} apply to random init, but load_from_pretrained_path is set: remove them"
                )
            subfolder = resolve_subfolder(path, config.get("subfolder"))
            kwargs = {"torch_dtype": torch_dtype} if torch_dtype is not None else {}
            model = load_pretrained_strict(cls, path, subfolder=subfolder, **kwargs)
            if "qk_norm_eps" not in config:
                sidecar = os.path.join(str(path), subfolder or "", SIDECAR)
                if os.path.isfile(sidecar):
                    with open(sidecar) as f:
                        eps = json.load(f)["qk_norm_eps"]
                    model.set_qk_norm_eps(None if eps is None else float(eps))
        else:
            variant = config.get("variant", "schnell")
            if variant not in VARIANTS:
                raise ValueError(f"unknown Flux variant {variant!r}; expected one of {sorted(VARIANTS)}")
            init = config.get("init", "torchtitan")
            if init not in ("torchtitan", "default"):
                raise ValueError(f"model.config.init must be 'torchtitan' or 'default', got {init!r}")
            seed = config.get("seed")
            if init == "torchtitan" and seed is None:
                raise ValueError(
                    "model.config.seed is required for init: torchtitan (every rank must draw the same weights; "
                    "it defaults to training.seed, so set training.seed or model.config.seed)"
                )
            init_device = config.get("init_device")
            if init_device is None:
                init_device = device  # the trainer's device (a gloo run on a GPU node is on the CPU)
            if init_device is None:
                init_device = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
            arch = {**VARIANTS[variant], **dict(config.get("arch") or {})}
            with torch.device(init_device):
                model = cls(**arch)
            if init == "torchtitan":
                model.init_weights(int(seed))
            if torch_dtype is not None:
                model = model.to(torch_dtype)
        if "qk_norm_eps" in config:
            eps = config["qk_norm_eps"]
            model.set_qk_norm_eps(None if eps is None else float(eps))
        return model
