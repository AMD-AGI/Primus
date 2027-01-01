###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

# Adapted from Hugging Face diffusers
# (src/diffusers/models/transformers/transformer_wan.py) (Apache License 2.0),
# https://github.com/huggingface/diffusers
# Modified by Advanced Micro Devices, Inc.
#
# Copyright 2025 The Wan Team and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Wan 2.1 T2V on the diffusers path: a subclass of ``WanTransformer3DModel`` with the Primus hooks.

``predict`` takes the contract's ``timestep`` in ``[0, 1]`` and scales it by ``timestep_scale`` (default 1000, the
range the sinusoidal embedding was trained with). The cross-attention
context is zero-padded to ``text_len`` (512) as the Wan pipelines and the native backend do, so results match both.

Wan 2.2 A14B (two timestep-expert transformers) is ``models/wan/a14b.py``, a subclass of this model that trains one
expert per run.
"""

from __future__ import annotations

import json
import os
from typing import Any, Mapping, Optional

import torch
from diffusers import WanTransformer3DModel

from primus.backends.diffusion.diffusers.interface import (
    Capabilities,
    PpPlan,
    PrimusDiffusionModel,
    QuantFilters,
    TpHeadPlan,
    TpSequencePlan,
)
from primus.backends.diffusion.diffusers.metrics import flops as flops_lib
from primus.backends.diffusion.diffusers.models._loading import load_pretrained_strict
from primus.backends.diffusion.diffusers.models._subfolder import resolve_subfolder
from primus.backends.diffusion.diffusers.models.wan import fused_qkv
from primus.backends.diffusion.diffusers.models.wan.conditioning import (
    WanConditioningAdapter,
    wan_latent_stats,
)
from primus.backends.diffusion.diffusers.registry import register_model

#: sidecar next to ``save_pretrained`` output holding the Primus-only runtime settings (stock diffusers ignores it)
SIDECAR = "primus_wan.json"

#: The scale between the contract's sigma in [0, 1] and Wan's timestep embedding input.
NUM_TRAIN_TIMESTEPS = 1000


def wan_stage_forward(model, blocks, carry, shape, first, last):
    """One pipeline stage of ``WanTransformer3DModel.forward`` (T2V and I2V; ``distributed/pp.py`` installs it).

    The model's own non-block glue, in the stock order and with the stock arithmetic, around the ``blocks`` this stage
    owns: the first stage runs the preamble (rotary table, patch embedding, condition embedder, image/text context
    concat), a middle stage only the block loop, the last stage the block loop and the epilogue (output norm,
    projection, unpatchify). The block, attention and processor code is not copied; the prologue/epilogue glue is
    adapted from diffusers (see the file header). ``carry`` is ``(latents, timestep, text
    [, image])`` for the first stage and the previous stage's ``(hidden_states, encoder_hidden_states, timestep_proj,
    temb)`` otherwise; a non-last stage returns the 4-tuple, the last stage the prediction. ``shape`` is the latent
    shape ``(B, C, F, H, W)``: the rotary table reads only it, so every stage recomputes the table locally. The stage-glue test
    compares the composed stages with the stock forward bit for bit, so a diffusers change to the glue fails there.
    ``timestep`` must be ``[B]`` (Wan 2.2 TI2V's per-token ``[B, seq]`` timestep is not covered).
    """
    batch_size, _, num_frames, height, width = shape
    p_t, p_h, p_w = model.config.patch_size
    rotary_emb = model.rope(torch.empty(shape, device="meta"))  # reads only .shape
    if first:
        hidden_states, timestep, encoder_hidden_states, *image = carry
        if timestep.ndim != 1:
            raise ValueError(
                f"pipeline parallelism covers a per-sample timestep [B]; got a timestep of shape "
                f"{tuple(timestep.shape)} (Wan 2.2 TI2V per-token timesteps are not supported)"
            )
        hidden_states = model.patch_embedding(hidden_states)
        hidden_states = hidden_states.flatten(2).transpose(1, 2)
        hidden_states = hidden_states.contiguous()
        temb, timestep_proj, encoder_hidden_states, encoder_hidden_states_image = model.condition_embedder(
            timestep, encoder_hidden_states, image[0] if image else None, timestep_seq_len=None
        )
        timestep_proj = timestep_proj.unflatten(1, (6, -1))
        if encoder_hidden_states_image is not None:
            encoder_hidden_states = torch.concat([encoder_hidden_states_image, encoder_hidden_states], dim=1)
    else:
        hidden_states, encoder_hidden_states, timestep_proj, temb = carry
    for block in blocks:
        hidden_states = block(hidden_states, encoder_hidden_states, timestep_proj, rotary_emb)
    if not last:
        return hidden_states, encoder_hidden_states, timestep_proj, temb
    shift, scale = (model.scale_shift_table + temb.unsqueeze(1)).chunk(2, dim=1)
    hidden_states = (model.norm_out(hidden_states.float()) * (1 + scale) + shift).type_as(hidden_states)
    hidden_states = model.proj_out(hidden_states)
    hidden_states = hidden_states.reshape(
        batch_size, num_frames // p_t, height // p_h, width // p_w, p_t, p_h, p_w, -1
    )
    hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
    return hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)


def wan_first_args(model, latents, timestep, conditioning):
    """The first stage's positional arguments: what ``PrimusWanTransformer.predict`` passes to the stock forward."""
    args = (latents, timestep * model.timestep_scale, conditioning["encoder_hidden_states"])
    image = conditioning.get("encoder_hidden_states_image")
    return args if image is None else args + (image,)


@register_model(WanTransformer3DModel, name="wan")
class PrimusWanTransformer(PrimusDiffusionModel, WanTransformer3DModel):
    INTERFACE_VERSION = 1
    #: the projection-fusion build hook (``distributed/projection_fusion.py``) fuses this model on this key
    projection_fusion_key = fused_qkv.KEY
    capabilities = Capabilities(
        cp=True,
        tp=True,
        pp=True,
        fp8=True,
        mx=True,
        lora=True,
        varlen=True,
        reference_objective_profiles=True,
    )
    #: the model input is ``sigma * timestep_scale``; the trainer sets it from the objective profile. Saved in the
    #: ``primus_wan.json`` sidecar.
    timestep_scale: float = float(NUM_TRAIN_TIMESTEPS)
    #: name of the objective profile the weights were trained under (informational; saved in the sidecar)
    objective_profile: str = "generic"
    #: the profile a loaded ``primus_wan.json`` recorded (None for a checkpoint without a sidecar)
    sidecar_objective_profile: Optional[str] = None

    def predict(self, latents, timestep, conditioning, guidance=None):
        """``latents`` ``[B, C, F, H, W]``; ``timestep`` ``[B]`` in [0, 1] (or ``[B, seq]`` per token, for
        TI2V's separated timestep); ``conditioning["encoder_hidden_states"]`` ``[B, L, text_dim]``.

        Under context parallelism the video tokens are split evenly over the CP ranks (the text context is not
        split); a latent shape whose token count does not divide by the CP degree is refused here, by name."""
        if getattr(self, "pp_stage", None) is not None:
            raise RuntimeError(
                "this rank holds pipeline stage %d of %d: the model cannot predict on its own (use the pipeline engine)"
                % self.pp_stage
            )
        # the chunks of a virtual rank (two per rank, or a slice run)
        if getattr(self, "pp_stages", None) is not None:
            raise RuntimeError(
                "this rank holds pipeline stages %s: the model cannot predict on its own (use the pipeline engine)"
                % (tuple(self.pp_stages),)
            )
        from primus.backends.diffusion.diffusers.attention.cp import require_even_split

        require_even_split(
            self,
            video_tokens=self.video_tokens(latents),
            hint="the text is not split, so change the resolution or frame count so that the video token count divides",
        )
        if getattr(self, "_ffn_down_fused", False) and timestep.ndim >= 2:
            raise ValueError(
                "primus_diffusion_wan.ffn_down_fused takes one timestep per sample ([B]); a per-token timestep "
                f"(shape {tuple(timestep.shape)}, Wan 2.2 TI2V) has a per-token gate the fused op does not support"
            )
        return self(
            hidden_states=latents,
            timestep=timestep * self.timestep_scale,
            encoder_hidden_states=conditioning["encoder_hidden_states"],
            encoder_hidden_states_image=conditioning.get("encoder_hidden_states_image"),
            return_dict=False,
        )[0]

    def video_tokens(self, latents) -> int:
        """Sequence length of one sample after the patch embedding: ``(F/pf) * (H/ph) * (W/pw)`` for latents
        ``[B, C, F, H, W]``."""
        pf, ph, pw = self.config.patch_size
        _, _, f, h, w = latents.shape
        return (f // pf) * (h // ph) * (w // pw)

    def copy_runtime_settings(self, other: "PrimusWanTransformer") -> None:
        """Copy the settings that live outside the diffusers config onto ``other`` (a model rebuilt from this one's
        config, e.g. by the export path)."""
        other.timestep_scale, other.objective_profile = self.timestep_scale, self.objective_profile

    def save_pretrained(self, save_directory, *args, **kwargs):
        """Stock ``save_pretrained`` plus the ``primus_wan.json`` sidecar (timestep scale, objective profile). A model
        with fused qkv/kv projections (``primus_diffusion_wan.fused_qkv``) is saved through an unfused meta copy, so the
        files carry the stock diffusers names."""
        if getattr(self, "_primus_fused_qkv", False):
            import torch

            state = self.state_dict()  # a fresh dict: stock_state_dict may consume it
            if any(fused_qkv._is_dtensor(t) for t in state.values()):
                raise ValueError(
                    "a sharded (DTensor) fused-qkv model cannot be saved directly: use DiffusersEngine.save_pretrained"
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
                json.dump(self._sidecar_payload(), f)
        return out

    def _sidecar_payload(self) -> dict:
        """What ``primus_wan.json`` holds (subclasses add their own runtime settings)."""
        return {"timestep_scale": self.timestep_scale, "objective_profile": self.objective_profile}

    def _apply_sidecar(self, saved: dict) -> None:
        """Restore the runtime settings a ``primus_wan.json`` recorded."""
        self.timestep_scale = float(saved.get("timestep_scale", self.timestep_scale))
        self.objective_profile = str(saved.get("objective_profile", self.objective_profile))
        self.sidecar_objective_profile = saved.get("objective_profile")

    def fsdp_wrap_units(self):
        # a pipeline stage keeps its blocks in an nn.ModuleDict (original index keys): iterate the modules, not the keys
        return (
            list(self.blocks.values()) if isinstance(self.blocks, torch.nn.ModuleDict) else list(self.blocks)
        )

    def pp_plan(self) -> PpPlan:
        """Pipeline stages: blocks split contiguously, the embedders on the first stage, the output norm and
        projection on the last, the parameter-free ``rope`` on every stage (it recomputes the rotary table locally).
        """
        return PpPlan(
            blocks="blocks",
            prologue=("patch_embedding", "condition_embedder"),
            epilogue=("norm_out", "proj_out", "scale_shift_table"),
            forward=wan_stage_forward,
            first_args=wan_first_args,
        )

    def _tp_attentions(self):
        """``(name, WanAttention)`` of every self- and cross-attention module."""
        return [
            (f"blocks.{i}.{a}", getattr(blk, a))
            for i, blk in enumerate(self.blocks)
            for a in ("attn1", "attn2")
        ]

    def tp_plan(self):
        """attention heads and the FFN of every block.

        Q/K/V (and the I2V ``add_k_proj`` / ``add_v_proj``) are column-parallel, so rank ``r`` owns the whole heads
        ``[r * H/tp, (r + 1) * H/tp)``; ``to_out.0`` is row-parallel (forward all-reduce, replicated bias); the FFN is
        colwise / rowwise as before. The QK norms (one RMSNorm over all heads) and ``attn.heads`` are handled by
        :meth:`tp_head_plan`. Everything else is replicated: ``norm1/2/3``, ``scale_shift_table``, the embedders,
        ``rope`` and ``proj_out``.

        The embedders, ``time_proj`` and ``proj_out`` stay replicated. AutoModel's
        ``WanParallelizationStrategy`` shards them too, but FSDP2 already shards the parameters (no memory saved), their
        compute is negligible, and they add collectives (a backward all-gather of ``seq x dim`` for ``proj_out``; for
        Wan 2.2 TI2V's per-token timesteps a forward all-gather of ``[B, seq, 6 * dim]``) and need non-default layouts
        that fail at the first forward rather than at setup.
        """
        from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel

        plan = {}
        for name, attn in self._tp_attentions():
            for proj in ("to_q", "to_k", "to_v"):
                plan[f"{name}.{proj}"] = ColwiseParallel()
            if attn.add_k_proj is not None:
                plan[f"{name}.add_k_proj"] = ColwiseParallel()
                plan[f"{name}.add_v_proj"] = ColwiseParallel()
            plan[f"{name}.to_out.0"] = RowwiseParallel()
        for i in range(len(self.blocks)):
            plan[f"blocks.{i}.ffn.net.0.proj"] = ColwiseParallel()
            plan[f"blocks.{i}.ffn.net.2"] = RowwiseParallel()
        return plan

    def tp_head_plan(self):
        norms = []
        for name, attn in self._tp_attentions():
            norms += [f"{name}.norm_q", f"{name}.norm_k"]
            if attn.add_k_proj is not None:
                norms.append(f"{name}.norm_added_k")
        return TpHeadPlan(
            heads=self.config.num_attention_heads,
            attention=[name for name, _ in self._tp_attentions()],
            norms=norms,
        )

    def tp_sequence_plan(self):
        """Opt-in sequence parallelism under TP (``parallelism.tp_sequence_parallel``), torchtitan's layout.

        The residual stream between the blocks is the local ``[B, S / tp, D]`` token shard. ``patch_embedding`` hands each
        rank its token range (``ScatterTokens``; the 3-D RoPE frequencies stay full length because attention runs on the
        gathered sequence), and ``norm_out`` gathers it back in front of the replicated head. In a block the norms, the
        modulation (``[B, 1, D]``: the same for every token), the gates and the residual adds run on the local tokens;
        ``attn1``, ``attn2`` and ``ffn`` all-gather their input (``Shard(1)`` to ``Replicate``, one gather feeding
        q/k/v, whose backward is one reduce-scatter) and ``to_out.0`` / ``ffn.net.2`` reduce-scatter their output
        (``RowwiseParallel(output_layouts=Shard(1))``). The text context stays replicated (cross-attention reads it for
        K/V only). ``scale_shift_table`` and the ``norm2`` affine are applied to local tokens, so their gradients are partial
        sums over ``tp`` (``partial_grad_params``); the timestep projection's gradient is summed at the embedder
        (``ReplicatedCondition``). Per-token timestep embeddings (Wan 2.2 TI2V) are refused at the first forward.
        """
        from torch.distributed.tensor import Replicate, Shard
        from torch.distributed.tensor.parallel import (
            PrepareModuleInput,
            RowwiseParallel,
        )

        from primus.backends.diffusion.diffusers.distributed.tp_sp import (
            ReplicatedCondition,
            ScatterTokens,
        )

        styles = {
            "patch_embedding": ScatterTokens(),
            "condition_embedder": ReplicatedCondition(),
            "norm_out": PrepareModuleInput(
                input_layouts=Shard(1), desired_input_layouts=Replicate(), use_local_output=True
            ),
        }
        partial = []
        for i, block in enumerate(self.blocks):
            name = f"blocks.{i}"
            for attn in ("attn1", "attn2"):
                # WanTransformerBlock calls ``attn(hidden_states, encoder_hidden_states, attention_mask, rotary_emb)``
                # positionally (diffusers 0.43.0): only the hidden states are gathered, the text stays replicated.
                styles[f"{name}.{attn}"] = PrepareModuleInput(
                    input_layouts=(Shard(1), None, None, None),
                    desired_input_layouts=(Replicate(), None, None, None),
                )
                styles[f"{name}.{attn}.to_out.0"] = RowwiseParallel(output_layouts=Shard(1))
            styles[f"{name}.ffn"] = PrepareModuleInput(
                input_layouts=Shard(1), desired_input_layouts=Replicate()
            )
            styles[f"{name}.ffn.net.2"] = RowwiseParallel(output_layouts=Shard(1))
            partial.append(f"{name}.scale_shift_table")
            partial += [
                f"{name}.norm2.{p}" for p, _ in block.norm2.named_parameters()
            ]  # none when norm2 is Identity
        return TpSequencePlan(styles=styles, partial_grad_params=partial)

    def ac_ffn_up_linears(self):
        """Each block's FFN up-projection (``dim -> ffn_dim``), whose output selective AC can keep."""
        blocks = self.blocks.values() if isinstance(self.blocks, torch.nn.ModuleDict) else self.blocks
        return [block.ffn.net[0].proj for block in blocks]

    def ac_qkv_linears(self):
        """Each block's self-attention ``to_q``, ``to_k``, ``to_v`` (three per block, in block order; the one fused
        ``to_qkv`` when ``primus_diffusion_wan.fused_qkv`` is on), whose outputs selective AC can keep
        (``primus_diffusion_parallel.keep_qkv_outputs``)."""
        if getattr(self, "_primus_fused_qkv", False):
            return [block.attn1.to_qkv for block in self.blocks]
        return [
            lin for block in self.blocks for lin in (block.attn1.to_q, block.attn1.to_k, block.attn1.to_v)
        ]

    def ac_qkv_linears_per_block(self) -> int:
        """How many linears :meth:`ac_qkv_linears` lists per block: 3, or 1 when the projections are fused."""
        return 1 if getattr(self, "_primus_fused_qkv", False) else 3

    def fuse_qkv_for_training(self) -> int:
        """Fuse each block's self-attention ``to_q/to_k/to_v`` into ``to_qkv`` and cross-attention ``to_k/to_v`` into
        ``to_kv``, deleting the originals (``primus_diffusion_wan.fused_qkv``; ``models/wan/fused_qkv.py``). Run before
        quantization, LoRA, AC, FSDP and the optimizer. Idempotent; refuses a partially fused model. Returns the
        blocks fused."""
        count, _ = fused_qkv.fuse_blocks(list(self.blocks))
        self._primus_fused_qkv = True
        fused_qkv.log(f"fused qkv: {count} self-attention to_qkv, {count} cross-attention to_kv")
        return count

    def export_splits(self):
        """``{fused name: [(stock name, row offset, rows), ...]}`` while the projections are fused, else ``None``."""
        if not getattr(self, "_primus_fused_qkv", False):
            return None
        return fused_qkv.split_table(self)

    def stock_state_dict(self, state: Mapping[str, Any]) -> dict:
        """``state`` (a mutable state dict of this model, full tensors) with the fused entries split back to the stock
        diffusers names (cloned row blocks); every other entry is passed through uncopied under its clean name. This
        **consumes and empties** ``state`` (each fused tensor is popped before it is split), so the host never holds a
        fused tensor and its split copy together. Not fused: returns a copy of ``state`` and leaves it intact.
        """
        from primus.backends.diffusion.diffusers.export.names import clean_name

        splits = self.export_splits()
        if not splits:
            return dict(state)
        out = {}
        for key in list(state):
            name = clean_name(key)
            pieces = splits.get(name)
            value = state.pop(key)
            if pieces is None:
                out[name] = value
            else:
                out.update(fused_qkv.split_rows(value.detach(), pieces))
                del value
        return out

    def runtime_state(self) -> Mapping[str, Any]:
        state = dict(super().runtime_state())
        if getattr(self, "_primus_fused_qkv", False):
            state["wan_fused_qkv"] = True  # recorded only when fused: unfused checkpoints stay byte-identical
        return state

    def check_resume_state(self, saved) -> None:
        super().check_resume_state(saved)
        was = bool(dict(saved or {}).get("wan_fused_qkv", False))  # a missing record means unfused
        now = bool(getattr(self, "_primus_fused_qkv", False))
        if was != now:
            raise ValueError(
                f"the checkpoint was written with primus_diffusion_wan.fused_qkv={str(was).lower()}, this run has "
                f"{str(now).lower()}: set it to match (resume needs the same parameter names)"
            )

    def use_ffn_down_fused(self, limit=None) -> int:
        """Run each block's FFN down-projection + gated residual as one Primus-Turbo op whose output selective AC keeps
        (``primus_diffusion_wan.ffn_down_fused``; ``models/wan/ffn_down_fused.py``). Refuses a DTensor, frozen or non-plain
        FFN-down; fp32 parameters need bf16 autocast at run time; a per-token timestep (TI2V) is refused when it
        reaches the model. ``limit``: switch only the first ``limit`` blocks (the checkpointed ones; the rest keep the
        stock forward). Returns the blocks switched."""
        from primus.backends.diffusion.diffusers.models.wan import ffn_down_fused

        count = ffn_down_fused.enable(list(self.blocks)[:limit])
        self._ffn_down_fused = True
        return count

    def quant_filters(self) -> QuantFilters:
        # The transformer-block linears; embeddings, modulation tables, norms and the output projection stay
        # in high precision (the numerics recipe of the native backend and the Wan reference).
        return QuantFilters(include=("blocks.*",), exclude=("*norm*",))

    def _flops_rules(self, latents, conditioning, txt=None):
        """``(rules, default_tokens, txt, ctx_img)``: how many positions each linear/conv layer of one sample runs on;
        ``txt`` is the text length to count (default: the conditioning's padded width)."""
        c = self.config
        _, _, f, h, w = latents.shape
        pf, ph, pw = c.patch_size
        img = (f // pf) * (h // ph) * (w // pw)
        txt = conditioning["encoder_hidden_states"].shape[1] if txt is None else txt
        image_ctx = conditioning.get("encoder_hidden_states_image")
        ctx_img = 0 if image_ctx is None else image_ctx.shape[1]
        rules = [  # first match wins; unlisted layers see the image tokens
            ("blocks.*.attn2.to_k", txt),
            ("blocks.*.attn2.to_v", txt),
            (
                "blocks.*.attn2.to_kv",
                txt,
            ),  # fused k/v (primus_diffusion_wan.fused_qkv): text tokens, not image
            ("blocks.*.attn2.add_k_proj", ctx_img),
            ("blocks.*.attn2.add_v_proj", ctx_img),
            ("condition_embedder.text_embedder", txt),
            ("condition_embedder.image_embedder", ctx_img),
            ("condition_embedder", 1),  # timestep embedder and projection: one position per sample
        ]
        return rules, img, txt, ctx_img

    def flops_per_sample(self, latents, conditioning):
        """Training FLOPs of one sample, for MFU (analytic; conventions as ``PrimusFluxTransformer``).

        * Linear/conv layers: 2*in*out per position, 3x for training (forward + backward), 2x for a layer whose
          weight is frozen (LoRA base layers). Positions: image tokens ``(F/pf)*(H/ph)*(W/pw)`` for the patch
          embedding, the blocks' q/out/FFN and ``proj_out``; the context length for cross-attention ``to_k/to_v`` and
          the text embedder; 1 for the timestep embedder and time projection. LoRA adapters follow the layer they wrap.
        * Attention matmuls (QK^T and PV, ``4*q*kv*heads*head_dim`` per call): self-attention over the image
          tokens and cross-attention from image to context tokens, in every block, 3x for training. Full attention
          is counted (no causal halving) and the context at its padded length (``text_len`` 512 from the adapter),
          since that is what runs. With packed text (``primus_diffusion_varlen``) every text position (the text
          embedder, the cross-attention ``to_k/to_v`` and the cross-attention matmuls) is counted at each sample's
          real length (the ``text_packing`` of the conditioning), the mean over the batch: what the samples cost run
          alone, so the padded rows, which the projections and the sdpa backend still compute, are not model work.
          Softmax, norms, RoPE and other elementwise work are ignored.
        * I2V checkpoints add image-context tokens (``encoder_hidden_states_image``): their embedder, the blocks'
          ``add_k_proj/add_v_proj`` and the extra attention are counted. (Stock diffusers splits the concatenated
          context at ``shape[1] - 512``, so the text context must be 512 tokens for this to describe the forward.)
        * Not counted: activation-checkpoint recompute (MFU measures model work). The activation gradient of the
          first layers (patch embedding, embedders: their inputs are data) is counted as if it ran (see
          ``matmul_flops``). TI2V's per-token ``[B, seq]`` timestep runs the timestep embedder and projection on
          ``seq`` positions instead of one, about 1-2% more than reported; the hook never sees the timestep, so it
          cannot count that.
        """
        padded = conditioning["encoder_hidden_states"].shape[1]
        return flops_lib.per_sample_over_text_rows(
            lambda txt: self._flops_at(latents, conditioning, txt), conditioning, padded
        )

    def _flops_at(self, latents, conditioning, txt):
        """:meth:`flops_per_sample` of one sample whose text has ``txt`` positions."""
        rules, img, txt, ctx_img = self._flops_rules(latents, conditioning, txt)
        c = self.config
        layers = flops_lib.matmul_flops(self, rules, default_tokens=img, training=True)
        heads, dim = c.num_attention_heads, c.attention_head_dim
        per_block = flops_lib.attention_flops(img, img, heads, dim) + flops_lib.attention_flops(
            img, txt, heads, dim
        )
        if ctx_img:
            per_block += flops_lib.attention_flops(img, ctx_img, heads, dim)
        return layers + flops_lib.training_flops(c.num_layers * per_block)

    def normalize_latents(self, latents):
        """Raw VAE posterior -> model space, ``(x - mean) / std`` per channel (Wan 2.1 VAE, 16 channels)."""
        mean, std = wan_latent_stats(latents.shape[1], latents)
        return ((latents.float() - mean) / std).to(latents.dtype)

    def denormalize_latents(self, latents):
        mean, std = wan_latent_stats(latents.shape[1], latents)
        return (latents.float() * std + mean).to(latents.dtype)

    def conditioning_adapter(self, normalize_latents: bool = False) -> WanConditioningAdapter:
        """Encoded Wan datasets hold model-space latents; pass ``normalize_latents=True`` for a raw-posterior
        dataset."""
        return WanConditioningAdapter(
            text_len=512,
            text_dim=self.config.text_dim,
            normalize_fn=self.normalize_latents if normalize_latents else None,
        )

    def meta_init_module(self, name, module, generator) -> bool:
        """Seeded init of the parameters ``reset_parameters`` does not cover: the modulation tables
        (``scale_shift_table``, ``randn / dim ** 0.5`` as diffusers draws them)."""
        table = module._parameters.get("scale_shift_table")
        if table is None:
            return False
        with torch.no_grad():
            table.copy_(torch.randn(tuple(table.shape), generator=generator) / table.shape[-1] ** 0.5)
        for key, p in module._parameters.items():
            if key != "scale_shift_table" and p is not None:
                return False  # a module with other own parameters is not a pure table holder
        return True

    @classmethod
    def load(cls, config, torch_dtype=None, meta=False) -> "PrimusWanTransformer":
        """``from_pretrained`` on a diffusers-format directory or hub id. ``subfolder``: see
        :func:`resolve_subfolder` (an explicit value, ``''`` for none, wins). A checkpoint whose keys differ from
        the model's (missing or unexpected) is refused, see :func:`load_pretrained_strict`.

        Without ``load_from_pretrained_path``: a random-init model from ``arch`` (``WanTransformer3DModel`` constructor
        overrides) and ``seed`` (both required). Every module draws from a generator seeded by ``(seed, module name)``
        (``models/meta_build.py``), so the weights are the same for any pipeline layout.

        ``meta`` (the trainer under ``pp_size > 1``; ``True`` or ``"meta"`` = strict): build on the meta device and let the
        build hooks allocate and fill only the stage's blocks; a checkpoint that is not a local safetensors directory is built
        in full unless ``meta == "meta"``."""
        import os

        from primus.backends.diffusion.diffusers.models import meta_build

        path = config.get("load_from_pretrained_path")
        if not path:
            arch, seed = config.get("arch"), config.get("seed")
            if arch is None or seed is None:
                raise ValueError(
                    "model.config.load_from_pretrained_path is required (or arch and seed, for a random-init model)"
                )
            factory = lambda: cls(**dict(arch))  # noqa: E731
            if meta:
                return meta_build.build_on_meta(factory, meta_build.MetaBuild(seed=int(seed)), torch_dtype)
            return meta_build.build_seeded(factory, int(seed), "cpu", torch_dtype)
        given = [k for k in ("arch", "seed") if k in config]
        if given:
            raise ValueError(
                f"model.config {given} apply to random init, but load_from_pretrained_path is set: remove them"
            )
        subfolder = resolve_subfolder(path, config.get("subfolder"))
        if meta:
            model = meta_build.pretrained_on_meta(cls, path, subfolder, torch_dtype, meta)
            if model is not None:
                sidecar = os.path.join(str(path), subfolder or "", SIDECAR)
                if os.path.isfile(sidecar):
                    with open(sidecar) as f:
                        model._apply_sidecar(json.load(f))
                return model
        kwargs = {"torch_dtype": torch_dtype} if torch_dtype is not None else {}
        model = load_pretrained_strict(cls, path, subfolder=subfolder, **kwargs)
        sidecar = os.path.join(str(path), subfolder or "", SIDECAR)
        if os.path.isfile(sidecar):  # a checkpoint saved by this path: restore the runtime settings
            with open(sidecar) as f:
                saved = json.load(f)
            model._apply_sidecar(saved)
        return model
