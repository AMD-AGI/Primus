###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

# Adapted from Hugging Face diffusers (src/diffusers/models/transformers/transformer_wan.py)
# (Apache License 2.0), https://github.com/huggingface/diffusers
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

"""Wan head and tail outside the transformer blocks: patch embedding as a linear, compiled output head.

Two opt-in keys, both default off (``primus_diffusion_wan``):

* ``patch_embed_linear``: the patch embedding is a ``Conv3d`` whose stride equals its kernel, i.e. a reshape followed by
  one GEMM whose output is already ``[B, L, C]``. The stock forward runs the convolution, then flattens and transposes
  its ``[B, C, F, H, W]`` output and makes it contiguous; the linear form skips those copies. Values match the
  convolution to rounding (summation order), not bitwise. The parameters, state dict and sharding are unchanged: the
  convolution module stays and its weight is reshaped at run time.
* ``compile_head_tail``: the output head (shift/scale, fp32 LayerNorm, modulation, projection, unpatchify) runs through
  ``torch.compile`` (the per-block compile of ``primus_diffusion_compile`` covers the blocks only).

With a key set, the model's ``forward`` is replaced on the instance by the copy below of the diffusers 0.43
``WanTransformer3DModel.forward`` (the ``[B]`` timestep path); a test compares it with the installed diffusers forward, so
a diffusers bump that changes the forward fails the test instead of drifting. With neither key the stock forward runs
untouched. A per-token timestep (``[B, S]``, Wan 2.2 TI2V) is handled by the stock forward (logged once). One mechanism,
no module-level variant: a module-level linear would have to hand back the convolution's layout and lose the saving.

Refused at setup (the rows of ``trainer.wan_key_refusals()``): context parallelism (the CP hooks sit on the patch
embedding input and ``proj_out``), tensor or pipeline parallelism and LoRA (``primus_diffusion_lora.rank > 0``);
``compile_head_tail`` under ``sharding: ddp | zero1`` on several ranks (compile is not validated with DDP) and either key
under ``sharding: zero1_flat`` on several ranks (``check_sharding``). Refused when
the build hook runs: a diffusers whose ``WanTransformer3DModel.forward`` is not the code copied here (compared by a digest
of its syntax tree, ``FORWARD_DIGEST``) or that another patch has wrapped, and a patch embedding or ``proj_out`` that is
not the plain module (quantized, LoRA-wrapped, DTensor). No kernels live here: ``F.linear`` and ``torch.compile`` only.
"""

from __future__ import annotations

import logging
import types
from typing import Any, Mapping, Optional

import torch
import torch.nn.functional as F
from torch import nn

from primus.backends.diffusion.diffusers import options

_LOG = logging.getLogger(__name__)

LINEAR_KEY = "primus_diffusion_wan.patch_embed_linear"
COMPILE_KEY = "primus_diffusion_wan.compile_head_tail"
options.declare("primus_diffusion_wan", "patch_embed_linear")  # patch embedding as a linear (false)
options.declare("primus_diffusion_wan", "compile_head_tail")  # compile the output head (false)

#: after quantization (200), LoRA (250) and context parallelism (260), before compile prepare (290), AC (300), FSDP (400)
HEAD_TAIL_HOOK_ORDER = 270

_MARKER = "_primus_head_tail"

#: Digest of the diffusers ``WanTransformer3DModel.forward`` that ``build_forward`` copies (``pinned_source``: its syntax
#: tree without docstring and annotations, with the ``apply_lora_scale`` decorator). The same in diffusers 0.40.0 and
#: 0.43.0, the pinned version; 0.39.0's forward lacks the ``contiguous()`` after the patch embedding.
FORWARD_DIGEST = "881b1b419f5ac803262bda446626731152f6ecedcb51d3543cb986db0f05893e"


_RECOMPILE_NOTE = (
    "[compile_head_tail] the compiled output head is one function shared by every model instance in the process: they "
    "share its code object and dynamo's recompile budget (8 entries per code object; each distinct input shape, "
    "stride layout and grad mode is one entry, and with fullgraph=True reaching the limit raises). Keep shapes static "
    "and check TORCH_LOGS=recompiles."
)
_warned = False


def _warn_recompile_budget_once() -> None:
    global _warned
    if not _warned:
        _warned = True
        _LOG.warning(_RECOMPILE_NOTE)


def linear_option() -> bool:
    return options.flag(LINEAR_KEY, False)


def compile_option() -> bool:
    return options.flag(COMPILE_KEY, False)


def enabled() -> bool:
    return linear_option() or compile_option()


def log(message: str) -> None:
    """Rank-0 log line (never fails the run)."""
    _LOG.info(message)
    try:
        from primus.core.utils.module_utils import log_rank_0

        log_rank_0(f"[Primus:Diffusion] {message}")
    except Exception:  # logging must never fail the build
        _LOG.debug("rank-0 log line not written", exc_info=True)


#: The ``sharding`` value whose all-gather wait is a forward-pre-hook on the module that owns the weight
#: (``distributed/flat_buckets.py``); named here because this module does not import that one.
_FLAT_SHARDINGS = ("zero1_flat",)


def check_sharding(sharding: str, world_size: int) -> None:
    """Refused on several ranks: ``compile_head_tail`` under ``sharding: ddp | zero1`` (as ``compile.enable`` is: the
    perf policy pins compile off there), and either key under ``sharding: zero1_flat``. There the weights of a bucket are
    all-gathered after each optimizer step and waited in a forward-pre-hook of the module that owns the weight. The
    linear form reads the patch embedding's weight without calling that module, so it can read the weight of the
    previous step; the compiled head calls ``proj_out`` inside the traced region, and Dynamo cannot trace the wait
    (``Work.wait``) when ``proj_out`` alone owns a bucket. A single process has neither the DDP wrapper nor the buckets.
    """
    if world_size <= 1:
        return
    if sharding in _FLAT_SHARDINGS and enabled():
        keys = ", ".join(
            k for k, on in ((LINEAR_KEY, linear_option()), (COMPILE_KEY, compile_option())) if on
        )
        raise ValueError(
            f"{keys}: not supported with sharding {sharding}: the weight all-gather is waited in a forward-pre-hook of "
            f"the module that owns the weight; {LINEAR_KEY} reads the patch embedding's weight without calling that "
            f"module (it can read the previous step's weight) and {COMPILE_KEY} makes Dynamo trace the hook "
            "(Work.wait cannot be traced); use sharding: zero3 or zero2, or leave the key off"
        )
    if not compile_option():
        return
    from primus.backends.diffusion.diffusers.distributed import ddp

    if sharding in ddp.REPLICATED:
        raise ValueError(
            f"{COMPILE_KEY}: sharding {sharding} is not validated with compile (no compile evidence for DDP, as for "
            "primus_diffusion_compile.enable); leave compile_head_tail off"
        )


def _is_dtensor(t: Any) -> bool:
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        return False
    return isinstance(t, DTensor)


def check_forward(model: Any) -> None:
    """Refuse a diffusers whose ``WanTransformer3DModel.forward`` is not the code ``build_forward`` copies. The stock
    forward carries diffusers' ``apply_lora_scale`` decorator, whose one wrapper layer is looked through; a forward that
    another patch wrapped as well (a second layer), or any other change, does not match."""
    from primus.backends.diffusion.diffusers.models import pinned_source

    key = LINEAR_KEY if linear_option() else COMPILE_KEY
    stock = type(model).forward
    pinned_source.require(
        key,
        "WanTransformer3DModel.forward",
        getattr(stock, "__wrapped__", stock),
        FORWARD_DIGEST,
        "0.40.0 to 0.43.0",
    )


def check_model(model: Any) -> None:
    """Refuse a model the override cannot serve: no patch embedding / ``proj_out``, or either one not the plain module."""
    keys = ", ".join(k for k, on in ((LINEAR_KEY, linear_option()), (COMPILE_KEY, compile_option())) if on)
    for name in (
        "patch_embedding",
        "proj_out",
        "norm_out",
        "scale_shift_table",
        "condition_embedder",
        "rope",
    ):
        if getattr(model, name, None) is None:
            raise ValueError(f"{keys}: the model has no {name} (a Wan transformer is expected)")
    if "forward" in vars(model) and not getattr(model.forward, _MARKER, False):
        raise ValueError(
            f"{keys}: the model already has an instance forward (a diffusers hook, for example the context-parallel "
            "input split); replacing it would drop that hook"
        )
    check_forward(model)
    conv = model.patch_embedding
    if type(conv) is not nn.Conv3d or _is_dtensor(conv.weight):
        raise ValueError(
            f"{keys}: patch_embedding is {type(conv).__name__}, not a plain nn.Conv3d (quantized, LoRA-wrapped or "
            "tensor-parallel layers are not supported)"
        )
    proj = model.proj_out
    if type(proj) is not nn.Linear or _is_dtensor(proj.weight):
        raise ValueError(
            f"{keys}: proj_out is {type(proj).__name__}, not a plain nn.Linear (quantized fp8/mx, LoRA-wrapped or "
            "tensor-parallel layers are not supported)"
        )
    if linear_option() and not conv_is_patchify(conv):
        raise ValueError(
            f"{LINEAR_KEY}: patch_embedding (kernel {tuple(conv.kernel_size)}, stride {tuple(conv.stride)}, padding "
            f"{tuple(conv.padding)}) is not a non-overlapping patchify convolution"
        )


def conv_is_patchify(conv: nn.Conv3d) -> bool:
    """A ``Conv3d`` that is a reshape plus a GEMM: stride == kernel, no padding, dilation 1, one group."""
    return (
        tuple(conv.kernel_size) == tuple(conv.stride)
        and all(p == 0 for p in conv.padding)
        and all(d == 1 for d in conv.dilation)
        and conv.groups == 1
        and conv.padding_mode == "zeros"
    )


def patchify_linear(conv: nn.Conv3d, hidden_states: torch.Tensor) -> torch.Tensor:
    """``conv(hidden_states).flatten(2).transpose(1, 2)`` for a patchify ``Conv3d``: ``[B, L, C_out]`` (L = F'H'W')."""
    kt, kh, kw = conv.kernel_size
    b, c, f, h, w = hidden_states.shape
    f, h, w = (
        (f // kt) * kt,
        (h // kh) * kh,
        (w // kw) * kw,
    )  # Conv3d drops a remainder smaller than the kernel
    hidden_states = hidden_states[..., :f, :h, :w]
    x = hidden_states.reshape(b, c, f // kt, kt, h // kh, kh, w // kw, kw)
    x = x.permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(b, (f // kt) * (h // kh) * (w // kw), c * kt * kh * kw)
    return F.linear(x, conv.weight.reshape(conv.out_channels, -1), conv.bias)


def tail(model, hidden_states, temb, batch_size, post_f, post_h, post_w, p_t, p_h, p_w):
    """The output head of the diffusers forward for a ``[B, D]`` ``temb``: norm, modulate, project, unpatchify."""
    shift, scale = (model.scale_shift_table.to(temb.device) + temb.unsqueeze(1)).chunk(2, dim=1)
    shift = shift.to(hidden_states.device)
    scale = scale.to(hidden_states.device)
    hidden_states = (model.norm_out(hidden_states.float()) * (1 + scale) + shift).type_as(hidden_states)
    hidden_states = model.proj_out(hidden_states)
    hidden_states = hidden_states.reshape(batch_size, post_f, post_h, post_w, p_t, p_h, p_w, -1)
    hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
    return hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)


def build_forward(
    original_forward, use_linear: bool, use_compile: bool, compile_kwargs: Optional[Mapping[str, Any]] = None
):
    """The replacement ``forward`` (``original_forward``, the stock one, serves what this copy does not)."""
    from diffusers.models.modeling_outputs import Transformer2DModelOutput
    from diffusers.utils import apply_lora_scale

    run_tail = tail
    if use_compile:
        _warn_recompile_budget_once()
        kwargs = dict(compile_kwargs or {})
        kwargs["dynamic"] = False
        run_tail = torch.compile(tail, **kwargs)
    seen = set()

    def once(path: str) -> None:
        if path not in seen:
            seen.add(path)
            log(
                f"wan head/tail forward path: {path} "
                f"(patch_embed_linear={str(use_linear).lower()}, compile_head_tail={str(use_compile).lower()})"
            )

    @apply_lora_scale("attention_kwargs")
    def forward(
        self,
        hidden_states,
        timestep,
        encoder_hidden_states,
        encoder_hidden_states_image=None,
        return_dict=True,
        attention_kwargs=None,
    ):
        if timestep.ndim != 1:  # per-token timestep (Wan 2.2 TI2V): the stock forward
            once("stock forward (per-token timestep)")
            return original_forward(
                self,
                hidden_states,
                timestep,
                encoder_hidden_states,
                encoder_hidden_states_image,
                return_dict,
                attention_kwargs,
            )
        once("override")
        batch_size, num_channels, num_frames, height, width = hidden_states.shape
        p_t, p_h, p_w = self.config.patch_size
        post_f, post_h, post_w = num_frames // p_t, height // p_h, width // p_w

        rotary_emb = self.rope(hidden_states)
        if use_linear:
            hidden_states = patchify_linear(self.patch_embedding, hidden_states)
        else:
            hidden_states = self.patch_embedding(hidden_states)
            hidden_states = hidden_states.flatten(2).transpose(1, 2)
            hidden_states = hidden_states.contiguous()

        temb, timestep_proj, encoder_hidden_states, encoder_hidden_states_image = self.condition_embedder(
            timestep, encoder_hidden_states, encoder_hidden_states_image, timestep_seq_len=None
        )
        timestep_proj = timestep_proj.unflatten(1, (6, -1))
        if encoder_hidden_states_image is not None:
            encoder_hidden_states = torch.concat([encoder_hidden_states_image, encoder_hidden_states], dim=1)

        if torch.is_grad_enabled() and self.gradient_checkpointing:
            for block in self.blocks:
                hidden_states = self._gradient_checkpointing_func(
                    block, hidden_states, encoder_hidden_states, timestep_proj, rotary_emb
                )
        else:
            for block in self.blocks:
                hidden_states = block(hidden_states, encoder_hidden_states, timestep_proj, rotary_emb)

        output = run_tail(self, hidden_states, temb, batch_size, post_f, post_h, post_w, p_t, p_h, p_w)
        if not return_dict:
            return (output,)
        return Transformer2DModelOutput(sample=output)

    setattr(forward, _MARKER, True)
    return forward


def install(model: Any, compile_kwargs: Optional[Mapping[str, Any]] = None) -> Any:
    """Replace ``model.forward`` (the instance, not the class). Idempotent."""
    if getattr(getattr(model, "forward", None), _MARKER, False):
        return model
    check_model(model)
    stock = type(model).forward
    fn = build_forward(stock, linear_option(), compile_option(), compile_kwargs)
    model.forward = types.MethodType(fn, model)
    log(
        f"wan head/tail installed: patch_embed_linear={str(linear_option()).lower()}, "
        f"compile_head_tail={str(compile_option()).lower()}"
    )
    return model


class HeadTailBuildHook:
    name = "wan_head_tail"
    order = HEAD_TAIL_HOOK_ORDER

    def applies(self, model: Any, config: Any) -> bool:
        return enabled()

    def apply(self, model: Any, config: Any) -> Any:
        from primus.backends.diffusion.diffusers.compile.config import CompileConfig
        from primus.backends.diffusion.diffusers.distributed.state import (
            get_parallel_mesh,
        )

        pmesh = get_parallel_mesh()
        if pmesh is not None and pmesh.dims.cp > 1:
            raise ValueError(f"{LINEAR_KEY} / {COMPILE_KEY} is not supported with context parallelism")
        if (options.integer("primus_diffusion_lora.rank", 0) or 0) > 0 or int(
            getattr(getattr(config, "lora", None), "rank", 0) or 0
        ) > 0:
            raise ValueError(f"{LINEAR_KEY} / {COMPILE_KEY} is not supported with LoRA")
        cfg = CompileConfig.from_options()
        # the whole compile section but ``dynamic`` (``build_forward`` pins it to False): backend, fullgraph, mode and, where
        # the config has them, the Inductor ``options``, so the head compiles under the same settings as the blocks
        kwargs = {k: v for k, v in cfg.compile_kwargs().items() if k != "dynamic"}
        return install(model, kwargs)
