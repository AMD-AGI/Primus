###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Flux single-block MLP and out-projection as Primus-Turbo's ``mlp_proj_fp6`` (``primus_diffusion_flux.fused_single_mlp``).

With ``primus_diffusion_precision.linear: mxfp6`` a single block runs ``proj_mlp`` -> tanh GELU -> concatenation with the
attention output -> ``proj_out`` as two ``Float6Linear`` GEMMs around two tensor passes: Inductor writes the bias, the
GELU and the concatenation into one ``[tokens, 15360]`` bf16 buffer, and the MXFP6 packer of ``proj_out`` reads the whole
buffer; backward does the same around the GELU's gradient. ``proj_out`` contracts over ``[attention | MLP]``, so its
weight splits by columns and the projection is the sum of two GEMMs: ``attention @ W[:, :D].T + gelu(...) @ W[:, D:].T``.
This key binds Turbo's ``mlp_proj_fp6``, which computes exactly that on MXFP6 GEMMs (the composition Megatron's local MXFP6
single block uses), with the bias and the GELU applied inside the packer that writes the activation's operand (forward) and
fc1's output gradient (backward), so neither the activation, nor its gradient, nor the concatenation is written to HBM. The
op, the packers and the GEMMs are Primus-Turbo's (``primus_turbo.pytorch.ops.mlp_proj_fp6``); this module only wires them,
with no kernel and no autograd of its own. The MXFP6 / MXFP4 backward, the GEMM backend and the operand layout are the
``Float6QuantConfig`` of the linears, which the op takes as it takes it from ``gemm_fp6``.

What is not bit-identical to the unfused block: the K split (two bf16-rounded GEMM outputs summed, not one accumulation over
15360), the packer's GELU rounding (``2 / (1 + exp(-2u))``), fc1's bias gradient from the packer's column sums; so the
precision gate applies before any default flip.

``proj_out`` is split into two parameters at build (``models/flux/split_proj_out.py``, the reverse of ``fused_qkv``):
``proj_out_attn`` (``weight [H, Ko]``, the bias) and ``proj_out_mlp`` (``weight [H, F]``), both ``Float6Linear``s of
``proj_out``'s config, bitwise copies of its columns. The op reads them in place, so there is no copy of a weight half per
forward and no concatenation of the weight gradient per backward (the packers read a contiguous row-major operand, which a
column slice of one ``[H, Ko + F]`` parameter is not). Exports and ``save_pretrained`` write the stock ``proj_out`` back; a DCP
resume checkpoint keeps the split names and must be resumed with the same setting (``check_resume_state``).

The forward is bound to the single-block *instances* (``module.forward = MethodType(...)``), as ``fused_ops`` does, so a
run without the key and every other model in the process keep diffusers' code. The bound forward is the pinned
``FluxSingleTransformerBlock.forward`` (diffusers 0.38.0 to 0.43.0) with ``act_mlp(proj_mlp(x))``, the concatenation and
``proj_out`` as one op; it clones its outputs when ``PrimusFluxTransformer.prepare_for_compile`` asks for it, as the other
bound single blocks do.

A request that cannot be honoured **raises** at model build: Primus-Turbo without ``mlp_proj_fp6``, a diffusers
single-block forward other than the pinned one, a block that is not ``proj_mlp`` -> tanh GELU -> concat -> ``proj_out``
(whose attention and MLP widths are not multiples of 256, which the op's GEMMs need),
a linear that is not a ``Float6Linear`` (precision other than ``mxfp6``), a ``Float6Linear`` with a forward-precision switch
(``heal_config`` / ``fprop_override``, which the fused forward would not follow), blocks whose
``Float6Linear`` configs differ (a group of ``primus_diffusion_precision.groups`` in another mode: all single blocks share one
config, or the key is refused), a frozen, hooked or DTensor linear, an instance ``forward`` already on the block, LoRA, and
tensor / pipeline / context parallelism (trainer setup). What is decided per call stays a fallback to the stock expression:
a non-CUDA or non-BF16 activation, fewer tokens than ``min_tokens``, and ``eval()`` mode with ``eval_precision: bf16``.

Tokens are zero-padded to 256 and sliced back, as ``Float6Linear`` does. The padded rows of the activation's operand hold
``gelu(b1)`` rather than zero (the activation is computed after the padding); their output gradient is zero, so no gradient
changes, and only the scale of a 32-token column block that straddles the padding differs from the unfused chain's. Training
shapes are multiples of 256 and take no padding.

The build hook runs at order 215: after quantization (200, which makes the ``Float6Linear``s) and the double-block feed-forward
key (210), before the LoRA slot (250), context parallelism, activation checkpointing, compile preparation and FSDP.
"""

from __future__ import annotations

import logging
import types
from typing import Any, Callable, Dict

import torch
from torch import nn

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.models.flux import fused_forwards as fwd
from primus.backends.diffusion.diffusers.models.flux import split_proj_out
from primus.backends.diffusion.diffusers.models.flux.fused_ops import (
    _FLAG as FUSED_OPS_FLAG,
)
from primus.backends.diffusion.diffusers.models.flux.fused_ops import (
    LN_MODULATE_KEY,
    _with_fresh_outputs,
    lora_active,
    turbo_ops,
)
from primus.backends.diffusion.diffusers.quantization.precision import MXFP6_ALIGN
from primus.backends.diffusion.diffusers.quantization.turbo import (
    Float6Linear,
    _compute,
    _pad_tokens,
)

_LOG = logging.getLogger(__name__)

SECTION = "primus_diffusion_flux"
KEY = f"{SECTION}.fused_single_mlp"
options.declare(
    SECTION, "fused_single_mlp"
)  # run the single-block MLP + proj_out as Turbo's mlp_proj_fp6 (false)

FUSED_SINGLE_MLP_HOOK_ORDER = 215
_FLAG = "_primus_flux_fused_single_mlp"  # on every single block that was bound

#: how many times the fused op was called by an eager (not compiled) forward since :func:`reset_calls`; a compiled
#: forward is traced once and not counted (the profiler trace is the evidence there). No logging inside the forward:
#: under ``fullgraph`` a logger call in a compiled frame is an error.
_CALLS = 0


def option() -> bool:
    return options.flag(KEY, False)


def log(message: str) -> None:
    _LOG.info(message)
    try:
        from primus.core.utils.module_utils import log_rank_0

        log_rank_0(f"[Primus:Diffusion] {message}")
    except Exception:  # logging must never fail the build
        _LOG.debug("rank-0 log line not written", exc_info=True)


def call_count() -> int:
    return _CALLS


def reset_calls() -> None:
    global _CALLS
    _CALLS = 0


def taken(hidden_states: torch.Tensor, dtype: torch.dtype) -> bool:
    """Whether the fused op serves this call: a CUDA activation, computing in BF16 (``gemm_fp6`` writes BF16 only).
    A module global that tests lift to run the fake op on CPU."""
    return hidden_states.is_cuda and dtype == torch.bfloat16


# --- build-time checks -----------------------------------------------------------------------


def _check_pinned() -> None:
    """The bound forward re-implements diffusers' ``FluxSingleTransformerBlock.forward`` (0.38.0 to 0.43.0); refuse any
    other source."""
    from diffusers.models.transformers.transformer_flux import (
        FluxSingleTransformerBlock,
    )

    if fwd.digest(FluxSingleTransformerBlock.forward) != fwd.SINGLE_FORWARD_DIGEST:
        raise ValueError(
            f"{KEY} replaces diffusers 0.38.0's to 0.43.0's FluxSingleTransformerBlock.forward; it differs "
            "(another diffusers version, or another patch wrapped it)"
        )


def _is_dtensor(t: Any) -> bool:
    return hasattr(t, "full_tensor") or type(t).__name__ == "DTensor"


def check_block(where: str, block: nn.Module) -> None:
    """Raise ``ValueError`` unless the single block ``block`` (named ``where``) is ``proj_mlp`` -> tanh GELU -> concat with
    the attention output -> ``proj_out``, with both linears ``Float6Linear``s of one config, trainable, hook-free and not
    sharded."""
    if "forward" in vars(block):
        raise ValueError(
            f"{KEY}: {where} already has an instance forward (a fused op or a diffusers hook); replacing it would "
            "drop it"
        )
    for name in ("proj_mlp", "act_mlp", "proj_out", "attn", "norm"):
        if not hasattr(block, name):
            raise ValueError(f"{KEY}: {where} has no {name}; it is not a Flux single block")
    act = block.act_mlp
    if not (isinstance(act, nn.GELU) and act.approximate == "tanh"):
        raise ValueError(f"{KEY}: {where}.act_mlp is not a tanh GELU")
    for name in ("proj_mlp", "proj_out"):
        mod = getattr(block, name)
        label = f"{where}.{name}"
        if type(mod) is not Float6Linear:
            raise ValueError(
                f"{KEY}: {label} is {type(mod).__name__}, not an MXFP6 linear: the fused single block is Turbo's "
                "MXFP6 MLP and needs primus_diffusion_precision.linear: mxfp6 on every single-block linear "
                "(a group of primus_diffusion_precision.groups in another mode is refused too; turn the key off)"
            )
        if getattr(mod, "heal_config", None) is not None or getattr(mod, "fprop_override", None) is not None:
            raise ValueError(
                f"{KEY}: {label} has a forward-precision switch (heal_config / fprop_override) that the "
                "fused single block would not follow; keep this block in mxfp6 or turn the key off"
            )
        if _is_dtensor(mod.weight):
            raise ValueError(
                f"{KEY}: {label} is a DTensor (tensor parallelism); the fused single block does not support it"
            )
        if not mod.weight.requires_grad:
            raise ValueError(
                f"{KEY}: {label} is frozen (LoRA / partial fine-tune): the fused single block computes the weight "
                "gradient regardless; turn the key off for this run"
            )
        if not fwd.has_no_hooks(mod):
            raise ValueError(f"{KEY}: {label} has a forward hook, which the fused single block would skip")
    if not fwd.has_no_hooks(block.act_mlp):
        raise ValueError(
            f"{KEY}: {where}.act_mlp has a forward hook, which the fused single block would skip"
        )
    proj_mlp, proj_out = block.proj_mlp, block.proj_out
    if proj_out.in_features <= proj_mlp.out_features:
        raise ValueError(
            f"{KEY}: {where}.proj_out takes {proj_out.in_features} features but proj_mlp makes "
            f"{proj_mlp.out_features}: proj_out must contract over [attention output | MLP activation]"
        )
    if proj_out.out_features != proj_mlp.in_features:
        raise ValueError(
            f"{KEY}: {where}.proj_out makes {proj_out.out_features} features but the block is "
            f"{proj_mlp.in_features} wide"
        )
    attention_width = proj_out.in_features - proj_mlp.out_features
    for what, width in (
        ("the attention output", attention_width),
        ("the MLP activation", proj_mlp.out_features),
    ):
        if width % MXFP6_ALIGN:
            raise ValueError(
                f"{KEY}: {where}.proj_out is split into one GEMM over {what} ({width} features), which must be a "
                f"multiple of {MXFP6_ALIGN}"
            )
    if proj_mlp.config != proj_out.config:
        raise ValueError(
            f"{KEY}: {where}'s proj_mlp and proj_out have different MXFP6 configs; the fused single block has one config"
        )


# --- forward ---------------------------------------------------------------------------------


def single_mlp_out(block: nn.Module, ops, norm_hidden_states, attn_output, gate) -> torch.Tensor:
    """diffusers' ``gate * proj_out(cat([attn_output, act_mlp(proj_mlp(norm_hidden_states))], dim=2))`` with the MLP, the
    concatenation and ``proj_out`` as ``ops.mlp_proj_fp6`` over the two halves of ``proj_out`` (``proj_out_attn`` and
    ``proj_out_mlp``: :mod:`split_proj_out`). The calls the op does not take run the stock expression on the halves, which
    is the K-split sum ``proj_out_attn(attn_output) + proj_out_mlp(act)`` through each half's own ``Float6Linear`` path.
    """
    global _CALLS
    proj_mlp, attn_half, mlp_half = block.proj_mlp, block.proj_out_attn, block.proj_out_mlp
    x2d, w1, dtype = _compute(norm_hidden_states, proj_mlp)
    if (
        (proj_mlp.eval_bf16 and not block.training)
        or not taken(norm_hidden_states, dtype)
        or x2d.shape[0] < proj_mlp.min_tokens
    ):
        mlp_hidden_states = block.act_mlp(proj_mlp(norm_hidden_states))
        return gate.unsqueeze(1) * (attn_half(attn_output) + mlp_half(mlp_hidden_states))
    if not torch.compiler.is_compiling():
        _CALLS += 1
    batch, seq, _ = norm_hidden_states.shape
    o2d = attn_output.reshape(-1, attn_output.shape[-1]).to(dtype).contiguous()
    padded_x, real = _pad_tokens(x2d, MXFP6_ALIGN)
    padded_o, _ = _pad_tokens(o2d, MXFP6_ALIGN)
    # proj_out's bias (the attention half's) is added here, outside the op and after the slice, as ``Float6Linear`` adds it
    out = ops.mlp_proj_fp6(
        padded_x,
        w1,
        None if proj_mlp.bias is None else proj_mlp.bias.to(dtype),
        padded_o,
        attn_half.weight.to(dtype),
        mlp_half.weight.to(dtype),
        None,
        config=proj_mlp.config,
    )
    if real != padded_x.shape[0]:
        out = out[:real]
    if attn_half.bias is not None:
        out = out + attn_half.bias.to(dtype)
    return gate.unsqueeze(1) * out.view(batch, seq, attn_half.out_features)


def single_block_forward(ops, mod_ops=None) -> Callable:
    """diffusers' ``FluxSingleTransformerBlock.forward`` with ``act_mlp(proj_mlp(x))``, the concatenation and ``proj_out`` as
    one ``mlp_proj_fp6`` (:func:`single_mlp_out`). With ``mod_ops`` (``fused_ln_modulate`` is on) the block's LayerNorm +
    modulation is Turbo's ``adaln_modulate_bsh_alias`` as well (:func:`fused_forwards.ln_modulate`), the residual being the
    op's alias of the concatenated stream; a block whose norm or streams the op does not take keeps ``self.norm``.
    """

    def forward(
        self, hidden_states, encoder_hidden_states, temb, image_rotary_emb=None, joint_attention_kwargs=None
    ):
        text_seq_len = encoder_hidden_states.shape[1]
        hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)

        if mod_ops is not None and fwd.is_adaln_zero_single(self.norm) and fwd._bsh_ok(hidden_states):
            norm = self.norm
            shift_msa, scale_msa, gate = norm.linear(norm.silu(temb)).chunk(3, dim=1)
            norm_hidden_states, residual = fwd.ln_modulate(
                mod_ops, hidden_states, scale_msa, shift_msa, norm.norm.eps
            )
        else:
            residual = hidden_states
            norm_hidden_states, gate = self.norm(hidden_states, emb=temb)
        joint_attention_kwargs = joint_attention_kwargs or {}
        attn_output = self.attn(
            hidden_states=norm_hidden_states,
            image_rotary_emb=image_rotary_emb,
            **joint_attention_kwargs,
        )
        hidden_states = residual + single_mlp_out(self, ops, norm_hidden_states, attn_output, gate)
        if hidden_states.dtype == torch.float16:
            hidden_states = hidden_states.clip(-65504, 65504)

        return hidden_states[:, :text_seq_len], hidden_states[:, text_seq_len:]

    return forward


def _bind(module: nn.Module, fn: Callable) -> None:
    # bound: a deepcopy rebinds to the copy's own parameters (the function is stateless)
    module.forward = types.MethodType(fn, module)
    setattr(module, _FLAG, True)
    # the block now has a fused forward that clones its outputs when ``prepare_for_compile`` asks for it
    setattr(module, FUSED_OPS_FLAG, True)


def enable(model: nn.Module) -> Dict[str, int]:
    """Bind the fused forward to every single block of ``model``; returns ``{"single_block": count}``. Raises
    ``ValueError`` for what cannot be honoured (module docstring); never half-applies (everything is checked first).
    """
    blocks = getattr(model, "single_transformer_blocks", None)
    if blocks is None:
        raise ValueError(f"{KEY}: {type(model).__name__} has no single_transformer_blocks (a Flux option)")
    _check_pinned()
    singles = [
        (f"single_transformer_blocks[{i}]", getattr(b, "_checkpoint_wrapped_module", b))
        for i, b in enumerate(blocks)
    ]
    if not singles:
        raise ValueError(f"{KEY}: the model has no single block to fuse")
    for where, block in singles:
        check_block(where, block)
    ref_where, ref_block = singles[0]
    odd = [where for where, block in singles if block.proj_mlp.config != ref_block.proj_mlp.config]
    if odd:
        raise ValueError(
            f"{KEY}: {odd[0]} has another MXFP6 config than {ref_where} (a primus_diffusion_precision.groups "
            f"entry in another mode); the key is all {len(singles)} single blocks or none"
        )
    ops = turbo_ops(KEY, "mlp_proj_fp6")
    # ``fused_ln_modulate`` leaves the single block's forward to this key (fused_ops does not bind it then)
    mod_ops = (
        turbo_ops(LN_MODULATE_KEY, "adaln_modulate_bsh_alias")
        if options.flag(LN_MODULATE_KEY, False)
        else None
    )
    forward = _with_fresh_outputs(single_block_forward(ops, mod_ops))
    for _, block in singles:
        split_proj_out.split_block(block, block.proj_mlp.out_features)
        _bind(block, forward)
    model._primus_split_proj_out = True  # the model's export, save_pretrained and resume guard read it
    reset_calls()
    log(
        f"fused Flux single-block MLP: {len(singles)} single blocks run Turbo's mlp_proj_fp6 "
        f"(the MXFP6 linears' config); each proj_out is split into proj_out_attn and proj_out_mlp "
        f"({len(singles)} more MXFP6 linears than the swap counted)"
        + (
            "; its LayerNorm + modulation is Turbo's adaln_modulate_bsh_alias (fused_ln_modulate)"
            if mod_ops
            else ""
        )
    )
    return {"single_block": len(singles)}


def is_bound(block: nn.Module) -> bool:
    return bool(getattr(getattr(block, "_checkpoint_wrapped_module", block), _FLAG, False))


class FusedSingleMlpBuildHook:
    name = "flux_fused_single_mlp"
    order = FUSED_SINGLE_MLP_HOOK_ORDER

    def applies(self, model: Any, config: Any) -> bool:
        return option()

    def apply(self, model: Any, config: Any) -> Any:
        if lora_active(config):
            raise ValueError(f"{KEY} is not supported with LoRA (primus_diffusion_lora.rank > 0)")
        enable(model)
        return model
