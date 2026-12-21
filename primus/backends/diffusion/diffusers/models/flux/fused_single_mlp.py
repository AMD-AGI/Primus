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

``fused_single_act_pack`` (opt-in, needs ``fused_single_mlp``) also packs the attention output ``o`` with the activation's
pack: Turbo's ``mlp_proj_fp6(..., merged_act_pack=True)`` runs one kernel that reads ``o`` and fc1's output once and writes the
bytes of the two packers it replaces (``quantize_mxfp6_dual`` of ``o`` and the ``BIAS_GELU`` fused packer), in the training
forward. The operands and the results are bit for bit the same as without the key; one launch and one read fewer per single
block. It needs the MXFP4 backward (``primus_diffusion_precision.mxfp6_backward: mxfp4``) and ``mxfp6_backend: flydsl_hybrid``,
the layouts that kernel writes. The kernel takes a token count (padded to 256) whose tiles are even and at least four
(:func:`merged_pack_takes`); the call passes ``merged_act_pack`` only then, and any other count keeps the two separate packs (the
same bytes, one launch and one read more), so the key never raises on a shape (this paragraph is the A6W6 form). With the A6W4
forward the argument selects the one-launch pack of ``[attention | activation]`` of the A6W4 recipe instead (below): one launch
for both legs; off is one launch per leg; the bytes are the same. That recipe has no hybrid backend and has the MXFP4 backward by
construction, and Turbo never refuses the argument for the token count, so the call passes it whatever the count and only the
argument is checked (:func:`check_act_pack`). The key means the same in both recipes and the A6W4 forward does not imply it: a run
that wants the one-launch pack under A6W4 sets ``fused_single_act_pack: true`` (the A6W4 launch config does); an explicit ``false``
stays one launch per leg.

**The A6W4 forward** (``primus_diffusion_precision.mxfp6_fprop_weight: mxfp4``, ``Float6QuantConfig.fprop_weight_format =
E2M1_X2``) runs the A6W4 branch of ``mlp_proj_fp6``, which contracts ``proj_out`` in ONE GEMM over ``[attention | MLP]`` (the
layout of the unfused block, and of the native Flux single block's ``linear2``) instead of the sum of two. ``proj_out`` is
therefore **not split** there: the block keeps its ``proj_out`` (one ``Float6Linear``, ``weight [H, Ko + F]``), the op gets that
weight whole (``w_2=None``: ``w_o`` is the full ``[H, Ko + F]`` weight, Turbo's general form for a projection over the
concatenation) and returns the gradient of the whole weight, ``model._primus_split_proj_out`` is not set (so exports,
``save_pretrained`` and the resume record see the stock layout), and the per-call fallback is the stock expression
``proj_out(cat([attention, activation]))``. ``proj_out``'s bias is added outside the op, as for the split. The op returns the
weight gradients (it does not write ``main_grad``), and
accepts ``triton_colsum`` without effect (its backward pack already finishes ``proj_mlp``'s bias gradient). Its operand rules
are Turbo's: bf16 contiguous operands, M and H multiples of 256 (M is padded here), K, F and Ko multiples of 1024 (checked at
build, :func:`check_block`). The gradient of the attention output comes back as a column view of the projection's input
gradient (row stride Ko + F), not a copy; nothing in this module needs it contiguous. With ``primus_diffusion_precision.mxfp6_prequant_gather:
true`` the weights of ``proj_mlp`` and ``proj_out`` are Turbo's pre-quantized A6W4 weights (the packs of the FSDP2 gather,
no bf16 copy): ``weight_in`` hands them to ``mlp_proj_fp6`` as the objects they are, with no cast, so the op
packs no weight; both ``w1`` and ``w_o`` must be pre-quantized (Turbo refuses a mix with a weight that kept the bf16 gather, naming
the op).

What is not bit-identical to the unfused block, MXFP6 (A6W6) forward: the K split (two bf16-rounded GEMM outputs summed, not one
accumulation over 15360), the packer's GELU rounding (``2 / (1 + exp(-2u))``), fc1's bias gradient from the packer's column sums;
so the precision gate applies before any default flip. With the A6W4 forward there is no K split (one GEMM over Ko + F, as in the
unfused A6W4 block); what differs from the unfused A6W4 chain is the packer's GELU, which can differ from torch's in the last bf16
place on near-tie values, and fc1's bias gradient, which is the dGELU pack's column sum accumulated with float32 atomics, so a fused
A6W4 run is not bitwise reproducible from run to run (Turbo documents both on ``mlp_proj_fp6``).

With the MXFP6 (A6W6) forward ``proj_out`` is split into two parameters at build (``models/flux/split_proj_out.py``, the reverse
of ``fused_qkv``): ``proj_out_attn`` (``weight [H, Ko]``, the bias) and ``proj_out_mlp`` (``weight [H, F]``), both
``Float6Linear``s of ``proj_out``'s config, bitwise copies of its columns. The op reads them in place, so there is no copy of a
weight half per forward and no concatenation of the weight gradient per backward (the packers read a contiguous row-major
operand, which a column slice of one ``[H, Ko + F]`` parameter is not). Exports and ``save_pretrained`` write the stock
``proj_out`` back; a DCP resume checkpoint keeps the split names and must be resumed with the same layout
(``check_resume_state``). The A6W4 forward does not split (above).

The forward is bound to the single-block *instances* (``module.forward = MethodType(...)``), as ``fused_ops`` does, so a
run without the key and every other model in the process keep diffusers' code. The bound forward is the pinned
``FluxSingleTransformerBlock.forward`` (diffusers 0.38.0 to 0.43.0) with ``act_mlp(proj_mlp(x))``, the concatenation and
``proj_out`` as one op; it clones its outputs when ``PrimusFluxTransformer.prepare_for_compile`` asks for it, as the other
bound single blocks do.

A request that cannot be honoured **raises** at model build: Primus-Turbo without ``mlp_proj_fp6`` (with the A6W4 forward: without
its A6W4 branch, or without the form that reads the pre-quantized weights when the gather is on; :func:`require_a6w4_fused_op`) (or, with
``fused_single_act_pack``, without its ``merged_act_pack`` argument, or a linear config that is not the MXFP4 backward on
``flydsl_hybrid``; under the A6W4 forward the hybrid backend is not needed, the MXFP4 backward is), ``fused_single_act_pack``
without ``fused_single_mlp``, a diffusers single-block forward other than the pinned one, a block that is not
``proj_mlp`` -> tanh GELU -> concat -> ``proj_out`` (whose attention and MLP widths are not multiples of 256, which the op's
GEMMs need; of 1024 with the A6W4 forward),
a linear that is not a ``Float6Linear`` (precision other than ``mxfp6``), a ``Float6Linear`` whose forward override
(``fprop_override``) is already set at build (the A6W4 -> FP8 switch sets it later, at ``fprop_switch_step``, and the fused forward
follows it on every call), blocks whose
``Float6Linear`` configs differ (a group of ``primus_diffusion_precision.groups`` in another mode: all single blocks share one
config, or the key is refused), a frozen, hooked or DTensor linear, an instance ``forward`` already on the block, LoRA, and
tensor / pipeline / context parallelism (trainer setup). What is decided per call stays a fallback to the stock expression:
a non-CUDA or non-BF16 activation, fewer tokens than ``min_tokens``, ``eval()`` mode with ``eval_precision: bf16``, and the
forward of the A6W4 -> FP8 switch (``forward_switched``, read on every call).

Tokens are zero-padded to 256 and sliced back, as ``Float6Linear`` does. The padded rows of the activation's operand hold
``gelu(b1)`` rather than zero (the activation is computed after the padding); their output gradient is zero, so no gradient
changes, and only the scale of a 32-token column block that straddles the padding differs from the unfused chain's. Training
shapes are multiples of 256 and take no padding.

``primus_diffusion_flux.fused_linear1`` (needs this key; :mod:`fused_linear1`) replaces the first half of the call: ``to_qkv`` and
``proj_mlp`` become ONE ``linear1`` parameter (built here, at the same hook), run as one ``linear_act_fp6`` whose q/k/v columns go to the
attention in place and whose MLP columns, the activation pending, go to ``mlp_proj_fp6`` over the whole ``proj_out`` (not split). The
recipe is the precision config's, as for this key; no sharding is refused, since ``linear1`` is one parameter (the A6W6 recipe needs ``mxfp6_backend: flydsl_hybrid``; the A6W4 forward has no hybrid backend and does not)

The build hook runs at order 215: after quantization (200, which makes the ``Float6Linear``s) and the double-block feed-forward
key (210), before the LoRA slot (250), context parallelism, activation checkpointing, compile preparation and FSDP.
"""

from __future__ import annotations

import inspect
import logging
import types
from typing import Any, Callable, Dict, NamedTuple, Optional

import torch
from torch import nn

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.models.flux import fused_forwards as fwd
from primus.backends.diffusion.diffusers.models.flux import (
    fused_linear1,
    split_proj_out,
)
from primus.backends.diffusion.diffusers.models.flux.fused_ops import (
    _FLAG as FUSED_OPS_FLAG,
)
from primus.backends.diffusion.diffusers.models.flux.fused_ops import (
    BIAS_COLSUM_KEY,
    GATED_RESIDUAL_KEY,
    LN_MODULATE_BWD_KEY,
    _with_fresh_outputs,
    check_glue_keys,
    fresh_pair,
    lora_active,
    report_after_first_forward,
    require_colsum,
    turbo_ops,
)
from primus.backends.diffusion.diffusers.quantization.precision import (
    A6W4_IN_ALIGN,
    MXFP6_ALIGN,
)
from primus.backends.diffusion.diffusers.quantization.turbo import (
    Float6Linear,
    _compute,
    _compute_dtype,
    _pad_tokens,
    forward_switched,
    is_a6w4,
    require_a6w4_fused_op,
)
from primus.backends.diffusion.diffusers.quantization.wgrad_args import (
    linear_act_wgrad_kwargs,
    mlp_proj_pending_wgrad_kwargs,
    mlp_proj_wgrad_kwargs,
    weight_in,
)

_LOG = logging.getLogger(__name__)

SECTION = "primus_diffusion_flux"
KEY = f"{SECTION}.fused_single_mlp"
options.declare(
    SECTION, "fused_single_mlp"
)  # run the single-block MLP + proj_out as Turbo's mlp_proj_fp6 (false)

PACK_KEY = f"{SECTION}.fused_single_act_pack"
options.declare(
    SECTION, "fused_single_act_pack"
)  # also pack the attention output with the activation's pack, one kernel (false; needs fused_single_mlp)

FUSED_SINGLE_MLP_HOOK_ORDER = 215
_FLAG = "_primus_flux_fused_single_mlp"  # on every single block that was bound
JOINT_FLAG = "_primus_flux_joint_capable"  # on a block whose forward takes the joint stream (``encoder_hidden_states=None``)

#: how many times the fused op was called by an eager (not compiled) forward since :func:`reset_calls`, and how many
#: calls the per-call guard sent to the stock expression instead; a compiled forward is traced once and not counted (the
#: profiler trace is the evidence there). No logging inside the forward: under ``fullgraph`` a logger call in a compiled
#: frame is an error, so both are logged by :func:`report_calls` after the model's first forward.
_CALLS = 0
_FALLBACKS = 0

#: with ``fused_ln_modulate_bwd`` the single block's modulated stream (two consumers: the attention projections and the MLP's
#: ``proj_mlp``) is handed to them as two aliases (Turbo's ``adaln_modulate_bsh_rows_split``), so the op's backward sums the two gradients in
#: registers; False: one stream, and the compiled graph sums the gradients in a kernel of its own before the op.
LN_SPLIT_CONSUMERS = True

#: with ``fused_ln_modulate_bwd`` the single block's residual is handed over as two aliases, the text rows and the image rows of
#: the concatenated stream (Turbo's ``res_rows``), and the block's two outputs are each ``residual part + gated projection part``:
#: the gradients of the two outputs reach the op's backward as they are, where one residual alias makes the compiled graph join
#: them into one [B, S, H] tensor first (a bf16 activation written, then read by the op); False: one residual alias. On: measured on
#: the compiled single block with ``fused_gated_residual`` on, the joined residual makes the block slower than without the op.
LN_RESIDUAL_HALVES = True


def option() -> bool:
    return options.flag(KEY, False)


def pack_option() -> bool:
    return options.flag(PACK_KEY, False)


def log(message: str) -> None:
    _LOG.info(message)
    try:
        from primus.core.utils.module_utils import log_rank_0

        log_rank_0(f"[Primus:Diffusion] {message}")
    except Exception:  # logging must never fail the build
        _LOG.debug("rank-0 log line not written", exc_info=True)


def call_count() -> int:
    return _CALLS


def fallback_count() -> int:
    return _FALLBACKS


def reset_calls() -> None:
    global _CALLS, _FALLBACKS
    _CALLS = _FALLBACKS = 0


def report_calls() -> None:
    """Rank-0 line after the first forward: how many single-block calls ran Turbo's op and how many took the stock
    expression, so a run whose calls all fell back shows it (the build line only says what was bound). A compiled block is
    traced, not run eagerly, so it counts 0 here; count the Turbo kernels in a profiler trace instead."""
    log(
        "fused Flux single-block MLP, calls in the first forward (eager only; compiled blocks are not counted): "
        f"{_CALLS} ran Turbo's mlp_proj_fp6, {_FALLBACKS} took the stock expression"
    )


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
    sharded. With the A6W4 forward (``is_a6w4`` of the config) ``proj_out`` is one GEMM over the whole width, and Turbo's
    A6W4 operand rules need the contraction of each part of it (the attention width Ko and the MLP width F) to be a multiple
    of 1024."""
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
        if getattr(mod, "fprop_override", None) is not None:
            raise ValueError(
                f"{KEY}: {label} already holds a forward override (fprop_override) at build; the fused single block "
                "follows the A6W4 -> FP8 switch per call, but not an override set before it is built; turn the key off"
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
    whole = is_a6w4(proj_mlp.config)
    align = A6W4_IN_ALIGN if whole else MXFP6_ALIGN
    for what, width in (
        ("the attention output", attention_width),
        ("the MLP activation", proj_mlp.out_features),
    ):
        if width % align:
            raise ValueError(
                f"{KEY}: {where}.proj_out is "
                + (
                    f"one GEMM over [attention | MLP] in the A6W4 forward, the part over {what}"
                    if whole
                    else f"split into one GEMM over {what}"
                )
                + f" ({width} features), which must be a multiple of {align}"
            )
    if proj_mlp.config != proj_out.config:
        raise ValueError(
            f"{KEY}: {where}'s proj_mlp and proj_out have different MXFP6 configs; the fused single block has one config"
        )


# --- forward ---------------------------------------------------------------------------------


def _count_fallback() -> None:
    """One call the per-call guard sent to the stock expression (eager only, like the op calls)."""
    global _FALLBACKS
    if not torch.compiler.is_compiling():
        _FALLBACKS += 1


#: the merged activation pack's tile rule (Turbo's ``mlp_proj_fp6``: the padded token count M with M / 256 even and at least 4,
#: refused with an error otherwise)
MERGED_PACK_TILE = 256
MERGED_PACK_MIN_TILES = 4


def merged_pack_takes(rows: int) -> bool:
    """Whether Turbo's merged activation pack takes ``rows`` (the padded token count): ``rows / 256`` even and at least 4.
    Any other count keeps the two separate packs, which write the same bytes (one launch and one read more), so the key
    never raises on a shape. A static shape: it traces under ``torch.compile`` without a guard."""
    tiles, rest = divmod(rows, MERGED_PACK_TILE)
    return rest == 0 and tiles >= MERGED_PACK_MIN_TILES and tiles % 2 == 0


def out_projection(block: nn.Module, whole: bool = False) -> nn.Module:
    """The linear that carries ``proj_out``'s bias and output width: the block's ``proj_out`` when it is whole (the A6W4
    forward), else its attention half ``proj_out_attn`` (the split)."""
    return block.proj_out if whole else block.proj_out_attn


def _proj_out(
    block: nn.Module,
    ops,
    norm_hidden_states,
    attn_output,
    colsum: bool,
    merged_pack: bool = False,
    whole: bool = False,
):
    """The ``ops.mlp_proj_fp6`` of the block's MLP and out-projection as ``(out [tokens, H], dtype)`` without ``proj_out``'s
    bias (the caller adds it), or ``None`` when the op does not take the call: ``eval()`` mode with ``eval_precision: bf16``,
    the forward of the A6W4 -> FP8 switch (``forward_switched``: the stock path runs the linears in FP8), a non-CUDA or non-BF16
    activation, fewer tokens than ``min_tokens``. ``colsum`` is ``fused_bias_colsum``; ``merged_pack``
    (``fused_single_act_pack``) has the op pack ``o`` with the activation: in the A6W6 forward when the padded token count qualifies
    (:func:`merged_pack_takes`), in the A6W4 forward whatever the count (each argument is passed only when on, so a Turbo without it
    serves every other run). ``whole`` (the A6W4 forward) hands the op ``proj_out``'s whole ``[H, Ko + F]`` weight as ``w_o`` and
    ``None`` as ``w_2``; otherwise the two halves.
    """
    global _CALLS
    proj_mlp = block.proj_mlp
    # the declines that need no operand come first: ``_compute`` copies the activation and reads the weight, dead work on a call the op does not take
    if (proj_mlp.eval_bf16 and not block.training) or forward_switched(proj_mlp):
        return None
    x2d, w1, dtype = _compute(norm_hidden_states, proj_mlp)
    if not taken(norm_hidden_states, dtype) or x2d.shape[0] < proj_mlp.min_tokens:
        return None
    if not torch.compiler.is_compiling():
        _CALLS += 1
    o2d = attn_output.reshape(-1, attn_output.shape[-1]).to(dtype).contiguous()
    padded_x, real = _pad_tokens(x2d, MXFP6_ALIGN)
    padded_o, _ = _pad_tokens(o2d, MXFP6_ALIGN)
    if whole:
        proj_out = block.proj_out
        w_o, w_2 = weight_in(proj_out, dtype), None
        wgrad = mlp_proj_wgrad_kwargs(
            proj_mlp, proj_out, proj_out
        )  # Turbo's A6W4 branch refuses these, naming the argument
    else:
        attn_half, mlp_half = block.proj_out_attn, block.proj_out_mlp
        w_o, w_2 = weight_in(attn_half, dtype), weight_in(mlp_half, dtype)
        wgrad = mlp_proj_wgrad_kwargs(proj_mlp, attn_half, mlp_half)
    # proj_out's bias (the attention half's) is the caller's, outside the op and after the slice, as ``Float6Linear`` adds it
    out = ops.mlp_proj_fp6(
        padded_x,
        w1,
        None if proj_mlp.bias is None else proj_mlp.bias.to(dtype),
        padded_o,
        w_o,
        w_2,
        None,
        config=proj_mlp.config,
        **(
            {"merged_act_pack": True}
            if merged_pack and (whole or merged_pack_takes(padded_x.shape[0]))
            else {}
        ),
        **({"triton_colsum": True} if colsum else {}),
        **wgrad,
    )
    if real != padded_x.shape[0]:
        out = out[:real]
    return out, dtype


class Linear1First(NamedTuple):
    """What :func:`_linear1_first` hands on: ``qkv`` ``[B, S, 3Ko]`` is the q/k/v projection (a column view with a row stride of
    ``3Ko + F``), ``qkv_bias`` the bias the fused q/k norm and RoPE op adds to it (``None``: ``qkv`` has its bias already, or there
    is none). The op took the call: ``pending`` is the MLP's pre-activation (the last ``F`` columns, the GELU not applied) for
    :func:`_linear1_proj_out`, and ``act`` is ``None``; the op did not: ``pending`` is ``None`` and ``act`` is the activation
    ``[B, S, F]`` of one ``linear1`` call."""

    qkv: torch.Tensor
    qkv_bias: Optional[torch.Tensor]
    pending: Any
    act: Optional[torch.Tensor]
    dtype: torch.dtype
    real: int


def _linear1_declined(
    block: nn.Module, norm_hidden_states, qkv_rows: int, dtype: torch.dtype, rows: int
) -> Linear1First:
    """One call of ``block.linear1`` itself (its own ``Float6Linear`` path, with the bias), split into the q/k/v columns and the GELU of the MLP columns."""
    y = block.linear1(norm_hidden_states)
    return Linear1First(y[..., :qkv_rows], None, None, block.act_mlp(y[..., qkv_rows:]), dtype, rows)


def _linear1_first(block: nn.Module, ops, norm_hidden_states, colsum: bool) -> Linear1First:
    """The first linear of the block under ``fused_linear1``: ``ops.linear_act_fp6`` over the block's ONE ``linear1`` weight (the
    weight a ``Float6Linear`` takes: ``fused_linear1`` module docstring), with the MLP's ``[F]`` bias as the activation's (the q/k/v
    bias is the rope op's, :attr:`Linear1First.qkv_bias`). A call the op does not take (evaluation mode with ``eval_precision: bf16``, the
    forward of the A6W4 -> FP8 switch (``forward_switched``), a non-CUDA or non-BF16 activation, fewer tokens than ``min_tokens``) is one
    call of ``linear1`` (its own ``Float6Linear`` path, with the bias: the FP8 forward after the switch) split into the q/k/v columns
    and the GELU of the MLP columns. ``colsum`` is ``fused_bias_colsum``, passed only when the
    op takes it."""
    global _CALLS
    linear1 = block.linear1
    qkv_rows, act_rows = fused_linear1.sizes_of(block)
    # the declines that need no operand come first: ``_compute`` copies the activation and reads the weight, dead work on a call the op does not take
    if (linear1.eval_bf16 and not block.training) or forward_switched(linear1):
        return _linear1_declined(
            block,
            norm_hidden_states,
            qkv_rows,
            _compute_dtype(norm_hidden_states),
            norm_hidden_states.numel() // linear1.in_features,
        )
    x2d, weight, dtype = _compute(norm_hidden_states, linear1)
    if not taken(norm_hidden_states, dtype) or x2d.shape[0] < linear1.min_tokens:
        return _linear1_declined(block, norm_hidden_states, qkv_rows, dtype, x2d.shape[0])
    if not torch.compiler.is_compiling():
        _CALLS += 1
    padded_x, real = _pad_tokens(x2d, MXFP6_ALIGN)
    head, pending = ops.linear_act_fp6(
        padded_x,
        weight,
        fused_linear1.act_bias(linear1, qkv_rows, dtype),
        linear1.config,
        act_features=act_rows,
        **({"triton_colsum": True} if colsum else {}),
        **linear_act_wgrad_kwargs(linear1),
    )
    if real != padded_x.shape[0]:
        head = head[:real]
    return Linear1First(
        head.view(*norm_hidden_states.shape[:-1], qkv_rows),
        fused_linear1.qkv_bias(linear1, qkv_rows),
        pending,
        None,
        dtype,
        real,
    )


def _linear1_proj_out(block: nn.Module, ops, first: Linear1First, attn_output, merged_pack: bool = False):
    """The ``ops.mlp_proj_fp6`` over the whole ``proj_out`` for a block whose first linear :func:`_linear1_first` ran through the op:
    ``(out [tokens, H], dtype)`` without ``proj_out``'s bias (the caller adds it), the activation taken from ``first``'s pending MLP
    columns; ``None`` when the op did not take the first linear (``first.pending`` is ``None``)."""
    if first.pending is None:
        return None
    proj_out = block.proj_out
    o2d = attn_output.reshape(-1, attn_output.shape[-1]).to(first.dtype).contiguous()
    padded_o, _ = _pad_tokens(o2d, MXFP6_ALIGN)
    out = ops.mlp_proj_fp6(
        first.pending,
        None,
        None,
        padded_o,
        weight_in(proj_out, first.dtype),
        None,
        None,
        config=block.linear1.config,
        **({"merged_act_pack": True} if merged_pack else {}),
        **mlp_proj_pending_wgrad_kwargs(proj_out),
    )
    if first.real != padded_o.shape[0]:
        out = out[: first.real]
    return out, first.dtype


def single_mlp_out(
    block: nn.Module,
    ops,
    norm_hidden_states,
    attn_output,
    gate,
    colsum: bool = False,
    merged_pack: bool = False,
    whole: bool = False,
    first=None,
    linear1: bool = False,
) -> torch.Tensor:
    """diffusers' ``gate * proj_out(cat([attn_output, act_mlp(proj_mlp(norm_hidden_states))], dim=2))`` with the MLP, the
    concatenation and ``proj_out`` as ``ops.mlp_proj_fp6`` over the two halves of ``proj_out`` (``proj_out_attn`` and
    ``proj_out_mlp``: :mod:`split_proj_out`). The calls the op does not take run the stock expression on the halves, which
    is the K-split sum ``proj_out_attn(attn_output) + proj_out_mlp(act)`` through each half's own ``Float6Linear`` path.
    With ``whole`` (the A6W4 forward) ``proj_out`` is not split: the op gets its whole weight and the fallback is diffusers'
    expression, ``proj_out`` over the concatenation.

    ``linear1`` (``fused_linear1``): ``proj_out`` is whole in either recipe and the first linear was :func:`_linear1_first`'s
    (``first``); when its op did not take the call (``first.pending`` is ``None``) this is diffusers' stock expression on the whole
    ``proj_out``, over the activation ``first`` carries.
    """
    if linear1:
        fused = _linear1_proj_out(block, ops, first, attn_output, merged_pack)
        projection = block.proj_out
        if fused is None:
            _count_fallback()
            return gate.unsqueeze(1) * projection(torch.cat([attn_output, first.act], dim=2))
    else:
        fused = _proj_out(block, ops, norm_hidden_states, attn_output, colsum, merged_pack, whole)
        projection = out_projection(block, whole)
        if fused is None:
            _count_fallback()
            mlp_hidden_states = block.act_mlp(block.proj_mlp(norm_hidden_states))
            if whole:
                return gate.unsqueeze(1) * block.proj_out(torch.cat([attn_output, mlp_hidden_states], dim=2))
            return gate.unsqueeze(1) * (
                block.proj_out_attn(attn_output) + block.proj_out_mlp(mlp_hidden_states)
            )
    out, dtype = fused
    batch, seq, _ = norm_hidden_states.shape
    if projection.bias is not None:
        out = out + projection.bias.to(dtype)
    return gate.unsqueeze(1) * out.view(batch, seq, projection.out_features)


def single_gated_outputs(
    block: nn.Module,
    ops,
    gbr_ops,
    norm_hidden_states,
    attn_output,
    gate,
    residual,
    text_seq_len: Optional[int],
    colsum: bool = False,
    merged_pack: bool = False,
    whole: bool = False,
    first=None,
    linear1: bool = False,
):
    """The single block's two outputs ``(residual + gate * proj_out(...))[:, :text_seq_len]`` and ``[:, text_seq_len:]``, as
    ``((text, image), fresh)``, with ``proj_out``'s bias and the gated residual as Turbo's ``gated_bias_residual``
    (``fused_gated_residual``): the op saves the projection's output without the bias, takes the two output gradients as they
    come (no concatenation), and its backward is one pass for the gradient of the projection, of the gate and of the bias.
    ``fresh`` says the outputs are fresh contiguous tensors (the op's), which need no clone for ``prepare_for_compile``; a
    call that ``mlp_proj_fp6`` or ``gated_bias_residual`` does not take is the stock expression (slices, ``fresh`` False).

    ``residual`` is one ``[B, S, H]`` tensor, or the pair ``(text rows, image rows)`` (``fused_ln_modulate_bwd``'s ``res_rows``
    views of the stream): the op then takes the two parts (``resid2``) and its backward returns the two output gradients as
    the two residual gradients, with no concatenation; a call the op does not take concatenates the pair.
    ``text_seq_len=None`` is the joint stream (``joint_single_stream``): ``residual`` is then one tensor and the result is the one
    fresh joint tensor, not a pair. ``whole`` is the A6W4 forward's unsplit ``proj_out`` (:func:`_proj_out`): its bias is the
    bias of the block's ``proj_out``. ``first`` and ``linear1`` are ``fused_linear1``'s (:func:`single_mlp_out`).
    """
    pair = isinstance(residual, tuple)
    if linear1:
        fused = _linear1_proj_out(block, ops, first, attn_output, merged_pack)
        projection = block.proj_out
    else:
        fused = _proj_out(block, ops, norm_hidden_states, attn_output, colsum, merged_pack, whole)
        projection = out_projection(block, whole)
    if fused is None:
        if pair:
            residual = torch.cat(residual, dim=1)
        hidden_states = residual + single_mlp_out(
            block, ops, norm_hidden_states, attn_output, gate, colsum, merged_pack, whole, first, linear1
        )
    else:
        out, dtype = fused
        batch, seq, _ = norm_hidden_states.shape
        out = out.view(batch, seq, projection.out_features)
        bias = None if projection.bias is None else projection.bias.to(dtype)
        if pair:
            error = fwd._shape_error(
                gbr_ops,
                "gated_bias_residual_shape_error",
                residual[0],
                out,
                gate,
                bias,
                text_seq_len,
                residual[1],
            )
            if error is None:
                return (
                    gbr_ops.gated_bias_residual(residual[0], out, gate, bias, text_seq_len, residual[1]),
                    True,
                )
            residual = torch.cat(residual, dim=1)
        else:
            error = fwd._shape_error(
                gbr_ops, "gated_bias_residual_shape_error", residual, out, gate, bias, text_seq_len
            )
            if error is None:
                return gbr_ops.gated_bias_residual(residual, out, gate, bias, text_seq_len), True
        hidden_states = residual + gate.unsqueeze(1) * (out if bias is None else out + bias)
    if hidden_states.dtype == torch.float16:
        hidden_states = hidden_states.clip(-65504, 65504)
    if text_seq_len is None:
        return hidden_states, True  # the sum is a fresh tensor
    return (hidden_states[:, :text_seq_len], hidden_states[:, text_seq_len:]), False


def _norm_decline(norm, hidden_states: torch.Tensor) -> str:
    """Why ``fused_ln_modulate_bwd``'s op does not take this single block's norm: the reason :func:`single_block_forward` reports
    once when the block keeps ``self.norm``."""
    if not fwd.is_adaln_zero_single(norm):
        return "norm is not a stock AdaLayerNormZeroSingle over an affine-free LayerNorm"
    if not fwd._bf16_cuda(hidden_states):
        return "a stream is not a BF16 CUDA tensor"
    return "a stream is not a contiguous [B, S, H] tensor"


def single_block_forward(
    ops,
    mod_ops=None,
    gbr_ops=None,
    colsum: bool = False,
    merged_pack: bool = False,
    whole: bool = False,
    linear1: bool = False,
) -> Callable:
    """diffusers' ``FluxSingleTransformerBlock.forward`` with ``act_mlp(proj_mlp(x))``, the concatenation and ``proj_out`` as
    one ``mlp_proj_fp6`` (:func:`single_mlp_out`). With ``mod_ops`` (``fused_ln_modulate_bwd`` is on) the block's LayerNorm +
    modulation is Turbo's ``adaln_modulate_bsh_rows_alias`` as well (:func:`fused_forwards.ln_modulate`), the residual being
    the op's alias of the concatenated stream; a block whose norm or streams the op does not take keeps ``self.norm``.

    With ``gbr_ops`` (``fused_gated_residual``) the bias, the gate and the residual add are Turbo's ``gated_bias_residual``
    (:func:`single_gated_outputs`); that forward returns its outputs fresh (the op's, or the clone :func:`fresh_pair` makes of
    a fallback's slices), so it must not be wrapped in ``_with_fresh_outputs``. ``colsum`` is ``fused_bias_colsum``;
    ``merged_pack`` is ``fused_single_act_pack`` (:func:`_proj_out`'s); ``whole`` says the blocks keep ``proj_out`` whole (the
    A6W4 forward: :func:`_proj_out`'s), and is a build-time constant of the forward.

    ``linear1`` (``fused_linear1``): ``to_qkv`` and ``proj_mlp`` are one ``linear_act_fp6`` (:func:`_linear1_first`) whose q/k/v
    columns the attention reads in place (``qkv_out``) and whose MLP columns reach the whole ``proj_out`` as a pending activation
    (:func:`_linear1_proj_out`). The modulated stream then has one consumer, so ``fused_ln_modulate_bwd`` gives the block one alias
    of it and not the two-alias split. The residual halves (``LN_RESIDUAL_HALVES``) belong to the two-alias split, so with ``fused_linear1``
    the residual stays one joined tensor, as in the joint stream: ``gated_bias_residual`` gets one whole residual (no ``resid2``) in the pair
    mode as well, and the cost of a joined residual that the README gives for ``fused_ln_modulate_bwd`` applies to the combination.

    ``encoder_hidden_states=None`` is the joint stream (``joint_single_stream``, :mod:`joint_single`): ``hidden_states`` is
    the whole text + image stream, there is no concatenation and no slicing, and the block returns the one joint tensor
    (fresh) instead of the pair. The pair mode is unchanged.
    """

    def forward(
        self, hidden_states, encoder_hidden_states, temb, image_rotary_emb=None, joint_attention_kwargs=None
    ):
        joint = encoder_hidden_states is None
        text_seq_len = None
        residual_img = None  # set with the residual halves (LN_RESIDUAL_HALVES, on by default; never in the joint stream)
        if not joint:
            text_seq_len = encoder_hidden_states.shape[1]
            hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)

        if mod_ops is not None and fwd.is_adaln_zero_single(self.norm) and fwd._bsh_ok(hidden_states):
            norm = self.norm
            shift_msa, scale_msa, gate = norm.linear(norm.silu(temb)).chunk(3, dim=1)
            if linear1:
                # one consumer of the modulated stream (the joined first linear): one alias, no two-alias split
                norm_hidden_states, residual = fwd.ln_modulate(
                    mod_ops, hidden_states, scale_msa, shift_msa, norm.norm.eps
                )
                norm_hidden_mlp = norm_hidden_states
            elif (
                isinstance(mod_ops, fwd.LnModulateBwdOps)
                and LN_SPLIT_CONSUMERS
                and LN_RESIDUAL_HALVES
                and not joint  # the joint stream's residual is one tensor: no halves, no resid2
                and 0 < text_seq_len < hidden_states.shape[1]
            ):
                # as below, with the residual as the text rows and the image rows (two outputs of the op)
                norm_hidden_states, norm_hidden_mlp, residual, residual_img = fwd.ln_modulate_split(
                    mod_ops, hidden_states, scale_msa, shift_msa, norm.norm.eps, res_rows=text_seq_len
                )
            elif isinstance(mod_ops, fwd.LnModulateBwdOps) and LN_SPLIT_CONSUMERS:
                # one alias of the modulated stream per consumer: the op's backward sums the two gradients in registers
                norm_hidden_states, norm_hidden_mlp, residual = fwd.ln_modulate_split(
                    mod_ops, hidden_states, scale_msa, shift_msa, norm.norm.eps
                )
            else:
                norm_hidden_states, residual = fwd.ln_modulate(
                    mod_ops, hidden_states, scale_msa, shift_msa, norm.norm.eps
                )
                norm_hidden_mlp = norm_hidden_states
        else:
            if mod_ops is not None:
                fwd._declined("single block, ln_modulate", _norm_decline(self.norm, hidden_states))
            residual = hidden_states
            norm_hidden_states, gate = self.norm(hidden_states, emb=temb)
            norm_hidden_mlp = norm_hidden_states
        joint_attention_kwargs = joint_attention_kwargs or {}
        first = _linear1_first(self, ops, norm_hidden_mlp, colsum) if linear1 else None
        attn_output = self.attn(
            hidden_states=norm_hidden_states,
            image_rotary_emb=image_rotary_emb,
            **({} if first is None else {"qkv_out": first.qkv, "qkv_bias": first.qkv_bias}),
            **joint_attention_kwargs,
        )
        if gbr_ops is not None:
            out, fresh = single_gated_outputs(
                self,
                ops,
                gbr_ops,
                norm_hidden_mlp,
                attn_output,
                gate,
                residual if residual_img is None else (residual, residual_img),
                text_seq_len,
                colsum,
                merged_pack,
                whole,
                first,
                linear1,
            )
            if joint:
                return out  # the one joint tensor (``single_gated_outputs`` with no text length)
            text, image = out
            return (text, image) if fresh else fresh_pair(self, text, image)
        mlp_out = single_mlp_out(
            self, ops, norm_hidden_mlp, attn_output, gate, colsum, merged_pack, whole, first, linear1
        )
        if residual_img is not None:
            text_out = residual + mlp_out[:, :text_seq_len]
            image_out = residual_img + mlp_out[:, text_seq_len:]
            if text_out.dtype == torch.float16:
                text_out, image_out = text_out.clip(-65504, 65504), image_out.clip(-65504, 65504)
            return text_out, image_out
        hidden_states = residual + mlp_out
        if hidden_states.dtype == torch.float16:
            hidden_states = hidden_states.clip(-65504, 65504)
        if joint:
            return hidden_states
        return hidden_states[:, :text_seq_len], hidden_states[:, text_seq_len:]

    return forward


def check_act_pack(ops, config: Any) -> None:
    """Raise ``ValueError`` unless ``fused_single_act_pack`` can be honoured: this Primus-Turbo's ``mlp_proj_fp6`` takes
    ``merged_act_pack`` and the linears' ``config`` is the one whose layouts the merged kernel writes (an MXFP4 weight-gradient
    GEMM, so the activation's column pack is MXFP4, on the ``flydsl_hybrid`` backend, so the forward reads the tilescale
    layout). With the A6W4 forward the argument selects the A6W4 recipe's one-launch pack of ``[attention | activation]`` (``False``
    is one launch per leg, the same bytes), which has no tilescale layout and no hybrid backend (the A6W4 GEMMs are FlyDSL kernels;
    ``primus_diffusion_precision`` refuses the other backends first), so the backend is not required, the MXFP4 backward is (Turbo's
    A6W4 config has it by construction) and Turbo never refuses the argument for the token count. Otherwise Turbo checks the token
    count and the final plan at the first call."""
    if "merged_act_pack" not in inspect.signature(ops.mlp_proj_fp6).parameters:
        raise ValueError(
            f"{PACK_KEY}: this Primus-Turbo's mlp_proj_fp6 has no merged_act_pack argument; it needs a version with "
            "the merged single-block activation pack"
        )
    try:
        from primus_turbo.pytorch.core.backend import BackendType
        from primus_turbo.pytorch.core.low_precision import Format
    except ImportError as exc:
        raise ValueError(
            f"{PACK_KEY}: Primus-Turbo's Float6QuantConfig enums are not importable ({exc})"
        ) from exc
    if getattr(config, "wgrad_format", None) != Format.E2M1_X2:
        raise ValueError(
            f"{PACK_KEY} needs the MXFP4 backward (primus_diffusion_precision.mxfp6_backward: mxfp4): the merged "
            "kernel writes the activation's column pack as MXFP4"
        )
    if is_a6w4(config):
        return
    if getattr(config, "default_backend", None) != BackendType.FLYDSL_HYBRID:
        raise ValueError(
            f"{PACK_KEY} needs primus_diffusion_precision.mxfp6_backend: flydsl_hybrid: the merged kernel writes the "
            "tilescale layout, which only that backend reads"
        )


def _bind(module: nn.Module, fn: Callable) -> None:
    # bound: a deepcopy rebinds to the copy's own parameters (the function is stateless)
    module.forward = types.MethodType(fn, module)
    setattr(module, _FLAG, True)
    setattr(
        module, JOINT_FLAG, True
    )  # ``encoder_hidden_states=None`` is the joint stream (joint_single_stream)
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
    check_glue_keys()
    whole = is_a6w4(
        ref_block.proj_mlp.config
    )  # the A6W4 forward contracts proj_out in one GEMM: it is not split
    linear1 = fused_linear1.option()
    if linear1:
        fused_linear1.check_options()
        for where, block in singles:
            fused_linear1.check_block(where, block)
        ops = turbo_ops(fused_linear1.KEY, "mlp_proj_fp6", "linear_act_fp6")
    else:
        ops = turbo_ops(KEY, "mlp_proj_fp6")
    if whole:  # a Turbo with the config field may still lack the A6W4 branch of the ops
        prequantized = bool(ref_block.proj_mlp.prequantized_weights)
        if linear1:
            require_a6w4_fused_op(fused_linear1.KEY, "linear_act_fp6", prequantized)
            require_a6w4_fused_op(fused_linear1.KEY, "mlp_proj_fp6 over a pending activation", prequantized)
        else:
            require_a6w4_fused_op(KEY, "mlp_proj_fp6", prequantized)
    merged_pack = pack_option()
    if merged_pack:
        check_act_pack(ops, ref_block.proj_mlp.config)
    colsum = options.flag(BIAS_COLSUM_KEY, False)
    if colsum and not linear1:
        require_colsum(ops.mlp_proj_fp6, "mlp_proj_fp6")
    gbr_ops = (
        turbo_ops(GATED_RESIDUAL_KEY, "gated_bias_residual", "gated_bias_residual_shape_error")
        if options.flag(GATED_RESIDUAL_KEY, False)
        else None
    )
    # ``fused_ln_modulate_bwd`` leaves the single block's forward to this key (fused_ops does not bind it then)
    mod_ops = (
        fwd.LnModulateBwdOps(
            turbo_ops(LN_MODULATE_BWD_KEY, "adaln_modulate_bsh_rows_alias", "adaln_modulate_bsh_rows_split")
        )
        if options.flag(LN_MODULATE_BWD_KEY, False)
        else None
    )
    inner = single_block_forward(ops, mod_ops, gbr_ops, colsum, merged_pack, whole, linear1)
    forward = (
        inner if gbr_ops is not None else _with_fresh_outputs(inner)
    )  # the folded forward returns fresh outputs
    for _, block in singles:
        if (
            linear1
        ):  # to_qkv + proj_mlp become linear1; proj_out stays whole: the op contracts the whole [H, Ko + F] weight
            fused_linear1.fuse_block(block)
        elif not whole:
            split_proj_out.split_block(block, block.proj_mlp.out_features)
        _bind(block, forward)
    if linear1:
        setattr(model, fused_linear1.MODEL_FLAG, True)  # the resume guard and the runtime record read it
    elif not whole:
        model._primus_split_proj_out = True  # the model's export, save_pretrained and resume guard read it
    reset_calls()
    report_after_first_forward(model, report_calls)
    log(
        (
            f"fused Flux single-block first linear (fused_linear1): {len(singles)} single blocks hold to_qkv and proj_mlp as one "
            "linear1 parameter, run Turbo's linear_act_fp6 over it (one GEMM, the activation pending) and mlp_proj_fp6 over the whole "
            "proj_out (not split)"
            + ("; fc1's bias gradient is one Triton column sum (fused_bias_colsum)" if colsum else "")
            if linear1
            else f"fused Flux single-block MLP: {len(singles)} single blocks run Turbo's mlp_proj_fp6 "
            + (
                "(the MXFP6 linears' config; A6W4 forward: proj_out stays whole, one GEMM over [attention | MLP])"
                if whole
                else f"(the MXFP6 linears' config); each proj_out is split into proj_out_attn and proj_out_mlp "
                f"({len(singles)} more MXFP6 linears than the swap counted)"
            )
        )
        + (
            "; its LayerNorm + modulation is Turbo's adaln_modulate_bsh_rows_alias (fused_ln_modulate_bwd)"
            if mod_ops
            else ""
        )
        + (
            "; fc1's bias gradient is one Triton column sum (fused_bias_colsum)"
            if colsum and not linear1
            else ""
        )
        + (
            (
                "; fused_single_act_pack is set and has no effect on the output or the op calls with fused_linear1 under "
                "A6W6 (Turbo's joined pack of the attention output and the activation is already one launch at the token "
                "counts the merged kernel takes)"
                if linear1 and not whole
                else "; the attention output is packed with the activation (fused_single_act_pack)"
            )
            if merged_pack
            else ""
        )
        + (
            "; proj_out's bias and the gated residual are Turbo's gated_bias_residual (fused_gated_residual)"
            if gbr_ops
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
        # the pack key and the linear1 key alone are errors (apply), not silent no-ops
        return option() or pack_option() or fused_linear1.option()

    def apply(self, model: Any, config: Any) -> Any:
        if pack_option() and not option():
            raise ValueError(f"{PACK_KEY} needs {KEY}: it is an option of the fused single block")
        if fused_linear1.option():
            fused_linear1.check_options()  # also names a missing fused_single_mlp
            fused_linear1.check_model_state(model, config)
        if lora_active(config):
            raise ValueError(f"{KEY} is not supported with LoRA (primus_diffusion_lora.rank > 0)")
        enable(model)
        return model
