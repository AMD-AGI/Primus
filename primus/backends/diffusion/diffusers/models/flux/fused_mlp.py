###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Flux double-block feed-forward as Primus-Turbo's fused MXFP6 MLP (``primus_diffusion_flux.fused_mlp``).

With ``primus_diffusion_precision.linear: mxfp6`` the feed-forward of each double-block stream (``ff``, ``ff_context``)
runs two ``Float6Linear`` GEMMs around a tanh GELU: the GELU is a separate pass over the 12288-wide activation, and the
MXFP6 packer of fc2 reads its output; backward does the same around the GELU's gradient and the packer of fc1's output
gradient. This key binds Turbo's ``mlp_fp6`` instead, which applies the bias and the GELU inside the packer that writes
fc2's operand (forward) and fc1's output gradient (backward), so the activation and its gradient are never written
to HBM. The op, the packers and the GEMMs are Primus-Turbo's (``primus_turbo.pytorch.ops.mlp_fp6``); this module only
wires them, with no kernel and no autograd of its own. The MXFP6 / MXFP4 backward, the GEMM backend and the operand
layout are the ``Float6QuantConfig`` of the linears, which the op takes as it takes it from ``gemm_fp6``.

With the A6W4 forward (``primus_diffusion_precision.mxfp6_fprop_weight: mxfp4``, ``Float6QuantConfig.fprop_weight_format =
E2M1_X2``) the same call runs the A6W4 branch of ``mlp_fp6``: the config alone chooses the recipe, so the operands are
passed exactly as above (tokens padded to 256, which that branch needs and does not do itself). That branch returns the
weight gradients and does not write ``main_grad``;
``fused_bias_colsum``'s ``triton_colsum`` is accepted and changes nothing there (its backward pack already finishes fc1's bias
gradient). Its numerics are Turbo's, documented on ``mlp_fp6``: the GELU starts from the float32 GEMM sum rather than the
bf16-rounded biased pre-activation (one rounding, so the activation can differ from the unfused A6W4 chain in the last bf16
place), and fc1's bias gradient is summed with float32 atomics, so a fused A6W4 run is not bitwise reproducible from run to run.

With ``primus_diffusion_precision.mxfp6_prequant_gather: true`` the linears' weights are Turbo's pre-quantized A6W4 weights (the packs of
the FSDP2 gather, no bf16 copy). ``weight_in`` hands such a weight to ``mlp_fp6`` as the object it is,
with no cast, so the op packs no weight and reads the gathered packs; both ``w1`` and ``w2`` must be pre-quantized (Turbo refuses a mix
with a weight that kept the bf16 gather, naming the op). Without the key the weights are cast to the compute dtype as before.

The forward is bound to the ``FeedForward`` *instances* (``module.forward = MethodType(...)``), as ``fused_ops`` does, so
a run without the key and every other model in the process keep diffusers' code.

Scope: the double blocks only. A single block's ``proj_mlp`` output is concatenated with the attention output and read
by one ``proj_out`` GEMM over the joint width; that block is ``fused_single_mlp``'s (``models/flux/fused_single_mlp.py``),
which splits ``proj_out`` by columns and runs Turbo's ``mlp_proj_fp6`` over the two parts.

Not bit-identical to the unfused chain, as Turbo's ``mlp_fp6`` documents: the packer evaluates the GELU as
``2 / (1 + exp(-2u))`` (a few packed codes per million differ by one step) and fc1's bias gradient is a different fp32
summation. The activation is rounded to BF16 as in the unfused chain (the packer rounds the bias add and the GELU result
to BF16 in registers before it packs them); it is only not written to memory. Run the precision gate before relying on
the key.

A request that cannot be honoured **raises** at model build: Primus-Turbo without ``mlp_fp6`` (with the A6W4 forward: without its
A6W4 branch, or without the form that reads the pre-quantized weights when the gather is on; :func:`require_a6w4_fused_op`), a diffusers
``FeedForward`` / ``GELU`` forward other than the pinned one, a feed-forward that is not Linear -> tanh GELU -> Dropout(0)
-> Linear, a linear that is not a ``Float6Linear`` (precision other than ``mxfp6``), a ``Float6Linear`` whose forward
override (``fprop_override``) is already set at build (the A6W4 -> FP8 switch sets it later, at ``fprop_switch_step``, and the fused
forward follows it on every call), streams whose ``Float6Linear`` configs differ (a group of ``primus_diffusion_precision.groups`` in another
mode: all 38 streams share one config, or the key is refused), a frozen, hooked or DTensor linear, LoRA, an instance
``forward`` already on the feed-forward (``fused_gelu``, which needs stock BF16 linears and is refused with any
quantized precision anyway). What is decided per call stays a fallback to diffusers' forward (the stock
``Float6Linear`` path): extra arguments, a non-CUDA or non-BF16 activation, fewer tokens than ``min_tokens``, ``eval()`` mode
with ``eval_precision: bf16``, and the forward of the A6W4 -> FP8 switch (``forward_switched``, read on every call).

Tokens are zero-padded to 256 and sliced back, as ``Float6Linear`` does. The padded rows of fc2's operand hold
``gelu(b1)`` rather than zero (the activation is computed after the padding); their output gradient is zero, so no
gradient changes, and the scale of a 32-token column block that straddles the padding differs from the unfused chain's (on
top of the differences above). Training shapes are multiples of 256 and take no padding.

The build hook runs at order 210: after quantization (200, which makes the ``Float6Linear``s), before the LoRA slot
(250), context parallelism, activation checkpointing, compile preparation and FSDP.
"""

from __future__ import annotations

import functools
import logging
import types
from typing import Any, Callable, Dict

import torch
from torch import nn

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.models.flux import fused_forwards as fwd
from primus.backends.diffusion.diffusers.models.flux.fused_ops import (
    BIAS_COLSUM_KEY,
    GATED_RESIDUAL_KEY,
    check_glue_keys,
    lora_active,
    report_after_first_forward,
    require_colsum,
    turbo_ops,
)
from primus.backends.diffusion.diffusers.quantization.precision import MXFP6_ALIGN
from primus.backends.diffusion.diffusers.quantization.turbo import (
    Float6Linear,
    _compute,
    _pad_tokens,
    forward_switched,
    is_a6w4,
    require_a6w4_fused_op,
)
from primus.backends.diffusion.diffusers.quantization.wgrad_args import (
    mlp_wgrad_kwargs,
    weight_in,
)

_LOG = logging.getLogger(__name__)

SECTION = "primus_diffusion_flux"
KEY = f"{SECTION}.fused_mlp"
options.declare(SECTION, "fused_mlp")  # run the double-block feed-forwards as Turbo's mlp_fp6 (false)

FUSED_MLP_HOOK_ORDER = 210
_FLAG = "_primus_flux_fused_mlp"  # on every FeedForward that was bound
STREAMS = ("ff", "ff_context")

#: how many times the fused op was called by an eager (not compiled) forward since :func:`reset_calls`, and how many
#: calls the per-call guard sent to diffusers' forward (the stock ``Float6Linear`` path) instead; a compiled forward is
#: traced once and not counted (the profiler trace is the evidence there). No logging inside the forward: under
#: ``fullgraph`` a logger call in a compiled frame is an error, so both are logged by :func:`report_calls` after the
#: model's first forward.
_CALLS = 0
_FALLBACKS = 0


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


def fallback_count() -> int:
    return _FALLBACKS


def reset_calls() -> None:
    global _CALLS, _FALLBACKS
    _CALLS = _FALLBACKS = 0


def report_calls() -> None:
    """Rank-0 line after the first forward: how many feed-forward calls ran Turbo's op and how many took the stock path,
    so a run whose calls all fell back shows it (the build line only says what was bound). A compiled block is traced,
    not run eagerly, so it counts 0 here; count the Turbo kernels in a profiler trace instead."""
    log(
        "fused Flux MLP, calls in the first forward (eager only; compiled blocks are not counted): "
        f"{_CALLS} ran Turbo's mlp_fp6, {_FALLBACKS} took the stock Float6Linear path"
    )


def taken(hidden_states: torch.Tensor, dtype: torch.dtype) -> bool:
    """Whether the fused op serves this call: a CUDA activation, computing in BF16 (``gemm_fp6`` writes BF16 only).
    A module global that tests lift to run the fake op on CPU."""
    return hidden_states.is_cuda and dtype == torch.bfloat16


# --- build-time checks -----------------------------------------------------------------------


def _check_pinned() -> None:
    """The per-call fallback and the module structure below assume diffusers' ``FeedForward`` / ``GELU`` forwards
    (0.38.0 to 0.43.0); refuse any other source."""
    from diffusers.models.activations import GELU
    from diffusers.models.attention import FeedForward

    bad = [
        name
        for name, fn, digest in (
            ("FeedForward.forward", FeedForward.forward, fwd.FEED_FORWARD_DIGEST),
            ("GELU.forward", GELU.forward, fwd.GELU_FORWARD_DIGEST),
        )
        if fwd.digest(fn) != digest
    ]
    if bad:
        raise ValueError(
            f"{KEY} replaces diffusers 0.38.0's to 0.43.0's feed-forward; {', '.join(bad)} differ "
            "(another diffusers version, or another patch wrapped them)"
        )


def _is_dtensor(t: Any) -> bool:
    return hasattr(t, "full_tensor") or type(t).__name__ == "DTensor"


def check_stream(where: str, ff: nn.Module) -> None:
    """Raise ``ValueError`` unless the feed-forward ``ff`` (named ``where``) is Linear -> tanh GELU -> Dropout(0) ->
    Linear with both linears ``Float6Linear``s of one config, trainable, hook-free and not sharded."""
    if "forward" in vars(ff):
        raise ValueError(
            f"{KEY}: {where} already has an instance forward (a fused op or a diffusers hook); replacing it would "
            "drop it"
        )
    net = ff.net
    if (
        len(net) != 3
        or type(net[0]).__name__ != "GELU"
        or net[0].approximate != "tanh"
        or not isinstance(net[1], nn.Dropout)
        or not isinstance(net[2], nn.Linear)
    ):
        raise ValueError(f"{KEY}: {where} is not Linear -> tanh GELU -> Dropout -> Linear")
    if net[1].p != 0:
        raise ValueError(f"{KEY}: {where} has dropout p={net[1].p}; the fused op has none (Flux uses 0)")
    for name, mod in ((f"{where}.net.0.proj", net[0].proj), (f"{where}.net.2", net[2])):
        if type(mod) is not Float6Linear:
            raise ValueError(
                f"{KEY}: {name} is {type(mod).__name__}, not an MXFP6 linear: the fused MLP is Turbo's MXFP6 "
                "MLP and needs primus_diffusion_precision.linear: mxfp6 on every double-block feed-forward linear "
                "(a group of primus_diffusion_precision.groups in another mode is refused too; turn the key off)"
            )
        if getattr(mod, "fprop_override", None) is not None:
            raise ValueError(
                f"{KEY}: {name} already holds a forward override (fprop_override) at build; the fused MLP follows the "
                "A6W4 -> FP8 switch per call, but not an override set before it is built; turn the key off"
            )
        if _is_dtensor(mod.weight):
            raise ValueError(
                f"{KEY}: {name} is a DTensor (tensor parallelism); the fused MLP does not support it"
            )
        if not mod.weight.requires_grad:
            raise ValueError(
                f"{KEY}: {name} is frozen (LoRA / partial fine-tune): the fused MLP computes the weight gradient "
                "regardless; turn the key off for this run"
            )
        if not fwd.has_no_hooks(mod):
            raise ValueError(f"{KEY}: {name} has a forward hook, which the fused MLP would skip")
    if not fwd.has_no_hooks(net[0]):
        raise ValueError(f"{KEY}: {where}.net.0 has a forward hook, which the fused MLP would skip")
    if net[0].proj.config != net[2].config:
        raise ValueError(
            f"{KEY}: {where}'s two linears have different MXFP6 configs; the fused MLP has one config"
        )


# --- forward ---------------------------------------------------------------------------------


def _count_fallback() -> None:
    """One call the per-call guard sent to the stock path (eager only, like the op calls)."""
    global _FALLBACKS
    if not torch.compiler.is_compiling():
        _FALLBACKS += 1


def _fused_out(self, ops, hidden_states: torch.Tensor, colsum: bool):
    """``ops.mlp_fp6`` of ``hidden_states`` through the feed-forward's linears, as ``(out [M, H], dtype)`` without fc2's bias
    (the caller adds it), or ``None`` when the op does not take the call: evaluation mode with ``eval_precision: bf16``, the
    forward of the A6W4 -> FP8 switch (``forward_switched``: the stock path runs the linears in FP8), a non-CUDA or non-BF16
    activation, fewer tokens than ``min_tokens``. ``colsum`` is ``fused_bias_colsum``."""
    global _CALLS
    fc1, fc2 = self.net[0].proj, self.net[2]
    if (fc1.eval_bf16 and not self.training) or forward_switched(fc1):
        _count_fallback()
        return None
    x2d, w1, dtype = _compute(hidden_states, fc1)
    if not taken(hidden_states, dtype) or x2d.shape[0] < fc1.min_tokens:
        _count_fallback()
        return None
    if not torch.compiler.is_compiling():
        _CALLS += 1
    padded, real = _pad_tokens(x2d, MXFP6_ALIGN)
    # fc2's bias is the caller's, outside the op and after the slice, as ``Float6Linear`` adds it
    out = ops.mlp_fp6(
        padded,
        w1,
        None if fc1.bias is None else fc1.bias.to(dtype),
        weight_in(fc2, dtype),
        None,
        config=fc1.config,
        **({"triton_colsum": True} if colsum else {}),
        **mlp_wgrad_kwargs(fc1, fc2),
    )
    if real != padded.shape[0]:
        out = out[:real]
    return out, dtype


def feed_forward_forward(ops, orig: Callable, colsum: bool = False) -> Callable:
    """diffusers' ``FeedForward.forward`` with fc1, the GELU and fc2 as ``ops.mlp_fp6``; ``orig`` (the stock forward, which
    runs the ``Float6Linear``s) serves the calls the op does not take."""

    @functools.wraps(orig)
    def forward(self, hidden_states, *args, **kwargs):
        if args or kwargs:
            _count_fallback()
            return orig(self, hidden_states, *args, **kwargs)
        fused = _fused_out(self, ops, hidden_states, colsum)
        if fused is None:
            return orig(self, hidden_states, *args, **kwargs)
        out, dtype = fused
        fc2 = self.net[2]
        if fc2.bias is not None:
            out = out + fc2.bias.to(dtype)
        return out.view(*hidden_states.shape[:-1], fc2.out_features)

    return forward


def gated_residual_forward(
    ops, gbr_ops, orig: Callable, colsum: bool = False, backward: str = "triton"
) -> Callable:
    """``resid + gate.unsqueeze(1) * ff(hidden_states)`` for a feed-forward ``ff``, with fc2's bias and the gated residual as
    Turbo's ``gated_bias_residual`` (``fused_gated_residual``): the op's output is saved without the bias, and its backward is
    one pass for the gradient of the output, of the gate and of the bias. A call that ``mlp_fp6`` or ``gated_bias_residual``
    does not take is the stock expression."""

    def forward(self, hidden_states, resid, gate):
        fused = _fused_out(self, ops, hidden_states, colsum)
        if fused is None:
            return resid + gate.unsqueeze(1) * orig(self, hidden_states)
        out, dtype = fused
        fc2 = self.net[2]
        out = out.view(*hidden_states.shape[:-1], fc2.out_features)
        bias = None if fc2.bias is None else fc2.bias.to(dtype)
        error = fwd._shape_error(gbr_ops, "gated_bias_residual_shape_error", resid, out, gate, bias)
        if error is not None:
            return resid + gate.unsqueeze(1) * (out if bias is None else out + bias)
        return gbr_ops.gated_bias_residual(resid, out, gate, bias)

    return forward


def _bind(module: nn.Module, fn: Callable, gated: Callable = None) -> None:
    # bound: a deepcopy rebinds to the copy's own parameters (the function is stateless)
    module.forward = types.MethodType(fn, module)
    if (
        gated is not None
    ):  # ``fused_gated_residual``: called by the double block's forward (``fused_forwards.gated_ff``)
        module.gated_residual_forward = types.MethodType(gated, module)
    setattr(module, _FLAG, True)


def enable(model: nn.Module) -> Dict[str, int]:
    """Bind the fused MLP forward to the ``ff`` and ``ff_context`` of every double block of ``model``; returns
    ``{"feed_forward": count}``. Raises ``ValueError`` for what cannot be honoured (module docstring); never
    half-applies (everything is checked first)."""
    blocks = getattr(model, "transformer_blocks", None)
    if blocks is None:
        raise ValueError(f"{KEY}: {type(model).__name__} has no transformer_blocks (a Flux option)")
    _check_pinned()
    streams = [
        (f"transformer_blocks[{i}].{name}", getattr(b, name))
        for i, b in enumerate(blocks)
        for name in STREAMS
    ]
    if not streams:
        raise ValueError(f"{KEY}: the model has no double-block feed-forward to fuse")
    for where, ff in streams:
        check_stream(where, ff)
    ref_where, ref_ff = streams[0]
    odd = [where for where, ff in streams if ff.net[0].proj.config != ref_ff.net[0].proj.config]
    if odd:
        raise ValueError(
            f"{KEY}: {odd[0]} has another MXFP6 config than {ref_where} (a primus_diffusion_precision.groups "
            f"entry in another mode); the key is all {len(streams)} streams or none"
        )
    check_glue_keys()
    ops = turbo_ops(KEY, "mlp_fp6")
    ref_linear = ref_ff.net[0].proj
    if is_a6w4(ref_linear.config):  # a Turbo with the config field may still lack the A6W4 branch of the op
        require_a6w4_fused_op(KEY, "mlp_fp6", prequantized=bool(ref_linear.prequantized_weights))
    colsum = options.flag(BIAS_COLSUM_KEY, False)
    if colsum:
        require_colsum(ops.mlp_fp6, "mlp_fp6")
    gbr_ops = None
    if options.flag(GATED_RESIDUAL_KEY, False):
        gbr_ops = turbo_ops(GATED_RESIDUAL_KEY, "gated_bias_residual", "gated_bias_residual_shape_error")
    from diffusers.models.attention import FeedForward

    forward = feed_forward_forward(ops, FeedForward.forward, colsum)
    gated = None if gbr_ops is None else gated_residual_forward(ops, gbr_ops, FeedForward.forward, colsum)
    for _, ff in streams:
        _bind(ff, forward, gated)
    reset_calls()
    report_after_first_forward(model, report_calls)
    log(
        f"fused Flux MLP: {len(streams)} double-block feed-forwards run Turbo's mlp_fp6 (the MXFP6 linears' config"
        + ("; A6W4 forward" if is_a6w4(ref_ff.net[0].proj.config) else "")
        + ")"
        + ("; fc1's bias gradient is one Triton column sum (fused_bias_colsum)" if colsum else "")
        + (
            "; fc2's bias and the gated residual are Turbo's gated_bias_residual (fused_gated_residual)"
            if gated
            else ""
        )
    )
    return {"feed_forward": len(streams)}


def is_bound(ff: nn.Module) -> bool:
    return bool(getattr(ff, _FLAG, False))


class FusedMlpBuildHook:
    name = "flux_fused_mlp"
    order = FUSED_MLP_HOOK_ORDER

    def applies(self, model: Any, config: Any) -> bool:
        return option()

    def apply(self, model: Any, config: Any) -> Any:
        if lora_active(config):
            raise ValueError(f"{KEY} is not supported with LoRA (primus_diffusion_lora.rank > 0)")
        enable(model)
        return model
