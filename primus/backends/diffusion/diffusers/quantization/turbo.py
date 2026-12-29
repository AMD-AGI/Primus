###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Primus-Turbo low-precision linears (the only place that imports ``primus_turbo``).

Only wiring: the numerics (quantization recipes, GEMMs, FP8/FP4 autograd) are Primus-Turbo's ``gemm_fp8`` and
``gemm_fp4`` ops. The modules here are ``nn.Linear`` subclasses that a plain linear is turned into in place
(``__class__`` assignment), so Parameter objects, names and state_dict keys are untouched.

* :class:`Float8Linear` runs FP8 (tensorwise) and MXFP8.
* :class:`Float6Linear` runs MXFP6, with an MXFP6 or MXFP4 backward (Turbo's ``gemm_fp6``, ``Float6QuantConfig``); the A6W4
  forward of it (``mxfp6_fprop_weight: mxfp4``) switches at ``fprop_switch_step`` to Turbo's tensorwise FP8 forward with the
  same MXFP4 backward (``gemm_fp8`` with a ``Float8QuantConfig`` whose ``dgrad_format`` / ``wgrad_format`` are ``E2M1_X2``).
* :class:`Float4Linear` runs MXFP4 (Turbo ships only the ``gemm_fp4`` op). With ``mxfp4_backward: fp8`` its
  backward is tensorwise FP8 with the output gradient in E5M2 and the weight and the activation in E4M3, the
  recipe of ``Format.HYBRID`` in the backward of ``gemm_fp8``, which is what runs after ``fprop_switch_step``.

Two runtime switches, both plain attributes the schedule / eval mode read, no new op: ``fprop_override`` (set by
``quantization/schedule.py`` at ``fprop_switch_step``) runs a Float4Linear in tensorwise FP8 or bf16 through the
same ``gemm_fp8`` / ``F.linear`` calls as its high-precision-backward path, runs a Float6Linear of the A6W4 forward in
Turbo's tensorwise FP8 forward with the A6W4 MXFP4 backward (below), and ``eval_bf16`` runs a linear in bf16
while the module is in ``eval()`` mode (``eval_precision: bf16``).

The FP8 forward of a Float6Linear (``fprop_override == "fp8"``) is ``gemm_fp8(x, w, config=fp8_config, scaling_state=fp8_state)``
and nothing else: Turbo's op pads the tokens, packs both operands and the MXFP4 column packs of its backward, and owns the
numerics. The scales live in ``fp8_state``, a Turbo ``ForwardDelayedScalingState`` the schedule makes for this linear at the start
of the run from the one ``DelayedScaling`` recipe it owns (a plain attribute: not a buffer, so it is neither moved by ``module.to``
nor saved in a checkpoint). The recipe's ``step()`` turns the amaxes of a step into the next scales, once per optimizer step; the
schedule calls it, resets the recipe after every weight load, and preserves it around an evaluation pass
(:func:`preserve_recipe`).

Turbo's ops are not autocast-aware: they would receive the fp32 activations and fp32 master weights of the
production configuration (fp32 params under bf16 autocast) and ask for an unsupported fp32-output GEMM.
Both linears therefore compute in the autocast dtype when autocast is on (as ``nn.Linear`` does), else in the
input dtype. Token counts are zero-padded where a GEMM needs aligned tokens (MXFP8: 32; MXFP4: 256, because
AITER's FP4 GEMM needs every contraction dim, for the weight gradient the tokens, a multiple of 256). Zero
padding is exact: the weight gradient is a sum over tokens.
"""

from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn as nn

from primus.backends.diffusion.diffusers.quantization.precision import (
    AITER_K_MULTIPLE,
    MXFP6_ALIGN,
    MXFP8_ALIGN,
    SECTION,
    Precision,
)
from primus.backends.diffusion.diffusers.quantization.wgrad_args import (
    FUSED_WGRAD_FLAG,
    gemm_wgrad_kwargs,
    weight_in,
)

Convert = Callable[[nn.Linear], None]


def prequantized_weight_types(fp8_switch: bool = False) -> tuple:
    """The classes of Turbo's pre-quantized A6W4 weight (``MXFP6A6W4PrequantizedWeight`` in ``primus_turbo.pytorch.ops.mxfp6_prequant``: the
    packs an FSDP2 gather hands the linear, with no bf16 copy), or ``()`` when this Turbo has none. With ``fp8_switch`` (the A6W4 -> FP8
    switch on the pre-quantized gather) the class of the weight the gather hands the linear from the switch step on is added
    (``FP8H16PrequantizedWeight`` in ``primus_turbo.pytorch.ops.fp8_prequant``): ``gemm_fp8`` reads its packs in place, so the FP8
    forward passes it on as it is too. Imports Turbo, so it is called at setup, never in a forward."""
    try:
        from primus_turbo.pytorch.ops import mxfp6_prequant
    except ImportError:
        return ()
    cls = getattr(mxfp6_prequant, "MXFP6A6W4PrequantizedWeight", None)
    if cls is None:
        return ()
    if not fp8_switch:
        return (cls,)
    try:
        from primus_turbo.pytorch.ops import fp8_prequant
    except ImportError:
        return (cls,)  # the switch's own preflight refuses a Turbo without the FP8 gather
    fp8_cls = getattr(fp8_prequant, "FP8H16PrequantizedWeight", None)
    return (cls,) if fp8_cls is None else (cls, fp8_cls)


# Primus-Turbo could provide this: token padding inside the Turbo ops (MXFP8 to 32, MXFP4/AITER to 256)
def _pad_tokens(x: torch.Tensor, multiple: int):
    """Zero-pad the token dim of a 2-D ``(tokens, features)`` tensor; returns ``(padded, real_tokens)``."""
    tokens = x.shape[0]
    padded = -(-tokens // multiple) * multiple
    if padded == tokens:
        return x, tokens
    return torch.nn.functional.pad(x, (0, 0, 0, padded - tokens)), tokens


def _fp4_forward(x, weight, out_dtype, config):
    from primus_turbo.pytorch.ops import gemm_fp4

    padded, real = _pad_tokens(x, AITER_K_MULTIPLE)
    out = gemm_fp4(padded, weight, trans_a=False, trans_b=True, out_dtype=out_dtype, config=config)
    return out[:real] if real != padded.shape[0] else out


def _quantize_grad_e5m2(grad: torch.Tensor):
    """The output gradient as a pre-quantized tensorwise E5M2 operand of ``gemm_fp8``.

    ``gemm_fp8`` called on plain tensors quantizes both operands for the forward stage, which is E4M3 for
    ``Format.HYBRID``; the gradient is quantized here so that it gets the E5M2 that ``HYBRID`` gives it in the
    backward of ``gemm_fp8``. ``QuantizedTensor.quantize`` is Turbo's public path to ``quantize_fp8``.
    """
    from primus_turbo.pytorch.core import QuantizedTensor
    from primus_turbo.pytorch.core.low_precision import ScalingGranularity, float8_e5m2

    return QuantizedTensor.quantize(grad, float8_e5m2, ScalingGranularity.TENSORWISE)


# Primus-Turbo could provide this: backward_precision on Float4QuantConfig and dW skip via needs_input_grad in Turbo
class _Fp4HighPrecisionBackward(torch.autograd.Function):
    """MXFP4 forward; backward in tensorwise FP8 (``fp8_config``) or bf16 (``fp8_config`` None).

    The FP8 backward is the recipe of the ``HYBRID`` backward of ``gemm_fp8``: the output gradient is quantized as
    E5M2 (:func:`_quantize_grad_e5m2`, once, for both GEMMs), the weight and the activation as E4M3 (``fp8_config``
    is ``HYBRID``, whose forward stage is E4M3). After ``fprop_switch_step`` the forward goes through ``gemm_fp8``'s
    own autograd, whose backward is that recipe, so the backward does not change at the switch.

    Saves the bf16 activation and weight and re-quantizes at backward time, which trades the
    activation-memory saving of a 4-bit forward for a more mature backward GEMM.
    """

    @staticmethod
    def forward(ctx, x, weight, out_dtype, fp4_config, fp8_config):
        out = _fp4_forward(x, weight, out_dtype, fp4_config).contiguous()
        ctx.save_for_backward(x, weight)
        ctx.out_dtype, ctx.fp8_config = out_dtype, fp8_config
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, weight = ctx.saved_tensors
        grad = grad_out.reshape(-1, grad_out.shape[-1]).contiguous()
        need_x, need_w = (
            ctx.needs_input_grad[0],
            ctx.needs_input_grad[1],
        )  # a frozen (LoRA base) weight: skip dW
        grad_x = grad_w = None
        if ctx.fp8_config is None:
            if need_x:
                grad_x = grad @ weight
            if need_w:
                grad_w = grad.t() @ x
        else:
            from primus_turbo.pytorch.ops import gemm_fp8

            kw = dict(out_dtype=ctx.out_dtype, config=ctx.fp8_config)
            if need_x or need_w:
                grad = _quantize_grad_e5m2(grad)
            if need_x:
                grad_x = gemm_fp8(grad, weight, trans_a=False, trans_b=False, **kw)
            if need_w:
                grad_w = gemm_fp8(grad, x, trans_a=True, trans_b=False, **kw)
        return grad_x, grad_w, None, None, None


# Primus-Turbo could provide this: a Turbo Float4Linear
class Float4Linear(nn.Linear):
    """Linear whose matmul runs in MXFP4 (bias outside the GEMM, in the compute dtype).

    ``backward_precision`` is ``mxfp4`` (Turbo's own backward), ``fp8`` (output gradient E5M2, weight and activation
    E4M3, see :class:`_Fp4HighPrecisionBackward`) or ``bf16``."""

    fp4_config = None
    backward_precision = "mxfp4"
    fp8_backward_config = None
    #: None, ``"fp8"`` or ``"bf16"``: the forward precision after ``fprop_switch_step`` (backward already is that
    #: precision, which the options enforce; for fp8 the same recipe, E5M2 gradient and E4M3 weight and activation);
    #: see ``quantization/schedule.py``
    fprop_override = None
    eval_bf16 = False

    def forward(self, x):
        if (self.eval_bf16 and not self.training) or self.fprop_override == "bf16":
            return nn.Linear.forward(self, x)  # the unquantized linear: the bf16 baseline's own forward
        if self.fprop_override == "fp8":
            return _fp8_linear(x, self, self.fp8_backward_config, 1)
        x2d, weight, dtype = _compute(x, self)
        if self.backward_precision == "mxfp4":
            out = _fp4_forward(x2d, weight, dtype, self.fp4_config)
        else:
            out = _Fp4HighPrecisionBackward.apply(
                x2d, weight, dtype, self.fp4_config, self.fp8_backward_config
            )
        if self.bias is not None:
            out = out + self.bias.to(dtype)
        return out.view(*x.shape[:-1], self.out_features)

    def extra_repr(self):
        return f"{super().extra_repr()}, mxfp4=True, backward={self.backward_precision}"


def _compute_dtype(x: torch.Tensor) -> torch.dtype:
    """The compute dtype of a call on ``x``: the autocast dtype if on, else ``x``'s."""
    return torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype


def _compute(x: torch.Tensor, linear: nn.Linear):
    """``(x2d, weight, dtype)`` in the compute dtype: the autocast dtype if on, else ``x``'s.

    ``x2d`` is made contiguous (a view such as a chunk of a modulation output keeps its strides through ``.to``);
    Turbo's quantizers take row-major 2-D operands.
    """
    dtype = _compute_dtype(x)
    x2d = x.reshape(-1, linear.in_features).to(dtype).contiguous()
    return x2d, weight_in(linear, dtype), dtype


def _fp8_linear(x, linear: nn.Linear, config, token_align: int, min_tokens: int = 2):
    """The FP8 / MXFP8 forward of ``linear`` (``config``), bias outside the GEMM; the body of ``Float8Linear.forward``."""
    from primus_turbo.pytorch.ops import gemm_fp8

    x2d, weight, dtype = _compute(x, linear)
    if x2d.shape[0] < min_tokens:
        out = torch.nn.functional.linear(
            x2d, weight, linear.bias.to(dtype) if linear.bias is not None else None
        )
        return out.view(*x.shape[:-1], linear.out_features)
    padded, real = _pad_tokens(x2d, token_align)
    out = gemm_fp8(padded, weight, trans_a=False, trans_b=True, out_dtype=dtype, config=config)
    out = out[:real]
    if linear.bias is not None:
        out = out + linear.bias.to(dtype)
    return out.view(*x.shape[:-1], linear.out_features)


def _fp6_linear(x, linear: nn.Linear, config, min_tokens: int = 2, add_bias: bool = True):
    """The MXFP6 forward of ``linear`` (``config``), bias outside the GEMM (``add_bias=False``: not added, for a caller
    that adds it itself). Tokens are zero-padded to 256: ``gemm_fp6`` needs M, N and K multiples of 256 (wgrad contracts
    over the tokens, and zero rows add nothing to it)."""
    from primus_turbo.pytorch.ops import gemm_fp6

    x2d, weight, dtype = _compute(x, linear)
    bias = linear.bias if add_bias else None
    if x2d.shape[0] < min_tokens:
        out = torch.nn.functional.linear(x2d, weight, bias.to(dtype) if bias is not None else None)
        return out.view(*x.shape[:-1], linear.out_features)
    padded, real = _pad_tokens(x2d, MXFP6_ALIGN)
    out = gemm_fp6(
        padded,
        weight,
        trans_a=False,
        trans_b=True,
        out_dtype=dtype,
        config=config,
        **gemm_wgrad_kwargs(linear),
    )
    out = out[:real]
    if bias is not None:
        out = out + bias.to(dtype)
    return out.view(*x.shape[:-1], linear.out_features)


def forward_switched(linear) -> bool:
    """Whether ``linear`` runs the forward of the A6W4 -> FP8 switch: ``fprop_override`` is set from ``fprop_switch_step`` on
    (``quantization/schedule.py``). The Flux fused MLP ops (Turbo's A6W4 ``mlp_fp6``, ``mlp_proj_fp6`` and ``linear_act_fp6``) read
    it on every call and do not take the call then: the block runs the stock expression over its linears, which run the FP8 forward
    (unfused FP8 after the switch). A plain attribute read, so a compiled block guards on it: the flip is one more compiled entry
    per block class (two training entries with delayed FP8 scales), made before step 0 by the warm-up precompile of an MLPerf run.
    """
    return getattr(linear, "fprop_override", None) is not None


def _fp8_switch_linear(x, linear: nn.Linear, add_bias: bool = True):
    """The tensorwise FP8 forward with the A6W4 MXFP4 backward of ``linear`` (``linear.fp8_config`` and its ``fp8_state``), bias outside
    the GEMM (``add_bias=False``: not added, for a caller that adds it itself). The tokens need no padding here: Turbo's op zero-pads
    them to 256 and slices the output back, as ``gemm_fp6`` plus ``_pad_tokens`` do.
    """
    from primus_turbo.pytorch.ops import gemm_fp8

    config, state = linear.fp8_config, linear.fp8_state
    if config is None:
        raise RuntimeError(
            f"{SECTION}.fprop_switch_step: a Float6Linear was switched to the FP8 forward but has no fp8_config (only the A6W4 "
            "linears converted with the switch on have one)"
        )
    if state is None:
        raise RuntimeError(
            f"{SECTION}.fprop_switch_step: this Float6Linear has no scaling state (the fprop_switch_step schedule makes it at the "
            "start of the run, before the first step)"
        )
    x2d, weight, dtype = _compute(x, linear)
    bias = linear.bias if add_bias else None
    if x2d.shape[0] < linear.min_tokens:
        out = torch.nn.functional.linear(x2d, weight, bias.to(dtype) if bias is not None else None)
        return out.view(*x.shape[:-1], linear.out_features)
    out = gemm_fp8(
        x2d,
        weight,
        trans_a=False,
        trans_b=True,
        out_dtype=dtype,
        config=config,
        scaling_state=state,
    )
    if bias is not None:
        out = out + bias.to(dtype)
    return out.view(*x.shape[:-1], linear.out_features)


# Primus-Turbo could provide this: autocast-aware Turbo Float6Linear
class Float6Linear(nn.Linear):
    """Linear whose matmul runs in MXFP6 (``self.config``: MXFP6 or MXFP4 backward), bias outside the GEMM.

    The A6W4 forward (``mxfp6_fprop_weight: mxfp4``) can switch to the tensorwise FP8 forward with the same MXFP4 backward:
    ``fp8_config`` (set at the swap when ``fprop_switch_step`` is on) is the config of that forward, ``fprop_override`` (set by
    ``quantization/schedule.py``) turns it on, and ``fp8_state`` holds its delayed scales. All three are class defaults, so a
    linear of a run without the switch has none of them in its ``__dict__``."""

    config = None
    min_tokens = (
        2  # the single-token guard of Float8Linear (the timestep embedder at batch 1); unmeasured here
    )
    eval_bf16 = False
    #: None or ``"fp8"``: the forward after ``fprop_switch_step`` (``quantization/schedule.py``)
    fprop_override = None
    #: ``Float8QuantConfig`` of the switched forward (TENSORWISE, E2M1_X2 backward); ``None`` when the linear cannot switch
    fp8_config = None
    #: the ``ForwardDelayedScalingState`` of this linear's FP8 GEMM, made by the schedule from its ``DelayedScaling`` recipe
    fp8_state = None
    #: the classes of Turbo's pre-quantized weights ``weight`` may be (the A6W4 one, and with the switch the FP8 one), which ``weight_in``
    #: passes on as they are. Set by the precision swap when ``mxfp6_prequant_gather`` and the A6W4 forward are on, ``()`` in every other
    #: run. Static: read by the forward at trace time.
    prequantized_weights = ()

    def forward(self, x):
        if self.eval_bf16 and not self.training:
            return nn.Linear.forward(self, x)
        if self.fprop_override == "fp8":
            return _fp8_switch_linear(x, self)
        return _fp6_linear(x, self, self.config, self.min_tokens)

    def forward_without_bias(self, x):
        """``forward`` without the bias add, for a caller that applies ``self.bias`` itself
        (``primus_diffusion_flux.fused_qk_norm_rope``: Turbo's ``dit_qk_norm_rope`` adds the QKV bias)."""
        if self.eval_bf16 and not self.training:
            return torch.nn.functional.linear(x, self.weight)
        if self.fprop_override == "fp8":
            return _fp8_switch_linear(x, self, add_bias=False)
        return _fp6_linear(x, self, self.config, self.min_tokens, add_bias=False)

    def extra_repr(self):
        return f"{super().extra_repr()}, config={self.config}"


class MainGradLinear(nn.Linear):
    """A bf16 linear, left unquantized (a Flux adaLN modulation linear: M = 32 rows, not worth an MXFP6 GEMM), whose weight
    gradient Turbo's ``linear_main_grad`` writes into ``weight.main_grad`` when ``sharding: zero1_flat`` with
    ``flat_fused_wgrad`` has wired it (``FUSED_WGRAD_FLAG``). Until then, and in every run without the key, it is the stock
    ``nn.Linear`` (the swap is by ``__class__`` assignment, ``models/flux/main_grad_linear.py``). The bias gradient is
    returned as usual."""

    def forward(self, x):
        if not getattr(self, FUSED_WGRAD_FLAG, False):
            return nn.Linear.forward(self, x)
        from primus_turbo.pytorch.ops import linear_main_grad

        # the resident weights are bf16 views of the flat buffer: under bf16 autocast the stock linear computes in bf16 too
        if x.dtype != self.weight.dtype:
            x = x.to(self.weight.dtype)
        return linear_main_grad(
            x, self.weight, self.bias, fuse_bgrad_accum_pattern="megatron", wgrad_overwrite=True
        )


# Primus-Turbo could provide this: autocast-aware Turbo Float8Linear
class Float8Linear(nn.Linear):
    """Linear whose matmul runs in FP8 or MXFP8 (``self.config``), bias outside the GEMM."""

    config = None
    #: Token handling, checked on gfx950 with the Turbo in rocm/primus:v26.8. The MXFP8 GEMM rejects 7 and 37
    #: tokens (multiples of 32 pass), so MXFP8 zero-pads tokens to 32. Tensorwise takes any token count. The
    #: single-token guard below (``min_tokens``) applies to both FP8 paths, tensorwise and MXFP8: it was measured
    #: with the (now removed) rowwise kernel, which faults on one token (the timestep embedder at batch 1), and is
    #: kept as a cheap safety that is unmeasured for tensorwise and MXFP8.
    token_align = 1
    min_tokens = 2
    eval_bf16 = False

    def forward(self, x):
        if self.eval_bf16 and not self.training:
            return nn.Linear.forward(self, x)
        return _fp8_linear(x, self, self.config, self.token_align, self.min_tokens)

    def extra_repr(self):
        return f"{super().extra_repr()}, config={self.config}"


def fp8_config(p: Precision):
    """The ``Float8QuantConfig`` of ``linear: fp8`` (granularity, format) or ``linear: mxfp8``. Turbo takes the format of
    the output gradient in its backward from the same field: ``E4M3`` quantizes it as E4M3, ``E5M2`` and ``HYBRID`` as E5M2.
    """
    from primus_turbo.pytorch.core.low_precision import (
        MXFP8_BLOCK_SIZE,
        Float8QuantConfig,
        Format,
        ScaleDtype,
        ScalingGranularity,
    )

    fmt = getattr(Format, p.fp8_format.upper())
    if p.linear == "mxfp8":
        return Float8QuantConfig(
            format=fmt,
            granularity=ScalingGranularity.MX_BLOCKWISE,
            block_size=MXFP8_BLOCK_SIZE,
            scale_dtype=ScaleDtype.E8M0,
        )
    return Float8QuantConfig(format=fmt, granularity=ScalingGranularity.TENSORWISE)


def fp6_config(p: Precision):
    """The ``Float6QuantConfig`` of ``linear: mxfp6``. The default recipe (MXFP6 forward and backward, Turbo's backend)
    names no optional field, so it builds on every Turbo that has ``Float6QuantConfig``; ``mxfp6_fprop_weight: mxfp4``
    names ``fprop_weight_format=E2M1_X2`` (the A6W4 forward)."""
    from primus_turbo.pytorch.core.backend import BackendType
    from primus_turbo.pytorch.core.low_precision import Float6QuantConfig, Format

    kwargs = {}
    if p.mxfp6_backward == "mxfp4":
        kwargs.update(dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2)
    if p.mxfp6_fprop_weight == "mxfp4":
        # the A6W4 forward; its Hadamard (H16) is implied by the recipe
        kwargs["fprop_weight_format"] = Format.E2M1_X2
    if p.mxfp6_backend != "default":
        kwargs["default_backend"] = getattr(BackendType, p.mxfp6_backend.upper())
    return Float6QuantConfig(**kwargs)


def fp8_switch_config():
    """The ``Float8QuantConfig`` the A6W4 linears run after ``fprop_switch_step``: tensorwise E4M3 with FP32 scales and delayed scaling
    (``ScalingStrategy.DELAYED``: Turbo's tensorwise forward with an MXFP4 backward has no other), and an MXFP4 backward
    (``dgrad_format`` = ``wgrad_format`` = ``E2M1_X2``). For this combination Turbo's backward is the A6W4 one (all four operands on
    the 16-point Hadamard), so the switch changes the forward only; the forward GEMM is Turbo's default for it (FlyDSL).
    """
    from primus_turbo.pytorch.core.low_precision import (
        Float8QuantConfig,
        Format,
        ScalingGranularity,
        ScalingStrategy,
    )

    return Float8QuantConfig(
        granularity=ScalingGranularity.TENSORWISE,
        strategy=ScalingStrategy.DELAYED,
        dgrad_format=Format.E2M1_X2,
        wgrad_format=Format.E2M1_X2,
    )


def new_delayed_scaling():
    """The one Turbo ``DelayedScaling`` recipe of a run: its ``step()`` (once per optimizer step) turns the amaxes the FP8 forwards
    recorded into the next scales. Defaults on purpose: every step records and updates (the native cadence), and each rank keeps its own
    amaxes (no ``amax_reduction_group``), as the native recipe does."""
    from primus_turbo.pytorch.core import DelayedScaling

    return DelayedScaling()


def make_fp8_state(recipe, linear: nn.Linear, *, weight_prequantized: bool = False):
    """A new forward scaling state of ``recipe`` for the FP8 GEMM of ``linear`` (its ``fp8_config``), on the device of its weight: the
    operands of the GEMM are on that device, and Turbo's op refuses a state on another one. It holds the scales of the activation and
    of the weight, the two operands the forward casts (``make_forward_state``). ``weight_prequantized``: the weight arrives as an
    ``FP8H16PrequantizedWeight`` from the FSDP2 gather (``mxfp6_prequant_gather``) and carries its own scale, so the state is Turbo's
    activation-only one (``operands=("input",)``), and Turbo's op refuses it with any other weight."""
    from primus_turbo.pytorch.core import make_forward_state

    operands = ("input",) if weight_prequantized else ("input", "weight")
    return make_forward_state(recipe, linear.fp8_config, device=linear.weight.device, operands=operands)


def preserve_recipe(recipe):
    """Context manager: run a block with the recipe recording and, if the caller says so, stepping as usual, then put every scale, amax and
    ready flag back to what it was on entry (also when the block raises): Turbo's ``preserve_delayed_scaling``. For an evaluation pass,
    whose forwards must not leave scales derived from their activations in a training step. The restore is in place, so the tensors keep
    their addresses. The recipe must have been stepped since its states were made or reset (Turbo refuses an unpacked one).
    """
    from primus_turbo.pytorch.core import preserve_delayed_scaling

    return preserve_delayed_scaling(recipe)


def fp4_config(p: Precision):
    from primus_turbo.pytorch.core.low_precision import Float4QuantConfig

    return Float4QuantConfig(use_gradient_sr=p.mxfp4_gradient_sr, use_preshuffle=p.mxfp4_preshuffle)


def _hybrid_tensorwise_fp8():
    from primus_turbo.pytorch.core.low_precision import (
        Float8QuantConfig,
        Format,
        ScalingGranularity,
    )

    return Float8QuantConfig(format=Format.HYBRID, granularity=ScalingGranularity.TENSORWISE)


#: Float6QuantConfig fields an MXFP4 backward / a backend choice of an MXFP6 linear needs (Turbo, public API)
FP6_BACKWARD_FIELDS = ("dgrad_format", "wgrad_format")
#: the Float6QuantConfig field of the A6W4 forward (``mxfp6_fprop_weight: mxfp4``)
FP6_FPROP_WEIGHT_FIELD = "fprop_weight_format"


def is_a6w4(linear_or_config: Any) -> bool:
    """Whether a ``Float6Linear`` (or its ``Float6QuantConfig``) runs the A6W4 forward: ``fprop_weight_format`` is ``E2M1_X2``. A
    config without the field, or with it unset, is the A6W6 forward; Turbo is imported only when the field is set.
    """
    config = getattr(linear_or_config, "config", linear_or_config)
    fmt = getattr(config, FP6_FPROP_WEIGHT_FIELD, None)
    if fmt is None:
        return False
    from primus_turbo.pytorch.core.low_precision import Format

    return fmt == Format.E2M1_X2


#: The custom ops (``primus_turbo::<name>``) a Primus-Turbo registers for the A6W4 recipe of each fused op: the first name is the
#: op's A6W4 branch, the second the form of it that reads a pre-quantized A6W4 weight (the packs of the FSDP2 gather). A Turbo
#: that has ``Float6QuantConfig.fprop_weight_format`` can still lack them: it then builds the fused ops and fails at the first step.
#: Turbo has no capability attribute for these branches (and exports none of their names from ``ops``), so the registered ops are
#: the probe; it stays one place, which a Turbo capability attribute would replace.
A6W4_FUSED_OPS = {
    "mlp_fp6": ("mlp_fp6_a6w4_fwd_impl", "mlp_fp6_a6w4_planes_fwd_impl"),
    "mlp_proj_fp6": ("mlp_proj_fp6_a6w4_fwd_impl", "mlp_proj_fp6_a6w4_planes_fwd_impl"),
    "linear_act_fp6": ("linear_act_fp6_a6w4_fwd_impl", "linear_act_fp6_a6w4_planes_fwd_impl"),
    "mlp_proj_fp6 over a pending activation": (
        "mlp_proj_fp6_a6w4_act_fwd_impl",
        "mlp_proj_fp6_a6w4_act_planes_fwd_impl",
    ),
}


def turbo_registers(name: str) -> bool:
    """Whether the dispatcher has the op ``primus_turbo::<name>`` (Turbo registers it when ``primus_turbo.pytorch.ops`` is imported)."""
    return hasattr(torch.ops.primus_turbo, name)


def require_a6w4_fused_op(key: str, op: str, prequantized: bool = False) -> None:
    """Raise ``ValueError`` naming ``key`` unless this Primus-Turbo has the A6W4 branch of its ``op`` (``mlp_fp6``, ``mlp_proj_fp6``
    or ``linear_act_fp6``), and, with ``prequantized`` (the linears hold the pre-quantized A6W4 weights of the FSDP2 gather), the
    form of it that reads them. Without this the build passes on a Turbo that only has the ``fprop_weight_format`` field, and the
    first step fails inside the op."""
    branch, planes = A6W4_FUSED_OPS[op]
    missing = [
        name for name in (branch, planes if prequantized else None) if name and not turbo_registers(name)
    ]
    if missing:
        raise ValueError(
            f"{key} with the A6W4 forward (mxfp6_fprop_weight: mxfp4) needs a Primus-Turbo whose {op} runs the A6W4 recipe"
            + (" on the pre-quantized weights of the FSDP2 gather" if prequantized else "")
            + f": this one does not register {', '.join('primus_turbo::' + name for name in missing)}"
        )


def _require_fp6(lp, p: Precision) -> None:
    """Raise unless ``lp`` and ``primus_turbo.pytorch.ops`` can run ``linear: mxfp6`` as ``p`` asks. Feature
    detection on public symbols (``gemm_fp6``, ``Float6QuantConfig`` and its fields, ``Format``, ``BackendType``),
    never on a version number; the message names the installed version for the reader."""
    import dataclasses
    import importlib

    import primus_turbo

    key = f"{SECTION}.linear=mxfp6"
    if torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.float16:
        raise RuntimeError(
            f"{key}: gemm_fp6 returns bf16 only, and the compute dtype under autocast is float16; use bf16 autocast"
        )
    # option -> the pieces of Turbo it needs and this Turbo lacks: every option that is set is checked and named, none
    # replaces another in the message
    needs = {}
    asked = [key]

    def need(option, piece):
        pieces = needs.setdefault(option, [])
        if piece not in pieces:
            pieces.append(piece)

    if getattr(importlib.import_module("primus_turbo.pytorch.ops"), "gemm_fp6", None) is None:
        need(key, "ops.gemm_fp6")
    cfg_cls = getattr(lp, "Float6QuantConfig", None)
    if cfg_cls is None:
        need(key, "Float6QuantConfig")
    else:
        have = {f.name for f in dataclasses.fields(cfg_cls)}
        if p.mxfp6_backward == "mxfp4":
            option = f"{SECTION}.mxfp6_backward=mxfp4"
            asked.append(option)
            for n in FP6_BACKWARD_FIELDS:
                if n not in have:
                    need(option, f"Float6QuantConfig.{n}")
            if not hasattr(lp.Format, "E2M1_X2"):
                need(option, "Format.E2M1_X2")
        if p.mxfp6_fprop_weight == "mxfp4":
            # feature check on the dataclass field, never a version number: only a Turbo that has it can run A6W4
            option = f"{SECTION}.mxfp6_fprop_weight=mxfp4"
            asked.append(option)
            if FP6_FPROP_WEIGHT_FIELD not in have:
                need(option, f"Float6QuantConfig.{FP6_FPROP_WEIGHT_FIELD}")
            if not hasattr(lp.Format, "E2M1_X2"):
                need(option, "Format.E2M1_X2")
        if p.mxfp6_backend != "default":
            option = f"{SECTION}.mxfp6_backend={p.mxfp6_backend}"
            asked.append(option)
            if "default_backend" not in have:
                need(option, "Float6QuantConfig.default_backend")
            else:
                from primus_turbo.pytorch.core.backend import BackendType

                if not hasattr(BackendType, p.mxfp6_backend.upper()):
                    need(option, f"BackendType.{p.mxfp6_backend.upper()}")
    if needs:
        version = getattr(primus_turbo, "__version__", "unknown")
        raise RuntimeError(
            "; ".join(
                f"{option} needs a Primus-Turbo with an MXFP6 GEMM that takes it; installed primus_turbo {version} "
                f"lacks {', '.join(pieces)}"
                for option, pieces in needs.items()
            )
        )
    try:
        fp6_config(p)  # Turbo validates the combination (for example a backend gemm_fp6 does not register)
    except (ValueError, TypeError) as exc:
        raise RuntimeError(f"{', '.join(asked)}: Turbo rejects the config: {exc}") from exc


#: the ``Float8QuantConfig`` fields of the FP8 forward with an MXFP4 backward (Turbo, public API)
FP8_SWITCH_FIELDS = ("strategy", "dgrad_format", "wgrad_format")
#: the names of ``primus_turbo.pytorch.core`` the delayed FP8 forward needs: the recipe, the state of a forward that casts no output
#: gradient, and the restore of a recipe after an evaluation pass
FP8_SWITCH_CORE_NAMES = ("DelayedScaling", "make_forward_state", "preserve_delayed_scaling")


def _require_fp8_switch(lp) -> None:
    """Raise unless ``lp`` and ``primus_turbo.pytorch`` can run the A6W4 -> FP8 forward switch: ``Float8QuantConfig`` with
    ``strategy`` / ``dgrad_format`` / ``wgrad_format``, ``ScalingStrategy.DELAYED``, ``gemm_fp8(scaling_state=)``, and in
    ``primus_turbo.pytorch.core`` the ``DelayedScaling`` recipe, ``make_forward_state`` (the state of a forward with no output-gradient
    cast) and ``preserve_delayed_scaling`` (an evaluation pass's updates taken back). Feature detection on public symbols, never on a
    version number; a Turbo that lacks any of them is refused with the list of what is missing."""
    import dataclasses
    import importlib
    import inspect

    import primus_turbo

    key = f"{SECTION}.fprop_switch_step"
    missing = []
    cfg_cls = getattr(lp, "Float8QuantConfig", None)
    if cfg_cls is None:
        missing.append("Float8QuantConfig")
    else:
        have = {f.name for f in dataclasses.fields(cfg_cls)}
        missing += [f"Float8QuantConfig.{n}" for n in FP8_SWITCH_FIELDS if n not in have]
    strategy = getattr(lp, "ScalingStrategy", None)
    if strategy is None or not hasattr(strategy, "DELAYED"):
        missing.append("ScalingStrategy.DELAYED")
    gemm_fp8 = getattr(importlib.import_module("primus_turbo.pytorch.ops"), "gemm_fp8", None)
    if gemm_fp8 is None:
        missing.append("ops.gemm_fp8")
    else:
        try:
            params = inspect.signature(gemm_fp8).parameters
            # a wrapper that takes **kwargs may pass it on: the two setup calls below hand it the state and tell
            has_state = "scaling_state" in params or any(
                q.kind is inspect.Parameter.VAR_KEYWORD for q in params.values()
            )
        except (TypeError, ValueError):
            has_state = False
        if not has_state:
            missing.append("gemm_fp8(scaling_state=)")
    core = importlib.import_module("primus_turbo.pytorch.core")
    missing += [f"core.{n}" for n in FP8_SWITCH_CORE_NAMES if not hasattr(core, n)]
    if missing:
        raise RuntimeError(
            f"{key} with the A6W4 forward needs a Primus-Turbo with the tensorwise FP8 forward with an MXFP4 backward on delayed "
            f"scales; installed primus_turbo {getattr(primus_turbo, '__version__', 'unknown')} lacks {', '.join(missing)}"
        )
    try:
        fp8_switch_config()  # Turbo validates the combination
    except (ValueError, TypeError, AssertionError) as exc:
        raise RuntimeError(f"{key}: Turbo rejects the FP8 switch config: {exc}") from exc


def _require_fp8_gather() -> None:
    """Raise unless Primus-Turbo has the FP8 pre-quantized gather (``ops.fp8_prequant``), the FSDP2 gather reset (``dist``) and
    ``make_forward_state(operands=)`` (the activation-only state of a weight that arrives with its own scale) that the A6W4 -> FP8 switch
    needs with ``mxfp6_prequant_gather: true``. Feature detection on public names, never on a version number.
    """
    import importlib

    import primus_turbo

    from primus.backends.diffusion.diffusers.distributed.mx6_prequant_gather import (
        require_fp8_ops,
    )

    modules = []
    for name in ("primus_turbo.pytorch.ops.fp8_prequant", "primus_turbo.pytorch.dist"):
        try:
            modules.append(importlib.import_module(name))
        except ImportError as exc:
            raise RuntimeError(
                f"{SECTION}.fprop_switch_step with {SECTION}.mxfp6_prequant_gather: true needs a Primus-Turbo with the FP8 pre-quantized gather "
                f"and the FSDP2 gather reset; installed primus_turbo {getattr(primus_turbo, '__version__', 'unknown')} has no {name} ({exc})"
            ) from exc
    try:
        require_fp8_ops(*modules)
    except ValueError as exc:
        raise RuntimeError(
            f"installed primus_turbo {getattr(primus_turbo, '__version__', 'unknown')}: {exc}"
        ) from exc
    import inspect

    from primus_turbo.pytorch.core import make_forward_state

    try:
        has_operands = "operands" in inspect.signature(make_forward_state).parameters
    except (TypeError, ValueError):
        has_operands = False
    if not has_operands:
        raise RuntimeError(
            f"{SECTION}.fprop_switch_step with {SECTION}.mxfp6_prequant_gather: true needs make_forward_state(operands=): the gathered FP8 "
            "weight carries its own scale, so its linear's state is the activation-only one; installed primus_turbo "
            f"{getattr(primus_turbo, '__version__', 'unknown')} lacks it"
        )


def _preflight_fp8_switch(p: Precision) -> None:
    """Run Turbo's FP8 forward with the A6W4 MXFP4 backward twice, eagerly, at setup (forward and backward of one 256 x 256 output
    tile, K 1024, constants), with a recipe step in between: the first call casts both operands dynamically and records their amaxes,
    the step turns them into scales, and the second call casts with them. Like ``_preflight_gemm``: the lazy first-call work happens
    here, outside any ``torch.compile`` region, and an unsupported GPU or Turbo is refused at setup rather than at the first step after
    the switch. The recipe and its state are scratch ones, not the model's."""
    n, k = MXFP6_ALIGN, p.in_feature_multiple()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    from primus_turbo.pytorch.core import make_forward_state
    from primus_turbo.pytorch.ops import gemm_fp8

    cfg = fp8_switch_config()
    recipe = new_delayed_scaling()
    state = make_forward_state(recipe, cfg, device=device)
    try:
        with torch.enable_grad(), torch.autocast(device_type=device, enabled=False):
            for _ in range(2):
                a = torch.full((n, k), 0.5, dtype=torch.bfloat16, device=device, requires_grad=True)
                b = torch.full((n, k), 0.5, dtype=torch.bfloat16, device=device, requires_grad=True)
                out = gemm_fp8(
                    a,
                    b,
                    trans_a=False,
                    trans_b=True,
                    out_dtype=torch.bfloat16,
                    config=cfg,
                    scaling_state=state,
                )
                out.float().sum().backward()
                recipe.step()
    except Exception as exc:
        raise RuntimeError(
            f"{SECTION}.fprop_switch_step: the two setup calls of the FP8 forward failed: {exc}"
        ) from exc


def _preflight_gemm(p: Precision) -> None:
    """Run Turbo's public GEMM once, eagerly, at setup (forward and backward, one 256 x 256 output tile of constants; K 256,
    or 1024 for the A6W4 forward).

    Turbo's lazy first-call work (the aiter import and its once-only version warning, kernel and packer loading,
    the per-device support check) then happens here, outside any ``torch.compile`` region: under ``fullgraph`` a
    ``logging.Logger`` call inside the first compiled forward is a hard error. It also refuses an unsupported GPU or
    aiter at setup rather than at the first step. Public API only (``gemm_fp6``); no RNG is used. Only ``linear: mxfp6`` runs it:
    the setup of the other modes is as it was.
    """
    n = MXFP6_ALIGN
    # the A6W4 forward contracts over a multiple of 1024
    k = p.in_feature_multiple()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    from primus_turbo.pytorch.ops import gemm_fp6 as gemm

    cfg = fp6_config(p)
    try:
        with torch.enable_grad(), torch.autocast(device_type=device, enabled=False):
            a = torch.full((n, k), 0.5, dtype=torch.bfloat16, device=device, requires_grad=True)
            b = torch.full((n, k), 0.5, dtype=torch.bfloat16, device=device, requires_grad=True)
            out = gemm(a, b, trans_a=False, trans_b=True, out_dtype=torch.bfloat16, config=cfg)
            out.float().sum().backward()
    except Exception as exc:
        # Turbo's reason (unsupported GPU, aiter missing / without the kernel) names the cause
        raise RuntimeError(f"{SECTION}.linear={p.linear}: the setup GEMM check failed: {exc}") from exc


class TurboBackend:
    """Builds the in-place converters from a :class:`Precision` (tests substitute a fake backend)."""

    def check(self, p: Precision) -> None:
        """Raise early, with a clear message, when this Turbo or GPU cannot run ``p``."""
        import primus_turbo.pytorch.core.low_precision as lp  # noqa: F401  (needs a GPU)

        if p.linear == "mxfp4":
            ok, reason = lp.check_mxfp4_support()
        elif p.linear == "mxfp8":
            ok, reason = lp.check_mxfp8_support()
        elif p.linear == "mxfp6":
            # Turbo's public MXFP6 check when it has one, else the gfx950 check of MXFP4 (a proxy: it does not see
            # a missing MXFP6 packer; ``gemm_fp6`` raises the precise reason at the first forward)
            check = getattr(lp, "check_mxfp6_support", None) or lp.check_mxfp4_support
            ok, reason = check()
        else:
            ok, reason = lp.check_fp8_support()
        if not ok:
            raise RuntimeError(f"{SECTION}.linear={p.linear}: {reason}")
        if p.linear == "mxfp6":
            _require_fp6(lp, p)
        if p.linear == "mxfp6":
            _preflight_gemm(p)
        if p.a6w4_fp8_switch:  # also when the A6W4 linears are a group, not ``linear``
            _require_fp8_switch(lp)
            if p.mxfp6_prequant_gather:
                _require_fp8_gather()
            _preflight_fp8_switch(p)

    def fp6(self, p: Precision) -> Convert:
        cfg = fp6_config(p)
        # the config of the A6W4 -> FP8 switch rides on the linear; a run without the switch sets nothing more than before
        switch_cfg = fp8_switch_config() if p.a6w4_fp8_switch else None
        # the A6W4 gather hands a linear Turbo's pre-quantized weight, which the forward must pass on as it is (``weight_in``); with the
        # switch the same gather hands it the FP8 one from the switch step on, which the FP8 forward and the fused ops' ``_compute`` meet
        prequantized = (
            prequantized_weight_types(p.a6w4_fp8_switch)
            if p.mxfp6_prequant_gather and p.mxfp6_fprop_weight == "mxfp4"
            else ()
        )

        def convert(lin: nn.Linear) -> None:
            lin.__class__, lin.config = Float6Linear, cfg
            if switch_cfg is not None:
                lin.fp8_config = switch_cfg
            if prequantized:
                lin.prequantized_weights = prequantized

        return convert

    def fp8(self, p: Precision) -> Convert:
        cfg = fp8_config(p)
        align = MXFP8_ALIGN if p.linear == "mxfp8" else 1

        def convert(lin: nn.Linear) -> None:
            lin.__class__, lin.config, lin.token_align = Float8Linear, cfg, align

        return convert

    def band_fp8(self) -> Convert:
        """Tensorwise hybrid FP8 for the sensitive band of an MXFP4 model."""
        cfg = _hybrid_tensorwise_fp8()

        def convert(lin: nn.Linear) -> None:
            lin.__class__, lin.config = Float8Linear, cfg

        return convert

    def fp4(self, p: Precision) -> Convert:
        cfg = fp4_config(p)
        bwd = _hybrid_tensorwise_fp8() if p.mxfp4_backward == "fp8" else None

        def convert(lin: nn.Linear) -> None:
            lin.__class__ = Float4Linear
            lin.fp4_config, lin.backward_precision, lin.fp8_backward_config = cfg, p.mxfp4_backward, bwd

        return convert
