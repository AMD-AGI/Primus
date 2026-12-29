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
* :class:`Float4Linear` runs MXFP4 (Turbo ships only the ``gemm_fp4`` op). With ``mxfp4_backward: fp8`` its
  backward is tensorwise FP8 with the output gradient in E5M2 and the weight and the activation in E4M3, the
  recipe of ``Format.HYBRID`` in the backward of ``gemm_fp8``, which is what runs after ``fprop_switch_step``.

Two runtime switches, both plain attributes the schedule / eval mode read, no new op: ``fprop_override`` (set by
``quantization/schedule.py`` at ``fprop_switch_step``) runs a Float4Linear in tensorwise FP8 or bf16 through the
same ``gemm_fp8`` / ``F.linear`` calls as its high-precision-backward path, and ``eval_bf16`` runs a linear in bf16
while the module is in ``eval()`` mode (``eval_precision: bf16``).

Turbo's ops are not autocast-aware: they would receive the fp32 activations and fp32 master weights of the
production configuration (fp32 params under bf16 autocast) and ask for an unsupported fp32-output GEMM.
Both linears therefore compute in the autocast dtype when autocast is on (as ``nn.Linear`` does), else in the
input dtype. Token counts are zero-padded where a GEMM needs aligned tokens (MXFP8: 32; MXFP4: 256, because
AITER's FP4 GEMM needs every contraction dim, for the weight gradient the tokens, a multiple of 256). Zero
padding is exact: the weight gradient is a sum over tokens.
"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn

from primus.backends.diffusion.diffusers.quantization.precision import (
    AITER_K_MULTIPLE,
    MXFP8_ALIGN,
    Precision,
)

Convert = Callable[[nn.Linear], None]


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


def _compute(x: torch.Tensor, linear: nn.Linear):
    """``(x2d, weight, dtype)`` in the compute dtype: the autocast dtype if on, else ``x``'s.

    ``x2d`` is made contiguous (a view such as a chunk of a modulation output keeps its strides through ``.to``);
    Turbo's quantizers take row-major 2-D operands.
    """
    dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
    x2d = x.reshape(-1, linear.in_features).to(dtype).contiguous()
    return x2d, linear.weight.to(dtype), dtype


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


class TurboBackend:
    """Builds the in-place converters from a :class:`Precision` (tests substitute a fake backend)."""

    def check(self, p: Precision) -> None:
        """Raise early, with a clear message, when this Turbo or GPU cannot run ``p``."""
        import primus_turbo.pytorch.core.low_precision as lp  # noqa: F401  (needs a GPU)

        if p.linear == "mxfp4":
            ok, reason = lp.check_mxfp4_support()
        elif p.linear == "mxfp8":
            ok, reason = lp.check_mxfp8_support()
        else:
            ok, reason = lp.check_fp8_support()
        if not ok:
            raise RuntimeError(f"primus_diffusion_precision.linear={p.linear}: {reason}")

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
