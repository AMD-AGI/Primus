###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Tensorwise FP8 linear that torch.compile traces (``primus_turbo.fp8_linear_impl: traceable``).

WHY:
  Primus-Turbo's ``Float8Linear`` runs ``gemm_fp8``'s autograd function, which takes a config
  object and QuantizedTensor subclasses, so Dynamo cannot trace it and every FP8 linear splits
  the compiled block: the bias add, the activation after it and the q/k/v split run as small
  kernels of their own. On some architectures it also forces the NT layout for the backward GEMMs, which
  writes an FP8 transpose of the input and of the weight in every forward and of the gradient
  in every backward.

WHAT:
  The tensorwise path of Megatron's local FP8 linear
  (``primus/backends/megatron/core/extensions/primus_turbo_float8_local.py``,
  ``OpaqueFP8LinearTensorwiseFunction`` with ``fp8_force_nt_layout: false``): Turbo's public
  tensorwise ``quantize_fp8`` and its ``gemm_fp8_impl`` custom op, the native layouts (dgrad NN,
  wgrad TN) and primitive-only autograd state, so a block compiles as one graph and the bias add
  joins the neighbouring fused kernel. Quantization is the same as ``Float8Linear``'s: dynamic
  tensorwise scales, E4M3 forward operands, and E5M2 gradients for the hybrid format. Not imported
  from the Megatron module, which needs megatron.core at import time.

  It lives in Primus because it only composes Turbo's public quantize and FP8 GEMM ops; what is
  specific to it is integration: the refresh schedule tied to the transformer's forward, the
  scale sharing between linears, and the ``primus_turbo.*`` options of this backend.

  The GEMM backend follows ``PRIMUS_TURBO_GEMM_BACKEND`` (hipBLASLt by default), as for
  ``Float8Linear``.

  ``dgrad_nt`` (``primus_turbo.fp8_linear_dgrad_layout: nt``) runs the input-gradient GEMM as NT
  against a transpose of the FP8 weight made in the backward; the weight is small next to the
  activations Float8Linear transposes, and the weight-gradient GEMM stays TN. Which layout is
  faster depends on the GEMM backend and the shapes.

OPTIONS (in ``_fp8_delayed_scaling``, which documents them and holds the schedule):
  ``fp8_linear_delayed_scaling`` keeps one fp32 scale per operand (input, weight, output
  gradient) in non-persistent buffers. A refresh forward quantizes dynamically, exactly as
  without the option, and stores the scales; every other forward casts with the stored scale
  (Turbo's ``quantize_fp8`` with ``scale=``) and skips the amax pass. An activation or weight
  whose amax grows past the stored one between two refreshes is clipped: there is no margin and
  no amax history. ``fp8_linear_inductor_cast`` writes those scaled casts as plain ops that
  Inductor fuses into the producing kernel, ``fp8_linear_shared_input_scales`` makes linears that
  read one tensor share its scale buffer, and ``fp8_linear_gemm_backend`` sets the default GEMM
  backend. The input and weight scales are stored by the module, outside the autograd function;
  the gradient scale is stored in the backward, so a linear can have one backward pending at a
  time (activation checkpointing recomputes and differentiates one block at a time, which fits).
  The scale buffers stay fp32 when the model is cast to another dtype.

  ``fp8_linear_delayed_gradient_scale`` (default false, this linear only) decides the output
  gradient's scale. With false it stays dynamic while inputs and weights use stored scales: a
  gradient's amax depends on the batch and the sampled timesteps and can grow severalfold between
  two refreshes, and a cast with the smaller stored amax clips everything above it. The gradient
  then pays its amax pass and its cast cannot be fused. True casts it with its stored scale too.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch

from primus.backends.automodel.quantization import _fp8_delayed_scaling


def quantize(
    x: torch.Tensor, fp8_dtype: torch.dtype, scale: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Tensorwise FP8 cast through Primus-Turbo's ``quantize_fp8``: (x_fp8, scale_inv).

    Without ``scale`` the cast measures ``x``'s amax; with it, the cast multiplies by the stored scale and
    skips the amax pass. ``x`` may be non-contiguous; Turbo makes it contiguous.
    """
    from primus_turbo.pytorch.core.low_precision import ScalingGranularity
    from primus_turbo.pytorch.ops import quantize_fp8

    if scale is None:
        return quantize_fp8(x, fp8_dtype, ScalingGranularity.TENSORWISE)
    # Turbo takes the scale as one float32 element on x's device.
    return quantize_fp8(x, fp8_dtype, ScalingGranularity.TENSORWISE, scale=scale.float())


# Bits of the delayed function's ``flags`` argument.
FLAG_INDUCTOR_CAST = 1
FLAG_DYNAMIC_GRADIENT = 2


def cast_scaled(x, fp8_dtype, scale, inductor_cast):
    """Quantize ``x`` with a stored scale: (x_fp8, scale_inv)."""
    if inductor_cast:
        # Turbo's scaled cast as plain ops, which Inductor fuses into x's producer. The GEMMs read
        # row-major operands; contiguous() is a no-op unless x was a transposed view.
        fp8_max = torch.finfo(fp8_dtype).max
        scale = scale.float()
        x_fp8 = (x.float() * scale).clamp(-fp8_max, fp8_max).to(fp8_dtype).contiguous()
        return x_fp8, torch.reciprocal(scale)
    return quantize(x, fp8_dtype, scale)


def stash_scale(buffer, scale_inv) -> None:
    """Store 1 / scale_inv; an all-zero or non-finite operand keeps the previous scale."""
    usable = (scale_inv > 0) & torch.isfinite(scale_inv)
    buffer.copy_(torch.where(usable, scale_inv.reciprocal().to(buffer.dtype), buffer))


class _FP8LinearTensorwise(torch.autograd.Function):
    """y = x @ w^T in FP8 with tensorwise scales; returns (y, saved FP8 operands)."""

    @staticmethod
    def forward(x, weight, fwd_dtype, bwd_dtype, granularity, backend, dgrad_nt):
        from primus_turbo.pytorch.kernels.gemm.gemm_fp8_impl import gemm_fp8_impl

        x_2d = x.reshape(-1, x.shape[-1])
        x_fp8, x_scale_inv = quantize(x_2d, fwd_dtype)
        w_fp8, w_scale_inv = quantize(weight, fwd_dtype)
        out = gemm_fp8_impl(
            x_fp8,
            x_scale_inv,
            False,
            w_fp8,
            w_scale_inv,
            True,
            x.dtype,
            False,
            granularity=granularity,
            default_backend=backend,
        )
        return out.reshape(*x.shape[:-1], out.shape[-1]), x_fp8, x_scale_inv, w_fp8, w_scale_inv

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, _, _, bwd_dtype, granularity, backend, dgrad_nt = inputs
        _, x_fp8, x_scale_inv, w_fp8, w_scale_inv = output
        ctx.save_for_backward(x_fp8, x_scale_inv, w_fp8, w_scale_inv)
        ctx.mark_non_differentiable(x_fp8, x_scale_inv, w_fp8, w_scale_inv)
        ctx.x_shape = x.shape
        ctx.out_dtype = x.dtype
        ctx.bwd_dtype = bwd_dtype
        ctx.granularity = granularity
        ctx.backend = backend
        ctx.dgrad_nt = dgrad_nt

    @staticmethod
    def backward(ctx, grad_out, *_):
        from primus_turbo.pytorch.kernels.gemm.gemm_fp8_impl import gemm_fp8_impl

        x_fp8, x_scale_inv, w_fp8, w_scale_inv = ctx.saved_tensors
        grad_2d = grad_out.contiguous().reshape(-1, grad_out.shape[-1])
        g_fp8, g_scale_inv = quantize(grad_2d, ctx.bwd_dtype)
        opts = dict(granularity=ctx.granularity, default_backend=ctx.backend)
        if ctx.dgrad_nt:
            # dgrad NT: [M, N] @ ([K, N])^T with the weight transposed here.
            w_t = w_fp8.t().contiguous()
            grad_x = gemm_fp8_impl(
                g_fp8, g_scale_inv, False, w_t, w_scale_inv, True, ctx.out_dtype, False, **opts
            )
        else:
            # dgrad NN: [M, N] @ [N, K].
            grad_x = gemm_fp8_impl(
                g_fp8, g_scale_inv, False, w_fp8, w_scale_inv, False, ctx.out_dtype, False, **opts
            )
        # wgrad TN: [M, N]^T @ [M, K].
        grad_w = gemm_fp8_impl(
            g_fp8, g_scale_inv, True, x_fp8, x_scale_inv, False, ctx.out_dtype, False, **opts
        )
        return grad_x.reshape(ctx.x_shape), grad_w, None, None, None, None, None


class _FP8LinearTensorwiseDelayed(torch.autograd.Function):
    """``_FP8LinearTensorwise`` whose operand scales are carried between refresh forwards.

    ``refresh`` quantizes dynamically (the same kernels and bytes as ``_FP8LinearTensorwise``);
    otherwise every operand is cast with its stored scale. The module stores the input and weight
    scales from the returned inverse scales; the gradient scale is stored here, in the backward.
    """

    @staticmethod
    def forward(
        x,
        weight,
        scale_x,
        scale_w,
        scale_g,
        fwd_dtype,
        bwd_dtype,
        granularity,
        backend,
        dgrad_nt,
        refresh,
        flags,
    ):
        from primus_turbo.pytorch.kernels.gemm.gemm_fp8_impl import gemm_fp8_impl

        inductor_cast = bool(flags & FLAG_INDUCTOR_CAST)
        x_2d = x.reshape(-1, x.shape[-1])
        if refresh:
            x_fp8, x_scale_inv = quantize(x_2d, fwd_dtype)
            w_fp8, w_scale_inv = quantize(weight, fwd_dtype)
        else:
            x_fp8, x_scale_inv = cast_scaled(x_2d, fwd_dtype, scale_x, inductor_cast)
            w_fp8, w_scale_inv = cast_scaled(weight, fwd_dtype, scale_w, inductor_cast)
        out = gemm_fp8_impl(
            x_fp8,
            x_scale_inv,
            False,
            w_fp8,
            w_scale_inv,
            True,
            x.dtype,
            False,
            granularity=granularity,
            default_backend=backend,
        )
        return out.reshape(*x.shape[:-1], out.shape[-1]), x_fp8, x_scale_inv, w_fp8, w_scale_inv

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, _, _, _, scale_g, _, bwd_dtype, granularity, backend, dgrad_nt, refresh, flags = inputs
        _, x_fp8, x_scale_inv, w_fp8, w_scale_inv = output
        ctx.save_for_backward(x_fp8, x_scale_inv, w_fp8, w_scale_inv, scale_g)
        ctx.mark_non_differentiable(x_fp8, x_scale_inv, w_fp8, w_scale_inv)
        ctx.x_shape = x.shape
        ctx.out_dtype = x.dtype
        ctx.bwd_dtype = bwd_dtype
        ctx.granularity = granularity
        ctx.backend = backend
        ctx.dgrad_nt = dgrad_nt
        ctx.refresh = refresh
        ctx.flags = flags

    @staticmethod
    def backward(ctx, grad_out, *_):
        from primus_turbo.pytorch.kernels.gemm.gemm_fp8_impl import gemm_fp8_impl

        x_fp8, x_scale_inv, w_fp8, w_scale_inv, scale_g = ctx.saved_tensors
        grad_2d = grad_out.contiguous().reshape(-1, grad_out.shape[-1])
        if ctx.refresh or ctx.flags & FLAG_DYNAMIC_GRADIENT:
            g_fp8, g_scale_inv = quantize(grad_2d, ctx.bwd_dtype)
            if ctx.refresh:
                stash_scale(scale_g, g_scale_inv)
        else:
            g_fp8, g_scale_inv = cast_scaled(
                grad_2d, ctx.bwd_dtype, scale_g, bool(ctx.flags & FLAG_INDUCTOR_CAST)
            )
        opts = dict(granularity=ctx.granularity, default_backend=ctx.backend)
        if ctx.dgrad_nt:
            w_t = w_fp8.t().contiguous()
            grad_x = gemm_fp8_impl(
                g_fp8, g_scale_inv, False, w_t, w_scale_inv, True, ctx.out_dtype, False, **opts
            )
        else:
            grad_x = gemm_fp8_impl(
                g_fp8, g_scale_inv, False, w_fp8, w_scale_inv, False, ctx.out_dtype, False, **opts
            )
        grad_w = gemm_fp8_impl(
            g_fp8, g_scale_inv, True, x_fp8, x_scale_inv, False, ctx.out_dtype, False, **opts
        )
        return (grad_x.reshape(ctx.x_shape), grad_w) + (None,) * 10


SCALE_BUFFERS = ("_fp8_scale_x", "_fp8_scale_w", "_fp8_scale_g")


def fp8_dtypes(fmt) -> Tuple[torch.dtype, torch.dtype]:
    """(forward, gradient) FP8 dtypes for a primus_turbo ``Format``."""
    from primus_turbo.pytorch.core.low_precision import Format, float8_e4m3, float8_e5m2

    if fmt == Format.E4M3:
        return float8_e4m3, float8_e4m3
    if fmt == Format.E5M2:
        return float8_e5m2, float8_e5m2
    if fmt == Format.HYBRID:
        return float8_e4m3, float8_e5m2
    raise ValueError(f"unsupported FP8 format {fmt!r}")


class TraceableFloat8Linear(torch.nn.Linear):
    """``nn.Linear`` with tensorwise FP8 GEMMs that Dynamo traces; the bias is added in bf16."""

    def __init__(
        self,
        in_features,
        out_features,
        bias=True,
        *,
        fp8_format,
        dgrad_nt=False,
        delayed_scaling=False,
        inductor_cast=False,
        delayed_gradient_scale=False,
        gemm_backend=None,
        device=None,
        dtype=None,
    ):
        super().__init__(in_features, out_features, bias, device=device, dtype=dtype)
        # Imported here rather than at module level so this module imports without primus_turbo.
        # Importing the ops package also loads ``quantize``'s dependency before Dynamo traces it.
        import primus_turbo.pytorch.ops  # noqa: F401
        from primus_turbo.pytorch.core.backend import BackendType
        from primus_turbo.pytorch.core.low_precision import ScalingGranularity

        self.fp8_format = fp8_format
        self.dgrad_nt = bool(dgrad_nt)
        self.delayed_scaling = bool(delayed_scaling)
        self.inductor_cast = bool(inductor_cast)
        self.delayed_gradient_scale = bool(delayed_gradient_scale)
        self._flags = (FLAG_INDUCTOR_CAST if self.inductor_cast else 0) | (
            0 if self.delayed_gradient_scale else FLAG_DYNAMIC_GRADIENT
        )
        self._fwd_dtype, self._bwd_dtype = fp8_dtypes(fp8_format)
        self._granularity = ScalingGranularity.TENSORWISE.value
        # Primus-Turbo's id of the default GEMM backend (``fp8_linear_gemm_backend``).
        self._backend = BackendType.HIPBLASLT.value if gemm_backend is None else int(gemm_backend)
        if self.delayed_scaling:
            for name in SCALE_BUFFERS:
                self.register_buffer(
                    name,
                    torch.ones((), dtype=torch.float32, device=self.weight.device),
                    persistent=False,
                )
            # False for the linears whose input scale another linear owns (shared input scales).
            self._fp8_scale_x_owner = True

    def _apply(self, fn, recurse=True):
        # Keep the scale buffers fp32 through a model-wide cast such as ``.to(torch.bfloat16)``:
        # Turbo reads the scale as one float32, and a narrower dtype would round it.
        super()._apply(fn, recurse)
        for name in SCALE_BUFFERS:
            buf = self._buffers.get(name)
            if buf is not None and buf.dtype != torch.float32:
                self._buffers[name] = buf.float()
        return self

    def forward(self, x):
        if self.delayed_scaling and self.training:
            # A global the step counter sets once per transformer forward; compiled code guards
            # on it, so each block keeps one graph for refresh forwards and one for scaled ones.
            refresh = _fp8_delayed_scaling.DELAYED_SCALE_STATE["refresh"]
            out, _, x_scale_inv, _, w_scale_inv = _FP8LinearTensorwiseDelayed.apply(
                x,
                self.weight,
                self._fp8_scale_x,
                self._fp8_scale_w,
                self._fp8_scale_g,
                self._fwd_dtype,
                self._bwd_dtype,
                self._granularity,
                self._backend,
                self.dgrad_nt,
                refresh,
                self._flags,
            )
            if refresh:
                if self._fp8_scale_x_owner:
                    stash_scale(self._fp8_scale_x, x_scale_inv)
                stash_scale(self._fp8_scale_w, w_scale_inv)
        else:
            out = _FP8LinearTensorwise.apply(
                x,
                self.weight,
                self._fwd_dtype,
                self._bwd_dtype,
                self._granularity,
                self._backend,
                self.dgrad_nt,
            )[0]
        if self.bias is not None:
            out = out + self.bias
        return out

    def extra_repr(self):
        fmt = getattr(self.fp8_format, "name", self.fp8_format)
        extra = f"{super().extra_repr()}, fp8_format={fmt}, dgrad={'NT' if self.dgrad_nt else 'NN'}"
        if self.delayed_scaling:
            extra += f", delayed_scaling{' + inductor_cast' if self.inductor_cast else ''}"
            if self.delayed_gradient_scale:
                extra += ", delayed gradient scale"
        return extra
