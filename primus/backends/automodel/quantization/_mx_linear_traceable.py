###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""MX linear that torch.compile traces (``fp8_linear_impl: traceable`` with ``fp8_linear_granularity: mx_blockwise``).

WHY:
  Primus-Turbo's ``Float8Linear`` with MX_BLOCKWISE runs ``gemm_fp8``'s autograd function, which Turbo keeps out of
  the compiled graph for every granularity but tensorwise, so each MX linear splits the compiled block. Its MXFP8
  dual-cast quantize also gives wrong results once its input has 2^30 elements or more, which large linears reach at a
  large micro-batch; the same kernel is correct on smaller inputs, so cutting the rows into slices avoids the fault.
  AMD-AGI/Primus-Turbo#763 fixes that quantize; once Primus's pinned Primus-Turbo includes it, the slicing is no longer
  needed and ``fp8_linear_mx_chunk`` can go.

  It lives in Primus because it only composes Primus-Turbo's ops: the public ``quantize_fp8_with_trans`` and
  ``quantize_fp4_with_trans``, and the ``gemm_fp8_impl`` / ``gemm_fp4_impl`` GEMM ops. None of those quantizes is a
  ``torch.library`` op (they take recipe objects and launch FlyDSL or extension kernels), and Turbo's public
  ``gemm_fp8`` / ``gemm_fp4`` run outside the graph for MX, so the ``primus_automodel::`` ops below only make that
  composition opaque to Dynamo, with shape-only fakes. There is no kernel here. Once Turbo's MX GEMM is traceable, this
  linear can call it instead.

WHAT:
  The MX path of Turbo's ``gemm_fp8``: forward NT GEMM of the row-wise MXFP8 input and weight;
  input gradient as the NT GEMM of the row-wise gradient and the column-wise weight; weight gradient as the NT GEMM of
  the column-wise gradient and column-wise input. Inputs and gradients use 1x32 block scales, weights 32x32 tile scales
  (``ScalingRecipe(use_2d_block=True)``), all E8M0; the forward and gradient FP8 formats follow ``fp8_linear_format``
  as for the tensorwise traceable linear.
  Quantize and GEMM run in custom ops with shape-only fake implementations, so a block compiles as one graph and the
  bias add joins the neighbouring fused kernel.

  Slicing (``fp8_linear_mx_chunk``):
    auto      quantize in row slices of whole 128-row tiles when a tensor has 2^30 elements or more (concatenated,
              the bytes are those of one call on a correct kernel); a no-op on smaller tensors.
    quantize  as auto, always (for tests).
    gemm      also run each GEMM on row slices: forward and input gradient per slice of output rows, weight gradient
              as the sum over slices of the reduction dimension (bf16 partial products added in fp32), so no
              activation or gradient GEMM operand has 2^30 elements (the weight is not sliced).
    off       one call each.
  Backward format (``fp8_linear_mx_backward``):
    mxfp8     as above.
    mxfp4     MXFP8 forward, MXFP4 (E2M1) backward GEMMs on Turbo's ``gemm_fp4_impl`` with the
              recipes of its ``FP4GemmMXFunction`` (column copies of the input and of the gradient with the random
              Hadamard transform, 32x32 weight tiles, hipBLASLt, no preshuffle) and E8M0 scale-rounding mode 1
              (Turbo's default is 0). The forward saves the bf16 input and weight and the backward quantizes them to
              MXFP4: the same quantize work as Turbo's, more memory between a block's forward and backward. The
              forward's MXFP8 quantize is sliced as above; the backward's MXFP4 quantizes are other kernels, not
              sliced, and ``fp8_linear_mx_backend`` does not apply to the MXFP4 GEMMs.
  GEMM backend: ``fp8_linear_mx_backend`` (default flydsl, Turbo's choice for MX), passed as the default backend;
  set ``PRIMUS_TURBO_STRICT_DISPATCH=1`` to make Turbo raise rather than fall back to another backend.
"""
from __future__ import annotations

from typing import List, Tuple

import torch

BLOCK = 32
TILE = 128  # the dual quantize pads both dimensions to 128
LIMIT = 2**30  # elements per quantized operand known to be safe


def _ceil(n: int, m: int) -> int:
    return (n + m - 1) // m * m


def _e8m0():
    return getattr(torch, "float8_e8m0fnu", torch.uint8)


def slice_rows(m: int, width: int, mode: str) -> int:
    """Rows per slice (whole 128-row tiles) for operands of m rows and up to ``width`` columns, or 0 for one call.

    auto slices only when an operand would reach 2^30 elements; quantize and gemm always slice (when there is more
    than one slice); off never does. A slice holds at most 2^29 elements of the widest operand.
    """
    w = _ceil(width, TILE)
    if mode == "off" or (mode == "auto" and m * w < LIMIT):
        return 0
    rows = max(TILE, (LIMIT // 2 // w) // TILE * TILE)
    return 0 if rows >= m else rows


def _quantize_dual_once(x, out_dtype, use_2d_block):
    from primus_turbo.pytorch.core.low_precision import (
        ScalingGranularity,
        ScalingRecipe,
    )
    from primus_turbo.pytorch.ops import quantize_fp8_with_trans

    recipe = ScalingRecipe(use_2d_block=use_2d_block)
    return quantize_fp8_with_trans(
        x.contiguous(),
        out_dtype,
        ScalingGranularity.MX_BLOCKWISE,
        block_size=BLOCK,
        scaling_recipe=recipe,
        scaling_recipe_for_trans=recipe,
    )


def _quantize_dual(x, out_dtype, use_2d_block, rows):
    """The dual quantize, in slices of ``rows`` rows when ``rows`` > 0 (see ``quantize_mxfp8_dual``)."""
    if rows <= 0:
        return _quantize_dual_once(x, out_dtype, use_2d_block)
    parts = [
        _quantize_dual_once(x[s : s + rows], out_dtype, use_2d_block) for s in range(0, x.shape[0], rows)
    ]
    return (
        torch.cat([p[0] for p in parts], 0),
        torch.cat([p[1] for p in parts], 0),
        torch.cat([p[2] for p in parts], 1),
        torch.cat([p[3] for p in parts], 1),
    )


@torch.library.custom_op("primus_automodel::quantize_mxfp8_dual", mutates_args=(), device_types="cuda")
def quantize_mxfp8_dual(
    x: torch.Tensor, out_dtype: torch.dtype, use_2d_block: bool, rows: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Row-wise [M, Kp] and column-wise [K, Mp] MXFP8 copies of x [M, K] with their E8M0 scales
    ([M, Kp / 32], [K, Mp / 32]); ``rows`` > 0 quantizes slices of that many rows and concatenates."""
    r, rs, c, cs = _quantize_dual(x, out_dtype, use_2d_block, rows)
    return r.contiguous(), rs.contiguous(), c.contiguous(), cs.contiguous()


@quantize_mxfp8_dual.register_fake
def _quantize_mxfp8_dual_fake(x, out_dtype, use_2d_block, rows):
    m, k = x.shape
    mp, kp = _ceil(m, TILE), _ceil(k, TILE)
    e8 = _e8m0()
    return (
        x.new_empty((m, kp), dtype=out_dtype),
        x.new_empty((m, kp // BLOCK), dtype=e8),
        x.new_empty((k, mp), dtype=out_dtype),
        x.new_empty((k, mp // BLOCK), dtype=e8),
    )


def _gemm_nt(a, a_s, b, b_s, out_dtype, backend):
    """a [m, k] x b [n, k]^T with E8M0 block scales."""
    from primus_turbo.pytorch.core.low_precision import ScalingGranularity
    from primus_turbo.pytorch.kernels.gemm.gemm_fp8_impl import gemm_fp8_impl

    return gemm_fp8_impl(
        a,
        a_s,
        False,
        b,
        b_s,
        True,
        out_dtype,
        False,
        granularity=ScalingGranularity.MX_BLOCKWISE.value,
        default_backend=backend,
    )


@torch.library.custom_op("primus_automodel::mx_gemm_nt", mutates_args=(), device_types="cuda")
def mx_gemm_nt(
    a: torch.Tensor,
    a_s: torch.Tensor,
    b: torch.Tensor,
    b_s: torch.Tensor,
    out_dtype: torch.dtype,
    backend: int,
    rows: int,
) -> torch.Tensor:
    """a @ b^T for MXFP8 operands; ``rows`` > 0 runs it per slice of a's rows (independent output rows)."""
    if rows <= 0:
        return _gemm_nt(a, a_s, b, b_s, out_dtype, backend)
    return torch.cat(
        [
            _gemm_nt(a[s : s + rows], a_s[s : s + rows], b, b_s, out_dtype, backend)
            for s in range(0, a.shape[0], rows)
        ],
        0,
    )


@mx_gemm_nt.register_fake
def _mx_gemm_nt_fake(a, a_s, b, b_s, out_dtype, backend, rows):
    return a.new_empty((a.shape[0], b.shape[0]), dtype=out_dtype)


@torch.library.custom_op("primus_automodel::mx_gemm_nt_ksplit", mutates_args=(), device_types="cuda")
def mx_gemm_nt_ksplit(
    a: torch.Tensor,
    a_s: torch.Tensor,
    b: torch.Tensor,
    b_s: torch.Tensor,
    out_dtype: torch.dtype,
    backend: int,
    cols: int,
) -> torch.Tensor:
    """a [m, kp] @ b [n, kp]^T as the sum over slices of ``cols`` reduction columns (whole 128-column tiles): each
    slice's product in ``out_dtype``, added in fp32."""
    acc = None
    for s in range(0, a.shape[1], cols):
        e = s + cols
        part = _gemm_nt(
            a[:, s:e].contiguous(),
            a_s[:, s // BLOCK : e // BLOCK].contiguous(),
            b[:, s:e].contiguous(),
            b_s[:, s // BLOCK : e // BLOCK].contiguous(),
            out_dtype,
            backend,
        ).float()
        acc = part if acc is None else acc.add_(part)
    return acc.to(out_dtype)


@mx_gemm_nt_ksplit.register_fake
def _mx_gemm_nt_ksplit_fake(a, a_s, b, b_s, out_dtype, backend, cols):
    return a.new_empty((a.shape[0], b.shape[0]), dtype=out_dtype)


class _MXLinear(torch.autograd.Function):
    """y = x @ w^T in MXFP8; returns (y, saved MX operands)."""

    @staticmethod
    def forward(x, weight, fwd_dtype, bwd_dtype, backend, chunk):
        x_2d = x.reshape(-1, x.shape[-1])
        m, k = x_2d.shape
        q_rows = slice_rows(m, max(k, weight.shape[0]), chunk)
        x_r, x_rs, x_c, x_cs = quantize_mxfp8_dual(x_2d, fwd_dtype, False, q_rows)
        w_r, w_rs, w_c, w_cs = quantize_mxfp8_dual(weight, fwd_dtype, True, 0)
        g_rows = q_rows if chunk == "gemm" else 0
        out = mx_gemm_nt(x_r, x_rs, w_r, w_rs, x.dtype, backend, g_rows)
        return out.reshape(*x.shape[:-1], out.shape[-1]), x_c, x_cs, w_c, w_cs

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, _, _, bwd_dtype, backend, chunk = inputs
        _, x_c, x_cs, w_c, w_cs = output
        ctx.save_for_backward(x_c, x_cs, w_c, w_cs)
        ctx.mark_non_differentiable(x_c, x_cs, w_c, w_cs)
        ctx.x_shape = x.shape
        ctx.out_dtype = x.dtype
        ctx.bwd_dtype = bwd_dtype
        ctx.backend = backend
        ctx.chunk = chunk

    @staticmethod
    def backward(ctx, grad_out, *_):
        x_c, x_cs, w_c, w_cs = ctx.saved_tensors
        g = grad_out.contiguous().reshape(-1, grad_out.shape[-1])
        m, n = g.shape
        q_rows = slice_rows(m, max(n, ctx.x_shape[-1]), ctx.chunk)
        g_r, g_rs, g_c, g_cs = quantize_mxfp8_dual(g, ctx.bwd_dtype, False, q_rows)
        if ctx.chunk == "gemm" and q_rows:
            grad_x = mx_gemm_nt(g_r, g_rs, w_c, w_cs, ctx.out_dtype, ctx.backend, q_rows)
            grad_w = mx_gemm_nt_ksplit(g_c, g_cs, x_c, x_cs, ctx.out_dtype, ctx.backend, q_rows)
        else:
            grad_x = mx_gemm_nt(g_r, g_rs, w_c, w_cs, ctx.out_dtype, ctx.backend, 0)
            grad_w = mx_gemm_nt(g_c, g_cs, x_c, x_cs, ctx.out_dtype, ctx.backend, 0)
        return grad_x.reshape(ctx.x_shape), grad_w, None, None, None, None


# E8M0 scale rounding for the MXFP4 backward: Turbo's ``scale_rounding_mode`` 1 (a one-ULP exponent bias; Turbo's
# Float4QuantConfig defaults to 0).
SCALE_ROUNDING_MODE = 1


@torch.library.custom_op("primus_automodel::mx8_forward", mutates_args=(), device_types="cuda")
def mx8_forward(
    x: torch.Tensor, w: torch.Tensor, fwd_dtype: torch.dtype, backend: int, rows: int
) -> torch.Tensor:
    """x [M, K] @ w [N, K]^T in MXFP8 (row-wise copies only), bf16 out; ``rows`` > 0 quantizes x in row slices."""
    x_r, x_rs, _, _ = _quantize_dual(x, fwd_dtype, False, rows)
    w_r, w_rs, _, _ = _quantize_dual_once(w, fwd_dtype, True)
    return _gemm_nt(x_r, x_rs, w_r, w_rs, x.dtype, backend)


@mx8_forward.register_fake
def _mx8_forward_fake(x, w, fwd_dtype, backend, rows):
    return x.new_empty((x.shape[0], w.shape[0]))


def _fp4_quantize(t, rows_recipe, cols_recipe):
    from primus_turbo.pytorch.core.low_precision import ScalingGranularity
    from primus_turbo.pytorch.ops.quantization import quantize_fp4_with_trans

    return quantize_fp4_with_trans(
        t.contiguous(),
        torch.float4_e2m1fn_x2,
        ScalingGranularity.MX_BLOCKWISE,
        block_size=BLOCK,
        scaling_recipe=rows_recipe,
        scaling_recipe_for_trans=cols_recipe,
        scale_rounding_mode=SCALE_ROUNDING_MODE,
    )


@torch.library.custom_op("primus_automodel::mx4_backward", mutates_args=(), device_types="cuda")
def mx4_backward(g: torch.Tensor, x: torch.Tensor, w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """(grad_x, grad_w) of y = x @ w^T with MXFP4 GEMMs, Turbo FP4GemmMXFunction's recipes."""
    from primus_turbo.pytorch.core.backend import BackendType
    from primus_turbo.pytorch.core.low_precision import (
        ScalingGranularity,
        ScalingRecipe,
    )
    from primus_turbo.pytorch.kernels.gemm.gemm_fp4_impl import gemm_fp4_impl

    plain = ScalingRecipe(
        use_2d_block=False, use_sr=False, use_rht=False, shuffle_scale=False, shuffle_out=False
    )
    rht = ScalingRecipe(
        use_2d_block=False, use_sr=False, use_rht=True, shuffle_scale=False, shuffle_out=False
    )
    tile = ScalingRecipe(
        use_2d_block=True, use_sr=False, use_rht=False, shuffle_scale=False, shuffle_out=False
    )
    _, _, x_c, x_cs = _fp4_quantize(x, plain, rht)
    _, _, w_c, w_cs = _fp4_quantize(w, tile, tile)
    g_r, g_rs, g_c, g_cs = _fp4_quantize(g, plain, rht)
    opts = dict(
        granularity=ScalingGranularity.MX_BLOCKWISE.value,
        default_backend=BackendType.HIPBLASLT.value,
        preshuffled=False,
    )
    grad_x = gemm_fp4_impl(g_r, g_rs, False, w_c, w_cs, True, x.dtype, False, **opts)
    grad_w = gemm_fp4_impl(g_c, g_cs, False, x_c, x_cs, True, x.dtype, False, **opts)
    return grad_x, grad_w


@mx4_backward.register_fake
def _mx4_backward_fake(g, x, w):
    return x.new_empty(x.shape), w.new_empty(w.shape)


class _MX8Fwd4Bwd(torch.autograd.Function):
    """y = x @ w^T: MXFP8 forward, MXFP4 backward."""

    @staticmethod
    def forward(x, weight, fwd_dtype, backend, chunk):
        x_2d = x.reshape(-1, x.shape[-1])
        rows = slice_rows(x_2d.shape[0], max(x_2d.shape[1], weight.shape[0]), chunk)
        out = mx8_forward(x_2d, weight, fwd_dtype, backend, rows)
        return out.reshape(*x.shape[:-1], out.shape[-1])

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, weight, _, _, _ = inputs
        ctx.save_for_backward(x, weight)

    @staticmethod
    def backward(ctx, grad_out):
        x, weight = ctx.saved_tensors
        g = grad_out.contiguous().reshape(-1, grad_out.shape[-1])
        grad_x, grad_w = mx4_backward(g, x.reshape(-1, x.shape[-1]), weight)
        return grad_x.reshape(x.shape), grad_w, None, None, None


CHUNK_MODES = ("auto", "quantize", "gemm", "off")
BACKWARD_FORMATS = ("mxfp8", "mxfp4")


def check_settings(chunk: str, backward: str) -> None:
    """Raise for an ``fp8_linear_mx_chunk`` or ``fp8_linear_mx_backward`` value this linear does not take."""
    if chunk not in CHUNK_MODES:
        raise ValueError(f"fp8_linear_mx_chunk={chunk!r} invalid; expected one of {', '.join(CHUNK_MODES)}")
    if backward not in BACKWARD_FORMATS:
        raise ValueError(
            f"fp8_linear_mx_backward={backward!r} invalid; expected one of {', '.join(BACKWARD_FORMATS)}"
        )


class TraceableMXLinear(torch.nn.Linear):
    """``nn.Linear`` with MXFP8 GEMMs that Dynamo traces; the bias is added in bf16."""

    def __init__(
        self,
        in_features,
        out_features,
        bias=True,
        *,
        fp8_format,
        gemm_backend,
        chunk="auto",
        backward="mxfp8",
        device=None,
        dtype=None,
    ):
        super().__init__(in_features, out_features, bias, device=device, dtype=dtype)
        from primus.backends.automodel.quantization._fp8_linear_traceable import (
            fp8_dtypes,
        )

        check_settings(chunk, backward)
        if in_features % BLOCK or out_features % BLOCK:
            raise ValueError(
                f"MX linear needs both dimensions divisible by {BLOCK}, got {in_features} x {out_features}"
            )
        self.fp8_format = fp8_format
        self._fwd_dtype, self._bwd_dtype = fp8_dtypes(fp8_format)
        self._backend = int(gemm_backend)
        self.chunk = chunk
        self.backward_format = backward

    def forward_no_bias(self, x):
        if self.backward_format == "mxfp4":
            return _MX8Fwd4Bwd.apply(x, self.weight, self._fwd_dtype, self._backend, self.chunk)
        return _MXLinear.apply(x, self.weight, self._fwd_dtype, self._bwd_dtype, self._backend, self.chunk)[0]

    def forward(self, x):
        out = self.forward_no_bias(x)
        if self.bias is not None:
            out = out + self.bias
        return out

    def extra_repr(self):
        fmt = getattr(self.fp8_format, "name", self.fp8_format)
        return f"{super().extra_repr()}, mx fp8_format={fmt}, backward={self.backward_format}, chunk={self.chunk}"


def saved_bytes(m: int, k: int, n: int) -> List[int]:
    """Bytes the forward saves for the backward (column-wise input and weight, with scales); for tests and logs."""
    mp, np_ = _ceil(m, TILE), _ceil(n, TILE)
    return [k * mp, k * mp // BLOCK, k * np_, k * np_ // BLOCK]
