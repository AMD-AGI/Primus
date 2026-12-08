# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""
Compile-friendly MXFP4 linear layers for Megatron local spec.

Self-contained autograd Functions that call Primus Turbo's low-level
quantize_mxfp4_dual / quantize_mxfp4 C++ ops and gemm_fp4_impl directly,
bypassing the higher-level wrappers that construct ScalingRecipe objects
and call check_mxfp4_support() global state.

Key properties:
- Uses setup_context pattern with primitive-only args so torch.compile
  can trace through without graph breaks.
- Two backward modes: pure MXFP4 or hybrid (FP4 fwd / FP8 bwd).
- gemm_fp4_impl and gemm_fp8_impl are torch.library.custom_op with register_fake.
- Zero TransformerEngine dependencies.
- Requires tensor_model_parallel_size=1, no GAF, no sequence_parallel.
"""

from typing import Tuple

import torch
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear
from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
)
from primus_turbo.pytorch.core.low_precision import (
    ScalingGranularity,
    check_mxfp4_support,
)
from primus_turbo.pytorch.kernels.gemm.gemm_fp4_impl import gemm_fp4_impl
from primus_turbo.pytorch.kernels.gemm.gemm_fp8_impl import gemm_fp8_impl

from .primus_turbo_float8_local import _quantize_fp8_tw

# The AITER MXFP4 preshuffle fast path used to be implemented here as a
# monkey patch on GEMMFP4AITERBackend.execute. It now lives in Primus-Turbo
# (commit 683a7de, "feat(gemm): add AITER MXFP4 preshuffle fast path") and
# is opted into per-call via the gemm_fp4_impl(preshuffled=...) kwarg.
#
# Primus-Turbo PR #383 ("refactor preshuffle ...") removed the public
# enable_preshuffle() helper and moved per-call preshuffle control onto
# Float4QuantConfig.use_preshuffle. MXFP4LinearFunction passes a plain bool
# into its custom ops (not a Float4QuantConfig), so we keep the original
# runtime probe here as a module-local helper, _enable_preshuffle(), which
# reproduces the removed upstream logic verbatim.
#
# We resolve _enable_preshuffle() once per MXFP4 linear at __init__ time and
# cache the result on self._preshuffle. If the dispatcher state changes
# after model construction (env unset, set_gemm_backend(None), autotune
# flipped on) the cached flag is stale and the forward path will
# mis-dispatch. Without the AITER pin the layers run canonical operands on any
# FP4 backend (_note_preshuffle_off only says so once). Resolving it at
# __init__ (not inside forward) also keeps it out of the torch.compile traced
# region.


def _enable_preshuffle() -> bool:
    """True iff the AITER FP4 preshuffle fast path is safe.

    Requires: (1) the FP4 GEMM backend is explicitly pinned to AITER (the only
    backend that understands the shuffled layout), and (2) autotune is disabled
    (AITER opts out of tuning, so the tuner cannot select a backend for
    preshuffled inputs). Reproduces the removed Primus-Turbo enable_preshuffle()
    (pre Primus-Turbo PR #383) so MXFP4LinearFunction can keep passing a bool
    into its custom ops.
    """
    # Newer Primus-Turbo returns a BackendChoice(backend, auto_tune) here
    # rather than a bare BackendType.
    choice = GlobalBackendManager.get_gemm_backend(PrecisionType.FP4)
    return (
        getattr(choice, "backend", choice) == BackendType.AITER
        and not getattr(choice, "auto_tune", False)
        and not GlobalBackendManager.auto_tune_enabled()
    )


def _fp4_backend_label() -> str:
    """Name of the FP4 GEMM backend that will run, for log messages.

    Resolved in the order of Primus-Turbo's AutoKernelDispatcher: a user pin,
    then auto-tune (per-op or global), then this module's default backend.
    """
    try:
        choice = GlobalBackendManager.get_gemm_backend(PrecisionType.FP4)
        backend = getattr(choice, "backend", choice)
        if backend is not None:
            return getattr(backend, "name", str(backend))
        if getattr(choice, "auto_tune", False) or GlobalBackendManager.auto_tune_enabled():
            return "autotuned (no FP4 pin)"
        return f"{BackendType(_DEFAULT_BACKEND).name} (default; no FP4 pin)"
    except Exception:  # logging aid only; never fail model construction
        return "unknown"


_PRESHUFFLE_OFF_LOGGED = False


def _note_preshuffle_off(config, preshuffle: bool) -> None:
    """Warn once (rank 0) when an MXFP4 layer runs without the AITER preshuffle fast path.

    The fast path is an optimisation of the AITER backend, not a requirement:
    with ``preshuffle=False`` the packers write canonical operands (row-major
    codes, ``[rows, K/32]`` E8M0 scales) that every FP4 GEMM backend reads.
    Only an AITER pin turns preshuffling on (``_enable_preshuffle``), so, for
    the dispatcher state at construction (the flag is cached in ``__init__``; see the
    header comment), a preshuffled operand does not reach another backend. Only for ``config.fp4 == "mxfp4"``.
    """
    global _PRESHUFFLE_OFF_LOGGED
    if getattr(config, "fp4", None) != "mxfp4" or preshuffle or _PRESHUFFLE_OFF_LOGGED:
        return
    _PRESHUFFLE_OFF_LOGGED = True
    from primus.core.utils.module_utils import warning_rank_0

    warning_rank_0(
        "MXFP4 linears: the AITER preshuffle fast path is off (it needs "
        "PRIMUS_TURBO_GEMM_BACKEND=FP4:AITER and no autotune); the FP4 GEMMs "
        f"take canonical operands on the FP4 backend in use: {_fp4_backend_label()}. "
        "This can be slower than the AITER fast path."
    )


# ---------------------------------------------------------------------------
# torch.compile-friendly wrappers for MXFP4 C++ quantization ops.
#
# The raw C++ ops lack an Autograd dispatch key. Wrapping them with
# @torch.library.custom_op provides Autograd dispatch and register_fake
# for shape inference during tracing.
# ---------------------------------------------------------------------------

_custom_op = torch.library.custom_op

MXFP4_BLOCK_SIZE = 32
# Bumped from 16 -> 128 to match Primus-Turbo PR #335 ("feat: add quantized
# tensor support"), which made `padding_align_size` an explicit positional arg
# of quantize_mxfp4{_dual} and asserts it equals MXFP4_PADDING_ALIGN_SIZE (=128)
# in csrc/include/primus_turbo/quantization.h.
MXFP4_PADDING_ALIGN_SIZE = 128


def _cdiv(a, b):
    return (a + b - 1) // b


# ---------------------------------------------------------------------------
# Primus-Turbo capability probes.
#
# Primus supports images whose Primus-Turbo predates two API changes:
#   - PR #335 added `padding_align_size` as a positional argument of
#     quantize_mxfp4{_dual}; before it, the C++ op takes 12 arguments.
#   - commit 683a7de added the `preshuffled=` kwarg to gemm_fp4_impl; before
#     it, the AITER backend decides preshuffling globally.
# rocm/primus:v26.3 predates both, so calling the modern signatures there
# raises. Both are probed from the registered schema rather than from
# inspect.signature: gemm_fp4_impl is a torch CustomOpDef whose __call__ is
# (*args, **kwargs), so a signature probe reports False on every image --
# including modern ones, where silently dropping `preshuffled` would hand
# unshuffled operands to a kernel expecting shuffled ones.
# ---------------------------------------------------------------------------


def _schema_argument_names(op) -> Tuple[str, ...]:
    """Registered argument names of a torch operator, or () if undiscoverable."""
    overload = getattr(op, "_opoverload", None)
    if overload is None:
        overloads = getattr(op, "overloads", None)
        if callable(overloads):
            names = overloads()
            overload = getattr(op, names[0], None) if names else None
    schema = getattr(overload, "_schema", None)
    if schema is None:
        return ()
    return tuple(arg.name for arg in schema.arguments)


_QUANTIZE_MXFP4_DUAL_TAKES_ALIGN = "padding_align_size" in _schema_argument_names(
    torch.ops.primus_turbo_cpp_extension.quantize_mxfp4_dual
)

_GEMM_FP4_SUPPORTS_PRESHUFFLE = "preshuffled" in _schema_argument_names(gemm_fp4_impl)


def _gemm_fp4(a, a_scale, trans_a, b, b_scale, trans_b, out_dtype, trans_c, preshuffle):
    """gemm_fp4_impl, forwarding `preshuffled` only where the op accepts it.

    Where it is absent the AITER backend applies its own global preshuffle
    decision, which `_enable_preshuffle()` mirrors -- so the operand layout
    and the kernel's expectation still agree.
    """
    kwargs = {"granularity": _GRAN_VALUE, "default_backend": _DEFAULT_BACKEND}
    if _GEMM_FP4_SUPPORTS_PRESHUFFLE:
        kwargs["preshuffled"] = preshuffle
    return gemm_fp4_impl(a, a_scale, trans_a, b, b_scale, trans_b, out_dtype, trans_c, **kwargs)


# ---------------------------------------------------------------------------
# GEMM shape alignment.
# ---------------------------------------------------------------------------

# Alignment applied to any axis an FP4 GEMM reduces over. See _aligned().
MXFP4_REDUCTION_ALIGN = 256


def _aligned(d: int, multiple: int = 16) -> int:
    """Smallest size >= ``d`` that a reduction axis may safely take.

    Three hazards force a reduction axis up to ``MXFP4_REDUCTION_ALIGN``:

    - AITER's FP4 dispatcher rejects ``d % 16 != 0``.
    - ``quantize_mxfp4_dual`` asserts that its input's last dimension is a
      multiple of the 32-wide MX block. Callers pass ``multiple=32`` for an axis
      that is some quantized tensor's last dimension.
    - A shuffled colwise scale buffer covers ``cdiv(cdiv(d, 32), 8) * 8`` E8M0
      blocks while the packed FP4 data covers only ``cdiv(d, 128) * 128``. When
      ``cdiv(d, 128)`` is odd, four blocks per logical row have no backing data.
      On the Primus-Turbo build that WAN MXFP4 was first trained on, the
      quantizer left them unwritten and the wgrad GEMM summed whatever the
      allocator left behind: the gradient norm jumped to ~1e6 and varied run to
      run. Turbo 0.4.1.dev26 and dev33 write every scale entry (the output is
      byte-identical over zeroed and 0x7F-filled free memory at 427 and 683
      blocks) and give bit-identical gradients without this padding; it stays
      for older builds.

    Rounding to 256 clears all three: it is a multiple of 32, and
    ``cdiv(256t, 128)`` is ``2t``, so every block is backed. Padding is not free
    -- it costs a full ``F.pad`` copy of the operand for every GEMM -- so an
    axis that already violates no rule is returned untouched: ``d`` passes when
    it is a multiple of ``multiple`` and ``cdiv(d, 128)`` is even, i.e. when
    ``d % 256`` is 0 or above 128. WAN 1.3B's hidden dims (1536, 4608, 8960)
    pass. Its token axis is ``micro_batch_size * tokens_per_sample``, so whether
    it pads depends on the micro-batch size, not on its parity.
    """
    if d % multiple == 0 and _cdiv(d, MXFP4_PADDING_ALIGN_SIZE) % 2 == 0:
        return d
    return _cdiv(d, MXFP4_REDUCTION_ALIGN) * MXFP4_REDUCTION_ALIGN


def _aligned_gemm_dims(m: int, k: int, n: int) -> Tuple[int, int, int]:
    """Padded ``(M, K, N)`` for the three FP4 GEMMs behind one linear layer.

    Each dim is the reduction axis of exactly one GEMM -- ``K`` for the forward,
    ``N`` for dgrad, ``M`` for wgrad -- so all three have to clear the
    dispatcher, not just the token count. ``K`` is the last dimension of the
    quantized activation and weight and ``N`` that of the quantized gradient,
    so those two also need the MX block; ``M`` never is a last dimension, so a
    token count that is only a multiple of 16 is not padded.
    """
    dims = (_aligned(m), _aligned(k, MXFP4_BLOCK_SIZE), _aligned(n, MXFP4_BLOCK_SIZE))
    for label, aligned, multiple in zip(("M", "K", "N"), dims, (16, MXFP4_BLOCK_SIZE, MXFP4_BLOCK_SIZE)):
        if aligned % multiple:
            raise RuntimeError(
                f"MXFP4 reduction axis {label} is misaligned after padding: "
                f"{aligned} (from M={m}, K={k}, N={n}); it needs {label} % {multiple} == 0."
            )
    return dims


def _pad2d(t: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Zero-pad a 2D tensor to ``[rows, cols]``; identity when already sized.

    Zeros are exact here: a padded index either sits on a reduction axis, where
    it contributes nothing to the sum, or on an output axis, where it is sliced
    off before the result leaves this Function.
    """
    if t.shape[0] == rows and t.shape[1] == cols:
        return t
    return torch.nn.functional.pad(t, (0, cols - t.shape[1], 0, rows - t.shape[0]))


# The quantize kernels take 16-bit input only, and the FP4 GEMM backends emit
# fp16/bf16 only. Diffusion backbones can feed FP32 activations, so clamp on the
# way in and out while leaving the surrounding activation dtype alone.
_Q_INPUT_DTYPES = (torch.bfloat16, torch.float16)
_GEMM_SUPPORTED_OUT_DTYPES = (torch.bfloat16, torch.float16)


def _to_quantizable(t: torch.Tensor) -> torch.Tensor:
    if t.dtype in _Q_INPUT_DTYPES:
        return t
    return t.to(torch.bfloat16)


def _gemm_out_dtype(dtype: torch.dtype) -> torch.dtype:
    return dtype if dtype in _GEMM_SUPPORTED_OUT_DTYPES else torch.bfloat16


@_custom_op("primus::quantize_mxfp4_dual", mutates_args=(), device_types="cuda")
def _quantize_mxfp4_dual_op(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    padding_align_size: int,
    rowwise_use_2d_block: bool,
    rowwise_use_sr: bool,
    rowwise_use_rht: bool,
    colwise_use_2d_block: bool,
    colwise_use_sr: bool,
    colwise_use_rht: bool,
    shuffle_rowwise_scale: bool,
    shuffle_rowwise: bool,
    shuffle_colwise_scale: bool,
    shuffle_colwise: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    align = (padding_align_size,) if _QUANTIZE_MXFP4_DUAL_TAKES_ALIGN else ()
    return torch.ops.primus_turbo_cpp_extension.quantize_mxfp4_dual(
        x,
        out_dtype,
        *align,
        rowwise_use_2d_block,
        rowwise_use_sr,
        rowwise_use_rht,
        colwise_use_2d_block,
        colwise_use_sr,
        colwise_use_rht,
        shuffle_rowwise_scale,
        shuffle_rowwise,
        shuffle_colwise_scale,
        shuffle_colwise,
    )


@_quantize_mxfp4_dual_op.register_fake
def _quantize_mxfp4_dual_fake(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    padding_align_size: int,
    rowwise_use_2d_block: bool,
    rowwise_use_sr: bool,
    rowwise_use_rht: bool,
    colwise_use_2d_block: bool,
    colwise_use_sr: bool,
    colwise_use_rht: bool,
    shuffle_rowwise_scale: bool,
    shuffle_rowwise: bool,
    shuffle_colwise_scale: bool,
    shuffle_colwise: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    M, N = x.shape
    M_pad = _cdiv(M, MXFP4_PADDING_ALIGN_SIZE) * MXFP4_PADDING_ALIGN_SIZE
    N_pad = _cdiv(N, MXFP4_PADDING_ALIGN_SIZE) * MXFP4_PADDING_ALIGN_SIZE

    if shuffle_rowwise_scale:
        rs_M = _cdiv(M, 256) * 256
        rs_N = _cdiv(_cdiv(N_pad, MXFP4_BLOCK_SIZE), 8) * 8
        rowwise_scale = torch.empty(rs_M, rs_N, dtype=torch.uint8, device=x.device)
    else:
        rowwise_scale = torch.empty(M, _cdiv(N_pad, MXFP4_BLOCK_SIZE), dtype=torch.uint8, device=x.device)

    rowwise_output = torch.empty(M, N_pad // 2, dtype=torch.uint8, device=x.device)

    if shuffle_colwise_scale:
        cs_M = _cdiv(N, 256) * 256
        cs_N = _cdiv(_cdiv(M_pad, MXFP4_BLOCK_SIZE), 8) * 8
        colwise_scale = torch.empty(cs_M, cs_N, dtype=torch.uint8, device=x.device)
    else:
        colwise_scale = torch.empty(N, _cdiv(M_pad, MXFP4_BLOCK_SIZE), dtype=torch.uint8, device=x.device)

    colwise_output = torch.empty(N, M_pad // 2, dtype=torch.uint8, device=x.device)

    return (
        rowwise_output.view(torch.float4_e2m1fn_x2),
        rowwise_scale.view(torch.float8_e8m0fnu),
        colwise_output.view(torch.float4_e2m1fn_x2),
        colwise_scale.view(torch.float8_e8m0fnu),
    )


def _quantize_mxfp4_dual_setup_context(ctx, inputs, output):
    pass


def _quantize_mxfp4_dual_backward(ctx, *grad_outputs):
    return (None,) * 13


_quantize_mxfp4_dual_op.register_autograd(
    _quantize_mxfp4_dual_backward,
    setup_context=_quantize_mxfp4_dual_setup_context,
)


# ---------------------------------------------------------------------------
# MXFP4 Autograd Function with setup_context (torch.compile friendly)
# ---------------------------------------------------------------------------


_FP4_DTYPE = torch.float4_e2m1fn_x2
_GRAN_VALUE = ScalingGranularity.MX_BLOCKWISE.value
_DEFAULT_BACKEND = BackendType.HIPBLASLT.value


def _quantize_input_dual(input_2d, preshuffle):
    """Quantize input (activation) with dual rowwise + colwise."""
    return _quantize_mxfp4_dual_op(
        input_2d,
        _FP4_DTYPE,
        MXFP4_PADDING_ALIGN_SIZE,
        False,
        False,
        False,  # rowwise: no 2d_block, no sr, no rht
        False,
        False,
        True,  # colwise: no 2d_block, no sr, yes rht
        preshuffle,
        False,  # shuffle_rowwise_scale, shuffle_rowwise
        preshuffle,
        preshuffle,  # shuffle_colwise_scale, shuffle_colwise
    )


def _quantize_weight_dual(weight, preshuffle):
    """Quantize weight with dual rowwise + colwise."""
    return _quantize_mxfp4_dual_op(
        weight,
        _FP4_DTYPE,
        MXFP4_PADDING_ALIGN_SIZE,
        True,
        False,
        False,  # rowwise: 2d_block, no sr, no rht
        True,
        False,
        False,  # colwise: 2d_block, no sr, no rht
        preshuffle,
        preshuffle,  # shuffle_rowwise_scale, shuffle_rowwise
        preshuffle,
        preshuffle,  # shuffle_colwise_scale, shuffle_colwise
    )


def _quantize_grad_dual(grad_2d, preshuffle, use_sr=True):
    """Quantize gradient (activation recipe) with dual rowwise + colwise."""
    return _quantize_mxfp4_dual_op(
        grad_2d,
        _FP4_DTYPE,
        MXFP4_PADDING_ALIGN_SIZE,
        False,
        use_sr,
        False,  # rowwise: no 2d_block, SR configurable, no rht
        False,
        use_sr,
        True,  # colwise: no 2d_block, SR configurable, yes rht
        preshuffle,
        False,  # shuffle_rowwise_scale, shuffle_rowwise
        preshuffle,
        False,  # shuffle_colwise_scale, shuffle_colwise
    )


# (2d block, stochastic rounding, RHT) per (rowwise, colwise) copy for the
# bf16-forward mode; sr None takes mxfp4_gradient_stochastic_rounding. RHT on
# every copy and 1x32 weight blocks is the recipe WAN's bf16-forward runs were
# measured with. Only the colwise copies of the activation and weight and both
# gradient copies reach a GEMM; the forward copies are made and dropped.
_BF16_FWD_RECIPE = {
    "act": ((False, False, True), (False, False, True)),
    "w": ((False, False, True), (False, False, True)),
    "grad": ((False, None, True), (False, None, True)),
}


def _quantize_dual(x, recipe, shuffle, use_sr=False):
    """quantize_mxfp4_dual with one ``_BF16_FWD_RECIPE`` entry and shuffle flags."""
    row, col = recipe
    return _quantize_mxfp4_dual_op(
        x,
        _FP4_DTYPE,
        MXFP4_PADDING_ALIGN_SIZE,
        row[0],
        use_sr if row[1] is None else row[1],
        row[2],
        col[0],
        use_sr if col[1] is None else col[1],
        col[2],
        *shuffle,
    )


class MXFP4BackwardLinearFunction(torch.autograd.Function):
    """Linear with a bf16 forward GEMM and MXFP4 dgrad and wgrad.

    The output is the bf16 GEMM of the unquantized operands. The forward also
    quantizes the padded activation and weight, as MXFP4LinearFunction does, and
    keeps only the colwise FP4 copies the backward reduces over.
    """

    @staticmethod
    def forward(ctx, input, weight, preshuffle, use_gradient_sr):
        gemm_out_dtype = _gemm_out_dtype(weight.dtype)
        orig_shape = input.shape
        input_2d = input.reshape(-1, input.shape[-1])
        m, k = input_2d.shape
        n = weight.shape[0]
        m_a, k_a, n_a = _aligned_gemm_dims(m, k, n)

        _, _, a_t_fp4, a_t_scale = _quantize_dual(
            _pad2d(_to_quantizable(input_2d), m_a, k_a),
            _BF16_FWD_RECIPE["act"],
            (preshuffle, False, preshuffle, preshuffle),
        )
        _, _, b_t_fp4, b_t_scale = _quantize_dual(
            _pad2d(_to_quantizable(weight), n_a, k_a),
            _BF16_FWD_RECIPE["w"],
            (preshuffle, preshuffle, preshuffle, preshuffle),
        )
        output = torch.nn.functional.linear(input_2d.to(gemm_out_dtype), weight.to(gemm_out_dtype))

        ctx.save_for_backward(a_t_fp4, a_t_scale, b_t_fp4, b_t_scale)
        ctx.preshuffle = preshuffle
        ctx.use_gradient_sr = use_gradient_sr
        ctx.input_dtype = input.dtype
        ctx.weight_dtype = weight.dtype
        ctx.orig_shape = orig_shape
        ctx.m, ctx.k, ctx.n = m, k, n
        ctx.m_a, ctx.k_a, ctx.n_a = m_a, k_a, n_a
        return output.reshape(*orig_shape[:-1], n)

    @staticmethod
    def backward(ctx, grad_output):
        grad_2d = grad_output.contiguous().reshape(-1, grad_output.shape[-1])
        a_t_fp4, a_t_scale, b_t_fp4, b_t_scale = ctx.saved_tensors
        preshuffle = ctx.preshuffle
        gemm_out_dtype = _gemm_out_dtype(ctx.weight_dtype)

        g_fp4, g_scale, g_t_fp4, g_t_scale = _quantize_dual(
            _pad2d(_to_quantizable(grad_2d), ctx.m_a, ctx.n_a),
            _BF16_FWD_RECIPE["grad"],
            (preshuffle, False, preshuffle, False),
            use_sr=ctx.use_gradient_sr,
        )
        grad_input = _gemm_fp4(
            g_fp4, g_scale, False, b_t_fp4, b_t_scale, True, gemm_out_dtype, False, preshuffle
        )
        if ctx.m_a != ctx.m or ctx.k_a != ctx.k:
            grad_input = grad_input[: ctx.m, : ctx.k]
        grad_input = grad_input.to(ctx.input_dtype).reshape(ctx.orig_shape)

        grad_weight = _gemm_fp4(
            g_t_fp4, g_t_scale, False, a_t_fp4, a_t_scale, True, gemm_out_dtype, False, preshuffle
        )
        if ctx.n_a != ctx.n or ctx.k_a != ctx.k:
            grad_weight = grad_weight[: ctx.n, : ctx.k].contiguous()
        grad_weight = grad_weight.to(ctx.weight_dtype)
        return grad_input, grad_weight, None, None


class MXFP4LinearFunction(torch.autograd.Function):
    """MXFP4 linear (Y = X @ W^T) with MX block-of-32 scaling.

    Two modes via backward_is_fp8 bool primitive:
    - Pure MXFP4: forward + backward both use FP4 quantization + gemm_fp4_impl
    - Hybrid: forward uses FP4, backward re-quantizes saved BF16 to FP8 tensorwise

    Uses setup_context pattern with primitive-only args for torch.compile.
    """

    @staticmethod
    def forward(
        input,
        weight,
        preshuffle,
        backward_is_fp8,
        fp8_bwd_dtype,
        fp8_gran_value,
        fp8_backend_value,
        use_gradient_sr,
    ):
        # Emit the parameter (compute) dtype -- typically bf16 under mixed
        # precision -- rather than the raw activation dtype, since native
        # linears run under autocast and downstream ops reject FP32.
        gemm_out_dtype = _gemm_out_dtype(weight.dtype)
        orig_shape = input.shape
        input_2d = input.reshape(-1, input.shape[-1])

        m, k = input_2d.shape
        n = weight.shape[0]
        m_a, k_a, n_a = _aligned_gemm_dims(m, k, n)

        # Quantize padded copies only: the tensors handed to the FP8-hybrid
        # backward below must stay at their true sizes. _pad2d is the identity
        # when the axis already clears the dispatcher, which is the usual case.
        a_fp4, a_scale, a_t_fp4, a_t_scale = _quantize_input_dual(
            _pad2d(_to_quantizable(input_2d), m_a, k_a), preshuffle
        )
        b_fp4, b_scale, b_t_fp4, b_t_scale = _quantize_weight_dual(
            _pad2d(_to_quantizable(weight), n_a, k_a), preshuffle
        )
        output = _gemm_fp4(
            a_fp4,
            a_scale,
            False,
            b_fp4,
            b_scale,
            True,
            gemm_out_dtype,
            False,
            preshuffle,
        )
        if m_a != m or n_a != n:
            output = output[:m, :n]
        output = output.reshape(*orig_shape[:-1], n)

        if backward_is_fp8:
            return output, input_2d.view_as(input_2d), weight.view_as(weight)
        else:
            # Return FP4/FP8 tensors as uint8 views to avoid
            # "fill_cuda not implemented for Float4_e2m1fn_x2" when
            # the autograd engine creates zero gradients for
            # non-differentiable outputs.
            return (
                output,
                a_t_fp4.view(torch.uint8),
                a_t_scale.view(torch.uint8),
                b_t_fp4.view(torch.uint8),
                b_t_scale.view(torch.uint8),
            )

    @staticmethod
    def setup_context(ctx, inputs, output):
        (
            _,
            _,
            preshuffle,
            backward_is_fp8,
            fp8_bwd_dtype,
            fp8_gran_value,
            fp8_backend_value,
            use_gradient_sr,
        ) = inputs

        ctx.preshuffle = preshuffle
        ctx.backward_is_fp8 = backward_is_fp8
        ctx.use_gradient_sr = use_gradient_sr
        # grad_input must match the forward input dtype (possibly FP32), while
        # grad_weight must match the parameter dtype (typically bf16).
        ctx.input_dtype = inputs[0].dtype
        ctx.weight_dtype = inputs[1].dtype
        ctx.orig_shape = inputs[0].shape

        # True and FP4-aligned GEMM dims. Recomputed here rather than smuggled
        # through the Function outputs: integer math on static shapes, so it
        # stays out of the traced region.
        ctx.m = inputs[0].numel() // inputs[0].shape[-1]
        ctx.k = inputs[0].shape[-1]
        ctx.n = inputs[1].shape[0]
        ctx.m_a, ctx.k_a, ctx.n_a = _aligned_gemm_dims(ctx.m, ctx.k, ctx.n)

        if backward_is_fp8:
            _, input_2d_saved, weight_saved = output
            ctx.save_for_backward(input_2d_saved, weight_saved)
            ctx.fp8_bwd_dtype = fp8_bwd_dtype
            ctx.fp8_gran_value = fp8_gran_value
            ctx.fp8_backend_value = fp8_backend_value
        else:
            _, a_t_u8, as_u8, b_t_u8, bs_u8 = output
            ctx.save_for_backward(
                a_t_u8.view(_FP4_DTYPE),
                as_u8.view(torch.float8_e8m0fnu),
                b_t_u8.view(_FP4_DTYPE),
                bs_u8.view(torch.float8_e8m0fnu),
            )
            ctx.mark_non_differentiable(a_t_u8, as_u8, b_t_u8, bs_u8)

    @staticmethod
    def backward(ctx, grad_output, *_):
        if not grad_output.is_contiguous():
            grad_output = grad_output.contiguous()

        grad_2d = grad_output.reshape(-1, grad_output.shape[-1])

        if ctx.backward_is_fp8:
            input_2d, weight = ctx.saved_tensors
            gemm_out_dtype = _gemm_out_dtype(ctx.weight_dtype)

            grad_fp8, grad_scale_inv = _quantize_fp8_tw(_to_quantizable(grad_2d), ctx.fp8_bwd_dtype)
            a_fp8, a_scale_inv = _quantize_fp8_tw(_to_quantizable(input_2d), ctx.fp8_bwd_dtype)
            b_fp8, b_scale_inv = _quantize_fp8_tw(_to_quantizable(weight), ctx.fp8_bwd_dtype)

            grad_input = gemm_fp8_impl(
                grad_fp8,
                grad_scale_inv,
                False,
                b_fp8,
                b_scale_inv,
                False,
                gemm_out_dtype,
                False,
                granularity=ctx.fp8_gran_value,
                default_backend=ctx.fp8_backend_value,
            )
            if grad_input.dtype != ctx.input_dtype:
                grad_input = grad_input.to(ctx.input_dtype)
            grad_input = grad_input.reshape(ctx.orig_shape)

            grad_weight = gemm_fp8_impl(
                a_fp8,
                a_scale_inv,
                True,
                grad_fp8,
                grad_scale_inv,
                False,
                gemm_out_dtype,
                True,
                granularity=ctx.fp8_gran_value,
                default_backend=ctx.fp8_backend_value,
            )
            if grad_weight.dtype != ctx.weight_dtype:
                grad_weight = grad_weight.to(ctx.weight_dtype)
        else:
            a_t_fp4, a_t_scale, b_t_fp4, b_t_scale = ctx.saved_tensors
            preshuffle = ctx.preshuffle
            gemm_out_dtype = _gemm_out_dtype(ctx.weight_dtype)

            # The saved operands were quantized from padded tensors, so the
            # gradient has to be padded to match before it can meet them.
            g_fp4, g_scale, g_t_fp4, g_t_scale = _quantize_grad_dual(
                _pad2d(_to_quantizable(grad_2d), ctx.m_a, ctx.n_a),
                preshuffle,
                use_sr=ctx.use_gradient_sr,
            )
            grad_input = _gemm_fp4(
                g_fp4,
                g_scale,
                False,
                b_t_fp4,
                b_t_scale,
                True,
                gemm_out_dtype,
                False,
                preshuffle,
            )
            if ctx.m_a != ctx.m or ctx.k_a != ctx.k:
                grad_input = grad_input[: ctx.m, : ctx.k]
            if grad_input.dtype != ctx.input_dtype:
                grad_input = grad_input.to(ctx.input_dtype)
            grad_input = grad_input.reshape(ctx.orig_shape)

            grad_weight = _gemm_fp4(
                g_t_fp4,
                g_t_scale,
                False,
                a_t_fp4,
                a_t_scale,
                True,
                gemm_out_dtype,
                False,
                preshuffle,
            )
            # Slice before any dtype cast so the parameter gradient reaches FSDP
            # and the optimizer at exactly the weight's shape.
            if ctx.n_a != ctx.n or ctx.k_a != ctx.k:
                grad_weight = grad_weight[: ctx.n, : ctx.k].contiguous()
            if grad_weight.dtype != ctx.weight_dtype:
                grad_weight = grad_weight.to(ctx.weight_dtype)

        return grad_input, grad_weight, None, None, None, None, None, None


# ---------------------------------------------------------------------------
# MXFP4-aware parallel linear layers
# ---------------------------------------------------------------------------


def _forward_is_bf16(config) -> bool:
    """Read ``mxfp4_forward_precision``; the bf16 forward has only an MXFP4 backward."""
    forward = getattr(config, "mxfp4_forward_precision", "mxfp4")
    if forward not in ("mxfp4", "bf16"):
        raise ValueError(f"mxfp4_forward_precision must be 'mxfp4' or 'bf16', got {forward!r}")
    if forward == "bf16" and getattr(config, "mxfp4_backward_precision", "mxfp4") != "mxfp4":
        raise ValueError("mxfp4_forward_precision='bf16' needs mxfp4_backward_precision='mxfp4'")
    return forward == "bf16"


class MXFP4ColumnParallelLinear(ColumnParallelLinear):
    """ColumnParallelLinear with per-module MXFP4. torch.compile friendly.

    Requires: tensor_model_parallel_size=1, gradient_accumulation_fusion=False,
    sequence_parallel=False.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        if self.config.tensor_model_parallel_size != 1:
            raise ValueError(
                "MXFP4ColumnParallelLinear requires tensor_model_parallel_size=1. "
                f"Got {self.config.tensor_model_parallel_size}."
            )
        if self.gradient_accumulation_fusion:
            raise ValueError("MXFP4ColumnParallelLinear requires gradient_accumulation_fusion=False.")
        if self.sequence_parallel:
            raise ValueError("MXFP4ColumnParallelLinear requires sequence_parallel=False.")

        supported, reason = check_mxfp4_support()
        if not supported:
            raise RuntimeError(f"MXFP4 not supported on this device: {reason}")

        self._preshuffle = _enable_preshuffle()
        _note_preshuffle_off(self.config, self._preshuffle)
        self._backward_is_fp8 = getattr(self.config, "mxfp4_backward_precision", "mxfp4") == "fp8"
        self._use_gradient_sr = getattr(self.config, "mxfp4_gradient_stochastic_rounding", False)
        self._forward_is_bf16 = _forward_is_bf16(self.config)

        if self._backward_is_fp8:
            from primus_turbo.pytorch.core.low_precision import float8_e5m2

            self._fp8_bwd_dtype = float8_e5m2
            self._fp8_gran_value = ScalingGranularity.TENSORWISE.value
            self._fp8_backend_value = BackendType.HIPBLASLT.value
        else:
            self._fp8_bwd_dtype = None
            self._fp8_gran_value = 0
            self._fp8_backend_value = 0

    def _forward_impl(self, input, weight, *args, **kwargs):
        bias = kwargs.get("bias", None)

        if self._forward_is_bf16:
            output = MXFP4BackwardLinearFunction.apply(input, weight, self._preshuffle, self._use_gradient_sr)
            return output if bias is None else output + bias

        result = MXFP4LinearFunction.apply(
            input,
            weight,
            self._preshuffle,
            self._backward_is_fp8,
            self._fp8_bwd_dtype,
            self._fp8_gran_value,
            self._fp8_backend_value,
            self._use_gradient_sr,
        )
        output = result[0]

        if bias is not None:
            output = output + bias
        return output


class MXFP4RowParallelLinear(RowParallelLinear):
    """RowParallelLinear with per-module MXFP4. torch.compile friendly.

    Requires: tensor_model_parallel_size=1, gradient_accumulation_fusion=False,
    sequence_parallel=False.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        if self.config.tensor_model_parallel_size != 1:
            raise ValueError(
                "MXFP4RowParallelLinear requires tensor_model_parallel_size=1. "
                f"Got {self.config.tensor_model_parallel_size}."
            )
        if self.gradient_accumulation_fusion:
            raise ValueError("MXFP4RowParallelLinear requires gradient_accumulation_fusion=False.")
        if self.sequence_parallel:
            raise ValueError("MXFP4RowParallelLinear requires sequence_parallel=False.")

        supported, reason = check_mxfp4_support()
        if not supported:
            raise RuntimeError(f"MXFP4 not supported on this device: {reason}")

        self._preshuffle = _enable_preshuffle()
        _note_preshuffle_off(self.config, self._preshuffle)
        self._backward_is_fp8 = getattr(self.config, "mxfp4_backward_precision", "mxfp4") == "fp8"
        self._use_gradient_sr = getattr(self.config, "mxfp4_gradient_stochastic_rounding", False)
        self._forward_is_bf16 = _forward_is_bf16(self.config)

        if self._backward_is_fp8:
            from primus_turbo.pytorch.core.low_precision import float8_e5m2

            self._fp8_bwd_dtype = float8_e5m2
            self._fp8_gran_value = ScalingGranularity.TENSORWISE.value
            self._fp8_backend_value = BackendType.HIPBLASLT.value
        else:
            self._fp8_bwd_dtype = None
            self._fp8_gran_value = 0
            self._fp8_backend_value = 0

    def _forward_impl(self, input, weight, *args, **kwargs):
        bias = kwargs.get("bias", None)

        if self._forward_is_bf16:
            output = MXFP4BackwardLinearFunction.apply(input, weight, self._preshuffle, self._use_gradient_sr)
            return output if bias is None else output + bias

        result = MXFP4LinearFunction.apply(
            input,
            weight,
            self._preshuffle,
            self._backward_is_fp8,
            self._fp8_bwd_dtype,
            self._fp8_gran_value,
            self._fp8_backend_value,
            self._use_gradient_sr,
        )
        output = result[0]

        if bias is not None:
            output = output + bias
        return output
