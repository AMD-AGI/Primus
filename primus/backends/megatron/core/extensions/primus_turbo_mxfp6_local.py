###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Compile-friendly MXFP6 (E2M3) linear layers for the Megatron local spec.

Built on Primus-Turbo's MXFP6 op layer: the dual packer (``quantize_mxfp6_dual``, one read
of a tensor gives its MXFP6 blobs along both axes), the fused packer with a bias + GELU
prologue (``quantize_mxfp6_fused_dual``) and the A6W6 GEMM on packed blobs
(``gemm_fp6_impl`` / ``gemm_fp6_out_impl``). Primus never calls aiter here; Turbo owns
that boundary, including whether the bias is folded into the GEMM's store epilogue or
added by a separate pass (the A6W6 GEMM in today's aiter release has no bias epilogue).

Compared with the MXFP4 sibling (``primus_turbo_mxfp4_local``) there is no configuration
surface to thread through: the 32-point Hadamard rotation is part of the packer, scales
are per 1x32 block along the contraction axis, and there is one GEMM backend, so the
Functions take only the tensors and two primitives.

What the layers add over calling ``primus_turbo.pytorch.ops.gemm_fp6``:

- **Bias through the GEMM, bias gradient from the packer.** The bias goes into
  ``gemm_fp6_impl`` and its gradient comes from the column sums the fused packer
  computes while packing ``grad_output``, so there is no separate reduction pass.
- **No column packs in a no-grad forward.** Only the backward reads them.
- **Weight gradient straight into ``main_grad``** (``mxfp6_fused_wgrad_accum``, or
  Megatron's ``gradient_accumulation_fusion``). Per weight and per step the forward picks
  one of three modes (``_select_wgrad_mode``):

  * ``WGRAD_OVERWRITE``: the A6W6 GEMM stores into ``main_grad`` with beta=0 and Turbo
    records the slice in ``primus_turbo.pytorch.core.grad_ownership``, so the
    ownership patch (``grad_buffer_ownership_patches``, ``PRIMUS_TURBO_GRAD_OWNERSHIP=1``)
    may skip zeroing it at the next step. Only when the write is the step's single
    contribution to that ``main_grad``: one microbatch per step, first use of the weight
    in the step, a contiguous bf16 ``main_grad``, no CUDA graphs.
  * ``WGRAD_ACCUMULATE``: the gradient is added into ``main_grad`` (``add_``) and nothing
    is recorded, so the ownership patch clears the slice as usual. This is the fallback
    for several microbatches per step, an fp32 ``main_grad`` or CUDA graphs.
  * ``WGRAD_RETURN``: the gradient goes back to autograd (no fusion requested, or no
    ``main_grad``, e.g. outside Megatron DDP).

  Producers that add into ``main_grad`` (TransformerEngine's or Megatron's accumulate
  fusion, ``WGRAD_ACCUMULATE``) never record ownership, so their slices are always
  cleared; the ownership patch also discards every record when a step has more than one
  microbatch.

Shape contract: M, N and K of every linear must be multiples of 256 (each is an output
dimension of one of the three GEMMs). N and K are checked when the layer is built, M by
Turbo at the first forward.

``MXFP6FusedMLP`` (``mxfp6_fused_mlp``) owns fc1 -> bias + GELU(tanh) -> fc2 as one
autograd Function, so the packer applies the activation as a prologue in both directions
and the activation never reaches HBM.

Requires tensor_model_parallel_size=1 and sequence_parallel=False, as the MXFP4 layers do.
"""

import functools

import torch
import torch.nn.functional as F
from megatron.core import num_microbatches_calculator
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear
from megatron.core.transformer.mlp import MLP
from primus_turbo.pytorch.core.low_precision import ScalingGranularity

try:  # Primus-Turbo's MXFP6 op layer
    from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import (
        gemm_fp6_impl,
        gemm_fp6_out_impl,
    )
    from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
        MXFP6Prologue,
        check_mxfp6_support,
        quantize_mxfp6_dual,
        quantize_mxfp6_fused_dual,
        quantize_mxfp6_row,
    )

    _TURBO_MXFP6_ERROR = None
except ImportError as exc:  # an older Primus-Turbo: the module imports, building a layer raises
    _TURBO_MXFP6_ERROR = f"{type(exc).__name__}: {exc}"
    gemm_fp6_impl = gemm_fp6_out_impl = None
    MXFP6Prologue = check_mxfp6_support = None
    quantize_mxfp6_dual = quantize_mxfp6_fused_dual = quantize_mxfp6_row = None

_GRAN_VALUE = ScalingGranularity.MX_BLOCKWISE.value

# Every M, N and K of an MXFP6 linear must be a multiple of this.
MXFP6_ALIGNMENT = 256

# Where a weight gradient goes; see the module docstring. Plain ints so they trace.
WGRAD_RETURN = 0
WGRAD_ACCUMULATE = 1
WGRAD_OVERWRITE = 2


# ---------------------------------------------------------------------------
# Weight-gradient mode: decided in the forward, carried out in the backward
# ---------------------------------------------------------------------------


def _one_microbatch_per_step() -> bool:
    """Whether the current step has exactly one microbatch.

    False when Megatron's calculator is not set up (a layer used outside a Megatron
    training loop): a beta=0 store is then not provably the only contribution.
    """
    calculator = num_microbatches_calculator._GLOBAL_NUM_MICROBATCHES_CALCULATOR
    return calculator is not None and calculator.get() == 1


def _uses_cuda_graphs(config) -> bool:
    """Whether Megatron's CUDA graphs are configured.

    Megatron then keeps ``grad_added_to_main_grad`` set across steps (a captured graph
    cannot reset it), so "first use in this step" is not observable, and Turbo does not
    record ownership under capture anyway.
    """
    if getattr(config, "enable_cuda_graph", False) or getattr(config, "external_cuda_graph", False):
        return True
    impl = getattr(config, "cuda_graph_impl", None)
    impl = getattr(impl, "value", impl)
    return impl is not None and str(impl).lower() not in ("", "none", "false")


def _select_wgrad_mode(fuse_wgrad: bool, overwrite_allowed: bool, weight: torch.Tensor) -> int:
    """Where this forward's weight gradient goes, and claim ``main_grad`` if it is written here.

    Called from the forward because the backward cannot touch the parameter object's
    attributes under torch.compile (dynamo refuses the mutation and breaks the graph
    around every linear). Setting ``grad_added_to_main_grad`` before the store is safe:
    Megatron's DDP hook that reads it runs after the backward has stored, and
    ``zero_grad_buffer`` clears it at the start of every step.
    """
    if not fuse_wgrad or not torch.is_grad_enabled():
        return WGRAD_RETURN
    main_grad = getattr(weight, "main_grad", None)
    if main_grad is None:
        return WGRAD_RETURN

    already_claimed = bool(getattr(weight, "grad_added_to_main_grad", False))
    weight.grad_added_to_main_grad = True
    if not overwrite_allowed or not _one_microbatch_per_step():
        return WGRAD_ACCUMULATE
    if already_claimed:
        # One microbatch, yet the weight already contributed this step: it is used twice
        # (shared weight). The earlier use was already given the beta=0 store, which would
        # run last in the backward and erase this use's gradient.
        raise RuntimeError(
            "An MXFP6 linear weight was used twice in one training step with "
            "mxfp6_fused_wgrad_accum / gradient_accumulation_fusion. Its beta=0 weight-gradient "
            "store would overwrite the other use's gradient; turn the fusion off for this model."
        )
    if main_grad.dtype != torch.bfloat16 or not main_grad.is_contiguous():
        return WGRAD_ACCUMULATE
    return WGRAD_OVERWRITE


def _wgrad(mode, weight, g_col, g_col_s, a_col, a_col_s, n, k, m, out_dtype):
    """Weight gradient ``[N, K] = grad^T @ input`` from the blobs contracting M.

    Returns what autograd gets for the weight: the gradient itself for ``WGRAD_RETURN``,
    otherwise a placeholder that Megatron's DDP hook drops unread (it is only there
    because the hook asserts a gradient when ``overlap_grad_reduce`` is on).
    """
    if mode == WGRAD_RETURN:
        return gemm_fp6_impl(g_col, g_col_s, a_col, a_col_s, n, k, m, out_dtype, _GRAN_VALUE)
    main_grad = weight.main_grad
    if mode == WGRAD_OVERWRITE:
        # beta=0 store; Turbo records the slice as overwritten (record_ownership).
        gemm_fp6_out_impl(g_col, g_col_s, a_col, a_col_s, main_grad, n, k, m, _GRAN_VALUE, None, True)
    else:
        main_grad.add_(gemm_fp6_impl(g_col, g_col_s, a_col, a_col_s, n, k, m, out_dtype, _GRAN_VALUE))
    return torch.empty_like(weight)


# ---------------------------------------------------------------------------
# Packing and the forward GEMM
# ---------------------------------------------------------------------------


def _pack(x: torch.Tensor, grad_enabled: bool):
    """``(row, row_scale, col, col_scale)``; the column pair only when a backward will read it."""
    if grad_enabled:
        return quantize_mxfp6_dual(x)
    row, row_s = quantize_mxfp6_row(x)
    return row, row_s, None, None


def _pack_grad(grad_2d: torch.Tensor, want_col_sum: bool):
    """Dual pack of a gradient, plus its column sums (a bias gradient) when asked.

    The fused packer with the identity prologue writes the same blobs as the dual packer.
    """
    if not want_col_sum:
        return (*quantize_mxfp6_dual(grad_2d), None)
    row, row_s, col, col_s, col_sum = quantize_mxfp6_fused_dual(
        grad_2d, None, None, MXFP6Prologue.IDENTITY, True
    )
    return row, row_s, col, col_s, col_sum.sum(0)


def _forward_gemm(a_row, a_row_s, b_row, b_row_s, m, n, k, out_dtype, bias):
    """``out[M, N] = A[M, K] @ B[N, K]^T (+ bias)`` on the row packs: every forward GEMM here.

    The one place a forward GEMM is issued. A backend that reads a different operand
    layout for the forward (a tile-scaled A6W6 kernel, for one) replaces this function and
    the row packs that feed it, for the shapes it covers; the column packs and the
    backward stay as they are.
    """
    return gemm_fp6_impl(a_row, a_row_s, b_row, b_row_s, m, n, k, out_dtype, _GRAN_VALUE, bias)


def _gemm_bias(bias, out_dtype):
    """The bias as the GEMM takes it: same dtype as the output."""
    return bias if bias is None or bias.dtype == out_dtype else bias.to(out_dtype)


# ---------------------------------------------------------------------------
# Linear
# ---------------------------------------------------------------------------


class MXFP6LinearFunction(torch.autograd.Function):
    """``Y = X @ W^T (+ b)`` with MXFP6 forward, dgrad and wgrad.

    The column-direction blobs leave the forward as extra outputs so that
    ``setup_context`` can save them; all non-tensor state is primitive so torch.compile
    traces without graph breaks.

    Args (forward): input ``[..., K]``, weight ``[N, K]``, bias ``[N]`` or None,
    ``wgrad_mode`` (``WGRAD_*``), ``grad_enabled`` (sampled by the caller: inside
    ``forward`` grad mode is always off).
    """

    @staticmethod
    def forward(input, weight, bias, wgrad_mode, grad_enabled):
        out_dtype = input.dtype
        input_2d = input.reshape(-1, input.shape[-1])
        m, k = input_2d.shape
        n = weight.shape[0]

        a_row, a_row_s, a_col, a_col_s = _pack(input_2d, grad_enabled)
        b_row, b_row_s, b_col, b_col_s = _pack(weight, grad_enabled)
        output = _forward_gemm(
            a_row, a_row_s, b_row, b_row_s, m, n, k, out_dtype, _gemm_bias(bias, out_dtype)
        )
        output = output.reshape(*input.shape[:-1], n)
        return output, a_col, a_col_s, b_col, b_col_s

    @staticmethod
    def setup_context(ctx, inputs, output):
        input, weight, bias, wgrad_mode, grad_enabled = inputs
        if not grad_enabled:
            return
        _, a_col, a_col_s, b_col, b_col_s = output
        ctx.mark_non_differentiable(a_col, a_col_s, b_col, b_col_s)
        ctx.wgrad_mode = wgrad_mode
        ctx.out_dtype = input.dtype
        ctx.orig_shape = input.shape
        ctx.bias_dtype = None if bias is None else bias.dtype
        # The blobs carry no shape.
        ctx.mnk = (input.numel() // input.shape[-1], weight.shape[0], input.shape[-1])
        # The weight rides along only when the backward writes its main_grad.
        extra = (weight,) if wgrad_mode != WGRAD_RETURN else ()
        ctx.save_for_backward(a_col, a_col_s, b_col, b_col_s, *extra)

    @staticmethod
    def backward(ctx, grad_output, *_):
        a_col, a_col_s, b_col, b_col_s, *extra = ctx.saved_tensors
        m, n, k = ctx.mnk
        out_dtype = ctx.out_dtype
        want_bias_grad = ctx.needs_input_grad[2]

        grad_2d = grad_output.reshape(-1, n)
        if grad_2d.dtype != out_dtype:
            grad_2d = grad_2d.to(out_dtype)
        grad_2d = grad_2d.contiguous()
        g_row, g_row_s, g_col, g_col_s, bias_sum = _pack_grad(grad_2d, want_bias_grad)

        # dgrad [M, K] = grad[M, N] @ W[N, K]: grad contracting N (row), W contracting N (col).
        grad_input = gemm_fp6_impl(g_row, g_row_s, b_col, b_col_s, m, k, n, out_dtype, _GRAN_VALUE)
        grad_input = grad_input.reshape(ctx.orig_shape)
        # wgrad [N, K] = grad^T @ X: both contracting M (col).
        weight = extra[0] if extra else None
        grad_weight = _wgrad(ctx.wgrad_mode, weight, g_col, g_col_s, a_col, a_col_s, n, k, m, out_dtype)
        grad_bias = bias_sum.to(ctx.bias_dtype) if want_bias_grad else None
        return grad_input, grad_weight, grad_bias, None, None


def _check_alignment(name: str, **dims) -> None:
    bad = {key: value for key, value in dims.items() if value % MXFP6_ALIGNMENT}
    if bad:
        raise ValueError(
            f"{name}: MXFP6 needs every GEMM dimension to be a multiple of {MXFP6_ALIGNMENT} "
            f"(each is an output dimension of the forward, dgrad or wgrad GEMM), got "
            + ", ".join(f"{key}={value}" for key, value in bad.items())
        )


def _refuse_megatron_fsdp(name: str) -> None:
    """Raise when the weight gradient would go into ``main_grad`` under Megatron-FSDP.

    The fused paths set ``grad_added_to_main_grad`` in the forward, which is Megatron DDP's contract (its hook then
    drops the placeholder gradient the layer returns). Megatron-FSDP resets that flag when it unshards the weight and
    then copies ``param.grad``, the uninitialised placeholder, into ``main_grad``: garbage weight gradients.
    """
    try:
        from megatron.training.global_vars import get_args

        args = get_args()
    except (AssertionError, ImportError):  # outside a Megatron training run: nothing to check
        return
    if getattr(args, "use_megatron_fsdp", False) or getattr(args, "use_custom_fsdp", False):
        raise ValueError(
            f"{name}: the weight gradient is written into main_grad (mxfp6_fused_wgrad_accum or "
            "gradient_accumulation_fusion), which needs Megatron DDP; Megatron-FSDP (use_megatron_fsdp) resets "
            "the layer's grad_added_to_main_grad flag and then copies its placeholder gradient into main_grad. "
            "Turn both off to train with Megatron-FSDP."
        )


def _init_mxfp6_linear(module) -> None:
    """Shared ``__init__`` tail of both MXFP6 parallel linears."""
    name = type(module).__name__
    config = module.config
    if config.tensor_model_parallel_size != 1:
        raise ValueError(
            f"{name} requires tensor_model_parallel_size=1. Got {config.tensor_model_parallel_size}."
        )
    if module.sequence_parallel:
        raise ValueError(f"{name} requires sequence_parallel=False.")
    if getattr(config, "delay_wgrad_compute", False):
        raise ValueError(f"{name} does not support delay_wgrad_compute.")
    out_features, in_features = module.weight.shape
    _check_alignment(name, in_features=in_features, out_features=out_features)

    if _TURBO_MXFP6_ERROR is not None:
        raise RuntimeError(f"{name} needs a Primus-Turbo with the MXFP6 op layer ({_TURBO_MXFP6_ERROR})")
    supported, reason = check_mxfp6_support()
    if not supported:
        raise RuntimeError(f"MXFP6 not supported on this device: {reason}")

    # Megatron's own flag means the same thing for every linear: the producer writes
    # main_grad itself. mxfp6_fused_wgrad_accum asks for it on the MXFP6 linears only.
    module._mxfp6_fuse_wgrad = bool(module.gradient_accumulation_fusion) or bool(
        getattr(config, "mxfp6_fused_wgrad_accum", False)
    )
    if module._mxfp6_fuse_wgrad:
        _refuse_megatron_fsdp(name)
    module._mxfp6_overwrite_allowed = not _uses_cuda_graphs(config)


def _mxfp6_linear_forward(module, input, weight, bias):
    mode = _select_wgrad_mode(module._mxfp6_fuse_wgrad, module._mxfp6_overwrite_allowed, weight)
    return MXFP6LinearFunction.apply(input, weight, bias, mode, torch.is_grad_enabled())[0]


class MXFP6ColumnParallelLinear(ColumnParallelLinear):
    """ColumnParallelLinear in MXFP6. torch.compile friendly.

    Requires tensor_model_parallel_size=1 and sequence_parallel=False, and both feature
    dimensions a multiple of 256.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _init_mxfp6_linear(self)

    def _forward_impl(self, input, weight, *args, **kwargs):
        return _mxfp6_linear_forward(self, input, weight, kwargs.get("bias", None))


class MXFP6RowParallelLinear(RowParallelLinear):
    """RowParallelLinear in MXFP6. torch.compile friendly.

    Requires tensor_model_parallel_size=1 and sequence_parallel=False, and both feature
    dimensions a multiple of 256.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _init_mxfp6_linear(self)

    def _forward_impl(self, input, weight, *args, **kwargs):
        return _mxfp6_linear_forward(self, input, weight, kwargs.get("bias", None))


# ---------------------------------------------------------------------------
# MLP with the bias + GELU folded into the packer
# ---------------------------------------------------------------------------


class MXFP6MLPFunction(torch.autograd.Function):
    """fc1 GEMM -> bias + GELU(tanh) -> fc2 GEMM as one op; the activation never reaches HBM.

    Forward: ``y1 = x @ w1^T`` (no bias), then the fused packer packs
    ``gelu_tanh(y1 + b1)`` in both directions straight from ``y1``. Backward: the fused
    packer packs ``gelu_tanh'(y1 + b1) * grad_a`` the same way and returns its column
    sums, which are fc1's bias gradient. ``y1`` is saved, which is what the unfused MLP
    saves for the activation's backward too. fc2's bias is not applied here: Megatron's
    MLP returns it to the caller (``skip_bias_add``).
    """

    @staticmethod
    def forward(hidden_states, w1, b1, w2, w1_mode, w2_mode, grad_enabled):
        out_dtype = hidden_states.dtype
        x = hidden_states.reshape(-1, hidden_states.shape[-1])
        m, k = x.shape
        f = w1.shape[0]
        h = w2.shape[0]

        x_row, x_row_s, x_col, x_col_s = _pack(x, grad_enabled)
        w1_row, w1_row_s, w1_col, w1_col_s = _pack(w1, grad_enabled)
        y1 = _forward_gemm(x_row, x_row_s, w1_row, w1_row_s, m, f, k, out_dtype, None)

        # The fused packer has no row-only mode, so a no-grad forward still packs both ways.
        a_row, a_row_s, a_col, a_col_s, _ = quantize_mxfp6_fused_dual(
            y1, None, _gemm_bias(b1, out_dtype), MXFP6Prologue.BIAS_GELU, False
        )
        if not grad_enabled:
            a_col = a_col_s = None
        w2_row, w2_row_s, w2_col, w2_col_s = _pack(w2, grad_enabled)
        output = _forward_gemm(a_row, a_row_s, w2_row, w2_row_s, m, h, f, out_dtype, None)
        output = output.reshape(*hidden_states.shape[:-1], h)
        return output, y1, x_col, x_col_s, a_col, a_col_s, w1_col, w1_col_s, w2_col, w2_col_s

    @staticmethod
    def setup_context(ctx, inputs, output):
        hidden_states, w1, b1, w2, w1_mode, w2_mode, grad_enabled = inputs
        if not grad_enabled:
            return
        _, y1, *blobs = output
        ctx.mark_non_differentiable(y1, *blobs)
        ctx.modes = (w1_mode, w2_mode)
        ctx.out_dtype = hidden_states.dtype
        ctx.orig_shape = hidden_states.shape
        ctx.b1_dtype = None if b1 is None else b1.dtype
        ctx.mkfh = (
            hidden_states.numel() // hidden_states.shape[-1],
            hidden_states.shape[-1],
            w1.shape[0],
            w2.shape[0],
        )
        weights = tuple(w for w, mode in ((w1, w1_mode), (w2, w2_mode)) if mode != WGRAD_RETURN)
        # b1 is needed to recompute the pre-activation for the GELU derivative.
        ctx.has_b1 = b1 is not None
        ctx.save_for_backward(y1, *blobs, *((b1,) if b1 is not None else ()), *weights)

    @staticmethod
    def backward(ctx, grad_output, *_):
        y1, x_col, x_col_s, a_col, a_col_s, w1_col, w1_col_s, w2_col, w2_col_s, *rest = ctx.saved_tensors
        b1 = rest.pop(0) if ctx.has_b1 else None
        w1_mode, w2_mode = ctx.modes
        w1 = rest.pop(0) if w1_mode != WGRAD_RETURN else None
        w2 = rest.pop(0) if w2_mode != WGRAD_RETURN else None
        m, k, f, h = ctx.mkfh
        out_dtype = ctx.out_dtype

        g2 = grad_output.reshape(-1, h)
        if g2.dtype != out_dtype:
            g2 = g2.to(out_dtype)
        g2_row, g2_row_s, g2_col, g2_col_s = quantize_mxfp6_dual(g2.contiguous())

        # fc2 dgrad [M, F] and wgrad [H, F].
        grad_a = gemm_fp6_impl(g2_row, g2_row_s, w2_col, w2_col_s, m, f, h, out_dtype, _GRAN_VALUE)
        grad_w2 = _wgrad(w2_mode, w2, g2_col, g2_col_s, a_col, a_col_s, h, f, m, out_dtype)

        # grad_y1 = gelu'(y1 + b1) * grad_a, packed without being assembled.
        want_b1_grad = ctx.needs_input_grad[2]
        g1_row, g1_row_s, g1_col, g1_col_s, b1_sum = quantize_mxfp6_fused_dual(
            y1, grad_a, _gemm_bias(b1, out_dtype), MXFP6Prologue.BIAS_GELU_BACKWARD, want_b1_grad
        )

        # fc1 dgrad [M, K] and wgrad [F, K].
        grad_x = gemm_fp6_impl(g1_row, g1_row_s, w1_col, w1_col_s, m, k, f, out_dtype, _GRAN_VALUE)
        grad_x = grad_x.reshape(ctx.orig_shape)
        grad_w1 = _wgrad(w1_mode, w1, g1_col, g1_col_s, x_col, x_col_s, f, k, m, out_dtype)
        grad_b1 = b1_sum.sum(0).to(ctx.b1_dtype) if want_b1_grad else None
        return grad_x, grad_w1, grad_b1, grad_w2, None, None, None


def _is_tanh_gelu(fn) -> bool:
    """Whether ``fn`` is exactly ``F.gelu(approximate="tanh")``, the prologue's function.

    Not any GELU: Flux's default ``openai_gelu_no_jit`` computes the same function in a
    different order and disagrees with the prologue well above its rounding.
    """
    return (
        isinstance(fn, functools.partial) and fn.func is F.gelu and fn.keywords.get("approximate") == "tanh"
    )


def fused_mlp_unusable_reason(mlp) -> str:
    """Why ``MXFP6FusedMLP`` cannot fuse this MLP, or ``""`` if it can.

    Each branch is a path of ``MLP.forward`` that the fused Function does not reproduce.
    """
    config = mlp.config
    if config.gated_linear_unit:
        return "gated_linear_unit splits the fc1 output, which the prologue does not do"
    if getattr(config, "bias_activation_fusion", False):
        return "bias_activation_fusion routes the activation through Megatron's own fused kernel"
    if getattr(config, "use_te_activation_func", False):
        return "use_te_activation_func replaces the activation with a TE module"
    if not _is_tanh_gelu(mlp.activation_func):
        name = getattr(mlp.activation_func, "__name__", type(mlp.activation_func).__name__)
        return f"the prologue implements F.gelu(approximate='tanh') only, but the activation is {name!r}"
    for name in ("linear_fc1", "linear_fc2"):
        linear = getattr(mlp, name)
        if not isinstance(linear, (MXFP6ColumnParallelLinear, MXFP6RowParallelLinear)):
            return f"{name} is {type(linear).__name__}, not an MXFP6 linear"
        if not linear.skip_bias_add:
            return f"{name} adds its own bias"
    return ""


def _run_fc_forward_pre_hooks(fc1, fc2, hidden_states) -> None:
    """Run the forward pre-hooks of ``fc1`` and ``fc2``, which the fused MLP never enters.

    With the distributed optimizer and ``overlap_param_gather``, Megatron DDP waits on a weight's parameter
    all-gather in a forward pre-hook, and its stock hook covers the parameters of the module it is registered on
    only: the MLP's own hook does not cover ``fc1`` / ``fc2``, so without this the GEMM can read weights whose
    all-gather is still in flight. The same helper as the dense MXFP4 MLP patch's, in the same order. Under the
    two-tier compile patch (``torch_compile`` on) the hook sits on the transformer layer instead, ``fc1`` and ``fc2``
    have none, and this does nothing.
    """
    if fc1._forward_pre_hooks or fc2._forward_pre_hooks:
        from primus.backends.megatron.patches.turbo.dense_mlp_fp4_patches import (
            _run_module_forward_pre_hooks,
        )

        _run_module_forward_pre_hooks(fc1, (hidden_states,))
        _run_module_forward_pre_hooks(fc2, (hidden_states,))


class MXFP6FusedMLP(MLP):
    """Megatron ``MLP`` whose bias + GELU(tanh) runs inside the MXFP6 packer, both directions.

    Same submodules, parameters, state dict and ``(output, output_bias)`` return as
    ``MLP``; only ``forward`` differs. Selected by ``mxfp6_fused_mlp``, which is an
    explicit request, so a configuration it cannot fuse raises at build time instead of
    quietly running the unfused MLP. Calls with ``per_token_scale`` (MoE experts) use
    ``MLP.forward``.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        reason = fused_mlp_unusable_reason(self)
        if reason:
            raise ValueError(f"mxfp6_fused_mlp is set but this MLP cannot be fused: {reason}")

    def forward(self, hidden_states, per_token_scale=None, **kwargs):
        if per_token_scale is not None:
            return super().forward(hidden_states, per_token_scale=per_token_scale, **kwargs)
        fc1, fc2 = self.linear_fc1, self.linear_fc2
        _run_fc_forward_pre_hooks(fc1, fc2, hidden_states)
        w1_mode = _select_wgrad_mode(fc1._mxfp6_fuse_wgrad, fc1._mxfp6_overwrite_allowed, fc1.weight)
        w2_mode = _select_wgrad_mode(fc2._mxfp6_fuse_wgrad, fc2._mxfp6_overwrite_allowed, fc2.weight)
        output = MXFP6MLPFunction.apply(
            hidden_states, fc1.weight, fc1.bias, fc2.weight, w1_mode, w2_mode, torch.is_grad_enabled()
        )[0]
        return output, fc2.bias
