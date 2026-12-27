###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The fp32 vision tower's linear layers on bf16 matrix cores (``muse_spark_vision_bf16x3_gemm``).

gfx1250 has matrix cores for bf16 operands and none for fp32: the fp32 GEMMs of an fp32 tower
(``muse_spark_vision_fp32``) run at about a tenth of the bf16 rate and are half of its time. An
fp32 value is, to 16 significant bits, the sum of two bf16 pieces (``hi = bf16(x)``,
``lo = bf16(x - hi)``), so

    x W^T  ~=  x_hi W_hi^T + x_hi W_lo^T + x_lo W_hi^T

is three bf16 GEMMs with an fp32 output, accumulated in fp32 (hipBLASLt takes bf16 operands
with an fp32 output and ``beta = 1``); the term left out, ``x_lo W_lo^T``, is of the size of
the pieces' own rounding. The backward is the same on the output gradient ``g``:

    dx ~= g_hi W_hi + g_hi W_lo + g_lo W_hi        dW ~= g_hi^T x_hi + g_hi^T x_lo + g_lo^T x_hi

Per GEMM the result differs from the fp32 one by a few 1e-6 of its norm (an fp32 GEMM's own
rounding is about 1e-6; a bf16 GEMM's is about 2e-3), so the tower stays an fp32 tower.

``muse_spark_vision_bf16x1_backward`` keeps that forward and computes the two gradients from
the leading pieces alone:

    dx ~= g_hi W_hi        dW ~= g_hi^T x_hi

one bf16 GEMM each instead of three, five GEMMs per linear instead of nine. The features, and
with them the loss, stay the fp32 tower's; the gradients carry the rounding of bf16 operands
(about 1e-3 of a GEMM's result) under an fp32 accumulation and an fp32 residual stream. The
bias gradient is the fp32 sum either way.

The activation and gradient pieces are formed by one kernel per tensor (the router's hi + lo
split); the weight's pieces are kept on the module and formed again when the weight may have
changed: after any optimizer step, when its version counter moved or when its storage did
(:func:`_weight_pieces`). The weight gradient goes into the weight's fp32 ``main_grad`` by
the GEMMs themselves when Megatron's DDP holds one (as ``muse_spark_norm_wgrad_accum`` does
for the norms).

:class:`MuseSparkVisionColumnParallelLinear` / :class:`MuseSparkVisionRowParallelLinear` are
Megatron's parallel linears with this GEMM where it applies: fp32 input and weight on a
gfx1250 GPU with Primus-Turbo, no tensor-parallel communication inside the GEMM. Anywhere
else (a bf16 tower, another GPU, the CPU, TP > 1 with sequence parallelism, a linear function
that a patch replaced) they are Megatron's linears unchanged. An input too small to gain
(below a few hundred patches) runs the fp32 GEMMs of Megatron's linear function
(:class:`_Fp32Linear`).

Which of the two GEMMs runs depends on the image; how the weight gradient reaches DDP must
not. With a ``main_grad`` both add the gradient into it and give autograd an uninitialized
one with ``grad_added_to_main_grad`` set, which DDP's hook drops unread. DDP clears that flag
when it zeroes its buffers, once per optimizer step, so a gradient that a later micro-batch of
the step (a smaller image) left to autograd would be dropped with it. A weight therefore has
one way only (:func:`_own_main_grad` reads the weight, never the input), and any backward
through these functions adds into ``main_grad`` (``torch.autograd.grad`` too), as Megatron's
fused weight-gradient GEMMs do. Two kinds of weight keep autograd's way whatever buffer they
have: a Megatron-FSDP parameter, and one with ``zero_out_wgrad`` (DDP's hook adds what
autograd gives that one even with the flag set).
"""

import logging
import os
from typing import Optional

import torch
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear

__all__ = [
    "MuseSparkVisionColumnParallelLinear",
    "MuseSparkVisionRowParallelLinear",
    "bf16x3_linear",
    "bf16x3_unavailable_reason",
    "megatron_linear_replaced",
]

logger = logging.getLogger(__name__)

# The kernels once resolved: (gemm, split), or why they cannot run (a str).
#   gemm(a, b, out_dtype, trans_a, trans_b, trans_c, beta, out): Primus-Turbo's hipBLASLt GEMM
#   split(t): the bf16 hi + lo pair of a contiguous fp32 tensor
_BACKEND = None
# Where the kernels' operands live: tensors on any other device type run as fp32 GEMMs.
_DEVICE = "cuda"
# The split kernel addresses a tensor with 32-bit offsets.
_MAX_NUMEL = 2**31
# Below this much work (rows x in x out) the fp32 GEMM is the faster one: forward and backward
# are nine bf16 GEMMs and three splits against three fp32 GEMMs, and the launches cost more than
# the matrix cores save (MI455X: the two meet at 5e9..6.5e9; a 32x32-patch image is 2e9..1.4e10).
_MIN_WORK = 6 * 10**9
# Optimizer steps seen in this process (any torch optimizer): part of the weight pieces' key.
_OPTIMIZER_STEPS = [0]
_STEP_HOOK = []
# Debugging: compare the kept weight pieces with fresh ones on every use (a device sync).
_VERIFY = os.environ.get("PRIMUS_MUSE_VISION_BF16X3_VERIFY", "0") == "1"


def megatron_linear_replaced() -> Optional[str]:
    """The class that stands in for Megatron's linear autograd function when a patch replaced
    it (a pipeline schedule that splits the weight gradient off the backward does), else None.
    The tower's linears then run that function, not GEMMs of their own."""
    from megatron.core.tensor_parallel import layers

    function = layers.LinearWithGradAccumulationAndAsyncCommunication
    if function.__module__ == layers.__name__:
        return None
    return f"{function.__module__}.{function.__qualname__}"


def _resolve_backend():
    try:
        replaced = megatron_linear_replaced()
        if replaced is not None:
            return f"Megatron's linear function is replaced by {replaced}"
        if not torch.cuda.is_available():
            return "no GPU"
        from primus.core.utils.gpu_arch import is_gfx1250

        if not is_gfx1250():
            return "not a gfx1250 GPU"
        import primus_turbo.pytorch  # noqa: F401 -- loads the extension that registers the GEMM

        from primus.backends.megatron.core.extensions._triton import router_gemm

        return torch.ops.primus_turbo_cpp_extension.hipblaslt_gemm, router_gemm.split2
    except Exception as exc:  # noqa: BLE001 -- no Primus-Turbo / Triton, or ones without these kernels
        return f"{type(exc).__name__}: {exc}"


def bf16x3_unavailable_reason() -> Optional[str]:
    """None when the three-GEMM path can run here, else why not. Resolved once per process;
    the reason is logged once."""
    global _BACKEND
    if _BACKEND is None:
        _BACKEND = _resolve_backend()
        if isinstance(_BACKEND, str):
            logger.warning(
                "Muse Spark vision tower: the bf16x3 GEMM of its fp32 linears is not used "
                f"({_BACKEND}); they run as fp32 GEMMs"
            )
    return _BACKEND if isinstance(_BACKEND, str) else None


def _count_optimizer_steps() -> bool:
    """Count every optimizer step of the process from now on; False when torch has no global
    optimizer hook (the weight pieces are then formed on every forward)."""
    if not _STEP_HOOK:
        try:
            from torch.optim.optimizer import register_optimizer_step_post_hook

            def _stepped(optimizer, args, kwargs):
                _OPTIMIZER_STEPS[0] += 1

            _STEP_HOOK.append(register_optimizer_step_post_hook(_stepped))
        except ImportError:
            _STEP_HOOK.append(None)
    return _STEP_HOOK[0] is not None


def _weight_pieces(holder, weight, split):
    """The bf16 hi + lo pair of ``weight``, kept on ``holder`` (the linear) between forwards.

    Formed again when the weight may have changed: an optimizer step happened (any torch
    optimizer of the process: Megatron's optimizers step shadow copies and write the model
    weights through views, which moves nothing on the parameter itself), the parameter's
    version counter moved (an in-place update or ``load_state_dict``) or its storage did. A
    weight changed in none of these ways (written through ``.data`` outside an optimizer step)
    is not seen. The new pair is a new allocation: a backward still pending holds the old one."""
    key = None
    if _count_optimizer_steps():
        key = (_OPTIMIZER_STEPS[0], weight._version, weight.data_ptr(), tuple(weight.shape))
    kept = holder.__dict__.get("_bf16x3_pieces")
    if key is not None and kept is not None and kept[0] == key:
        if _VERIFY:
            fresh = split(weight.detach())
            if not (torch.equal(fresh[0], kept[1][0]) and torch.equal(fresh[1], kept[1][1])):
                raise RuntimeError(
                    "muse_spark_vision_bf16x3_gemm: a weight changed without an optimizer step, a "
                    "version change or a new storage; its bf16 pieces are stale"
                )
        return kept[1]
    pieces = split(weight.detach())
    holder.__dict__["_bf16x3_pieces"] = (key, pieces)
    return pieces


def _rows(t):
    """``t`` as a contiguous ``[rows, features]`` matrix."""
    t = t.reshape(-1, t.shape[-1])
    return t if t.is_contiguous() else t.contiguous()


def _gemm3(gemm, a, b, trans_a, trans_b, out=None):
    """``out`` (fp32; new when None, else accumulated into) ``+= a_hi b_hi + a_hi b_lo + a_lo b_hi``
    for the piece pairs ``a`` and ``b`` under the given transposes."""
    f32 = torch.float32
    if out is None:
        out = gemm(a[0], b[0], f32, trans_a, trans_b, False, 0.0, None)
    else:
        gemm(a[0], b[0], f32, trans_a, trans_b, False, 1.0, out)
    gemm(a[0], b[1], f32, trans_a, trans_b, False, 1.0, out)
    gemm(a[1], b[0], f32, trans_a, trans_b, False, 1.0, out)
    return out


def _own_main_grad(weight):
    """The fp32 ``main_grad`` of ``weight`` when the linear functions of this module add its
    gradient into it themselves, else None (autograd carries the gradient to Megatron's hook, or
    to whoever reads ``weight.grad``). It reads the weight alone: every function and every
    input size gives the same answer for one weight (see the module docstring)."""
    from primus.backends.megatron.core.transformer.muse_spark.norm_wgrad_accum import (
        accum_target,
    )

    # Megatron-FSDP hands out its gradient buffers itself. DDP's hook adds what autograd gives a
    # ``zero_out_wgrad`` weight (a shared embedding) whatever the flag says: that has to be the
    # gradient, not the uninitialized tensor this module hands over.
    if hasattr(weight, "__fsdp_param__") or getattr(weight, "zero_out_wgrad", False):
        return None
    main = accum_target(weight)
    return main if main is not None and main.dtype == torch.float32 else None


def _handed_over(weight):
    """What autograd gets for a weight whose gradient this backward added into ``main_grad``."""
    from primus.backends.megatron.core.transformer.muse_spark.norm_wgrad_accum import (
        hand_over,
    )

    return hand_over(weight)


class _Fp32Linear(torch.autograd.Function):
    """``F.linear(x, weight, bias)`` as the fp32 GEMMs of Megatron's linear function at
    tensor-parallel size 1 (``matmul(x, W.t())`` then the bias; ``g W``, ``g^T x`` and the column
    sums of ``g``, each only when needed): the inputs :class:`_Bf16x3Linear` does not gain on.
    The weight gradient reaches DDP as :class:`_Bf16x3Linear`'s does: with a ``main_grad``
    (:func:`_own_main_grad`) it is added there, by the ``add_`` DDP's hook would run."""

    @staticmethod
    def forward(ctx, x, weight, bias):
        ctx.save_for_backward(x, weight)
        out = torch.matmul(x.reshape(-1, x.shape[-1]), weight.t())
        if bias is not None:
            out = out + bias
        return out.view(*x.shape[:-1], out.shape[-1])

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        need_x, need_w, need_b = ctx.needs_input_grad
        g = grad.reshape(-1, grad.shape[-1])
        dx = dw = db = None
        if need_x:
            dx = g.matmul(weight).view(x.shape)
        if need_w:
            dw = g.t().matmul(x.reshape(-1, x.shape[-1]))
            main = _own_main_grad(weight)
            if main is not None:
                main.add_(dw)
                dw = _handed_over(weight)
        if need_b:
            db = g.sum(dim=0)
        return dx, dw, db


class _Bf16x3Linear(torch.autograd.Function):
    """``F.linear(x, weight, bias)`` for fp32 operands on bf16 GEMMs (see the module docstring).
    ``w_hi`` / ``w_lo``: the weight's pieces; ``backend``: ``(gemm, split)``; ``leading``: the
    backward from the leading pieces alone (``muse_spark_vision_bf16x1_backward``)."""

    @staticmethod
    def forward(ctx, x, weight, bias, w_hi, w_lo, backend, leading):
        gemm, split = backend
        x_pieces = split(_rows(x))
        out = _gemm3(gemm, x_pieces, (w_hi, w_lo), False, True)
        if bias is not None:
            out += bias
        # the pieces go with the saved tensors: a backward without retain_graph releases them,
        # where attributes of ctx would live as long as the graph does
        if leading:
            ctx.save_for_backward(weight, x_pieces[0], w_hi)
        else:
            ctx.save_for_backward(weight, x_pieces[0], x_pieces[1], w_hi, w_lo)
        ctx.backend = backend
        ctx.shape = x.shape
        ctx.leading = leading
        return out.view(*x.shape[:-1], out.shape[-1])

    @staticmethod
    def backward(ctx, grad):
        gemm, split = ctx.backend
        need_x, need_w, need_b = ctx.needs_input_grad[:3]
        g = _rows(grad if grad.dtype == torch.float32 else grad.float())
        dx = dw = db = None
        if ctx.leading:
            weight, x_hi, w_hi = ctx.saved_tensors
            f32 = torch.float32
            if need_x or need_w:
                g_hi = g.to(torch.bfloat16)
            if need_x:
                dx = gemm(g_hi, w_hi, f32, False, False, False, 0.0, None).view(ctx.shape)
            if need_w:
                main = _own_main_grad(weight)
                if main is not None:
                    gemm(g_hi, x_hi, f32, True, False, False, 1.0, main)
                    dw = _handed_over(weight)
                else:
                    dw = gemm(g_hi, x_hi, f32, True, False, False, 0.0, None)
        else:
            weight, x_hi, x_lo, w_hi, w_lo = ctx.saved_tensors
            x_pieces, w_pieces = (x_hi, x_lo), (w_hi, w_lo)
            if need_x or need_w:
                g_pieces = split(g)
            if need_x:
                dx = _gemm3(gemm, g_pieces, w_pieces, False, False).view(ctx.shape)
            if need_w:
                main = _own_main_grad(weight)
                if main is not None:
                    _gemm3(gemm, g_pieces, x_pieces, True, False, out=main)
                    dw = _handed_over(weight)
                else:
                    dw = _gemm3(gemm, g_pieces, x_pieces, True, False)
        if need_b:
            db = g.sum(0)
        return dx, dw, db, None, None, None, None


def bf16x3_linear(holder, input, weight, bias=None, **kwargs):
    """``F.linear(input, weight, bias)`` as :class:`_Bf16x3Linear`, or as :class:`_Fp32Linear`
    for an input too small to gain (``_MIN_WORK``) or a tensor too large for the split kernel;
    None where neither applies: operands that are not fp32 on a gfx1250 GPU, no Primus-Turbo,
    an FSDP2-sharded weight, a linear function that a patch replaced, or tensor-parallel work
    inside Megatron's linear (``kwargs``: the arguments Megatron's parallel linears pass to
    their GEMM). None never follows from the input's size: the caller's own linear, which leaves
    the weight gradient to autograd, must not take one micro-batch of a step while a function
    of this module takes another (see the module docstring). ``holder``: the module that keeps
    the weight's pieces; its ``config.vision_bf16x1_backward`` asks for the backward from the
    leading pieces alone. ``bias`` gets its gradient whether or not the weight is frozen."""
    if (
        input.dtype != torch.float32
        or weight.dtype != torch.float32
        or (bias is not None and bias.dtype != torch.float32)
        or input.device.type != _DEVICE
        or weight.device != input.device
        or (bias is not None and bias.device != input.device)
        or weight.dim() != 2
        or not weight.is_contiguous()
        or hasattr(weight, "device_mesh")
        or input.shape[-1] != weight.shape[1]
        or kwargs.get("allreduce_dgrad")
        or kwargs.get("sequence_parallel")
        or kwargs.get("grad_output_buffer") is not None
        or (kwargs.get("gtp_remat_size") or 1) > 1
    ):
        return None
    if bf16x3_unavailable_reason() is not None:
        return None
    rows = input.numel() // weight.shape[1]
    if (
        rows == 0
        or rows * weight.numel() < _MIN_WORK
        or max(input.numel(), weight.numel(), rows * weight.shape[0]) >= _MAX_NUMEL
    ):
        return _Fp32Linear.apply(input, weight, bias)
    w_hi, w_lo = _weight_pieces(holder, weight, _BACKEND[1])
    leading = bool(getattr(getattr(holder, "config", None), "vision_bf16x1_backward", False))
    return _Bf16x3Linear.apply(input, weight, bias, w_hi, w_lo, _BACKEND, leading)


class _Bf16x3Mixin:
    """Megatron's parallel linear with its GEMM as :func:`bf16x3_linear` where that applies;
    the tensor-parallel copies, gathers and reductions around the GEMM are Megatron's."""

    def _forward_impl(self, input, weight, *args, **kwargs):
        out = None
        if not args:
            bias = kwargs.get("bias")
            if bias is not None and bias.requires_grad and not weight.requires_grad:
                # Megatron's linear of a frozen weight gives the bias it is handed no gradient
                kwargs = {**kwargs, "bias": bias.detach()}
            out = bf16x3_linear(self, input, weight, **kwargs)
        if out is None:
            return super()._forward_impl(input, weight, *args, **kwargs)
        return out


class MuseSparkVisionColumnParallelLinear(_Bf16x3Mixin, ColumnParallelLinear):
    """``ColumnParallelLinear`` of the vision tower with ``muse_spark_vision_bf16x3_gemm``."""


class MuseSparkVisionRowParallelLinear(_Bf16x3Mixin, RowParallelLinear):
    """``RowParallelLinear`` of the vision tower with ``muse_spark_vision_bf16x3_gemm``."""
