###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Wan linears whose outputs full AC keeps (``primus_wan.ac_keep_ffn_up``, ``primus_wan.ac_keep_qkv``).

WHY:
  With ``primus_wan.ac_keep_self_attention`` the recompute of a checkpointed Wan
  block no longer runs the attention forward, and the largest GEMMs left in it
  are the FFN up-projection (``ffn.net[0].proj``, dim -> ffn_dim) and, for the
  small models, the fused self-attention QKV (``attn1.to_qkv``). Keeping their
  outputs removes those GEMMs from the recompute, for one bf16 output per
  block each (tokens x out_features x 2 bytes).

  The checkpoint policy cannot keep a GEMM that Inductor compiled: the compiled
  block calls it as an ``out=`` extern kernel, and selective checkpointing hands
  back the kept tensor without writing the caller's buffer. So the chosen
  linears call ``primus_automodel::kept_linear``, a functional custom op that the
  compiled block calls through the dispatcher, like the attention op, and the
  policy keeps its output. The op runs ``F.linear`` and its backward is the
  linear's.

FP8:
  A traceable FP8 linear (``primus_turbo.fp8_linear_impl: traceable``) is routed through
  ``primus_automodel::kept_fp8_linear`` instead: the same tensorwise quantize and FP8 GEMM, as one op
  whose output the policy keeps. Its backward quantizes the input and the weight again (the recompute
  no longer does) and runs the linear's two FP8 gradient GEMMs, so the recompute loses the forward GEMM
  and the gradients are computed from the same FP8 operands. The op adds the bias too, in the input's
  dtype as the unrouted linear does, so that its kept output is the linear's output (see ``REUSE_SAFE_OPS``);
  Primus-Turbo's FP8 GEMM takes no bias, so that is one elementwise pass, and the backward reduces the
  bias gradient itself.

  With delayed scaling (``primus_turbo.fp8_linear_delayed_scaling``) the linear goes through
  ``primus_automodel::kept_fp8_linear_delayed`` on scaled forwards: it casts with the stored scales, and the
  backward does the same for the operands it quantizes again (the gradient follows
  ``fp8_linear_delayed_gradient_scale``), so it computes what the unrouted linear does. A refresh forward
  (the first forwards, then every n-th) runs the unrouted linear, which measures and stores the scales; it is
  not kept, so the recompute runs it again, as without the keep. Eval-mode forwards use the dynamic op, as
  the unrouted linear does. The op's forward casts are opaque to the compiler, so
  ``fp8_linear_inductor_cast`` and the deduplication of shared input scales apply only to the casts in its
  backward; the forward casts run Primus-Turbo's scaled cast, which gives the same bytes.

  The FP8 ops take no autocast rule, like the unrouted FP8 linear: they quantize both operands and return
  the input's dtype.

Other linears (``Float8Linear``, MXFP4) are left as they are. In an autocast region a routed plain linear casts its
inputs to the region's dtype first, as ``nn.Linear`` does, so the op saves tensors of the dtype its backward computes
in.
"""
from __future__ import annotations

import functools
import logging
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

KEPT_LINEAR_OPS = (
    "primus_automodel::kept_linear.default",
    "primus_automodel::kept_fp8_linear.default",
    "primus_automodel::kept_fp8_linear_delayed.default",
)
# Kept ops that are safe from Inductor's buffer reuse in a compiled Wan block (see ``apply_keeping_self_attention``),
# one ``namespace::name`` per op. Each adds its bias inside the op and returns only the linear's output, which in a
# Wan block feeds ops whose backward saves it: the FFN activation, and for the fused QKV the QK RMSNorm and the
# attention. The delayed-scaling op runs only scaled forwards and returns no scales (a refresh forward is not kept).
# Checked on GPU on Wan blocks with Inductor's reuse on, narrow and at a Wan model's width, including that the output
# leaves the compiled forward (``test_keep_policy_inductor_reuse.py``, the FP8 ops across refresh and scaled steps).
# The declaration holds for Wan blocks only and is the caller's to make: nothing checks the block type, so a caller
# wrapping other blocks must not pass it, or those blocks compile with the reuse on. A kept op not declared safe
# compiles its blocks with the reuse off. The Wan parallelizer passes only the ops the routed linears call
# (``routed_ops``).
REUSE_SAFE_OPS = (
    "primus_automodel::kept_linear",
    "primus_automodel::kept_fp8_linear",
    "primus_automodel::kept_fp8_linear_delayed",
)


def _linear(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]) -> torch.Tensor:
    return F.linear(x, weight, bias)


@torch.library.custom_op("primus_automodel::kept_linear", mutates_args=())
def kept_linear(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]) -> torch.Tensor:
    return _linear(x, weight, bias)


@kept_linear.register_fake
def _kept_linear_fake(x, weight, bias):
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


def _setup_context(ctx, inputs, output):
    x, weight, bias = inputs
    ctx.save_for_backward(x, weight)
    # The bias gradient is produced only when the bias asks for one: a caller that passes a detached bias and takes
    # its gradient elsewhere (a fused op's backward) must not pay a column-sum pass over the output gradient.
    ctx.has_bias = bias is not None and bias.requires_grad


def _backward(ctx, grad):
    x, weight = ctx.saved_tensors
    need_x, need_weight, need_bias = ctx.needs_input_grad
    grad_2d = grad.reshape(-1, grad.shape[-1])
    grad_x = grad @ weight if need_x else None
    grad_weight = grad_2d.t() @ x.reshape(-1, x.shape[-1]) if need_weight else None
    grad_bias = grad_2d.sum(0) if ctx.has_bias and need_bias else None
    return grad_x, grad_weight, grad_bias


kept_linear.register_autograd(_backward, setup_context=_setup_context)


def _autocast(x, weight, bias):
    """Inputs as ``nn.Linear`` sees them in an autocast region: cast to the region's dtype, so the op computes and
    saves tensors in that dtype and its backward matches."""
    device_type = x.device.type
    if not torch.is_autocast_enabled(device_type):
        return x, weight, bias
    dtype = torch.get_autocast_dtype(device_type)
    return x.to(dtype), weight.to(dtype), None if bias is None else bias.to(dtype)


def _kept_forward(self, x):
    return torch.ops.primus_automodel.kept_linear(*_autocast(x, self.weight, self.bias))


def _quantize(t, fp8_dtype, scale=None, inductor_cast=False):
    """Tensorwise FP8 cast of ``t`` as a 2D operand: dynamic without ``scale``, else with the stored scale."""
    from primus.backends.automodel.quantization._fp8_linear_traceable import (
        cast_scaled,
        quantize,
    )

    t_2d = t.reshape(-1, t.shape[-1])
    if scale is None:
        return quantize(t_2d, fp8_dtype)
    return cast_scaled(t_2d, fp8_dtype, scale, inductor_cast)


def _fp8_gemm(x_fp8, x_scale_inv, w_fp8, w_scale_inv, out_dtype, granularity, backend):
    from primus_turbo.pytorch.kernels.gemm.gemm_fp8_impl import gemm_fp8_impl

    return gemm_fp8_impl(
        x_fp8,
        x_scale_inv,
        False,
        w_fp8,
        w_scale_inv,
        True,
        out_dtype,
        False,
        granularity=granularity,
        default_backend=backend,
    )


def _fp8_gradients(ctx, x, weight, g_fp8, g_scale_inv, scale_x=None, scale_w=None, inductor_cast=False):
    """The linear's input and weight gradients (dgrad NN or NT, wgrad TN), each only if autograd needs it.

    The input and weight are quantized again here, dynamically or with ``scale_x`` / ``scale_w``: the kept
    forward did not run in the recompute.
    """
    from primus_turbo.pytorch.kernels.gemm.gemm_fp8_impl import gemm_fp8_impl

    fwd_dtype, _, granularity, backend, dgrad_nt = ctx.fp8[:5]
    need_x, need_weight = ctx.needs_input_grad[:2]
    opts = dict(granularity=granularity, default_backend=backend)
    grad_x = grad_w = None
    if need_x:
        w_fp8, w_scale_inv = _quantize(weight, fwd_dtype, scale_w, inductor_cast)
        if dgrad_nt:
            w_t = w_fp8.t().contiguous()
            grad_x = gemm_fp8_impl(g_fp8, g_scale_inv, False, w_t, w_scale_inv, True, x.dtype, False, **opts)
        else:
            grad_x = gemm_fp8_impl(
                g_fp8, g_scale_inv, False, w_fp8, w_scale_inv, False, x.dtype, False, **opts
            )
        grad_x = grad_x.reshape(x.shape)
    if need_weight:
        x_fp8, x_scale_inv = _quantize(x, fwd_dtype, scale_x, inductor_cast)
        grad_w = gemm_fp8_impl(g_fp8, g_scale_inv, True, x_fp8, x_scale_inv, False, x.dtype, False, **opts)
    return grad_x, grad_w


def _bias_grad(ctx, grad, bias_index):
    """The bias gradient, reduced as autograd reduces a broadcast ``out + bias`` (the unrouted linear's)."""
    if not (ctx.has_bias and ctx.needs_input_grad[bias_index]):
        return None
    return grad.sum_to_size(ctx.bias_shape)


@torch.library.custom_op("primus_automodel::kept_fp8_linear", mutates_args=())
def kept_fp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    fwd_dtype: torch.dtype,
    bwd_dtype: torch.dtype,
    granularity: int,
    backend: int,
    dgrad_nt: bool,
) -> torch.Tensor:
    """``x @ weight^T + bias`` as ``TraceableFloat8Linear`` computes it with dynamic scales.

    The bias is added here, in the input's dtype as the unrouted linear adds it, so that the kept output is the
    linear's output: in a Wan block that is the input of ops whose backward saves it (see ``REUSE_SAFE_OPS``).
    """
    x_fp8, x_scale_inv = _quantize(x, fwd_dtype)
    w_fp8, w_scale_inv = _quantize(weight, fwd_dtype)
    out = _fp8_gemm(x_fp8, x_scale_inv, w_fp8, w_scale_inv, x.dtype, granularity, backend)
    out = out.reshape(*x.shape[:-1], out.shape[-1])
    return out if bias is None else out + bias


@kept_fp8_linear.register_fake
def _kept_fp8_linear_fake(x, weight, bias, fwd_dtype, bwd_dtype, granularity, backend, dgrad_nt):
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


def _fp8_setup_context(ctx, inputs, output):
    x, weight, bias = inputs[:3]
    ctx.save_for_backward(x, weight)
    ctx.has_bias = bias is not None
    ctx.bias_shape = None if bias is None else bias.shape
    ctx.fp8 = inputs[3:]


def _fp8_backward(ctx, grad):
    """The linear's FP8 backward with dynamic scales."""
    x, weight = ctx.saved_tensors
    bwd_dtype = ctx.fp8[1]
    g_fp8, g_scale_inv = _quantize(grad, bwd_dtype)
    grad_x, grad_w = _fp8_gradients(ctx, x, weight, g_fp8, g_scale_inv)
    return grad_x, grad_w, _bias_grad(ctx, grad, 2), None, None, None, None, None


kept_fp8_linear.register_autograd(_fp8_backward, setup_context=_fp8_setup_context)


def _kept_fp8_forward(self, x):
    return torch.ops.primus_automodel.kept_fp8_linear(
        x,
        self.weight,
        self.bias,
        self._fwd_dtype,
        self._bwd_dtype,
        self._granularity,
        self._backend,
        self.dgrad_nt,
    )


@torch.library.custom_op("primus_automodel::kept_fp8_linear_delayed", mutates_args=())
def kept_fp8_linear_delayed(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    scale_x: torch.Tensor,
    scale_w: torch.Tensor,
    scale_g: torch.Tensor,
    fwd_dtype: torch.dtype,
    bwd_dtype: torch.dtype,
    granularity: int,
    backend: int,
    dgrad_nt: bool,
    flags: int,
) -> torch.Tensor:
    """``kept_fp8_linear`` for a scaled (not refresh) forward with delayed scaling: casts with the stored scales.

    A refresh forward does not come here (see ``_kept_fp8_delayed_forward``): it measures the scales for the module
    to store, and a scale returned only for that store would be an output that neither the block's backward saves
    nor the block returns, which Inductor may overwrite while the keep policy holds it.
    """
    # Turbo's scaled cast, not the plain-op one: this body runs eagerly, where the plain ops would be
    # several passes.
    x_fp8, x_scale_inv = _quantize(x, fwd_dtype, scale_x)
    w_fp8, w_scale_inv = _quantize(weight, fwd_dtype, scale_w)
    out = _fp8_gemm(x_fp8, x_scale_inv, w_fp8, w_scale_inv, x.dtype, granularity, backend)
    out = out.reshape(*x.shape[:-1], out.shape[-1])
    return out if bias is None else out + bias


@kept_fp8_linear_delayed.register_fake
def _kept_fp8_linear_delayed_fake(
    x, weight, bias, scale_x, scale_w, scale_g, fwd_dtype, bwd_dtype, granularity, backend, dgrad_nt, flags
):
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


def _fp8_delayed_setup_context(ctx, inputs, output):
    x, weight, bias, scale_x, scale_w, scale_g = inputs[:6]
    ctx.save_for_backward(x, weight, scale_g, scale_x, scale_w)
    ctx.has_bias = bias is not None
    ctx.bias_shape = None if bias is None else bias.shape
    ctx.fp8 = inputs[6:]


def _fp8_delayed_backward(ctx, grad):
    from primus.backends.automodel.quantization._fp8_linear_traceable import (
        FLAG_DYNAMIC_GRADIENT,
        FLAG_INDUCTOR_CAST,
    )

    bwd_dtype, flags = ctx.fp8[1], ctx.fp8[5]
    inductor_cast = bool(flags & FLAG_INDUCTOR_CAST)
    x, weight, scale_g, scale_x, scale_w = ctx.saved_tensors
    if flags & FLAG_DYNAMIC_GRADIENT:
        g_fp8, g_scale_inv = _quantize(grad, bwd_dtype)
    else:
        g_fp8, g_scale_inv = _quantize(grad, bwd_dtype, scale_g, inductor_cast)
    grad_x, grad_w = _fp8_gradients(ctx, x, weight, g_fp8, g_scale_inv, scale_x, scale_w, inductor_cast)
    return (grad_x, grad_w, _bias_grad(ctx, grad, 2)) + (None,) * 9


kept_fp8_linear_delayed.register_autograd(_fp8_delayed_backward, setup_context=_fp8_delayed_setup_context)


def _kept_fp8_delayed_forward(self, x):
    if not self.training:
        return torch.ops.primus_automodel.kept_fp8_linear(
            x,
            self.weight,
            self.bias,
            self._fwd_dtype,
            self._bwd_dtype,
            self._granularity,
            self._backend,
            self.dgrad_nt,
        )
    from primus.backends.automodel.quantization import _fp8_delayed_scaling

    if _fp8_delayed_scaling.DELAYED_SCALE_STATE["refresh"]:
        # The unrouted linear: it stores the scales it measures, and the recompute runs it again.
        return type(self).forward(self, x)
    return torch.ops.primus_automodel.kept_fp8_linear_delayed(
        x,
        self.weight,
        self.bias,
        self._fp8_scale_x,
        self._fp8_scale_w,
        self._fp8_scale_g,
        self._fwd_dtype,
        self._bwd_dtype,
        self._granularity,
        self._backend,
        self.dgrad_nt,
        self._flags,
    )


def route(linear: torch.nn.Module) -> bool:
    """Make a plain ``nn.Linear`` call ``primus_automodel::kept_linear`` and a ``TraceableFloat8Linear``
    call ``primus_automodel::kept_fp8_linear`` (``kept_fp8_linear_delayed`` with delayed scaling); False
    for anything else.
    """
    # A partial, not a bound method: a bound method pickles as an attribute lookup by name, which fails on load.
    if type(linear) is torch.nn.Linear:
        linear.forward = functools.partial(_kept_forward, linear)
        return True
    from primus.backends.automodel.quantization._fp8_linear_traceable import (
        TraceableFloat8Linear,
    )

    if type(linear) is TraceableFloat8Linear:
        forward = _kept_fp8_delayed_forward if linear.delayed_scaling else _kept_fp8_forward
        linear.forward = functools.partial(forward, linear)
        return True
    return False


# The kept ops each routed forward calls (a delayed-scaling linear's eval forwards call the dynamic op).
_OPS_OF_FORWARD = {
    _kept_forward: ("primus_automodel::kept_linear.default",),
    _kept_fp8_forward: ("primus_automodel::kept_fp8_linear.default",),
    _kept_fp8_delayed_forward: (
        "primus_automodel::kept_fp8_linear_delayed.default",
        "primus_automodel::kept_fp8_linear.default",
    ),
}


def routed_ops(model) -> Tuple[str, ...]:
    """The kept ops the linears ``install`` routed in ``model.blocks`` call, in ``KEPT_LINEAR_OPS`` order: what to
    pass to the keep policy, so that an op no linear calls (an FP8 op in a BF16 run) does not make the blocks
    compile keep-safe."""
    used = set()
    for block in getattr(model, "blocks", ()):
        for module in block.modules():
            forward = getattr(module, "forward", None)
            used.update(_OPS_OF_FORWARD.get(getattr(forward, "func", None), ()))
    return tuple(op for op in KEPT_LINEAR_OPS if op in used)


def install(model, *, ffn_up: bool, qkv: bool, log_prefix: str) -> int:
    """Route the chosen linears of every block in ``model.blocks``; returns how many were routed."""
    routed = skipped = 0
    for block in getattr(model, "blocks", ()):
        chosen = []
        if ffn_up:
            chosen.append(block.ffn.net[0].proj)
        if qkv:
            to_qkv = getattr(block.attn1, "to_qkv", None)
            if to_qkv is None:
                skipped += 1
            else:
                chosen.append(to_qkv)
        for linear in chosen:
            if route(linear):
                routed += 1
            else:
                skipped += 1
    logger.info(
        "%s routed %d Wan linears through primus_automodel::kept_linear / kept_fp8_linear "
        "(ffn_up=%s, qkv=%s); %d left as they are (neither a plain nn.Linear nor a traceable FP8 linear, "
        "or no fused to_qkv)",
        log_prefix,
        routed,
        ffn_up,
        qkv,
        skipped,
    )
    return routed
