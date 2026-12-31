###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The Muse Spark norm weights and residual gates: their gradients added into ``main_grad`` by the
backward kernels that compute them (``muse_spark_norm_wgrad_accum``).

Megatron's DDP backward hook adds every parameter's gradient into its ``main_grad`` with one
``add_``. A norm weight or a residual gate has a few thousand elements, so that is one kernel
launch for a few KB of work, per parameter and micro-batch, after the backward kernel that
reduced the gradient over the rows. With the switch on, that reduction ends with
``main_grad += round(dw)`` itself (``round``: to the parameter's dtype, as the ``param.grad``
that Megatron would add), in:

* the Triton ``post_expert_norm`` backward (``post_expert_norm.py``): the per-expert post norm and
  the input-scaled post-MoE norm on the fused path;
* the ``torch.compile`` regions (``muse_spark_compile_norms``) of the centered norms and of the
  gated residuals (``compiled_norms.py``): their backward is written out and compiled on its own,
  so Inductor's weight-gradient reduction kernel performs the add. On gfx950 and gfx1250, with a Primus-Turbo
  that has them, the backward runs as Primus-Turbo's FlyDSL kernels of the same math instead
  (``primus_turbo.flydsl.normalization.muse_norm_bwd_kernel``: one pass over the rows, their
  weight-gradient partials reduced and added by a second launch); other shapes stay compiled.
  Their forwards run, on gfx1250, as Primus's Triton kernels of the same formulas (``norm_fwd_kernels.py``: one pass
  over each row) where those take the rows, else as the compiled forward.

The parameter then gets an uninitialized gradient with ``grad_added_to_main_grad`` set, which
Megatron's hook drops unread (it still fires, so the bucket bookkeeping and
``register_grad_ready`` are unchanged), as Primus-Turbo's fused-wgrad GEMMs do. It is allocated
without a kernel and referenced by autograd only, so ``AccumulateGrad`` keeps it without a copy.

The weight-gradient reductions run in a fixed order but not in the order of the paths they
replace (a ``torch.sum`` over per-program partials, AOTAutograd's backward graph), so the
gradients differ from those paths in the last bits; they are deterministic. A parameter
without a usable ``main_grad`` (no Megatron DDP, FSDP2, CPU) takes the paths above unchanged.
"""

import torch

from primus.backends.megatron.core.transformer.muse_spark.centered_norm import (
    centered_gain,
)
from primus.backends.megatron.core.transformer.muse_spark.compiled_norms import (
    centered_norm_bwd_accum_math,
    centered_norm_math,
    compiled,
    gated_residual_bwd_accum_math,
    gated_residual_math,
)

__all__ = ["accum_target", "hand_over", "centered_norm_accum", "gated_residual_accum"]

_FLYDSL_BWD = []
_FWD_KERNELS = []


def _fwd_kernels(x):
    """Primus's Triton forwards of these regions (``norm_fwd_kernels``) when they take ``x`` (gfx1250, bf16, a
    power-of-two width), else None (the compiled forward runs)."""
    if not _FWD_KERNELS:
        try:
            from primus.backends.megatron.core.transformer.muse_spark import (
                norm_fwd_kernels as kernels,
            )
        except ImportError:
            kernels = None
        _FWD_KERNELS.append(kernels)
    kernels = _FWD_KERNELS[0]
    return kernels if kernels is not None and kernels.takes(x) else None


def _flydsl_bwd(x):
    """Primus-Turbo's FlyDSL backward kernels of these regions when they take ``x`` (gfx950 or gfx1250, a supported
    shape), else None (the compiled backward runs)."""
    if not _FLYDSL_BWD:
        kernels = None
        try:
            from primus.core.utils.gpu_arch import is_gfx950, is_gfx1250

            if is_gfx950() or is_gfx1250():
                from primus_turbo.flydsl.normalization import (
                    muse_norm_bwd_kernel as kernels,
                )
            if is_gfx950() and not hasattr(kernels, "is_gfx950"):
                kernels = None  # a Primus-Turbo whose kernels are gfx1250's only
        except ImportError:
            kernels = None
        _FLYDSL_BWD.append(kernels)
    kernels = _FLYDSL_BWD[0]
    return kernels if kernels is not None and kernels.muse_norm_bwd_supported(x) else None


def accum_target(param):
    """``param.main_grad`` when the backward may add ``param``'s gradient into it, else None: a
    contiguous FP32 / BF16 buffer of the parameter's shape on its GPU, with Megatron's
    ``grad_added_to_main_grad`` flag present."""
    if param is None or not param.requires_grad:
        return None
    main = getattr(param, "main_grad", None)
    if (
        main is None
        or not hasattr(param, "grad_added_to_main_grad")
        or not main.is_cuda
        or main.device != param.device
        or main.dtype not in (torch.float32, torch.bfloat16)
        or main.shape != param.shape
        or not main.is_contiguous()
    ):
        return None
    return main


def _target_now(param):
    main = accum_target(param)
    if main is None:
        raise RuntimeError(
            "muse_spark_norm_wgrad_accum: a parameter's main_grad went away between the forward and the backward"
        )
    return main


def hand_over(param):
    """The gradient autograd gives ``param`` once its real gradient is in ``main_grad``."""
    param.grad_added_to_main_grad = True
    return torch.empty_like(param)


class _CenteredNormAccum(torch.autograd.Function):
    """``compiled(centered_norm_math)`` forward (Primus's Triton forward on gfx1250); the written-out backward,
    compiled (Primus-Turbo's FlyDSL backward on gfx950 and gfx1250), adds dw into the weight's ``main_grad``.
    """

    @staticmethod
    def forward(ctx, x, weight, eps):
        ctx.eps = eps
        kernels = _fwd_kernels(x)
        if kernels is not None and weight.shape == x.shape[-1:]:
            out, gain = kernels.centered_norm_fwd(x, weight, eps)
        else:
            # HF's gain, rounded in the weight's dtype outside the compiled region
            gain = centered_gain(weight)
            out = compiled(centered_norm_math)(x, gain, eps)
        ctx.save_for_backward(x, weight, gain)
        return out

    @staticmethod
    def backward(ctx, g):
        x, weight, gain = ctx.saved_tensors
        kernels = _flydsl_bwd(x)
        if kernels is not None and g.shape == x.shape:
            dx = kernels.muse_centered_norm_bwd_accum(x, gain, g, ctx.eps, _target_now(weight), weight.dtype)
        else:
            dx = compiled(centered_norm_bwd_accum_math)(
                x, gain, g, ctx.eps, _target_now(weight), weight.dtype
            )
        return dx, hand_over(weight), None


class _GatedResidualAccum(torch.autograd.Function):
    """``compiled(gated_residual_math)`` forward (Primus's Triton forward on gfx1250); the written-out backward,
    compiled (Primus-Turbo's FlyDSL backward on gfx950 and gfx1250), adds the gate's and the post-norm weight's gradients into
    their ``main_grad``."""

    @staticmethod
    def forward(ctx, branch, residual, gate, post_weight, temperature, eps):
        ctx.temperature, ctx.eps = temperature, eps
        kernels = _fwd_kernels(branch)
        if (
            kernels is not None
            and residual.shape == branch.shape
            and residual.dtype == branch.dtype
            and gate.shape == branch.shape[-1:]
            and (post_weight is None or post_weight.shape == gate.shape)
        ):
            out, post_gain = kernels.gated_residual_fwd(branch, residual, gate, post_weight, temperature, eps)
        else:
            post_gain = None if post_weight is None else centered_gain(post_weight)
            out = compiled(gated_residual_math)(branch, residual, gate, post_gain, temperature, eps)
        ctx.save_for_backward(branch, residual, gate, post_weight, post_gain)
        return out

    @staticmethod
    def backward(ctx, g):
        branch, residual, gate, post_weight, post_gain = ctx.saved_tensors
        post_main = None if post_weight is None else _target_now(post_weight)
        kernels = _flydsl_bwd(branch)
        bwd = (
            kernels.muse_gated_residual_bwd_accum
            if kernels is not None and residual.shape == branch.shape == g.shape
            else compiled(gated_residual_bwd_accum_math)
        )
        d_branch, d_residual = bwd(
            branch,
            residual,
            gate,
            post_gain,
            g,
            ctx.temperature,
            ctx.eps,
            _target_now(gate),
            post_main,
            None if post_weight is None else post_weight.dtype,
        )
        d_post = None if post_weight is None else hand_over(post_weight)
        return d_branch, d_residual, hand_over(gate), d_post, None, None


def centered_norm_accum(x, weight, eps):
    """``compiled(centered_norm_math)(x, centered_gain(weight), eps)``, its weight gradient added into
    ``weight.main_grad``; None when that buffer is not usable (the caller runs its own path)."""
    if not (x.is_cuda and torch.is_grad_enabled() and accum_target(weight) is not None):
        return None
    return _CenteredNormAccum.apply(x, weight, eps)


def gated_residual_accum(branch, residual, gate, post_weight, temperature, eps):
    """``compiled(gated_residual_math)(...)``, the gate's and the post-norm weight's gradients added
    into their ``main_grad``; None when one of those buffers is not usable (the caller runs its own path)."""
    if not (branch.is_cuda and torch.is_grad_enabled() and accum_target(gate) is not None):
        return None
    if post_weight is not None and accum_target(post_weight) is None:
        return None
    return _GatedResidualAccum.apply(branch, residual, gate, post_weight, temperature, eps)
