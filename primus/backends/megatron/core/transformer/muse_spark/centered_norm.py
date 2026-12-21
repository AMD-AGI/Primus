###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Muse Spark centered RMSNorm ``norm(x) * (1 + w)`` on Primus's shared fused RMSNorm.

The eager form (``MuseSparkCenteredRMSNorm``, HF ``MuseSparkTextCenteredRMSNorm``)::

    out = round(x.float() * rsqrt(mean(x.float()**2) + eps) * gain)
    gain = (w + 1).float()                     # 1 + w formed in w's dtype (centered_gain)

``round`` is a cast to ``x.dtype``. The gain is HF's ``(1.0 + self.weight).float()``: in a
bf16 model the sum ``1 + w`` is rounded to bf16 before the fp32 multiply, as in HF and in
torchtitan's eager ``MuseSparkRMSNorm`` (``weight + gain_center``); forming it in fp32
instead would scale each channel by up to ~0.4 % differently from the reference, the same
for every token. The rest of the math is fp32 and the result is rounded once. That is the
shared ``fused_rms_norm`` (``v4_attention_kernels/_triton_common/rmsnorm.py``) with the
weight ``gain``, ``mid_cast=False`` and ``out_dtype=x.dtype``: its Triton forward /
backward on GPU, its eager reference elsewhere. Autograd carries ``d gain/dw = 1``, so
``w`` gets the shared kernel's weight gradient.

On GPU, when Primus-Turbo is installed, the norm runs on Primus-Turbo's ``rmsnorm`` with
the same fp32 gain (not its ``zero_centered`` mode, which forms ``1 + w`` in fp32): the same
math, rounded once to ``x.dtype``. Only builds that have the ``zero_centered`` argument
(Primus-Turbo 0.4 and later) are used: those are the builds tested with an fp32 gain and bf16
inputs; an older build takes the shared kernel. Its backward reduces the weight gradient in two stages
in a fixed order; the shared kernel's backward adds every row's weight gradient into the
same ``D`` floats with ``tl.atomic_add``, which serialises it (two orders of magnitude
slower at ``[4096, 8192]``) and changes the sum from run to run.

Deterministic mode, on the shared kernel: under ``torch.use_deterministic_algorithms``
(Megatron's ``--deterministic-mode``) :func:`weighted_rms_norm` runs it without a weight
(no atomics), in fp32, and multiplies by the weight in torch: the same forward math, a
deterministic gradient.
"""

from __future__ import annotations

import functools
import inspect

import torch

from primus.backends.megatron.core.transformer.v4_attention_kernels._triton_common.rmsnorm import (
    fused_rms_norm,
)

__all__ = ["centered_gain", "centered_rms_norm", "centered_rms_norm_reference", "weighted_rms_norm"]


@functools.lru_cache(maxsize=None)
def _turbo_rmsnorm():
    """Primus-Turbo's ``rmsnorm``, or None when it is not installed or predates ``zero_centered``.
    The norms do not use that mode (they pass HF's gain as ``gamma``); the argument marks the
    builds (0.4 and later) tested with an fp32 ``gamma`` and bf16 inputs."""
    try:
        from primus_turbo.pytorch.ops.normalization import rmsnorm
    except ImportError:
        return None
    return rmsnorm if "zero_centered" in inspect.signature(rmsnorm).parameters else None


def _turbo_rmsnorm_for(x, weight):
    """The Turbo ``rmsnorm`` when it takes this call (GPU tensors), else None."""
    if not (x.is_cuda and weight.is_cuda):
        return None
    return _turbo_rmsnorm()


def centered_gain(weight):
    """HF's gain ``(1.0 + w).float()``: ``1 + w`` in the weight's dtype (rounded to bf16 for a
    bf16 weight, as HF and torchtitan's eager path do; exact for an fp32 weight), then fp32.
    Computed eagerly and passed into the kernels and compiled regions as an fp32 tensor, so
    the bf16 rounding is never fused away."""
    return (weight + 1.0).float()


def weighted_rms_norm(x, weight32, eps):
    """``round(norm(x.float()) * weight32)`` with the shared fused RMSNorm (``weight32``: fp32).

    Primus-Turbo's ``rmsnorm`` when available (deterministic). Otherwise normally one fused
    kernel with the weight; under ``torch.use_deterministic_algorithms`` the kernel runs
    without the weight (its weight gradient is an atomic sum over rows) and the fp32 product
    is formed in torch, whose weight-gradient reduction is deterministic.
    """
    turbo = _turbo_rmsnorm_for(x, weight32)
    if turbo is not None:
        return turbo(x, weight32, eps=eps)
    if torch.are_deterministic_algorithms_enabled():
        normed = fused_rms_norm(x, None, eps=eps, mid_cast=False, out_dtype=torch.float32)
        return (normed * weight32).to(x.dtype)
    return fused_rms_norm(x, weight32, eps=eps, mid_cast=False, out_dtype=x.dtype)


def centered_rms_norm_reference(x, weight, eps):
    """The eager path: fp32 ``norm(x) * centered_gain(w)``, rounded once to ``x.dtype``."""
    xf = x.float()
    out = xf * torch.pow(xf.pow(2).mean(-1, keepdim=True) + eps, -0.5)
    return (out * centered_gain(weight)).type_as(x)


def centered_rms_norm(x, weight, eps, fused: bool = True):
    """``round(norm(x.float()) * centered_gain(w))`` over the last dim: Primus-Turbo's
    ``rmsnorm`` on GPU when installed, else the shared fused RMSNorm (Triton on GPU, its eager
    reference elsewhere), or the eager formula when ``fused`` is False."""
    if fused and x.numel():
        return weighted_rms_norm(x, centered_gain(weight), eps)
    return centered_rms_norm_reference(x, weight, eps)
