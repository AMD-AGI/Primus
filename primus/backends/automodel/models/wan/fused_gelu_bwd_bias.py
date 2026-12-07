###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Wan FFN-up: tanh-GELU backward and the up-projection's bias gradient in one pass
(``primus_perf.wan_fused_gelu_bwd_bias``).

WHY:
  Inductor runs the FFN-up backward as a GELU-backward kernel that writes grad_h and a separate column-sum pass over
  grad_h for the bias gradient (the linear's, or ``primus_automodel::kept_linear``'s backward), which reads grad_h again.
  Primus-Turbo's ``gelu_tanh_backward_bias(grad, h) -> (grad_h, grad_bias)`` does both in one pass.

WHAT (no diffusers fork, no kernel in Primus):
  Wraps ``diffusers.models.activations.GELU.forward`` for ``approximate="tanh"`` modules with a plain bf16 ``nn.Linear``
  projection that has a bias. The projection runs with ``bias.detach()`` (through ``primus_automodel::kept_linear`` when the
  linear is routed, so selective checkpointing still keeps its output), and the GELU is a small autograd function that
  takes the bias as a second input: its backward calls the Turbo op and returns ``grad_bias`` as the bias's gradient. The
  bias therefore receives exactly the gradient it would have received from the linear (the column sums of grad_h), once.
  Anything else (no bias, another dtype, ``approximate="none"``, a swapped linear, a projection with forward hooks or
  DTensor weights as under tensor parallelism, a forward replaced by something other than ``kept_linear``) keeps the
  stock forward, since the wrapper calls the linear on ``proj.weight`` itself and would bypass hooks.

  Declines with a warning when the installed Primus-Turbo has no ``gelu_tanh_backward_bias``, or when
  ``GELU.forward`` is not the diffusers code this re-implements (another release, or another patch wrapped it).

Settings (module config, ``primus_perf:`` section):
  wan_fused_gelu_bwd_bias: false   enable the wrapper (default off)
"""
from __future__ import annotations

import logging

from primus.backends.automodel import options
from primus.backends.automodel.models.flux import pinned_source
from primus.backends.automodel.turbo_ops import turbo_ops

logger = logging.getLogger(__name__)

_LOG_PREFIX = "[PrimusWan-FusedGeluBwdBias]"
_TURBO_TAG = "PrimusWan-FusedGeluBwdBias"
_MARKER = "_primus_fused_gelu_bwd_bias"
# ``pinned_source.digest`` of the diffusers ``GELU.forward`` this re-implements
GELU_FORWARD_DIGEST = "07f1ace97bbeb237f9347ced72bf8913564e21854df1464e77693b16898a1b38"

# the Turbo op, set by install(); replaceable in CPU tests
_gelu_bwd_bias = None


def is_enabled() -> bool:
    return options.flag("primus_perf.wan_fused_gelu_bwd_bias")


def _make_function():
    import torch
    import torch.nn.functional as F

    class GeluTanhBiasCarry(torch.autograd.Function):
        """``gelu_tanh(h)``; ``bias`` is only a carrier for the up-projection's bias gradient."""

        @staticmethod
        def forward(ctx, h, bias):
            ctx.save_for_backward(h)
            ctx.bias_dtype = bias.dtype
            return F.gelu(h, approximate="tanh")

        @staticmethod
        def backward(ctx, grad):
            (h,) = ctx.saved_tensors
            n = h.shape[-1]
            grad_h, grad_bias = _gelu_bwd_bias(grad.reshape(-1, n), h.reshape(-1, n))
            return grad_h.reshape(h.shape), grad_bias.to(ctx.bias_dtype)

    return GeluTanhBiasCarry


def _eligible(module, x, kept_forward) -> bool:
    import torch

    from primus.backends.automodel.models.wan.ffn_down_fused import (
        has_hooks,
        is_dtensor,
    )

    proj = getattr(module, "proj", None)
    if type(proj) is not torch.nn.Linear:
        return False
    own_forward = vars(proj).get("forward")
    return (
        getattr(module, "approximate", None) == "tanh"
        and proj.bias is not None
        and proj.bias.requires_grad
        and x.dtype == torch.bfloat16
        and proj.weight.dtype == x.dtype
        and x.is_cuda
        and not is_dtensor(proj.weight)
        and not has_hooks(
            proj
        )  # forward and backward hooks: the wrapper calls the linear on proj.weight itself
        and (own_forward is None or getattr(own_forward, "__func__", None) is kept_forward)
    )


def install() -> bool:
    """Wrap ``diffusers.models.activations.GELU.forward``. Idempotent; False when already installed or declined."""
    global _gelu_bwd_bias
    import torch
    import torch.nn.functional as F
    from diffusers.models import activations

    from primus.backends.automodel.models.wan import kept_linear

    original = activations.GELU.forward
    if getattr(original, _MARKER, False):
        return False
    ops = turbo_ops(_TURBO_TAG, "gelu_tanh_backward_bias")
    if ops is None:
        return False
    if pinned_source.digest(original) != GELU_FORWARD_DIGEST:
        logger.warning(
            "%s GELU.forward is not the diffusers code this re-implements (another release, or another patch "
            "wrapped it); the stock forward is kept.",
            _LOG_PREFIX,
        )
        return False
    if _gelu_bwd_bias is None:
        _gelu_bwd_bias = ops.gelu_tanh_backward_bias
    carry = _make_function()
    kept_forward = kept_linear._kept_forward

    def forward(self, hidden_states):
        # the option is read per call, so a later job in the same process that turns it off gets the stock forward
        if not (is_enabled() and _eligible(self, hidden_states, kept_forward)):
            return original(self, hidden_states)
        proj = self.proj
        bias = proj.bias.detach()
        if vars(proj).get("forward") is not None:  # _eligible: kept_linear.route's forward, so keep the op
            h = torch.ops.primus_automodel.kept_linear(hidden_states, proj.weight, bias)
        else:
            h = F.linear(hidden_states, proj.weight, bias)
        return carry.apply(h, proj.bias)

    setattr(forward, _MARKER, True)
    activations.GELU.forward = forward
    logger.info("%s FFN-up tanh-GELU backward and bias gradient run as one Turbo pass", _LOG_PREFIX)
    return True
