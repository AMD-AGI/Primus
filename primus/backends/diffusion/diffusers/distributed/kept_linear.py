###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The linear whose output selective AC keeps by op identity: ``primus_diffusion::kept_linear``.

The op, its fake, its backward and the autocast cast are copied from ``primus/backends/automodel/models/wan/kept_linear.py``
so that this backend does not import that package (importing it registers the AutoModel adapter). The op is registered
under this backend's own namespace, so the two backends load in one process without registering the same name twice;
the AutoModel file is unchanged. Only the op is copied: which linears are routed through it is
:func:`~primus.backends.diffusion.diffusers.distributed.selective_ac.route_linears`.

WHY: the checkpoint policy cannot keep a GEMM that Inductor compiled: the compiled block calls it as an ``out=`` extern
kernel, and selective checkpointing hands back the kept tensor without writing the caller's buffer. A routed linear calls
this functional custom op, which the compiled block reaches through the dispatcher, like the attention op, and the
policy keeps its output. The op runs ``F.linear`` and its backward is the linear's. In an autocast region the routed
linear casts its inputs to the region's dtype first, as ``nn.Linear`` does (:func:`_autocast`), so the op saves tensors
of the dtype its backward computes in.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

#: the op as the checkpoint policy names it (``resolve_ops`` finds the overloads)
KEPT_LINEAR_OPS = ("primus_diffusion.kept_linear.default",)


def _linear(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]) -> torch.Tensor:
    return F.linear(x, weight, bias)


@torch.library.custom_op("primus_diffusion::kept_linear", mutates_args=())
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
