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

Plain ``nn.Linear`` modules only; FP8 / MXFP4 linear swaps are left as they are. In an autocast region the routed
linear casts its inputs to the region's dtype first, as ``nn.Linear`` does, so the op saves tensors of the dtype its
backward computes in.
"""
from __future__ import annotations

import functools
import logging
from typing import Optional

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

KEPT_LINEAR_OPS = ("primus_automodel::kept_linear.default",)
# Kept ops that are safe from Inductor's buffer reuse in a compiled Wan block (see ``apply_keeping_self_attention``),
# one ``namespace::name`` per op. The linear adds its bias inside the op, and in a Wan block its output feeds ops
# whose backward saves it: the FFN activation, and for the fused QKV the QK RMSNorm and the attention. Checked on GPU
# on Wan blocks with Inductor's reuse on, narrow and at a Wan model's width, including that the output leaves the
# compiled forward (``test_keep_policy_inductor_reuse.py``). The declaration holds for Wan blocks only and is the
# caller's to make: nothing checks the block type, so a caller wrapping other blocks must not pass it, or those blocks
# compile with the reuse on. A kept op not declared safe compiles its blocks with the reuse off, and so does every kept op
# of a model that trains only partly (LoRA or frozen weights), where a block's backward may not save the output.
REUSE_SAFE_OPS = ("primus_automodel::kept_linear",)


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


def route(linear: torch.nn.Module) -> bool:
    """Make a plain ``nn.Linear`` call ``primus_automodel::kept_linear``; False for anything else."""
    if type(linear) is not torch.nn.Linear:
        return False
    # A partial, not a bound method: a bound method pickles as an attribute lookup by name, which fails on load.
    linear.forward = functools.partial(_kept_forward, linear)
    return True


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
        "%s routed %d Wan linears through primus_automodel::kept_linear (ffn_up=%s, qkv=%s); %d left as they are "
        "(not a plain nn.Linear, or no fused to_qkv)",
        log_prefix,
        routed,
        ffn_up,
        qkv,
        skipped,
    )
    return routed
