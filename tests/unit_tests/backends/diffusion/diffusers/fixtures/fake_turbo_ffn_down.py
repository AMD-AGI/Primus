###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""A CPU ``torch.library`` stand-in for Primus-Turbo's ``primus_turbo::ffn_down_gated_residual`` (Turbo >= v0.8.0), so the
``primus_diffusion_wan.ffn_down_fused`` tests run in CI on an image whose Turbo does not register the op.

The real op is ``out = resid + gate * linear(a, weight, bias)`` (gate ``[B, 1, D]``, fp32 arithmetic, result in the
residual's dtype) with its own backward. This fake registers the same op name as an opaque custom op (so selective AC
sees the same ``OpOverload`` and Inductor does not trace into it), a fake kernel and an autograd formula. Nothing here is
a kernel for production: it lives in the tests only, and is installed only while a test asks for it and the installed
Turbo does not register the real op.
"""

from __future__ import annotations

import sys
import types
from contextlib import contextmanager
from typing import Dict

import torch
import torch.nn.functional as F

NAMESPACE, NAME = "primus_turbo", "ffn_down_gated_residual"
SCHEMA = f"{NAME}(Tensor a, Tensor weight, Tensor? bias, Tensor resid, Tensor gate) -> Tensor"


def _forward(runs, a, weight, bias, resid, gate):
    runs["down"] += 1  # one real GEMM of the forward
    y = F.linear(a, weight, bias)
    return (resid.float() + y.float() * gate.float()).to(resid.dtype)


def _autograd_function(runs):
    class FfnDownGatedResidual(torch.autograd.Function):
        @staticmethod
        def forward(ctx, a, weight, bias, resid, gate):
            ctx.has_bias = bias is not None
            ctx.save_for_backward(a, weight, bias if bias is not None else a.new_empty(0), gate)
            with torch._C._AutoDispatchBelowAutograd():  # redispatch the op itself (selective AC and Inductor see it)
                return torch.ops.primus_turbo.ffn_down_gated_residual.default(a, weight, bias, resid, gate)

        @staticmethod
        def backward(ctx, g):
            a, weight, bias, gate = ctx.saved_tensors
            bias = bias if ctx.has_bias else None
            dy = (g.float() * gate.float()).to(g.dtype)  # [B, S, D]
            d_a = dy @ weight  # [B, S, F]
            d_weight = dy.reshape(-1, dy.shape[-1]).t() @ a.reshape(-1, a.shape[-1])
            d_bias = dy.float().sum((0, 1)).to(bias.dtype) if bias is not None else None
            y = F.linear(a, weight, bias)
            d_gate = (g.float() * y.float()).sum(1, keepdim=True).to(gate.dtype)
            return d_a, d_weight.to(weight.dtype), d_bias, g, d_gate

    return FfnDownGatedResidual


def _register(runs: Dict[str, int]):
    """Define ``primus_turbo::ffn_down_gated_residual`` (CPU kernel, fake kernel, autograd) in a library that the caller
    destroys; returns the library."""
    lib = torch.library.Library(NAMESPACE, "FRAGMENT")
    lib.define(SCHEMA)
    lib.impl(NAME, lambda a, w, b, r, g: _forward(runs, a, w, b, r, g), "CompositeExplicitAutograd")
    function = _autograd_function(runs)
    lib.impl(NAME, lambda a, w, b, r, g: function.apply(a, w, b, r, g), "Autograd")
    torch.library.register_fake(f"{NAMESPACE}::{NAME}", lambda a, w, b, r, g: torch.empty_like(r), lib=lib)
    return lib


@contextmanager
def installed(runs: Dict[str, int]):
    """Register the fake op and a fake ``primus_turbo.pytorch.ops`` module exposing ``ffn_down_gated_residual``;
    ``runs["down"]`` counts the forward GEMMs. Everything is removed on exit."""
    lib = _register(runs)

    def ffn_down_gated_residual(a, weight, bias, resid, gate, wgrad_dtype=torch.float32):
        """The public v0.8.0 wrapper's entry checks (``ops/gated_residual.py``), copied so a caller that hands the wrong
        dtype or shape fails on CPU as it would on GPU. ``wgrad_dtype`` is the real argument name."""
        if wgrad_dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(
                f"ffn_down_gated_residual: wgrad_dtype must be torch.float32 or torch.bfloat16, got {wgrad_dtype}"
            )
        if a.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or resid.dtype != torch.bfloat16:
            raise ValueError("ffn_down_gated_residual: a, weight and resid must be bf16")
        if (
            resid.dim() != 3
            or a.dim() != 3
            or a.shape[:2] != resid.shape[:2]
            or weight.shape != (resid.shape[2], a.shape[2])
        ):
            raise ValueError(
                f"ffn_down_gated_residual: bad shapes a={tuple(a.shape)} W={tuple(weight.shape)} resid={tuple(resid.shape)}"
            )
        if gate.numel() != resid.shape[0] * resid.shape[2]:
            raise ValueError(
                "ffn_down_gated_residual: gate must be [B, 1, D] (one gate per batch element and channel)"
            )
        gate = gate.reshape(resid.shape[0], 1, resid.shape[2])
        return torch.ops.primus_turbo.ffn_down_gated_residual(a, weight, bias, resid, gate)

    modules = {}
    for name in ("primus_turbo", "primus_turbo.pytorch", "primus_turbo.pytorch.ops"):
        module = types.ModuleType(name)
        module.__path__ = []
        modules[name] = module
    modules["primus_turbo"].pytorch = modules["primus_turbo.pytorch"]
    modules["primus_turbo.pytorch"].ops = modules["primus_turbo.pytorch.ops"]
    modules["primus_turbo.pytorch.ops"].ffn_down_gated_residual = ffn_down_gated_residual
    saved = {name: sys.modules.get(name) for name in modules}
    sys.modules.update(modules)
    try:
        yield lib
    finally:
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old
        torch._dynamo.reset()  # compiled graphs hold the fake op
        lib._destroy()
