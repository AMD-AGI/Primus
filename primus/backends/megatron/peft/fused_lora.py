###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Fused LoRA adapter path (opt-in), after LoRAFusion (EuroSys '26, arXiv 2510.00206).

Why
---
With a frozen base model the adapter is tiny in FLOPs but expensive in memory
traffic.  The unfused module (``ParallelLinearAdapter`` -> ``LoRALinear``) runs

    dropout(x)                  read+write [T, k]   (+ saves a mask / copy)
    S   = x_hat @ A^T           skinny GEMM, [T, r]
    Y_l = S @ B^T               write [T, n]
    Y_l = Y_l * (alpha / r)     read+write [T, n]
    Y   = Y0 + Y_l              read 2 + write [T, n]

so the large ``[T, n]`` activation is touched ~6 times, and the backward repeats
the pattern.  These ops are memory bound, which is why LoRA layers run ~35-40%
slower than the frozen linear they wrap even though they add <1% of the FLOPs
(LoRAFusion, sec. 2).  ``torch.compile`` does not help (same paper).

What this module does
---------------------
LoRAFusion's *graph splitting*: cut the LoRA graph at the rank-``r`` tensor
``S`` (cheap to materialise) and fuse everything around the big tensors.

* forward: ``Y0 += (alpha/r) * S @ B^T`` is one GEMM with a ``beta=1`` epilogue
  (``addmm_``), written **in place** into the base GEMM output.  No ``Y_l``,
  no scale pass, no separate add, no output allocation.
* dropout is applied to ``x`` from a seed (Triton, Philox).  Backward re-generates the
  mask from the seed for ``dX``, so no mask tensor is stored (only ``x_hat``, which the
  stock path stores too).
* backward: the scale is folded into the rank-``r`` tensors, so ``dY`` is only
  read by the two skinny GEMMs (``dS`` and ``dB``) and never rewritten.

What it deliberately does NOT do (yet)
--------------------------------------
* It does not fuse the adapter into the *base* GEMM (LoRAFusion's FusedLoRA
  kernel does, because it owns the base GEMM).  Here the base GEMM is TE /
  Primus-Turbo and stays untouched, so FP8 / MXFP4 base paths keep working.
* It does not fuse the two backward skinny GEMMs into one read of ``dY``.
* TP>1, expert (MoE) adapters, ``dropout_position='post'`` and non-identity
  adapter activations take the stock path (see :func:`can_use_fused_lora`).

This file imports only torch (+ optional triton) so it can be unit tested
without Megatron / TE installed.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn

try:  # Triton is only needed for the dropout kernel on GPU.
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:  # pragma: no cover - exercised on CPU-only machines
    triton = None
    tl = None
    HAVE_TRITON = False


# --------------------------------------------------------------------------- #
# Seeded dropout (forward and backward use the same mask, nothing is stored)  #
# --------------------------------------------------------------------------- #

_BLOCK = 4096
# tl.rand takes int32 offsets; larger tensors use the torch path.
_MAX_TRITON_NUMEL = 2**31 - 1

if HAVE_TRITON:

    # seed changes every call: without do_not_specialize Triton recompiles for each
    # divisible-by-16 / ==1 variant it sees (observed as multi-ms outliers in timing).
    @triton.jit(do_not_specialize=["seed"])
    def _seeded_dropout_kernel(x_ptr, out_ptr, n_elements, p, inv_keep, seed, BLOCK: tl.constexpr):
        pid = tl.program_id(axis=0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        in_bounds = offs < n_elements
        x = tl.load(x_ptr + offs, mask=in_bounds, other=0.0)
        keep = tl.rand(seed, offs) >= p
        y = tl.where(keep, x.to(tl.float32) * inv_keep, 0.0)
        tl.store(out_ptr + offs, y.to(x.dtype), mask=in_bounds)


def _seeded_dropout_triton(x: torch.Tensor, p: float, seed: int) -> torch.Tensor:
    """``dropout(x, p)`` as a pure function of ``(seed, flat index)``."""
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, _BLOCK),)
    _seeded_dropout_kernel[grid](x, out, n, p, 1.0 / (1.0 - p), seed, BLOCK=_BLOCK)
    return out


def _seeded_dropout_torch(x: torch.Tensor, p: float, seed: int) -> torch.Tensor:
    gen = torch.Generator(device=x.device)
    gen.manual_seed(seed)
    keep = torch.rand(x.shape, generator=gen, device=x.device) >= p
    return torch.where(keep, x * (1.0 / (1.0 - p)), torch.zeros((), dtype=x.dtype, device=x.device))


def seeded_dropout(x: torch.Tensor, p: float, seed: int) -> torch.Tensor:
    """Deterministic dropout: the same ``(x.shape, p, seed)`` always gives the same mask.

    Applying it to ``dX_hat`` in backward with the forward's seed is exactly the
    dropout backward, so no mask has to be saved.
    """
    if HAVE_TRITON and x.is_cuda and x.numel() <= _MAX_TRITON_NUMEL:
        return _seeded_dropout_triton(x, p, seed)
    return _seeded_dropout_torch(x, p, seed)


def _new_seed() -> int:
    # CPU generator on purpose: no device sync, and Megatron's activation
    # checkpointing saves/restores the CPU RNG state, so a recompute draws the
    # same seed as the original forward.
    return int(torch.randint(0, 2**31 - 1, (1,), dtype=torch.int64).item())


def _scaled(t: torch.Tensor, scale: float) -> torch.Tensor:
    return t if scale == 1.0 else t * scale


# --------------------------------------------------------------------------- #
# Autograd function                                                           #
# --------------------------------------------------------------------------- #


class FusedLoRAFunction(torch.autograd.Function):
    """``y += scale * dropout(x) @ A^T @ B^T`` in place, with a graph-split backward.

    Args:
        x: adapter input ``[..., k]`` (the linear's input / layernorm output).
        y: base linear output ``[..., n]``, contiguous; **modified in place**
           and returned.
        a: LoRA A ``[r, k]``.
        b: LoRA B ``[n, r]``.
        scale: ``alpha / r``.
        p: dropout probability applied to ``x`` (0 disables).
        seed: dropout seed (ignored when ``p == 0``).
    """

    @staticmethod
    def forward(ctx, x, y, a, b, scale, p, seed):
        k = x.shape[-1]
        n = y.shape[-1]
        x2 = x.reshape(-1, k)

        x_hat = seeded_dropout(x2, p, seed) if p > 0.0 else x2
        s = torch.mm(x_hat, a.t())  # [T, r]

        # Autograd forbids in-place writes into a view that was created under no_grad (the
        # base linear output is such a view on the v26.9 image).  For those, write the sum to
        # a fresh tensor: same GEMM traffic, one extra [T, n] buffer.  Otherwise accumulate in
        # place as before (beta=1 GEMM epilogue).
        y_is_view = y._base is not None
        if y_is_view:
            out = torch.addmm(y.reshape(-1, n), s, b.t(), alpha=scale).view(y.shape)
        else:
            y.view(-1, n).addmm_(s, b.t(), alpha=scale)
            out = y

        # With dropout, keep x_hat (what the stock path also keeps for A's wgrad) instead of
        # x: backward then needs one dropout pass (dX), not two.  The mask itself is never
        # stored; dX regenerates it from the seed.
        ctx.save_for_backward(x_hat, a, b, s)
        ctx.scale = scale
        ctx.p = p
        ctx.seed = seed
        ctx.x_shape = x.shape
        if not y_is_view:
            ctx.mark_dirty(y)
        return out

    @staticmethod
    def backward(ctx, dy):
        x_hat, a, b, s = ctx.saved_tensors
        scale, p, seed = ctx.scale, ctx.p, ctx.seed
        need_x, need_y, need_a, need_b = ctx.needs_input_grad[:4]

        dx = da = db = None
        dy2 = dy.reshape(-1, b.shape[0])

        # dB = scale * dY^T S           [n, r]
        if need_b:
            db = torch.mm(dy2.t(), _scaled(s, scale))

        if need_x or need_a:
            # dS = scale * dY B           [T, r]
            ds = _scaled(torch.mm(dy2, b), scale)
            if need_a:
                da = torch.mm(ds.t(), x_hat)  # [r, k]
            if need_x:
                dx_hat = torch.mm(ds, a)  # [T, k]
                dx = seeded_dropout(dx_hat, p, seed) if p > 0.0 else dx_hat
                dx = dx.view(ctx.x_shape)

        # Y0 enters with coefficient 1: its gradient is dY unchanged.
        return dx, (dy if need_y else None), da, db, None, None, None


# --------------------------------------------------------------------------- #
# Module-level helpers (duck-typed on ParallelLinearAdapter)                  #
# --------------------------------------------------------------------------- #


def can_use_fused_lora(adapter: nn.Module, *, is_expert: bool, tp_size: int) -> bool:
    """Static (transform-time) eligibility of an adapter for the fused path."""
    if is_expert or tp_size != 1:
        return False
    if getattr(adapter, "use_a2a", False):
        return False
    if not getattr(adapter, "disable_sequence_parallel_comm", True):
        return False
    if not isinstance(getattr(adapter, "activation", nn.Identity()), nn.Identity):
        return False
    cfg = getattr(adapter, "config", None)
    if cfg is not None and getattr(cfg, "cpu_offloading", False):
        return False
    return hasattr(adapter, "linear_in") and hasattr(adapter, "linear_out")


def _dropout_p(adapter: nn.Module) -> float:
    drop = getattr(adapter, "dropout", None)
    if isinstance(drop, nn.Dropout) and adapter.training:
        return float(drop.p)
    return 0.0


def fused_lora_supported_at_runtime(adapter: nn.Module, x: torch.Tensor, y: torch.Tensor) -> bool:
    """Per-call guard; ``False`` means "use the stock adapter path"."""
    a = adapter.linear_in.weight
    b = adapter.linear_out.weight
    if _dropout_p(adapter) > 0.0 and getattr(adapter, "dropout_position", "pre") != "pre":
        return False  # 'post' dropout acts on the [T, n] adapter output
    if not (x.dtype == y.dtype == a.dtype == b.dtype):
        return False
    if not y.is_contiguous():
        return False
    if a.dim() != 2 or b.dim() != 2 or a.shape[1] != x.shape[-1] or b.shape[0] != y.shape[-1]:
        return False
    if a.shape[0] != b.shape[1]:
        return False
    return x.shape[:-1] == y.shape[:-1]


def fused_lora_apply(adapter: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Return ``y + adapter(x)``, computed by :class:`FusedLoRAFunction` (``y`` is modified in place)."""
    p = _dropout_p(adapter)
    scale = adapter.alpha / adapter.dim
    seed = _new_seed() if p > 0.0 else 0
    return FusedLoRAFunction.apply(
        x, y, adapter.linear_in.weight, adapter.linear_out.weight, scale, p, seed
    )


__all__ = [
    "FusedLoRAFunction",
    "can_use_fused_lora",
    "fused_lora_apply",
    "fused_lora_supported_at_runtime",
    "seeded_dropout",
]
