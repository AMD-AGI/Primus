###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Muse Spark expert SwiGLU ``silu(a) * b`` as two Triton kernels, bitwise the ``torch.compile`` region.

``compiled(swiglu_math)`` (``compiled_norms.py``) runs one Inductor kernel per pass. Its backward writes the
``[rows, 2 * half]`` gradient element by element and evaluates the expressions of both halves for every element
(the other half's on masked loads): two exponentials and two divisions per element. The kernels here keep
Inductor's FP32 expressions, rounded once at the store::

    forward    y  = (a / (exp(-a) + 1)) * b
    backward   da = ((g * b) * sigmoid(a)) * (a * (1 - sigmoid(a)) + 1)
               db = g * (a / (exp(-a) + 1))

with the same two exponentials (libdevice's ``exp``; Triton's ``sigmoid``, whose ``exp`` is another function on
gfx1250), and evaluate each once per ``(row, column)`` pair: half the exponentials and divisions of the backward.

Depends on Inductor's code generation, so a torch change can break it silently: ``bitwise_check`` compares the
kernels with the compiled region before their first use (on the real input, with every bf16 bit pattern as ``a``
in its leading rows), and the caller keeps the compiled region on a mismatch.
"""

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice

from primus.backends.megatron.core.fusions import bitwise_check

__all__ = ["matches_compiled", "swiglu", "usable"]

# pairs per program: the launch config changes no value
_BLOCK = 1024
_NUM_WARPS = 4
# a program stays inside one row: its block divides the half width
_MIN_BLOCK = 64


@triton.jit
def _swiglu_fwd_kernel(X, Y, HALF: tl.constexpr, BLOCK: tl.constexpr):
    start = tl.program_id(0).to(tl.int64) * BLOCK
    cols = start % HALF + tl.arange(0, BLOCK)
    x_row = X + (start // HALF) * (2 * HALF)
    a = tl.load(x_row + cols).to(tl.float32)
    b = tl.load(x_row + HALF + cols).to(tl.float32)
    y = (a / (libdevice.exp(-a) + 1.0)) * b
    tl.store(Y + start + tl.arange(0, BLOCK), y.to(tl.bfloat16))


@triton.jit
def _swiglu_bwd_kernel(G, X, DX, HALF: tl.constexpr, BLOCK: tl.constexpr):
    start = tl.program_id(0).to(tl.int64) * BLOCK
    cols = start % HALF + tl.arange(0, BLOCK)
    row = (start // HALF) * (2 * HALF)
    g = tl.load(G + start + tl.arange(0, BLOCK)).to(tl.float32)
    a = tl.load(X + row + cols).to(tl.float32)
    b = tl.load(X + row + HALF + cols).to(tl.float32)
    s = tl.sigmoid(a)
    da = ((g * b) * s) * (a * (1.0 - s) + 1.0)
    db = g * (a / (libdevice.exp(-a) + 1.0))
    tl.store(DX + row + cols, da.to(tl.bfloat16))
    tl.store(DX + row + HALF + cols, db.to(tl.bfloat16))


def _block(half: int) -> int:
    return math.gcd(half, _BLOCK)


class _SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        half = x.shape[-1] // 2
        block = _block(half)
        y = torch.empty((*x.shape[:-1], half), dtype=x.dtype, device=x.device)
        with torch.cuda.device(x.device):
            _swiglu_fwd_kernel[(y.numel() // block,)](x, y, HALF=half, BLOCK=block, num_warps=_NUM_WARPS)
        ctx.save_for_backward(x)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        half = x.shape[-1] // 2
        block = _block(half)
        g = g.contiguous()
        dx = torch.empty_like(x)
        with torch.cuda.device(x.device):
            _swiglu_bwd_kernel[(g.numel() // block,)](g, x, dx, HALF=half, BLOCK=block, num_warps=_NUM_WARPS)
        return dx


def usable(x: torch.Tensor) -> bool:
    """Inputs the kernels cover: contiguous bf16 CUDA ``[..., 2 * half]`` with at least one row and a half width
    that a block of at least 64 columns divides."""
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.dim() >= 1
        and x.numel() > 0
        and x.shape[-1] % 2 == 0
        and _block(x.shape[-1] // 2) >= _MIN_BLOCK
        and x.is_contiguous()
    )


def swiglu(x: torch.Tensor) -> torch.Tensor:
    """``silu(a) * b`` on the halves of ``x``. Call only when ``usable`` and ``matches_compiled`` hold."""
    return _SwiGLU.apply(x)


def matches_compiled(x: torch.Tensor, reference) -> bool:
    """Whether :func:`swiglu` is bit-identical to ``reference`` (the compiled region), forward and gradient, in
    this process; decided once per ``(half, dtype)`` on a copy of ``x`` itself (so the compiled region keeps its
    static shape) whose leading rows hold every bf16 bit pattern as ``a``. An ``x`` with too few rows for them
    decides nothing: False until a larger one has passed."""
    half = x.shape[-1] // 2
    n = -(-65536 // half)  # rows that hold every pattern
    enough = x.numel() // (2 * half) >= n

    def outputs_and_grads(fn):
        if not enough:
            return []  # nothing to compare
        p = x.detach().clone()
        patterns = torch.arange(n * half, dtype=torch.int32, device=x.device).to(torch.int16)
        p.view(-1, 2 * half)[:n, :half] = patterns.view(torch.bfloat16).view(n, half)
        return bitwise_check.outputs_and_grads(fn, p)

    return bitwise_check.passed(
        "muse_spark_triton_swiglu",
        lambda: outputs_and_grads(swiglu),
        lambda: outputs_and_grads(reference),
        key=(half, x.dtype),
    )
