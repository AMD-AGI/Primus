###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Triton kernels around the Muse Spark vision tower's FlyDSL attention: one launch each for

- ``pack_qkv``: the QKV linear's output ``[tokens, heads * 3 * head_dim]`` (per head ``q | k | v``, as
  Megatron's ``SelfAttention`` lays it out; fp32 or bf16) to the varlen kernels' operands
  ``q / k / v [tokens, heads, head_dim]`` in bf16: the split and the rotate-half RoPE of q and k (fp32 math
  on fp32 ``cos`` / ``sin`` tables, one rounding to bf16);
- ``unpack_qkv_grad``: the kernels' dq / dk / dv back to the gradient of the QKV linear's output, with the
  transpose of the rotation.

They replace about twenty elementwise / cat / copy launches per layer and direction with two, which matters
because the tower's step is bound by the host's launch rate once its attention runs on the FlyDSL kernels.
A program is one token; its loads and stores are masked to the heads and the head dim, and the tensors'
shapes are checked on the host before every launch.

``reference_*`` are the same operations in plain torch (any device): the specification the kernels are
checked against on the card, and the stand-ins of the CPU unit tests.
"""

import torch
import triton
import triton.language as tl

__all__ = ["pack_qkv", "unpack_qkv_grad", "reference_pack_qkv", "reference_unpack_qkv_grad"]

_WARPS = 4


@triton.jit
def _pack_qkv_kernel(
    X, COS, SIN, Q, K, V, NH: tl.constexpr, HD: tl.constexpr, HB: tl.constexpr, DB: tl.constexpr
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, HB)[:, None]
    i = tl.arange(0, DB)[None, :]
    real = i < HD
    live = (h < NH) & real
    low = i < HD // 2
    partner = tl.where(low, i + HD // 2, i - HD // 2)
    c = tl.load(COS + t * HD + i, mask=real, other=0.0)
    s = tl.load(SIN + t * HD + i, mask=real, other=0.0)
    s = tl.where(low, -s, s)  # rotate-half: y = x cos + cat(-x2, x1) sin
    src = X + t * (NH * 3 * HD) + h * (3 * HD)
    dst = (t * NH + h) * HD + i

    x = tl.load(src + i, mask=live, other=0.0).to(tl.float32)
    xp = tl.load(src + partner, mask=live, other=0.0).to(tl.float32)
    tl.store(Q + dst, (x * c + xp * s).to(tl.bfloat16), mask=live)

    x = tl.load(src + HD + i, mask=live, other=0.0).to(tl.float32)
    xp = tl.load(src + HD + partner, mask=live, other=0.0).to(tl.float32)
    tl.store(K + dst, (x * c + xp * s).to(tl.bfloat16), mask=live)

    v = tl.load(src + 2 * HD + i, mask=live, other=0.0)
    tl.store(V + dst, v.to(tl.bfloat16), mask=live)


@triton.jit
def _unpack_qkv_grad_kernel(
    DQ, DK, DV, COS, SIN, DX, NH: tl.constexpr, HD: tl.constexpr, HB: tl.constexpr, DB: tl.constexpr
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, HB)[:, None]
    i = tl.arange(0, DB)[None, :]
    real = i < HD
    live = (h < NH) & real
    low = i < HD // 2
    partner = tl.where(low, i + HD // 2, i - HD // 2)
    c = tl.load(COS + t * HD + i, mask=real, other=0.0)
    sp = tl.load(SIN + t * HD + partner, mask=real, other=0.0)
    sp = tl.where(low, sp, -sp)  # the transpose of the rotation: dx = dy cos + cat(dy2 sin2, -dy1 sin1)
    src = (t * NH + h) * HD
    dst = DX + t * (NH * 3 * HD) + h * (3 * HD)

    g = tl.load(DQ + src + i, mask=live, other=0.0).to(tl.float32)
    gp = tl.load(DQ + src + partner, mask=live, other=0.0).to(tl.float32)
    tl.store(dst + i, (g * c + gp * sp).to(DX.dtype.element_ty), mask=live)

    g = tl.load(DK + src + i, mask=live, other=0.0).to(tl.float32)
    gp = tl.load(DK + src + partner, mask=live, other=0.0).to(tl.float32)
    tl.store(dst + HD + i, (g * c + gp * sp).to(DX.dtype.element_ty), mask=live)

    g = tl.load(DV + src + i, mask=live, other=0.0)
    tl.store(dst + 2 * HD + i, g.to(DX.dtype.element_ty), mask=live)


def _block(n: int) -> int:
    """A program's extent along the heads / the head dim: the next power of two (Triton's arange);
    the rest is masked."""
    return 1 << max(n - 1, 0).bit_length()


def _check(cond: bool, what: str):
    if not cond:
        raise ValueError(f"vision_pack: {what}")


def _check_operands(x, cos, sin, heads, head_dim, name):
    """``x``: the QKV linear's output or its gradient; ``cos`` / ``sin``: one row per token."""
    tokens = x.shape[0]
    _check(heads > 0 and head_dim > 0 and head_dim % 2 == 0, "need heads and an even head_dim")
    _check(
        x.dtype in (torch.float32, torch.bfloat16)
        and x.is_contiguous()
        and tuple(x.shape) == (tokens, heads * 3 * head_dim),
        f"{name} must be contiguous fp32 / bf16 [tokens, {heads * 3 * head_dim}], got {x.dtype} {list(x.shape)}",
    )
    for t in (cos, sin):
        _check(
            t.dtype == torch.float32 and t.is_contiguous() and tuple(t.shape) == (tokens, head_dim),
            f"cos / sin must be contiguous fp32 [{tokens}, {head_dim}]",
        )


def pack_qkv(x, cos, sin, heads, head_dim):
    """q, k, v as one bf16 tensor ``[3, tokens, heads, head_dim]`` from the QKV linear's output
    ``x [tokens, heads * 3 * head_dim]`` (see the module docstring)."""
    _check_operands(x, cos, sin, heads, head_dim, "x")
    tokens = x.shape[0]
    qkv = torch.empty((3, tokens, heads, head_dim), dtype=torch.bfloat16, device=x.device)
    if tokens:
        _pack_qkv_kernel[(tokens,)](
            x,
            cos,
            sin,
            qkv[0],
            qkv[1],
            qkv[2],
            NH=heads,
            HD=head_dim,
            HB=_block(heads),
            DB=_block(head_dim),
            num_warps=_WARPS,
        )
    return qkv


def unpack_qkv_grad(dq, dk, dv, cos, sin, dx, heads, head_dim):
    """``dx [tokens, heads * 3 * head_dim]`` (fp32 or bf16) ``<-`` the kernels' dq / dk / dv
    (bf16 ``[tokens, heads, head_dim]``), q's and k's through the transpose of the rotation."""
    _check_operands(dx, cos, sin, heads, head_dim, "dx")
    tokens = dx.shape[0]
    for t, name in ((dq, "dq"), (dk, "dk"), (dv, "dv")):
        _check(
            t.dtype == torch.bfloat16 and t.is_contiguous() and tuple(t.shape) == (tokens, heads, head_dim),
            f"{name} must be contiguous bf16 [{tokens}, {heads}, {head_dim}], got {t.dtype} {list(t.shape)}",
        )
    if tokens:
        _unpack_qkv_grad_kernel[(tokens,)](
            dq,
            dk,
            dv,
            cos,
            sin,
            dx,
            NH=heads,
            HD=head_dim,
            HB=_block(heads),
            DB=_block(head_dim),
            num_warps=_WARPS,
        )
    return dx


# ---------------------------------------------------------------------------
# the same operations in plain torch
# ---------------------------------------------------------------------------


def _rotate(t, cos, sin):
    """Rotate-half RoPE of ``t [tokens, heads, head_dim]`` (fp32) by the tables ``[tokens, head_dim]``."""
    half = t.shape[-1] // 2
    rot = torch.cat((-t[..., half:], t[..., :half]), dim=-1)
    return t * cos[:, None, :] + rot * sin[:, None, :]


def _unrotate(g, cos, sin):
    """The transpose of :func:`_rotate`."""
    half = g.shape[-1] // 2
    gs = g * sin[:, None, :]
    return g * cos[:, None, :] + torch.cat((gs[..., half:], -gs[..., :half]), dim=-1)


def reference_pack_qkv(x, cos, sin, heads, head_dim):
    xf = x.reshape(x.shape[0], heads, 3, head_dim).float()
    parts = (_rotate(xf[:, :, 0], cos, sin), _rotate(xf[:, :, 1], cos, sin), xf[:, :, 2])
    return torch.stack(parts).to(torch.bfloat16)


def reference_unpack_qkv_grad(dq, dk, dv, cos, sin, dx, heads, head_dim):
    parts = (_unrotate(dq.float(), cos, sin), _unrotate(dk.float(), cos, sin), dv.float())
    dx.copy_(torch.stack(parts, dim=2).reshape(dx.shape).to(dx.dtype))
    return dx
