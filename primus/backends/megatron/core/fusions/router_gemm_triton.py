###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Triton kernels for the fp32 MoE router GEMM backward (``PRIMUS_ROUTER_TRITON=1``, with PRIMUS_ROUTER_SPLIT_BF16=1).

Shapes (GPT-OSS 20B, MBS 8): x [T=32768, H=2880] bf16, W [E=32, H] bf16, g = dL/dlogits [T, E] fp32.

  wgrad[E, H] = g^T @ x   (fp32)   hipBLASLt ran it as one [3E, H] tile row with K = T: ~23 tiles, ~0.9 ms/layer.
  dgrad[T, H] = g @ W     (bf16)   K = E is tiny; memory bound (write 189 MB).

Both keep the 3-term exact BF16 split of the fp32 grad (hi + mid + lo carries all 24 mantissa bits), so every product
is exact and the only difference from an fp32 GEMM is the accumulation order. wgrad is split-K over T: each program
writes an fp32 partial [E, BLOCK_H] tile, and a second tiny reduction sums the partials (deterministic).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _split3(g):
    hi = g.to(tl.bfloat16)
    r = g - hi.to(tl.float32)
    mid = r.to(tl.bfloat16)
    lo = (r - mid.to(tl.float32)).to(tl.bfloat16)
    return hi, mid, lo


@triton.jit
def _router_wgrad_partial_kernel(
    g_ptr, x_ptr, part_ptr, T, E, H, rows_per_split,
    BLOCK_E: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_H: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_e = tl.arange(0, BLOCK_E)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_t0 = tl.arange(0, BLOCK_T)
    t_begin = pid_s * rows_per_split
    t_end = tl.minimum(t_begin + rows_per_split, T)
    acc = tl.zeros((BLOCK_E, BLOCK_H), dtype=tl.float32)
    for t in range(t_begin, t_end, BLOCK_T):
        offs_t = t + offs_t0
        mt = offs_t < t_end
        # g^T tile [BLOCK_E, BLOCK_T] (fp32, row-major g [T, E])
        gt = tl.load(g_ptr + offs_t[None, :] * E + offs_e[:, None], mask=mt[None, :] & (offs_e[:, None] < E), other=0.0)
        xs = tl.load(x_ptr + offs_t[:, None] * H + offs_h[None, :], mask=mt[:, None] & (offs_h[None, :] < H), other=0.0)
        hi, mid, lo = _split3(gt)
        acc = tl.dot(hi, xs, acc)
        acc = tl.dot(mid, xs, acc)
        acc = tl.dot(lo, xs, acc)
    out = part_ptr + pid_s * E * H + offs_e[:, None] * H + offs_h[None, :]
    tl.store(out, acc, mask=(offs_e[:, None] < E) & (offs_h[None, :] < H))


@triton.jit
def _router_dgrad_kernel(
    g_ptr, w_ptr, dx_ptr, T, E, H,
    BLOCK_E: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_H: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_e = tl.arange(0, BLOCK_E)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mt = offs_t < T
    me = offs_e < E
    g = tl.load(g_ptr + offs_t[:, None] * E + offs_e[None, :], mask=mt[:, None] & me[None, :], other=0.0)
    w = tl.load(w_ptr + offs_e[:, None] * H + offs_h[None, :], mask=me[:, None] & (offs_h[None, :] < H), other=0.0)
    hi, mid, lo = _split3(g)
    acc = tl.dot(hi, w)
    acc = tl.dot(mid, w, acc)
    acc = tl.dot(lo, w, acc)
    tl.store(dx_ptr + offs_t[:, None] * H + offs_h[None, :], acc.to(tl.bfloat16), mask=mt[:, None] & (offs_h[None, :] < H))


def router_wgrad(g: torch.Tensor, x: torch.Tensor, splits: int = 64, block_t: int = 32, block_h: int = 128):
    """g [T, E] fp32, x [T, H] bf16 -> [E, H] fp32 = g^T x (exact products, fp32 accumulation)."""
    T, E = g.shape
    H = x.shape[1]
    assert g.dtype == torch.float32 and x.dtype == torch.bfloat16 and g.is_contiguous() and x.is_contiguous()
    BLOCK_E = max(16, triton.next_power_of_2(E))
    rows = triton.cdiv(triton.cdiv(T, splits), block_t) * block_t
    splits = triton.cdiv(T, rows)
    part = torch.empty((splits, E, H), dtype=torch.float32, device=g.device)
    grid = (triton.cdiv(H, block_h), splits)
    _router_wgrad_partial_kernel[grid](g, x, part, T, E, H, rows, BLOCK_E=BLOCK_E, BLOCK_T=block_t, BLOCK_H=block_h,
                                       num_warps=4)
    return part.sum(0)


def router_dgrad(g: torch.Tensor, w: torch.Tensor, block_t: int = 256, block_h: int = 128):
    """g [T, E] fp32, w [E, H] bf16 -> [T, H] bf16 = round(g @ w) (exact products, fp32 accumulation)."""
    T, E = g.shape
    H = w.shape[1]
    assert g.dtype == torch.float32 and w.dtype == torch.bfloat16 and g.is_contiguous() and w.is_contiguous()
    BLOCK_E = max(16, triton.next_power_of_2(E))
    dx = torch.empty((T, H), dtype=torch.bfloat16, device=g.device)
    grid = (triton.cdiv(T, block_t), triton.cdiv(H, block_h))
    _router_dgrad_kernel[grid](g, w, dx, T, E, H, BLOCK_E=BLOCK_E, BLOCK_T=block_t, BLOCK_H=block_h, num_warps=8)
    return dx


@triton.jit
def _router_fwd_kernel(X, W, O, T, K, N: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    """O [T, N] fp32 = X [T, K] bf16 . W [N, K]^T bf16 (fp32 accumulate), K masked (hidden 2880)."""
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    rn = tl.arange(0, N)
    acc = tl.zeros((BM, N), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        km = rk < K
        x = tl.load(X + rm.to(tl.int64)[:, None] * K + rk[None, :], mask=(rm < T)[:, None] & km[None, :], other=0.0)
        w = tl.load(W + rn[:, None] * K + rk[None, :], mask=km[None, :], other=0.0)
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(O + rm.to(tl.int64)[:, None] * N + rn[None, :], acc, mask=(rm < T)[:, None])


def router_fwd(x, weight, bm=64, bk=128):
    """fp32 router logits of bf16 x [T, H] and weight [E, H] (E a power of two, 16..128)."""
    T, K = x.shape
    N = weight.shape[0]
    out = torch.empty((T, N), dtype=torch.float32, device=x.device)
    _router_fwd_kernel[(triton.cdiv(T, bm),)](x, weight, out, T, K, N=N, BM=bm, BK=bk, num_warps=4)
    return out
