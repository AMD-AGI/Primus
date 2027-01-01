###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Triton GEMMs for an FP32 MoE router: the gating GEMM and its backward.

The router GEMM is [tokens x hidden] x [hidden x experts] with few experts, an output too narrow for
hipBLASLt to spread over the GPU. These kernels give each workgroup a block of tokens and the whole
expert dimension:

- forward: FP32 logits = BF16 x @ BF16 W^T with FP32 accumulation, the math of TE's BF16 -> FP32 GEMM;
- backward: BF16 dX = dlogits @ W, and dW from FP32 partial sums over token splits, summed and cast to
  W's dtype. The FP32 dlogits enter the MMAs as a BF16 hi + lo pair, which keeps the backward about as
  accurate as Megatron's FP32 GEMMs without FP32 copies of x and W.

:func:`supported` says which operands they take. On gfx1250 the forward has its own launch config and the
backward forms the hi + lo pair once, in a kernel both GEMMs read; both give the bits of the default
kernels, as each output sums the same products in the same order.

The FP32-weight kernels (``*_fp32_weight``, below) serve gfx1250 only; :func:`supported_fp32_weight` says
which operands they take.
"""

import functools

import torch
import triton
import triton.language as tl

from primus.backends.megatron.core.extensions._triton.direct_launch import direct_launch
from primus.core.utils.gpu_arch import is_gfx1250

_FWD_BLOCK_M, _FWD_BLOCK_K = 32, 64
# dX with four warps: eight are slower with many experts. Its tiles, widest first: a tile holds g [BLOCK_M, N]
# and w [N, BLOCK_H] in LDS as bf16, so with 256 experts a 64 KiB LDS (gfx942) takes the 64 x 64 one. Every tile
# sums each output over all N experts at once, so they give the same bits. dW's tile (``_dw_config``) depends
# on the expert count: the narrow block is faster from 128 experts up.
_DX_TILES, _DX_WARPS = ((128, 128), (64, 64)), 4

# gfx1250 forward: a deep, three-stage k-loop keeps W's tile in flight. Every output still sums the same
# 32-deep k-steps in the same order, so the logits are those of the default config bit for bit; the
# stages must fit in LDS, so the k-step shrinks as the expert count grows.
_FWD_STAGES, _FWD_LDS_BUDGET = 3, 256 * 1024


def _fwd_launch(k: int, n: int, gfx1250: bool):
    """(BLOCK_K, launch kwargs) of the forward for K = ``k`` and ``n`` experts."""
    if gfx1250:
        for block_k in (256, 128):
            if k % block_k == 0 and _FWD_STAGES * (_FWD_BLOCK_M + n) * block_k * 2 <= _FWD_LDS_BUDGET:
                return block_k, {"num_warps": 4, "num_stages": _FWD_STAGES}
    return _FWD_BLOCK_K, {"num_warps": 4}


def _dw_config(num_experts: int):
    return (32, 64, 4, 4) if num_experts >= 128 else (64, 64, 4, 8)


# gfx1250 backward on a pre-split hi + lo pair (``_split``), formed once instead of in every workgroup of
# both GEMMs. The row block and the split count of dW stay those of ``_dw_config``: they fix each
# output's summation order.
_SPLIT_BLOCK = 4096
_DX_SPLIT_LAUNCH = (128, 256, {"num_warps": 8, "num_stages": 1})
_DW_SPLIT_BLOCK_H, _DW_SPLIT_STAGES = 64, 3


def _dw_split_warps(num_experts: int) -> int:
    return 4 if num_experts >= 256 else 8


@direct_launch
@triton.jit
def _router_fwd_kernel(
    X, W, O, M, sxm, swn, som, K: tl.constexpr, N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr
):
    """O[M, N] (fp32) = X[M, K] @ W[N, K]^T; N is the whole expert dimension."""
    pid = tl.program_id(0)
    rm = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = tl.arange(0, N)
    rk = tl.arange(0, BLOCK_K)
    mmask = rm < M
    acc = tl.zeros((BLOCK_M, N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        x = tl.load(X + rm[:, None] * sxm + (k0 + rk)[None, :], mask=mmask[:, None], other=0.0)
        w = tl.load(W + rn[None, :] * swn + (k0 + rk)[:, None])
        acc += tl.dot(x, w)
    tl.store(O + rm[:, None] * som + rn[None, :], acc, mask=mmask[:, None])


@direct_launch
@triton.jit
def _router_dx_kernel(
    G, W, DX, M, sgm, swn, sdm, N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr
):
    """DX[M, H] (bf16) = G[M, N] (fp32, as bf16 hi + lo) @ W[N, H] (bf16)."""
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rh = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    rn = tl.arange(0, N)
    mmask = rm < M
    g = tl.load(G + rm[:, None] * sgm + rn[None, :], mask=mmask[:, None], other=0.0)
    w = tl.load(W + rn[:, None] * swn + rh[None, :])
    g_hi = g.to(tl.bfloat16)
    acc = tl.dot(g_hi, w)
    acc += tl.dot((g - g_hi.to(tl.float32)).to(tl.bfloat16), w)
    tl.store(DX + rm[:, None] * sdm + rh[None, :], acc.to(tl.bfloat16), mask=mmask[:, None])


@triton.jit
def _router_dw_kernel(
    G, X, P, M, sgm, sxm, sps, spn, N: tl.constexpr, M_PER_SPLIT, BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr
):
    """P[s, N, H] (fp32) = G[rows of split s, N]^T @ X[rows of split s, H] (G as bf16 hi + lo)."""
    pid_h = tl.program_id(0)
    pid_s = tl.program_id(1)
    rn = tl.arange(0, N)
    rh = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    acc = tl.zeros((N, BLOCK_H), dtype=tl.float32)
    m_start = pid_s * M_PER_SPLIT
    for m0 in range(m_start, m_start + M_PER_SPLIT, BLOCK_M):
        rm = m0 + tl.arange(0, BLOCK_M)
        mmask = rm < M
        g = tl.load(G + rm[None, :] * sgm + rn[:, None], mask=mmask[None, :], other=0.0)
        x = tl.load(X + rm[:, None] * sxm + rh[None, :], mask=mmask[:, None], other=0.0)
        g_hi = g.to(tl.bfloat16)
        acc += tl.dot(g_hi, x)
        acc += tl.dot((g - g_hi.to(tl.float32)).to(tl.bfloat16), x)
    tl.store(P + pid_s * sps + rn[:, None] * spn + rh[None, :], acc)


@direct_launch
@triton.jit
def _router_split_kernel(G, HI, LO, numel, BLOCK: tl.constexpr):
    """HI, LO (bf16) = the hi + lo pair of G (fp32), formed as the kernels above form it."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    g = tl.load(G + offs, mask=mask)
    hi = g.to(tl.bfloat16)
    tl.store(HI + offs, hi, mask=mask)
    tl.store(LO + offs, (g - hi.to(tl.float32)).to(tl.bfloat16), mask=mask)


@direct_launch
@triton.jit
def _router_dx_split_kernel(
    GH, GL, W, DX, M, sgm, swn, sdm, N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr
):
    """DX[M, H] (bf16) = (GH + GL)[M, N] @ W[N, H]."""
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rh = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    rn = tl.arange(0, N)
    mmask = rm < M
    gh = tl.load(GH + rm[:, None] * sgm + rn[None, :], mask=mmask[:, None], other=0.0)
    gl = tl.load(GL + rm[:, None] * sgm + rn[None, :], mask=mmask[:, None], other=0.0)
    w = tl.load(W + rn[:, None] * swn + rh[None, :])
    acc = tl.dot(gh, w)
    acc += tl.dot(gl, w)
    tl.store(DX + rm[:, None] * sdm + rh[None, :], acc.to(tl.bfloat16), mask=mmask[:, None])


@triton.jit
def _router_dw_split_kernel(
    GH,
    GL,
    X,
    P,
    M,
    sgm,
    sxm,
    sps,
    spn,
    N: tl.constexpr,
    M_PER_SPLIT,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """P[s, N, H] (fp32) = (GH + GL)[rows of split s, N]^T @ X[rows of split s, H], the products summed
    in the order of ``_router_dw_kernel``."""
    pid_h = tl.program_id(0)
    pid_s = tl.program_id(1)
    rn = tl.arange(0, N)
    rh = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    acc = tl.zeros((N, BLOCK_H), dtype=tl.float32)
    m_start = pid_s * M_PER_SPLIT
    for m0 in range(m_start, m_start + M_PER_SPLIT, BLOCK_M):
        rm = m0 + tl.arange(0, BLOCK_M)
        mmask = rm < M
        gh = tl.load(GH + rm[None, :] * sgm + rn[:, None], mask=mmask[None, :], other=0.0)
        gl = tl.load(GL + rm[None, :] * sgm + rn[:, None], mask=mmask[None, :], other=0.0)
        x = tl.load(X + rm[:, None] * sxm + rh[None, :], mask=mmask[:, None], other=0.0)
        acc += tl.dot(gh, x)
        acc += tl.dot(gl, x)
    tl.store(P + pid_s * sps + rn[:, None] * spn + rh[None, :], acc)


def supported(inp: torch.Tensor, weight: torch.Tensor, bias, router_dtype) -> bool:
    """Whether these kernels take the router GEMM of ``inp`` [..., hidden] and ``weight`` [N, hidden]."""
    n, k = weight.shape
    return (
        router_dtype == torch.float32
        and inp.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and bias is None
        and inp.is_cuda
        and weight.is_contiguous()
        and inp.shape[-1] == k
        and 16 <= n <= 256
        and n & (n - 1) == 0
        # the tiles along hidden are not masked: hidden is a multiple of the widest (gfx1250's dX, 256)
        and k % 256 == 0
        # the kernels index with int32 offsets
        and inp.numel() < 2**31
    )


def forward(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """FP32 logits [M, N] = ``x`` [M, K] @ ``w`` [N, K]^T, for operands :func:`supported` takes."""
    out = torch.empty(x.shape[0], w.shape[0], dtype=torch.float32, device=x.device)
    block_k, launch = _fwd_launch(x.shape[1], w.shape[0], is_gfx1250())
    _router_fwd_kernel[(triton.cdiv(x.shape[0], _FWD_BLOCK_M),)](
        x,
        w,
        out,
        x.shape[0],
        x.stride(0),
        w.stride(0),
        out.stride(0),
        K=x.shape[1],
        N=w.shape[0],
        BLOCK_M=_FWD_BLOCK_M,
        BLOCK_K=block_k,
        **launch,
    )
    return out


def backward(g: torch.Tensor, x: torch.Tensor, w: torch.Tensor):
    """(dX [M, K] bf16, dW [N, K] in ``w``'s dtype) for FP32 dlogits ``g`` [M, N] of :func:`forward`."""
    if is_gfx1250():
        hi, lo = _split(g)
        return _dx_split(hi, lo, w), _dw_split(hi, lo, x).to(w.dtype)
    return _dx(g, w), _dw(g, x).to(w.dtype)


@functools.lru_cache(maxsize=None)
def _lds_bytes(device: int) -> int:
    """The LDS a workgroup may use on GPU ``device``, the limit Triton checks a kernel against."""
    return triton.runtime.driver.active.utils.get_device_properties(device)["max_shared_mem"]


def _dx_tile(n: int, device: int):
    """(BLOCK_M, BLOCK_H) of the dX kernel for ``n`` experts: the widest tile whose operands fit in LDS."""
    for block_m, block_h in _DX_TILES:
        if 2 * (block_m + block_h) * n <= _lds_bytes(device):
            return block_m, block_h
    return _DX_TILES[-1]


def _dx(g: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    dx = torch.empty(g.shape[0], w.shape[1], dtype=torch.bfloat16, device=g.device)
    block_m, block_h = _dx_tile(w.shape[0], g.device.index)
    _router_dx_kernel[(triton.cdiv(g.shape[0], block_m), w.shape[1] // block_h)](
        g,
        w,
        dx,
        g.shape[0],
        g.stride(0),
        w.stride(0),
        dx.stride(0),
        N=w.shape[0],
        BLOCK_M=block_m,
        BLOCK_H=block_h,
        num_warps=_DX_WARPS,
    )
    return dx


def _dw(g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    m = g.shape[0]
    block_m, block_h, splits, warps = _dw_config(g.shape[1])
    per = triton.cdiv(triton.cdiv(m, splits), block_m) * block_m
    p = torch.empty(splits, g.shape[1], x.shape[1], dtype=torch.float32, device=g.device)
    _router_dw_kernel[(x.shape[1] // block_h, splits)](
        g,
        x,
        p,
        m,
        g.stride(0),
        x.stride(0),
        p.stride(0),
        p.stride(1),
        N=g.shape[1],
        M_PER_SPLIT=per,
        BLOCK_M=block_m,
        BLOCK_H=block_h,
        num_warps=warps,
    )
    return p.sum(0)


def _split(g: torch.Tensor):
    hi = torch.empty(g.shape, dtype=torch.bfloat16, device=g.device)
    lo = torch.empty_like(hi)
    _router_split_kernel[(triton.cdiv(g.numel(), _SPLIT_BLOCK),)](g, hi, lo, g.numel(), BLOCK=_SPLIT_BLOCK)
    return hi, lo


def split2(t: torch.Tensor):
    """The BF16 hi + lo pair of the contiguous FP32 tensor ``t`` (fewer than 2**31 elements):
    hi = bf16(t), lo = bf16(t - hi), so hi + lo == t to 16 significant bits. One launch."""
    return _split(t)


def _dx_split(hi: torch.Tensor, lo: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    dx = torch.empty(hi.shape[0], w.shape[1], dtype=torch.bfloat16, device=hi.device)
    block_m, block_h, launch = _DX_SPLIT_LAUNCH
    _router_dx_split_kernel[(triton.cdiv(hi.shape[0], block_m), w.shape[1] // block_h)](
        hi,
        lo,
        w,
        dx,
        hi.shape[0],
        hi.stride(0),
        w.stride(0),
        dx.stride(0),
        N=w.shape[0],
        BLOCK_M=block_m,
        BLOCK_H=block_h,
        **launch,
    )
    return dx


def _dw_split(hi: torch.Tensor, lo: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    m = hi.shape[0]
    block_m, _, splits, _ = _dw_config(hi.shape[1])
    per = triton.cdiv(triton.cdiv(m, splits), block_m) * block_m
    p = torch.empty(splits, hi.shape[1], x.shape[1], dtype=torch.float32, device=hi.device)
    _router_dw_split_kernel[(x.shape[1] // _DW_SPLIT_BLOCK_H, splits)](
        hi,
        lo,
        x,
        p,
        m,
        hi.stride(0),
        x.stride(0),
        p.stride(0),
        p.stride(1),
        N=hi.shape[1],
        M_PER_SPLIT=per,
        BLOCK_M=block_m,
        BLOCK_H=_DW_SPLIT_BLOCK_H,
        num_warps=_dw_split_warps(hi.shape[1]),
        num_stages=_DW_SPLIT_STAGES,
    )
    return p.sum(0)


# ---- FP32 router weight (Muse Spark keeps the router weight in FP32, as HF does); gfx1250 only ----
#
# The FP32 weight W enters the BF16 MMAs as three BF16 pieces W = W1 + W2 + W3 (each the BF16 rounding of what
# the previous ones left: 3 x 8 mantissa bits cover FP32's 24, and BF16 has FP32's exponent range), the FP32
# dlogits as three pieces G1 + G2 + G3 likewise. x is BF16, so every product is exact; only the FP32 summation
# order differs from an FP32 GEMM. Forward: all three weight pieces. dX (rounded to BF16): G1 W1 + G1 W2 + G2 W1,
# the dropped terms being ~2^-16 relative. dW (FP32): G1^T x + G2^T x + G3^T x over token splits, the partials
# summed in split order (into ``main_grad`` when given).


@direct_launch
@triton.jit
def _split3_kernel(T, P1, P2, P3, numel, BLOCK: tl.constexpr):
    """P1 + P2 + P3 (bf16) = T (fp32): each piece the bf16 rounding of what the previous ones left."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    t = tl.load(T + offs, mask=mask)
    p1 = t.to(tl.bfloat16)
    r = t - p1.to(tl.float32)
    p2 = r.to(tl.bfloat16)
    tl.store(P1 + offs, p1, mask=mask)
    tl.store(P2 + offs, p2, mask=mask)
    tl.store(P3 + offs, (r - p2.to(tl.float32)).to(tl.bfloat16), mask=mask)


@direct_launch
@triton.jit
def _router_fwd_w3_kernel(
    X,
    W1,
    W2,
    W3,
    O,
    M,
    sxm,
    swn,
    som,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """O[M, N] (fp32) = X[M, K] @ (W1 + W2 + W3)[N, K]^T, one BLOCK_M x BLOCK_N tile per program, the programs of
    one expert block next to each other."""
    pid = tl.program_id(0)
    row_blocks = tl.cdiv(M, BLOCK_M)
    rm = (pid % row_blocks) * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = (pid // row_blocks) * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    mmask = rm < M
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        x = tl.load(X + rm[:, None] * sxm + (k0 + rk)[None, :], mask=mmask[:, None], other=0.0)
        wo = rn[None, :] * swn + (k0 + rk)[:, None]
        acc += tl.dot(x, tl.load(W1 + wo))
        acc += tl.dot(x, tl.load(W2 + wo))
        acc += tl.dot(x, tl.load(W3 + wo))
    tl.store(O + rm[:, None] * som + rn[None, :], acc, mask=mmask[:, None])


@triton.jit
def _router_dx_w2_term(acc, G, W, rm, rh, mmask, sgm, swn, N: tl.constexpr, BLOCK_N: tl.constexpr):
    rn = tl.arange(0, BLOCK_N)
    for n0 in range(0, N, BLOCK_N):
        g = tl.load(G + rm[:, None] * sgm + (n0 + rn)[None, :], mask=mmask[:, None], other=0.0)
        acc += tl.dot(g, tl.load(W + (n0 + rn)[:, None] * swn + rh[None, :]))
    return acc


@direct_launch
@triton.jit
def _router_dx_w2_kernel(
    G1,
    G2,
    W1,
    W2,
    DX,
    M,
    sgm,
    swn,
    sdm,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """DX[M, H] (bf16) = G1 W1 + G1 W2 + G2 W1 (G: the fp32 dlogits' pieces, W: the fp32 weight's), each term summed
    over the experts in BLOCK_N steps into one accumulator, term after term: the order of one dot over all N.
    """
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rh = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mmask = rm < M
    acc = tl.zeros((BLOCK_M, BLOCK_H), dtype=tl.float32)
    acc = _router_dx_w2_term(acc, G1, W1, rm, rh, mmask, sgm, swn, N, BLOCK_N)
    acc = _router_dx_w2_term(acc, G1, W2, rm, rh, mmask, sgm, swn, N, BLOCK_N)
    acc = _router_dx_w2_term(acc, G2, W1, rm, rh, mmask, sgm, swn, N, BLOCK_N)
    tl.store(DX + rm[:, None] * sdm + rh[None, :], acc.to(tl.bfloat16), mask=mmask[:, None])


@triton.jit
def _router_dw_g3_kernel(
    G1,
    G2,
    G3,
    X,
    P,
    M,
    sgm,
    sxm,
    sps,
    spn,
    M_PER_SPLIT,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """P[s, N, H] (fp32) = (G1 + G2 + G3)[rows of split s, N]^T @ X[rows of split s, H], one BLOCK_N x BLOCK_H tile
    per program."""
    pid_h = tl.program_id(0)
    pid_s = tl.program_id(1)
    rn = tl.program_id(2) * BLOCK_N + tl.arange(0, BLOCK_N)
    rh = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    acc = tl.zeros((BLOCK_N, BLOCK_H), dtype=tl.float32)
    m_start = pid_s * M_PER_SPLIT
    for m0 in range(m_start, m_start + M_PER_SPLIT, BLOCK_M):
        rm = m0 + tl.arange(0, BLOCK_M)
        mmask = rm < M
        go = rm[None, :] * sgm + rn[:, None]
        x = tl.load(X + rm[:, None] * sxm + rh[None, :], mask=mmask[:, None], other=0.0)
        acc += tl.dot(tl.load(G1 + go, mask=mmask[None, :], other=0.0), x)
        acc += tl.dot(tl.load(G2 + go, mask=mmask[None, :], other=0.0), x)
        acc += tl.dot(tl.load(G3 + go, mask=mmask[None, :], other=0.0), x)
    tl.store(P + pid_s * sps + rn[:, None] * spn + rh[None, :], acc)


@direct_launch
@triton.jit
def _router_dw_finish_kernel(P, OUT, splits, numel, ACCUM: tl.constexpr, BLOCK: tl.constexpr):
    """OUT (fp32) = (or +=, with ACCUM) the sum of P[0..splits) in split order."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    part = P + offs
    for _ in range(0, splits):
        acc += tl.load(part, mask=mask, other=0.0)
        part += numel
    if ACCUM:
        acc += tl.load(OUT + offs, mask=mask, other=0.0)
    tl.store(OUT + offs, acc, mask=mask)


_FINISH_BLOCK = 4096


def supported_fp32_weight(inp: torch.Tensor, weight: torch.Tensor, bias) -> bool:
    """Whether the FP32-weight kernels take the FP32 router GEMM of BF16 ``inp`` [..., hidden] and FP32
    ``weight`` [N, hidden] (the shapes of :func:`supported`). gfx1250 only: their tiles hold three BF16
    pieces of W (forward) and are sized for its LDS; elsewhere the FP32 GEMM runs."""
    n, k = weight.shape
    return (
        inp.dtype == torch.bfloat16
        and weight.dtype == torch.float32
        and bias is None
        and inp.is_cuda
        and weight.is_cuda
        and is_gfx1250()
        and weight.is_contiguous()
        and inp.shape[-1] == k
        and 16 <= n <= 256
        and n & (n - 1) == 0
        and k % 256 == 0
        and inp.numel() < 2**31
    )


def split3(t: torch.Tensor):
    """The three BF16 pieces of the contiguous FP32 tensor ``t``: P1 + P2 + P3 == t."""
    pieces = torch.empty((3,) + tuple(t.shape), dtype=torch.bfloat16, device=t.device)
    _split3_kernel[(triton.cdiv(t.numel(), _SPLIT_BLOCK),)](
        t, pieces[0], pieces[1], pieces[2], t.numel(), BLOCK=_SPLIT_BLOCK
    )
    return pieces


def _fwd_w3_launch(k: int, n: int):
    """(BLOCK_K, launch kwargs) of the three-piece forward: the stages hold x's tile and three of W's."""
    for block_k in (256, 128):
        if k % block_k == 0 and _FWD_STAGES * (_FWD_BLOCK_M + 3 * n) * block_k * 2 <= _FWD_LDS_BUDGET:
            return block_k, {"num_warps": 4, "num_stages": _FWD_STAGES}
    return _FWD_BLOCK_K, {"num_warps": 4}


# The three-piece forward's (BLOCK_M, BLOCK_N, launch kwargs) by expert count, where a tile narrower than all experts
# was faster (gfx1250, 4096 tokens x 8192 hidden, 256 experts: -42%). BLOCK_K stays _fwd_w3_launch's for the whole
# expert count, so every logit sums the same k-steps in the same order: the same bits as one tile of all experts.
_FWD_W3_TILES = {256: (64, 64, {"num_warps": 4, "num_stages": 3})}


def _fwd_w3_tile(k: int, n: int):
    """(BLOCK_M, BLOCK_N, BLOCK_K, launch kwargs) of the three-piece forward for K = ``k`` and ``n`` experts."""
    block_k, launch = _fwd_w3_launch(k, n)
    block_m, block_n, tiled = _FWD_W3_TILES.get(n, (_FWD_BLOCK_M, n, launch))
    return block_m, block_n, block_k, tiled


def forward_fp32_weight(x: torch.Tensor, w_pieces: torch.Tensor) -> torch.Tensor:
    """FP32 logits [M, N] = BF16 ``x`` [M, K] @ W^T for the FP32 weight W given as :func:`split3` pieces."""
    assert is_gfx1250(), "the FP32-weight router kernels serve gfx1250 only (see supported_fp32_weight)"
    n, k = w_pieces.shape[1], w_pieces.shape[2]
    out = torch.empty(x.shape[0], n, dtype=torch.float32, device=x.device)
    block_m, block_n, block_k, launch = _fwd_w3_tile(k, n)
    _router_fwd_w3_kernel[(triton.cdiv(x.shape[0], block_m) * (n // block_n),)](
        x,
        w_pieces[0],
        w_pieces[1],
        w_pieces[2],
        out,
        x.shape[0],
        x.stride(0),
        w_pieces.stride(1),
        out.stride(0),
        K=k,
        BLOCK_N=block_n,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        **launch,
    )
    return out


# The three-piece dW partials' (BLOCK_N, BLOCK_H, launch kwargs) by expert count, where a tile of part of the
# experts, pipelined, was faster (gfx1250, 256 experts: -25% at 4096 tokens x 8192 hidden for BLOCK_H 128, then
# -21% at 12288 tokens for the expert tile and three stages). The row block and the split count (_dw_config) fix
# each sum; the tile does not change it.
_DW_G3_TILES = {256: (128, 128, {"num_warps": 4, "num_stages": 3})}

# The three-piece dX's (BLOCK_M, BLOCK_H, BLOCK_N, launch kwargs) by expert count, where stepping over the experts
# in a pipelined loop was faster than holding all of them (gfx1250, 256 experts x 8192 hidden: -20% at 12288 tokens).
_DX_W2_TILES = {256: (128, 128, 64, {"num_warps": 4, "num_stages": 3})}


def _dx_w2_tile(n: int, device: int):
    """(BLOCK_M, BLOCK_H, BLOCK_N, launch kwargs) of the gfx1250 dX kernel: the tile of ``_DX_W2_TILES``, else the
    widest tile whose operands (g's two pieces, W's two, all ``n`` experts) fit in LDS."""
    if n in _DX_W2_TILES:
        return _DX_W2_TILES[n]
    for block_m, block_h in _DX_TILES:
        if 4 * (block_m + block_h) * n <= _lds_bytes(device):
            return block_m, block_h, n, {"num_warps": _DX_WARPS}
    return _DX_TILES[-1] + (n, {"num_warps": _DX_WARPS})


def _dw_g3_tile(n: int):
    """(BLOCK_N, BLOCK_H, launch kwargs) of the three-piece dW partials for ``n`` experts."""
    _, block_h, _, warps = _dw_config(n)
    return _DW_G3_TILES.get(n, (n, block_h, {"num_warps": warps}))


def backward_fp32_weight(g: torch.Tensor, x: torch.Tensor, w_pieces: torch.Tensor, main_grad=None):
    """(dX [M, K] bf16, dW [N, K] fp32) for FP32 dlogits ``g`` [M, N] of :func:`forward_fp32_weight`. With
    ``main_grad`` (the weight's FP32 [N, K] buffer) dW is added into it instead, and None is returned for it.
    """
    assert is_gfx1250(), "the FP32-weight router kernels serve gfx1250 only (see supported_fp32_weight)"
    g = g.contiguous()
    m, n = g.shape
    k = w_pieces.shape[2]
    gp = split3(g)
    dx = torch.empty(m, k, dtype=torch.bfloat16, device=g.device)
    block_m, block_h, block_n, launch = _dx_w2_tile(n, g.device.index)
    _router_dx_w2_kernel[(triton.cdiv(m, block_m), k // block_h)](
        gp[0],
        gp[1],
        w_pieces[0],
        w_pieces[1],
        dx,
        m,
        gp.stride(1),
        w_pieces.stride(1),
        dx.stride(0),
        N=n,
        BLOCK_M=block_m,
        BLOCK_H=block_h,
        BLOCK_N=block_n,
        **launch,
    )
    dw_block_m, _, splits, _ = _dw_config(n)
    dw_block_n, dw_block_h, dw_launch = _dw_g3_tile(n)
    per = triton.cdiv(triton.cdiv(m, splits), dw_block_m) * dw_block_m
    p = torch.empty(splits, n, k, dtype=torch.float32, device=g.device)
    _router_dw_g3_kernel[(k // dw_block_h, splits, n // dw_block_n)](
        gp[0],
        gp[1],
        gp[2],
        x,
        p,
        m,
        gp.stride(1),
        x.stride(0),
        p.stride(0),
        p.stride(1),
        M_PER_SPLIT=per,
        BLOCK_N=dw_block_n,
        BLOCK_M=dw_block_m,
        BLOCK_H=dw_block_h,
        **dw_launch,
    )
    accum = main_grad is not None
    dw = main_grad if accum else torch.empty(n, k, dtype=torch.float32, device=g.device)
    _router_dw_finish_kernel[(triton.cdiv(n * k, _FINISH_BLOCK),)](
        p, dw, splits, n * k, ACCUM=accum, BLOCK=_FINISH_BLOCK
    )
    return dx, (None if accum else dw)
