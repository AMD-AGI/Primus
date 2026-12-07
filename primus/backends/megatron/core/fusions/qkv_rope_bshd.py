###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""QKV split + RoPE + sbhd->bshd relayout in one kernel (and its backward in one kernel).

Megatron's GQA attention input path (no QK norm, RoPE on q and k, rotate-half):

    mixed_qkv [s, b, ng, (r + 2) * d]  --split-->  q [s, b, ng*r, d], k / v [s, b, ng, d]
    --RoPE (q, k)-->  --.contiguous() bshd for the attention kernel-->

costs a reshape copy (q), two RoPE kernels, three bshd copies in the forward and two RoPE kernels plus a
``torch.cat`` (the split's backward) in the backward. Here the forward reads ``mixed_qkv`` once and writes
q / k / v already rotated, in contiguous ``[b, s, h, d]`` storage; it returns them as ``[s, b, h, d]``
views (``permute(1, 0, 2, 3)``), so the sbhd attention wrapper hands bshd-contiguous tensors to the kernel
without a copy. The backward reads dq / dk / dv (bshd) once and writes d(mixed_qkv) in its own layout.

Math matches TE's fused RoPE (non-interleaved, fp32 compute):
    fwd: y[i] = x[i] * cos(f[i]) + rot[i] * sin(f[i]),          rot[i] = -x[i + d/2] (i < d/2), x[i - d/2]
    bwd: dx[i] = dy[i] * cos(f[i]) + drot[i],  drot[i] = dy[i + d/2] * sin(f[i + d/2])  (i < d/2)
                                                       = -dy[i - d/2] * sin(f[i - d/2]) (i >= d/2)
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _rot(lo, hi, c_lo, s_lo, c_hi, s_hi, SIGN: tl.constexpr):
    """fwd (SIGN=-1): y_lo = lo*c - hi*s, y_hi = hi*c + lo*s; bwd (SIGN=+1) with the partner's sin."""
    if SIGN < 0:
        return lo * c_lo + hi * (-s_lo), hi * c_hi + lo * s_hi
    return lo * c_lo + hi * s_hi, hi * c_hi + lo * (-s_lo)


@triton.jit
def _rope_heads(src, sstride, dst, dstride, NH: tl.constexpr, HALF: tl.constexpr, c_lo, s_lo, c_hi, s_hi,
                SIGN: tl.constexpr, ROT: tl.constexpr):
    """NH head vectors: src + sstride[h] + [0, 2*HALF) -> dst + dstride[h] + same."""
    j = tl.arange(0, HALF)[None, :]
    sp = src + sstride[:, None] + j
    dp = dst + dstride[:, None] + j
    lo = tl.load(sp)
    hi = tl.load(sp + HALF)
    if ROT:
        ylo, yhi = _rot(lo.to(tl.float32), hi.to(tl.float32), c_lo, s_lo, c_hi, s_hi, SIGN)
        tl.store(dp, ylo.to(dst.dtype.element_ty))
        tl.store(dp + HALF, yhi.to(dst.dtype.element_ty))
    else:
        tl.store(dp, lo)
        tl.store(dp + HALF, hi)


@triton.jit
def _qkv_rope_fwd_kernel(
    qkv_ptr,  # [S, B, NG, (R + 2) * D] contiguous
    freqs_ptr,  # [S, D] fp32 (angles)
    out_ptr,  # q [B, S, NG*R, D] | k [B, S, NG, D] | v [B, S, NG, D], one buffer
    S,
    B,
    k_off,
    v_off,
    NG: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    TOK: tl.constexpr,
    FMA: tl.constexpr,
):
    pid = tl.program_id(0)
    HALF: tl.constexpr = D // 2
    j = tl.arange(0, HALF)
    hq = tl.arange(0, NG * R)
    gk = tl.arange(0, NG)
    for t in tl.static_range(TOK):
        row = pid * TOK + t  # sbhd row = s * B + b
        s_idx = row // B
        b_idx = row % B
        orow = (b_idx * S + s_idx).to(tl.int64)
        src = qkv_ptr + row.to(tl.int64) * (NG * (R + 2) * D)
        f_lo = tl.load(freqs_ptr + s_idx * D + j)
        f_hi = tl.load(freqs_ptr + s_idx * D + HALF + j)
        c_lo = tl.cos(f_lo)[None, :]
        s_lo = tl.sin(f_lo)[None, :]
        c_hi = tl.cos(f_hi)[None, :]
        s_hi = tl.sin(f_hi)[None, :]
        qs = (hq // R) * ((R + 2) * D) + (hq % R) * D
        _rope_heads(src, qs, out_ptr + orow * (NG * R * D), hq * D, NG * R, HALF, c_lo, s_lo, c_hi, s_hi, -1, True)
        ks = gk * ((R + 2) * D) + R * D
        _rope_heads(src, ks, out_ptr + k_off + orow * (NG * D), gk * D, NG, HALF, c_lo, s_lo, c_hi, s_hi, -1, True)
        _rope_heads(src, ks + D, out_ptr + v_off + orow * (NG * D), gk * D, NG, HALF, c_lo, s_lo, c_hi, s_hi, -1,
                    False)


@triton.jit
def _qkv_rope_bwd_kernel(
    dq_ptr,  # [B, S, NG*R, D] contiguous
    dk_ptr,  # [B, S, NG, D]
    dv_ptr,  # [B, S, NG, D]
    freqs_ptr,  # [S, D] fp32
    dqkv_ptr,  # [S, B, NG, (R+2)*D]
    S,
    B,
    NG: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    TOK: tl.constexpr,
    FMA: tl.constexpr,
):
    pid = tl.program_id(0)
    HALF: tl.constexpr = D // 2
    j = tl.arange(0, HALF)
    hq = tl.arange(0, NG * R)
    gk = tl.arange(0, NG)
    for t in tl.static_range(TOK):
        row = pid * TOK + t
        s_idx = row // B
        b_idx = row % B
        irow = (b_idx * S + s_idx).to(tl.int64)
        dst = dqkv_ptr + row.to(tl.int64) * (NG * (R + 2) * D)
        f_lo = tl.load(freqs_ptr + s_idx * D + j)
        f_hi = tl.load(freqs_ptr + s_idx * D + HALF + j)
        c_lo = tl.cos(f_lo)[None, :]
        s_lo = tl.sin(f_lo)[None, :]
        c_hi = tl.cos(f_hi)[None, :]
        s_hi = tl.sin(f_hi)[None, :]
        qd = (hq // R) * ((R + 2) * D) + (hq % R) * D
        _rope_heads(dq_ptr + irow * (NG * R * D), hq * D, dst, qd, NG * R, HALF, c_lo, s_lo, c_hi, s_hi, 1, True)
        kd = gk * ((R + 2) * D) + R * D
        _rope_heads(dk_ptr + irow * (NG * D), gk * D, dst, kd, NG, HALF, c_lo, s_lo, c_hi, s_hi, 1, True)
        _rope_heads(dv_ptr + irow * (NG * D), gk * D, dst, kd + D, NG, HALF, c_lo, s_lo, c_hi, s_hi, 1, False)


_CFG = {"TOK": 1, "num_warps": 1, "FMA": False}


def _bshd(t):
    """[s, b, h, d] view -> contiguous [b, s, h, d] (free when t is a permute of bshd storage)."""
    return t.transpose(0, 1).contiguous()


class QKVRoPEBSHD(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, q_freqs, k_freqs, split_arg_list):
        S, B, NG, W = qkv.shape
        qw, kw, vw = split_arg_list
        D = kw
        assert vw == D and qw % D == 0 and qw + kw + vw == W, (split_arg_list, qkv.shape)
        R = qw // D
        assert q_freqs is k_freqs or torch.equal(q_freqs, k_freqs), "q/k freqs must match"
        freqs = q_freqs.reshape(q_freqs.shape[0], -1)[:S].float().contiguous()
        assert freqs.shape[1] == D, f"partial rotary not supported ({freqs.shape} vs d={D})"
        qkv = qkv.contiguous()
        nq = B * S * NG * R * D
        nk = B * S * NG * D
        buf = torch.empty(nq + 2 * nk, dtype=qkv.dtype, device=qkv.device)
        grid = (S * B // _CFG["TOK"],)
        _qkv_rope_fwd_kernel[grid](
            qkv, freqs, buf, S, B, nq, nq + nk, NG=NG, R=R, D=D, TOK=_CFG["TOK"], FMA=_CFG["FMA"],
            num_warps=_CFG["num_warps"],
        )
        q = buf[:nq].view(B, S, NG * R, D)
        k = buf[nq : nq + nk].view(B, S, NG, D)
        v = buf[nq + nk :].view(B, S, NG, D)
        ctx.save_for_backward(freqs)
        ctx.dims = (S, B, NG, R, D)
        return q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)

    @staticmethod
    def backward(ctx, dq, dk, dv):
        (freqs,) = ctx.saved_tensors
        S, B, NG, R, D = ctx.dims
        dq, dk, dv = _bshd(dq), _bshd(dk), _bshd(dv)
        dqkv = torch.empty((S, B, NG, (R + 2) * D), dtype=dq.dtype, device=dq.device)
        grid = (S * B // _CFG["TOK"],)
        _qkv_rope_bwd_kernel[grid](
            dq, dk, dv, freqs, dqkv, S, B, NG=NG, R=R, D=D, TOK=_CFG["TOK"], FMA=_CFG["FMA"],
            num_warps=_CFG["num_warps"],
        )
        return dqkv, None, None, None


def qkv_rope_bshd(qkv, q_freqs, k_freqs, qkv_split_arg_list, *args, **kwargs):
    """Drop-in for TE's apply_fused_qkv_rotary_pos_emb (sbhd, non-interleaved, no cp / offsets).
    Returns q [s, b, ng*r, d], k / v [s, b, ng, d] as views of bshd-contiguous storage."""
    assert not args and not kwargs.get("interleaved", False) and kwargs.get("cp_size", 1) == 1
    assert kwargs.get("start_positions") is None and kwargs.get("tensor_format", "sbhd") == "sbhd"
    return QKVRoPEBSHD.apply(qkv, q_freqs, k_freqs, list(qkv_split_arg_list))


@triton.jit
def _swap01_kernel(x_ptr, y_ptr, D0, D1, W: tl.constexpr, ROWS: tl.constexpr, BW: tl.constexpr):
    """x [D0, D1, W] contiguous -> y [D1, D0, W] contiguous; ROWS output rows per program."""
    pid = tl.program_id(0)
    w = tl.arange(0, BW)
    for r in tl.static_range(ROWS):
        orow = pid * ROWS + r  # = i1 * D0 + i0
        i1 = orow // D0
        i0 = orow % D0
        irow = (i0 * D1 + i1).to(tl.int64)
        for w0 in tl.static_range(0, W, BW):
            v = tl.load(x_ptr + irow * W + w0 + w)
            tl.store(y_ptr + orow.to(tl.int64) * W + w0 + w, v)


_SWAP_CFG = {"ROWS": 2, "BW": 4096, "num_warps": 8}


def swap01(x):
    """[D0, D1, ...] contiguous -> contiguous [D1, D0, ...] (a row-permute copy at HBM speed)."""
    x = x.contiguous()
    D0, D1 = x.shape[0], x.shape[1]
    W = x[0, 0].numel()
    y = torch.empty((D1, D0) + tuple(x.shape[2:]), dtype=x.dtype, device=x.device)
    rows = _SWAP_CFG["ROWS"] if (D0 * D1) % _SWAP_CFG["ROWS"] == 0 else 1
    bw = min(_SWAP_CFG["BW"], W)
    assert W % bw == 0 and bw & (bw - 1) == 0, W
    _swap01_kernel[(D0 * D1 // rows,)](x, y, D0, D1, W=W, ROWS=rows, BW=bw, num_warps=_SWAP_CFG["num_warps"])
    return y


class Swap01(torch.autograd.Function):
    """Materialised transpose(0, 1) whose backward is the same fast copy (keeps dO bshd-contiguous)."""

    @staticmethod
    def forward(ctx, x):
        return swap01(x)

    @staticmethod
    def backward(ctx, g):
        return swap01(g)
