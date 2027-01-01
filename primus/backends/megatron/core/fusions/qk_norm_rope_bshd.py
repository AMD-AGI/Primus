###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""QKV split + per-head Q/K RMSNorm + RoPE + sbhd->bshd relayout in one Triton kernel (fwd and bwd).

Used for Qwen3 (head_dim 128) and GPT-OSS (head_dim 64) when ``PRIMUS_QK_NORM_ROPE_TRITON=1``.
On gfx1250, Turbo's FlyDSL ``fused_qkv_rmsnorm_rope`` may already accept head_dim 128 but can be
slower than this Triton path; on older Turbo builds FlyDSL is gfx950-only. Megatron's unfused path
otherwise runs: QKV split + reshape copy, two RMSNorm kernels, two TE RoPE kernels, and bshd
``.contiguous()`` copies in front of attention.

    fwd: n = x * rstd * g  (rstd = 1/sqrt(mean(x^2) + eps), fp32),  y = rope(n)    [q, k];  v copied
    bwd: dn = rope^T(dy);  dx = rstd * (dn*g - xhat * mean(dn*g*xhat)),  dg = sum_rows(dn * xhat)

q / k / v are returned as [s, b, h, d] views of bshd-contiguous storage; the backward reads dq / dk /
dv with any (s, b, h) strides and writes d(mixed_qkv) plus per-program dgamma partials.

Constraints (see ``qk_norm_rope_bshd_supported``): full rotary only, ``(S*B) % TOK == 0``, and
power-of-two Triton arange extents over ``D/2``, ``NG``, and ``NG*R``.
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _rope_fwd(lo, hi, c_lo, s_lo, c_hi, s_hi):
    return lo * c_lo - hi * s_lo, hi * c_hi + lo * s_hi


@triton.jit
def _rope_bwd(dlo, dhi, c_lo, s_lo, c_hi, s_hi):
    # transpose of [[c_lo, -s_lo], [s_hi, c_hi]]
    return dlo * c_lo + dhi * s_hi, dhi * c_hi - dlo * s_lo


@triton.jit
def _fwd_heads(src, sstride, dst, dstride, g_lo, g_hi, c_lo, s_lo, c_hi, s_hi, eps, HALF: tl.constexpr):
    j = tl.arange(0, HALF)[None, :]
    sp = src + sstride[:, None] + j
    lo = tl.load(sp).to(tl.float32)
    hi = tl.load(sp + HALF).to(tl.float32)
    ms = (tl.sum(lo * lo, axis=1) + tl.sum(hi * hi, axis=1)) / (2 * HALF)
    rstd = tl.rsqrt(ms + eps)[:, None]
    nlo = lo * rstd * g_lo
    nhi = hi * rstd * g_hi
    ylo, yhi = _rope_fwd(nlo, nhi, c_lo, s_lo, c_hi, s_hi)
    dp = dst + dstride[:, None] + j
    tl.store(dp, ylo.to(dst.dtype.element_ty))
    tl.store(dp + HALF, yhi.to(dst.dtype.element_ty))


@triton.jit
def _bwd_heads(dy, dystride, x, xstride, dx, g_lo, g_hi, c_lo, s_lo, c_hi, s_hi, eps, HALF: tl.constexpr):
    """returns per-column dgamma partials (lo, hi) summed over these heads."""
    j = tl.arange(0, HALF)[None, :]
    xp = x + xstride[:, None] + j
    lo = tl.load(xp).to(tl.float32)
    hi = tl.load(xp + HALF).to(tl.float32)
    ms = (tl.sum(lo * lo, axis=1) + tl.sum(hi * hi, axis=1)) / (2 * HALF)
    rstd = tl.rsqrt(ms + eps)[:, None]
    xlo = lo * rstd
    xhi = hi * rstd
    dp = dy + dystride[:, None] + j
    dlo = tl.load(dp).to(tl.float32)
    dhi = tl.load(dp + HALF).to(tl.float32)
    nlo, nhi = _rope_bwd(dlo, dhi, c_lo, s_lo, c_hi, s_hi)
    glo = nlo * g_lo
    ghi = nhi * g_hi
    m = ((tl.sum(glo * xlo, axis=1) + tl.sum(ghi * xhi, axis=1)) / (2 * HALF))[:, None]
    dxlo = rstd * (glo - xlo * m)
    dxhi = rstd * (ghi - xhi * m)
    op = dx + xstride[:, None] + j
    tl.store(op, dxlo.to(dx.dtype.element_ty))
    tl.store(op + HALF, dxhi.to(dx.dtype.element_ty))
    return tl.sum(nlo * xlo, axis=0), tl.sum(nhi * xhi, axis=0)


@triton.jit
def _fwd_kernel(
    qkv_ptr,
    freqs_ptr,
    qg_ptr,
    kg_ptr,
    out_ptr,
    S,
    B,
    k_off,
    v_off,
    eps,
    NG: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    TOK: tl.constexpr,
):
    pid = tl.program_id(0)
    HALF: tl.constexpr = D // 2
    j = tl.arange(0, HALF)
    hq = tl.arange(0, NG * R)
    gk = tl.arange(0, NG)
    qg_lo = tl.load(qg_ptr + j).to(tl.float32)[None, :]
    qg_hi = tl.load(qg_ptr + HALF + j).to(tl.float32)[None, :]
    kg_lo = tl.load(kg_ptr + j).to(tl.float32)[None, :]
    kg_hi = tl.load(kg_ptr + HALF + j).to(tl.float32)[None, :]
    qs = (hq // R) * ((R + 2) * D) + (hq % R) * D
    ks = gk * ((R + 2) * D) + R * D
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
        _fwd_heads(
            src, qs, out_ptr + orow * (NG * R * D), hq * D, qg_lo, qg_hi, c_lo, s_lo, c_hi, s_hi, eps, HALF
        )
        _fwd_heads(
            src,
            ks,
            out_ptr + k_off + orow * (NG * D),
            gk * D,
            kg_lo,
            kg_hi,
            c_lo,
            s_lo,
            c_hi,
            s_hi,
            eps,
            HALF,
        )
        jj = tl.arange(0, D)[None, :]
        v = tl.load(src + (ks + D)[:, None] + jj)
        tl.store(out_ptr + v_off + orow * (NG * D) + (gk * D)[:, None] + jj, v)


@triton.jit
def _bwd_kernel(
    dq_ptr,
    dk_ptr,
    dv_ptr,
    sq_s,
    sq_b,
    sq_h,
    sk_s,
    sk_b,
    sk_h,
    sv_s,
    sv_b,
    sv_h,
    qkv_ptr,
    freqs_ptr,
    qg_ptr,
    kg_ptr,
    dqkv_ptr,
    dgq_ptr,
    dgk_ptr,
    B,
    eps,
    NG: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    TOK: tl.constexpr,
):
    pid = tl.program_id(0)
    HALF: tl.constexpr = D // 2
    j = tl.arange(0, HALF)
    hq = tl.arange(0, NG * R)
    gk = tl.arange(0, NG)
    qg_lo = tl.load(qg_ptr + j).to(tl.float32)[None, :]
    qg_hi = tl.load(qg_ptr + HALF + j).to(tl.float32)[None, :]
    kg_lo = tl.load(kg_ptr + j).to(tl.float32)[None, :]
    kg_hi = tl.load(kg_ptr + HALF + j).to(tl.float32)[None, :]
    qs = (hq // R) * ((R + 2) * D) + (hq % R) * D
    ks = gk * ((R + 2) * D) + R * D
    aq_lo = tl.zeros([HALF], dtype=tl.float32)
    aq_hi = tl.zeros([HALF], dtype=tl.float32)
    ak_lo = tl.zeros([HALF], dtype=tl.float32)
    ak_hi = tl.zeros([HALF], dtype=tl.float32)
    for t in tl.static_range(TOK):
        row = pid * TOK + t
        s_idx = row // B
        b_idx = row % B
        s64 = s_idx.to(tl.int64)
        b64 = b_idx.to(tl.int64)
        roff = row.to(tl.int64) * (NG * (R + 2) * D)
        f_lo = tl.load(freqs_ptr + s_idx * D + j)
        f_hi = tl.load(freqs_ptr + s_idx * D + HALF + j)
        c_lo = tl.cos(f_lo)[None, :]
        s_lo = tl.sin(f_lo)[None, :]
        c_hi = tl.cos(f_hi)[None, :]
        s_hi = tl.sin(f_hi)[None, :]
        a, b = _bwd_heads(
            dq_ptr + s64 * sq_s + b64 * sq_b,
            hq * sq_h,
            qkv_ptr + roff,
            qs,
            dqkv_ptr + roff,
            qg_lo,
            qg_hi,
            c_lo,
            s_lo,
            c_hi,
            s_hi,
            eps,
            HALF,
        )
        aq_lo += a
        aq_hi += b
        a, b = _bwd_heads(
            dk_ptr + s64 * sk_s + b64 * sk_b,
            gk * sk_h,
            qkv_ptr + roff,
            ks,
            dqkv_ptr + roff,
            kg_lo,
            kg_hi,
            c_lo,
            s_lo,
            c_hi,
            s_hi,
            eps,
            HALF,
        )
        ak_lo += a
        ak_hi += b
        jj = tl.arange(0, D)[None, :]
        dv = tl.load(dv_ptr + s64 * sv_s + b64 * sv_b + (gk * sv_h)[:, None] + jj)
        tl.store(dqkv_ptr + roff + (ks + D)[:, None] + jj, dv)
    tl.store(dgq_ptr + pid * D + j, aq_lo)
    tl.store(dgq_ptr + pid * D + HALF + j, aq_hi)
    tl.store(dgk_ptr + pid * D + j, ak_lo)
    tl.store(dgk_ptr + pid * D + HALF + j, ak_hi)


@triton.jit
def _bwd2_heads(dy, dystride, x, xstride, dx, g, c, sw, eps, HALF: tl.constexpr):
    """[H, 2, HALF] tiles (k = lo / hi half); the rotate-half partner comes from a second (cache-hit) load at the
    swapped half. Returns the per-element dgamma terms dn * xhat [H, 2, HALF] (summed over rows by the caller).
    """
    k = tl.arange(0, 2)[None, :, None]
    j = tl.arange(0, HALF)[None, None, :]
    o = k * HALF + j
    osw = (1 - k) * HALF + j
    xv = tl.load(x + xstride[:, None, None] + o).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(tl.sum(xv * xv, axis=2), axis=1) / (2 * HALF) + eps)[:, None, None]
    xh = xv * rstd
    dp = dy + dystride[:, None, None]
    n = tl.load(dp + o).to(tl.float32) * c + tl.load(dp + osw).to(tl.float32) * sw
    gg = n * g
    m = (tl.sum(tl.sum(gg * xh, axis=2), axis=1) / (2 * HALF))[:, None, None]
    tl.store(dx + xstride[:, None, None] + o, (rstd * (gg - xh * m)).to(dx.dtype.element_ty))
    return n * xh


@triton.jit
def _bwd_kernel2(
    dq_ptr,
    dk_ptr,
    dv_ptr,
    sq_s,
    sq_b,
    sq_h,
    sk_s,
    sk_b,
    sk_h,
    sv_s,
    sv_b,
    sv_h,
    qkv_ptr,
    freqs_ptr,
    qg_ptr,
    kg_ptr,
    dqkv_ptr,
    dgq_ptr,
    dgk_ptr,
    B,
    eps,
    RPP,
    NG: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
):
    """persistent over RPP sbhd rows; dgamma partials kept per element in registers, reduced once per program."""
    pid = tl.program_id(0)
    HALF: tl.constexpr = D // 2
    k = tl.arange(0, 2)[None, :, None]
    j = tl.arange(0, HALF)[None, None, :]
    o = k * HALF + j
    osw = (1 - k) * HALF + j
    sgn = (1 - 2 * k).to(tl.float32)
    hq = tl.arange(0, NG * R)
    gk = tl.arange(0, NG)
    qg = tl.load(qg_ptr + o).to(tl.float32)
    kg = tl.load(kg_ptr + o).to(tl.float32)
    qs = (hq // R) * ((R + 2) * D) + (hq % R) * D
    ks = gk * ((R + 2) * D) + R * D
    aq = tl.zeros([NG * R, 2, HALF], dtype=tl.float32)
    ak = tl.zeros([NG, 2, HALF], dtype=tl.float32)
    jj = tl.arange(0, D)[None, :]
    for row in range(pid * RPP, pid * RPP + RPP):
        s_idx = row // B
        b_idx = row % B
        s64 = s_idx.to(tl.int64)
        b64 = b_idx.to(tl.int64)
        roff = row.to(tl.int64) * (NG * (R + 2) * D)
        c = tl.cos(tl.load(freqs_ptr + s_idx * D + o))
        sw = tl.sin(tl.load(freqs_ptr + s_idx * D + osw)) * sgn
        aq += _bwd2_heads(
            dq_ptr + s64 * sq_s + b64 * sq_b,
            hq * sq_h,
            qkv_ptr + roff,
            qs,
            dqkv_ptr + roff,
            qg,
            c,
            sw,
            eps,
            HALF,
        )
        ak += _bwd2_heads(
            dk_ptr + s64 * sk_s + b64 * sk_b,
            gk * sk_h,
            qkv_ptr + roff,
            ks,
            dqkv_ptr + roff,
            kg,
            c,
            sw,
            eps,
            HALF,
        )
        dv = tl.load(dv_ptr + s64 * sv_s + b64 * sv_b + (gk * sv_h)[:, None] + jj)
        tl.store(dqkv_ptr + roff + (ks + D)[:, None] + jj, dv)
    po = pid * D + tl.reshape(o, [2, HALF])
    tl.store(dgq_ptr + po, tl.sum(aq, axis=0))
    tl.store(dgk_ptr + po, tl.sum(ak, axis=0))


_CFG = {
    "TOK_F": 1,
    "TOK_B": 2,
    "warps_f": 1,
    "warps_b": 1,
    # PRIMUS_QKNR_BWD_V2=1: persistent [H, 2, HALF]-tile backward (_bwd_kernel2) with P programs
    "v2": os.environ.get("PRIMUS_QKNR_BWD_V2", "0") == "1",
    "v2_progs": int(os.environ.get("PRIMUS_QKNR_BWD_V2_PROGS", "2048")),
    "v2_warps": int(os.environ.get("PRIMUS_QKNR_BWD_V2_WARPS", "2")),
}


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def qk_norm_rope_bshd_supported(qkv, freqs, split_sizes, tok: Optional[int] = None) -> Optional[str]:
    """Return a rejection reason, or ``None`` if the Triton kernel can run this shape."""
    if qkv.dim() != 4:
        return f"qk_norm_rope_bshd expects qkv rank 4, got {tuple(qkv.shape)}"
    S, B, NG, W = qkv.shape
    qw, kw, vw = split_sizes
    D = kw
    if not (vw == D and qw % D == 0 and qw + kw + vw == W):
        return f"qk_norm_rope_bshd unsupported split_sizes={split_sizes} for W={W}"
    R = qw // D
    if not (_is_power_of_two(D // 2) and _is_power_of_two(NG) and _is_power_of_two(NG * R)):
        return f"qk_norm_rope_bshd needs power-of-two D/2, NG, NG*R " f"(got D={D}, NG={NG}, R={R})"
    f = freqs.reshape(freqs.shape[0], -1)
    if f.shape[1] != D:
        return f"qk_norm_rope_bshd partial rotary not supported ({tuple(freqs.shape)} vs d={D})"
    tok = _CFG["TOK_F"] if tok is None else tok
    if (S * B) % tok != 0:
        return f"qk_norm_rope_bshd needs (S*B) % {tok} == 0 (got S={S}, B={B})"
    return None


class QKNormRoPEBSHD(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, q_gamma, k_gamma, freqs, split_sizes, eps):
        S, B, NG, W = qkv.shape
        qw, kw, vw = split_sizes
        D = kw
        why = qk_norm_rope_bshd_supported(qkv, freqs, split_sizes)
        if why is not None:
            raise ValueError(why)
        R = qw // D
        f = freqs.reshape(freqs.shape[0], -1)[:S].float().contiguous()
        qkv = qkv.contiguous()
        nq = B * S * NG * R * D
        nk = B * S * NG * D
        buf = torch.empty(nq + 2 * nk, dtype=qkv.dtype, device=qkv.device)
        tok = _CFG["TOK_F"]
        _fwd_kernel[(S * B // tok,)](
            qkv,
            f,
            q_gamma,
            k_gamma,
            buf,
            S,
            B,
            nq,
            nq + nk,
            float(eps),
            NG=NG,
            R=R,
            D=D,
            TOK=tok,
            num_warps=_CFG["warps_f"],
        )
        ctx.save_for_backward(qkv, q_gamma, k_gamma, f)
        ctx.dims = (S, B, NG, R, D, float(eps))
        q = buf[:nq].view(B, S, NG * R, D)
        k = buf[nq : nq + nk].view(B, S, NG, D)
        v = buf[nq + nk :].view(B, S, NG, D)
        return q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)

    @staticmethod
    def backward(ctx, dq, dk, dv):
        qkv, q_gamma, k_gamma, f = ctx.saved_tensors
        S, B, NG, R, D, eps = ctx.dims
        if dq.stride(3) != 1:
            dq = dq.contiguous()
        if dk.stride(3) != 1:
            dk = dk.contiguous()
        if dv.stride(3) != 1:
            dv = dv.contiguous()
        dqkv = torch.empty_like(qkv)
        if _CFG["v2"] and (S * B) % _CFG["v2_progs"] == 0:
            P = _CFG["v2_progs"]
            dgq = torch.empty((P, D), dtype=torch.float32, device=qkv.device)
            dgk = torch.empty((P, D), dtype=torch.float32, device=qkv.device)
            _bwd_kernel2[(P,)](
                dq,
                dk,
                dv,
                dq.stride(0),
                dq.stride(1),
                dq.stride(2),
                dk.stride(0),
                dk.stride(1),
                dk.stride(2),
                dv.stride(0),
                dv.stride(1),
                dv.stride(2),
                qkv,
                f,
                q_gamma,
                k_gamma,
                dqkv,
                dgq,
                dgk,
                B,
                eps,
                S * B // P,
                NG=NG,
                R=R,
                D=D,
                num_warps=_CFG["v2_warps"],
            )
            return dqkv, dgq.sum(0).to(q_gamma.dtype), dgk.sum(0).to(k_gamma.dtype), None, None, None
        tok = _CFG["TOK_B"]
        if (S * B) % tok:
            tok = 1
        nprog = S * B // tok
        dgq = torch.empty((nprog, D), dtype=torch.float32, device=qkv.device)
        dgk = torch.empty((nprog, D), dtype=torch.float32, device=qkv.device)
        _bwd_kernel[(nprog,)](
            dq,
            dk,
            dv,
            dq.stride(0),
            dq.stride(1),
            dq.stride(2),
            dk.stride(0),
            dk.stride(1),
            dk.stride(2),
            dv.stride(0),
            dv.stride(1),
            dv.stride(2),
            qkv,
            f,
            q_gamma,
            k_gamma,
            dqkv,
            dgq,
            dgk,
            B,
            eps,
            NG=NG,
            R=R,
            D=D,
            TOK=tok,
            num_warps=_CFG["warps_b"],
        )
        return dqkv, dgq.sum(0).to(q_gamma.dtype), dgk.sum(0).to(k_gamma.dtype), None, None, None


def qk_norm_rope_bshd(qkv, q_gamma, k_gamma, freqs, split_sizes, eps):
    """mixed_qkv [s, b, ng, (r+2)*d] -> q [s, b, ng*r, d], k / v [s, b, ng, d] (views of bshd storage)."""
    return QKNormRoPEBSHD.apply(qkv, q_gamma, k_gamma, freqs, list(split_sizes), eps)


def reference(qkv, q_gamma, k_gamma, freqs, split_sizes, eps):
    """unfused fp32 reference: split, RMSNorm, rotate-half RoPE."""
    S, B, NG, W = qkv.shape
    qw, kw, vw = split_sizes
    D = kw
    q, k, v = qkv.split([qw, kw, vw], dim=3)
    q = q.reshape(S, B, -1, D)

    def norm(x, g):
        x = x.float()
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * g.float()

    f = freqs.reshape(freqs.shape[0], 1, 1, -1)[:S].float()

    def rope(x):
        x1, x2 = x[..., : D // 2], x[..., D // 2 :]
        return x * f.cos() + torch.cat([-x2, x1], -1) * f.sin()

    return rope(norm(q, q_gamma)).to(qkv.dtype), rope(norm(k, k_gamma)).to(qkv.dtype), v
