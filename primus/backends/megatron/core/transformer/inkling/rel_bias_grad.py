###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The gradient of Inkling's relative-logit bias, outside FlexAttention.

Inkling's score is ``q_t . k_u * scale + rel_logits[t, t - u]`` for
``0 <= t - u < rel_extent``. When ``rel_logits`` is a captured buffer that
requires grad, Inductor's flex backward writes its gradient with an
element-wise atomic scatter (in the buffer's dtype, inside the dq loop), for
every score of every visited tile, in band or not. That scatter dominates the
backward.

The bias gradient is only a band of the score gradient::

    d rel_logits[t, d] = dS[t, t - d] = P[t, t-d] * (dO_t . v_{t-d} - delta_t)

with ``P = exp(score - lse)`` and ``delta_t = dO_t . O_t``. Every ``(t, d)``
is one score, so it is written once, without atomics, by a kernel that visits
only the key blocks of the band. FlexAttention then sees a buffer that needs
no gradient and generates its plain backward for q, k and v.
"""

from __future__ import annotations

from typing import Optional

import torch

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except ImportError:  # pragma: no cover
    _HAVE_TRITON = False

__all__ = ["rel_bias_grad", "rel_bias_grad_reference", "attach_rel_bias_grad", "HAVE_TRITON"]

HAVE_TRITON = _HAVE_TRITON

_BM = 64  # query rows per program
_BN = 64  # key columns per inner step


if _HAVE_TRITON:

    @triton.jit
    def _rel_bias_grad_kernel(
        Q,
        K,
        V,
        O,
        DO,
        LSE,
        REL,
        DREL,
        sqb,
        sqh,
        sqs,
        sqd,
        skb,
        skh,
        sks,
        skd,
        svb,
        svh,
        svs,
        svd,
        sob,
        soh,
        sos,
        sod,
        sgb,
        sgh,
        sgs,
        sgd,
        slb,
        slh,
        sls,
        srb,
        srh,
        srs,
        sre,
        sdb,
        sdh,
        sds,
        sde,
        H,
        S,
        scale,
        GROUP: tl.constexpr,
        EXTENT: tl.constexpr,
        D: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        NBLK: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        bh = tl.program_id(1)
        b = (bh // H).to(tl.int64)
        h = (bh % H).to(tl.int64)
        g = h // GROUP
        t0 = pid_m * BM
        t = t0 + tl.arange(0, BM)
        dd = tl.arange(0, D)
        tmask = t < S
        t64 = t.to(tl.int64)

        q = tl.load(
            Q + b * sqb + h * sqh + t64[:, None] * sqs + dd[None, :] * sqd, mask=tmask[:, None], other=0.0
        )
        do = tl.load(
            DO + b * sgb + h * sgh + t64[:, None] * sgs + dd[None, :] * sgd, mask=tmask[:, None], other=0.0
        )
        o = tl.load(
            O + b * sob + h * soh + t64[:, None] * sos + dd[None, :] * sod, mask=tmask[:, None], other=0.0
        )
        delta = tl.sum(do.to(tl.float32) * o.to(tl.float32), axis=1)
        lse = tl.load(LSE + b * slb + h * slh + t64 * sls, mask=tmask, other=0.0)

        rel_row = REL + b * srb + h * srh + t64[:, None] * srs
        drel_row = DREL + b * sdb + h * sdh + t64[:, None] * sds
        # NBLK key blocks ending at t0 + BM cover the band [t0 - (EXTENT - 1), t0 + BM);
        # blocks wholly before 0 or past S are skipped.
        first = t0 + BM - NBLK * BN
        for i in range(NBLK):
            n0 = first + i * BN
            if (n0 + BN > 0) & (n0 < S):
                u = n0 + tl.arange(0, BN)
                umask = (u >= 0) & (u < S)
                u64 = u.to(tl.int64)
                k = tl.load(
                    K + b * skb + g * skh + u64[:, None] * sks + dd[None, :] * skd,
                    mask=umask[:, None],
                    other=0.0,
                )
                v = tl.load(
                    V + b * svb + g * svh + u64[:, None] * svs + dd[None, :] * svd,
                    mask=umask[:, None],
                    other=0.0,
                )
                dist = t[:, None] - u[None, :]
                inband = (dist >= 0) & (dist < EXTENT) & tmask[:, None] & umask[None, :]
                bias = tl.load(rel_row + dist.to(tl.int64) * sre, mask=inband, other=0.0).to(tl.float32)
                score = tl.dot(q, tl.trans(k)) * scale + bias
                p = tl.exp(score - lse[:, None])
                dp = tl.dot(do, tl.trans(v))
                ds = p * (dp - delta[:, None])
                tl.store(drel_row + dist.to(tl.int64) * sde, ds.to(DREL.dtype.element_ty), mask=inband)


def rel_bias_grad(q, k, v, out, dout, lse, rel_logits, scale: float, extent: int) -> torch.Tensor:
    """``d rel_logits`` ``[b, h, s, rel_extent]`` from flex's inputs, output, lse (natural log) and ``dout``.

    ``q``/``out``/``dout`` ``[b, h, s, d]``, ``k``/``v`` ``[b, g, s, d]``,
    ``rel_logits`` ``[b, h, s, rel_extent]`` (any strides). ``extent`` is the
    band that carries the bias and is attended (``min(rel_extent, window)``);
    columns past it, and ``d > t``, get zero.
    """
    B, H, S, D = q.shape
    G = k.shape[1]
    drel = torch.zeros(rel_logits.shape, dtype=rel_logits.dtype, device=rel_logits.device)
    grid = (triton.cdiv(S, _BM), B * H)
    _rel_bias_grad_kernel[grid](
        q,
        k,
        v,
        out,
        dout,
        lse,
        rel_logits,
        drel,
        *q.stride(),
        *k.stride(),
        *v.stride(),
        *out.stride(),
        *dout.stride(),
        *lse.stride(),
        *rel_logits.stride(),
        *drel.stride(),
        H,
        S,
        float(scale),
        GROUP=H // G,
        EXTENT=int(extent),
        D=D,
        BM=_BM,
        BN=_BN,
        NBLK=triton.cdiv(int(extent) - 1 + _BM, _BN),
        num_warps=4,
    )
    return drel


def rel_bias_grad_reference(q, k, v, out, dout, lse, rel_logits, scale: float, extent: int) -> torch.Tensor:
    """Dense fp32 reference of :func:`rel_bias_grad` (``[s, s]`` per head; tests only)."""
    B, H, S, D = q.shape
    G = k.shape[1]
    kk = k.float().repeat_interleave(H // G, dim=1)
    vv = v.float().repeat_interleave(H // G, dim=1)
    pos = torch.arange(S, device=q.device)
    dist = pos[:, None] - pos[None, :]
    inband = (dist >= 0) & (dist < extent)
    idx = dist.clamp(0, rel_logits.shape[-1] - 1).expand(B, H, S, S)
    bias = rel_logits.float().gather(-1, idx)
    score = torch.matmul(q.float(), kk.transpose(-1, -2)) * scale + bias
    p = torch.exp(score - lse.float()[..., None])
    delta = (dout.float() * out.float()).sum(-1, keepdim=True)
    ds = p * (torch.matmul(dout.float(), vv.transpose(-1, -2)) - delta)
    ds = torch.where(inband, ds, torch.zeros_like(ds))
    drel = torch.zeros(rel_logits.shape, dtype=torch.float32, device=q.device)
    drel.scatter_add_(-1, idx, ds)
    return drel.to(rel_logits.dtype)


class _AttachRelBiasGrad(torch.autograd.Function):
    """Identity on flex's output; its backward returns ``dout`` and the bias gradient."""

    @staticmethod
    def forward(ctx, out, rel_logits, q, k, v, lse, scale, extent):
        ctx.save_for_backward(q, k, v, out, lse, rel_logits)
        ctx.scale = scale
        ctx.extent = extent
        return out.view_as(out)

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, lse, rel_logits = ctx.saved_tensors
        drel = None
        if ctx.needs_input_grad[1]:
            drel = rel_bias_grad(q, k, v, out, dout, lse, rel_logits, ctx.scale, ctx.extent)
        return dout, drel, None, None, None, None, None, None


def attach_rel_bias_grad(
    out: torch.Tensor,
    rel_logits: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lse: torch.Tensor,
    scale: float,
    rel_extent: int,
    window: Optional[int],
) -> torch.Tensor:
    """Route ``d rel_logits`` around flex: ``out`` came from flex with ``rel_logits.detach()``."""
    extent = rel_extent if window is None else min(rel_extent, window)
    return _AttachRelBiasGrad.apply(
        out, rel_logits, q.detach(), k.detach(), v.detach(), lse.detach(), scale, extent
    )
