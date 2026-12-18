###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Census-step checks of multiplicative errors (numbug_census.py, NUMBUG_CENSUS_GAIN=1, the default).

Accumulation bias (z_tile / z_rn_tile) misses gain errors: a cast that shrinks values, or a normalizer that does not
match the values it divides. These checks report where such an error arises and how large it is.

M1  End-to-end gain of every FP8 op against an UNQUANTIZED reference (FP64 of the op's BF16 inputs).
    gain(y, r): g = <y - r, r> / <r, r> (the error's projection on the reference), z_g with the standard error
    clustered on the Scheme 4 sigma tile; bias = mean(y - r) / rms(r); bias_perp = the same after removing the gain;
    cos = <e, r> / (|e| |r|); rel = |e| / |r|.
    The checks split the error by where it arises:
      * GEMM (Turbo MXFP8 gemm_nt: fwd / dgrad / wgrad), on NUMBUG_CENSUS_GAIN_ROWS strided rows x columns:
        - tot = y vs r;
        - quant = r_q vs r, where r_q is the FP64 product of the dequantized MXFP8 operands (the operand casts);
        - acc = y vs r_q (accumulation and output rounding);
        - gA / gB = the gain of each operand cast.
      * FP8 attention O / dQ / dK / dV, on batches [0, NUMBUG_CENSUS_GAIN_ATTN_B):
        - tot = y vs r;
        - quant = exact attention on the dequantized e4m3 Q / K / V / dO, vs r;
        - rest = y vs quant.
        On batch 0, from a DBGM 2 replay of the kernels (all heads), rest is split further:
        - kern = exact accumulation over the kernel's own e4m3 P / P^T / dS / dS^T, vs quant (P / dS casts, the
          normalizer, delta);
        - acc = y vs kern.
M2  Cast health of each FP8 cast site:
    - sites: the GEMM X / W / dY row and column copies; attention Q / K / V / dO (per-tensor current scaling);
      P (forward), P^T (dK / dV), dS (dQ), dS^T (dK);
    - fields: amax, scale, sat (fraction with |x| / scale > 448), under (nonzero inputs that become code 0) and
      under_mass (their share of sum |x|), sub (subnormal codes), the cast gain g, lag = scale * 448 / amax.
      Current scaling gives lag = 1 by construction; a delayed scale would show its lag here.
M3  Attention invariants:
    - normalizer: l8 / l - 1 per query row. l is the kernel's normalizer: the fp32 sum of the unquantized P when
      FLUX_FP8_ATTN_LSUM=0, the default. l8 is the sum of the e4m3 P that the PV product takes. O = sum(P8 V) / l,
      so O carries this ratio as a gain.
    - softmax-gradient identity: sum_j dS_ij = 0 per query row. Checked on the kernel's unquantized dS and after the
      dQ and dK dS casts; values are relative to sum_j |dS_ij|.
    - key-shift invariance: sum_j dK_j = 0 per (batch, head). kinv = |sum_j dK_j| / sqrt(sum_j |dK_j|^2); an
      uncorrelated error of relative size eps gives kinv ~ eps.

Read-only: every reference is computed on copies, with no RNG and no writes to training tensors.
"""

from __future__ import annotations

import math
import os

import torch

ON = os.environ.get("NUMBUG_CENSUS_GAIN", "1") == "1"
ROWS = int(os.environ.get("NUMBUG_CENSUS_GAIN_ROWS", "1024"))
ATTN_B = int(os.environ.get("NUMBUG_CENSUS_GAIN_ATTN_B", "4"))
GPU_BYTES = float(os.environ.get("NUMBUG_CENSUS_GAIN_GPU_GB", "4")) * 2**30  # GEMM source stash on GPU, then CPU
F8 = torch.float8_e4m3fn
FP8_MAX = 448.0
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453


def sub(m: int, n: int | None = None):
    """evenly strided subset of range(m) (n = ROWS), None = all."""
    n = ROWS if n is None else n
    if m <= n:
        return None
    return torch.linspace(0, m - 1, n).round().long().unique()


def _z(m, v):
    return m / math.sqrt(v) if v > 0 else (0.0 if m == 0 else math.copysign(1e9, m))


def _f64(t):
    """FP64 copy of a float / e4m3 tensor."""
    return t.float().double() if t.dtype in (F8, torch.float8_e5m2) else t.double()


@torch.no_grad()
def gain(y, r, key) -> dict:
    """y vs the reference r (same shape), clusters = values of key (broadcast to the shape)."""
    r = r.to(torch.float64)
    shape = r.shape
    y = y.to(r.device, torch.float64).reshape(-1)
    r = r.reshape(-1)
    key = key.to(r.device).expand(shape).reshape(-1)
    fin = torch.isfinite(y) & torch.isfinite(r)
    nbad = int((~fin).sum())
    if nbad:
        y, r, key = y[fin], r[fin], key[fin]
    n = y.numel()
    rr = float((r * r).sum())
    if n < 2 or rr == 0:
        return dict(n=n, nonfinite=nbad)
    e = y - r
    ee = float((e * e).sum())
    _, inv = torch.unique(key, return_inverse=True)
    G = int(inv.max()) + 1
    f = G / max(G - 1, 1)
    er = e * r
    g = float(er.sum()) / rr
    vg = float((torch.bincount(inv, weights=er, minlength=G) - g * torch.bincount(inv, weights=r * r, minlength=G))
               .pow(2).sum()) * f / rr ** 2
    cnt = torch.bincount(inv, minlength=G).to(torch.float64)
    rms = math.sqrt(rr / n)
    m = float(e.mean())
    vm = float((torch.bincount(inv, weights=e, minlength=G) - cnt * m).pow(2).sum()) * f / n ** 2
    ep = e - g * r
    mp = float(ep.mean())
    vp = float((torch.bincount(inv, weights=ep, minlength=G) - cnt * mp).pow(2).sum()) * f / n ** 2
    return dict(g=g, z_g=_z(g, vg), bias=m / rms, z_bias=_z(m, vm), bias_perp=mp / rms, z_bias_perp=_z(mp, vp),
                cos=float(er.sum()) / math.sqrt(ee * rr) if ee > 0 else 0.0, rel=math.sqrt(ee / rr), n=n, tiles=G,
                nonfinite=nbad)


def _rowkey(t):
    """cluster key = the leading index of a 2-D (or more) tensor."""
    return torch.arange(t.shape[0], device=t.device).view(-1, *([1] * (t.dim() - 1))).expand(t.shape)


# ---------------------------------------------------------------------------------------------------- GEMM (M1, M2)
@torch.no_grad()
def gemm(a_src, b_src, a_q, b_q, y, ia, jb, tile=(256, 256)) -> dict:
    """M1 of one GEMM y = A B^T on the sub-grid rows ia x columns jb (None = all): a_src / b_src the BF16 source rows
    of A / B, a_q / b_q the dequantized operand rows (FP64), y the output sub-grid."""
    dev = y.device
    A, B = a_src.to(dev, torch.float64), b_src.to(dev, torch.float64)
    a_q, b_q = a_q.to(dev, torch.float64), b_q.to(dev, torch.float64)
    r = A @ B.t()
    rq = a_q @ b_q.t()
    yy = y.to(torch.float64)
    I, J = r.shape
    ri = torch.arange(I, device=dev) if ia is None else ia.to(dev)
    cj = torch.arange(J, device=dev) if jb is None else jb.to(dev)
    key = (ri[:, None] // tile[0]) * (1 << 24) + (cj[None, :] // tile[1])
    out = dict(tot=gain(yy, r, key), quant=gain(rq, r, key), acc=gain(yy, rq, key),
               gA=gain(a_q, A, _rowkey(A)), gB=gain(b_q, B, _rowkey(B)))
    # a wrong source (stale stash entry) shows as an operand error far above the MXFP8 rounding (~0.03)
    out["src_ok"] = bool(out["gA"].get("rel", 1.0) < 0.25 and out["gB"].get("rel", 1.0) < 0.25)
    return out


@torch.no_grad()
def mx_cast(x, codes, ebytes, chunk: int = 2048) -> dict:
    """M2 of one MXFP8 cast: x [R, C] BF16 source, codes e4m3 [R, C], ebytes E8M0 [R, C / 32] (32-blocks along C)."""
    R, C = x.shape
    tot = dict(n=0, nz=0, sat=0, under=0, sub=0, amass=0.0, umass=0.0, num=0.0, den=0.0, ee=0.0)
    rows_num, rows_den = [], []
    emin, emax, hsum, hn = 10**9, -10**9, 0.0, 0
    amax = 0.0
    for r0 in range(0, R, chunk):
        xd = x[r0:r0 + chunk].double()
        e = ebytes[r0:r0 + chunk].double() - 127.0
        sc = torch.exp2(e).repeat_interleave(32, -1)
        cd = codes[r0:r0 + chunk]
        mag = cd.view(torch.uint8) & 0x7F
        deq = cd.view(F8).float().double() * sc
        ax = xd.abs()
        nz = ax > 0
        under = nz & (mag == 0)
        tot["n"] += xd.numel()
        tot["nz"] += int(nz.sum())
        tot["sat"] += int(((ax / sc) > FP8_MAX).sum())
        tot["under"] += int(under.sum())
        tot["sub"] += int(((mag != 0) & (mag < 8)).sum())
        tot["amass"] += float(ax.sum())
        tot["umass"] += float(ax[under].sum())
        err = deq - xd
        rows_num.append((err * xd).sum(1))
        rows_den.append((xd * xd).sum(1))
        tot["ee"] += float((err * err).sum())
        amb = ax.view(ax.shape[0], C // 32, 32).amax(-1)
        ok = amb > 0
        if bool(ok.any()):
            ee_ = e[ok]
            emin, emax = min(emin, int(ee_.min())), max(emax, int(ee_.max()))
            h = FP8_MAX * torch.exp2(ee_) / amb[ok]
            hsum += float(h.sum())
            hn += int(ok.sum())
        amax = max(amax, float(ax.max()))
        del xd, e, sc, deq, ax, err
    num, den = torch.cat(rows_num), torch.cat(rows_den)
    D = float(den.sum())
    g = float(num.sum()) / D if D > 0 else 0.0
    G = num.numel()
    vg = float((num - g * den).pow(2).sum()) * G / max(G - 1, 1) / D ** 2 if D > 0 else 0.0
    nz = max(tot["nz"], 1)
    return dict(scaling="mx_block_current", amax=amax, e_min=emin, e_max=emax, sat=tot["sat"] / max(tot["n"], 1),
                under=tot["under"] / nz, under_mass=tot["umass"] / max(tot["amass"], 1e-300), sub=tot["sub"] / nz,
                headroom=hsum / max(hn, 1), g=g, z_g=_z(g, vg), rel=math.sqrt(tot["ee"] / D) if D > 0 else 0.0,
                lag=1.0)


@torch.no_grad()
def tensor_cast(x, x8, scale) -> dict:
    """M2 of one per-tensor current-scaled e4m3 cast: x BF16 [B, S, ...], x8 its e4m3 copy, scale the dequant scale.
    Clusters of the gain's standard error: the leading two indices (tokens)."""
    sc = float(scale)
    xd = x.double()
    q = _f64(x8) * sc
    ax = xd.abs()
    amax = float(ax.max())
    mag = x8.view(torch.uint8) & 0x7F
    nz = ax > 0
    under = nz & (mag == 0)
    nnz = max(int(nz.sum()), 1)
    key = torch.arange(x.shape[0] * x.shape[1], device=x.device).view(x.shape[0], x.shape[1], *([1] * (x.dim() - 2)))
    gq = gain(q, xd, key.expand(x.shape))
    return dict(scaling="tensor_current", amax=amax, scale=sc, lag=sc * FP8_MAX / amax if amax > 0 else float("nan"),
                sat=float(((ax / sc) > FP8_MAX).double().mean()), under=int(under.sum()) / nnz,
                under_mass=float(ax[under].sum()) / max(float(ax.sum()), 1e-300),
                sub=int(((mag != 0) & (mag < 8)).sum()) / nnz, g=gq.get("g"), z_g=gq.get("z_g"), rel=gq.get("rel"))


def _elem_cast(q, x, key, zero_from=None) -> dict:
    """M2 of an in-kernel cast: q the dequantized cast values, x the unquantized values (same frame), key clusters."""
    ax = x.abs()
    nz = ax > 0
    under = nz & (q == 0)
    gq = gain(q, x, key)
    return dict(under=int(under.sum()) / max(int(nz.sum()), 1),
                under_mass=float(ax[under].sum()) / max(float(ax.sum()), 1e-300),
                g=gq.get("g"), z_g=gq.get("z_g"), rel=gq.get("rel"), bias=gq.get("bias"), z_bias=gq.get("z_bias"))


def _rowstats(v, key) -> dict:
    """per-row values v (flattened) -> mean (z clustered on key), rms, min, max, 1% / 99% quantiles."""
    v = v.reshape(-1).double()
    key = key.reshape(-1)
    m = float(v.mean())
    _, inv = torch.unique(key, return_inverse=True)
    G = int(inv.max()) + 1
    cnt = torch.bincount(inv, minlength=G).double()
    var = float((torch.bincount(inv, weights=v, minlength=G) - cnt * m).pow(2).sum()) * G / max(G - 1, 1) / v.numel() ** 2
    vs = v.sort().values
    q = lambda p: float(vs[min(v.numel() - 1, int(p * v.numel()))])
    return dict(mean=m, z=_z(m, var), rms=float(v.pow(2).mean().sqrt()), min=float(vs[0]), max=float(vs[-1]),
                p01=q(0.01), p99=q(0.99), frac_abs_gt_1e3=float((v.abs() > 1e-3).double().mean()))


# ---------------------------------------------------------------------------------------------------- attention
def _bhsd(t, nb):
    """[B, S, H, D] -> FP64 [nb, H, S, D]."""
    return _f64(t[:nb]).permute(0, 2, 1, 3)


def _att(Q, K, V, sm):
    p = torch.softmax(Q @ K.transpose(-1, -2) * sm, -1)
    return p @ V


def _att_grads(Q, K, V, dO, sm):
    """exact attention gradients [.., H, S, D] (FP64) and the exact dS."""
    p = torch.softmax(Q @ K.transpose(-1, -2) * sm, -1)
    O = p @ V
    dV = p.transpose(-1, -2) @ dO
    dP = dO @ V.transpose(-1, -2)
    dS = p * (dP - (dO * O).sum(-1, keepdim=True))
    return dict(dQ=dS @ K * sm, dK=dS.transpose(-1, -2) @ Q * sm, dV=dV)


def _rkey(nb, H, S, D, blk):
    """cluster key of [nb, H, S, D] (or [nb, H, S] with D = 0): (b, h, row // blk)."""
    k = (torch.arange(nb * H).view(nb, H, 1) * (S // blk + 1) + torch.arange(S).view(1, 1, S) // blk)
    return k if D == 0 else k.unsqueeze(-1).expand(nb, H, S, D)


def kinv(dk) -> float:
    """key-shift invariance of dK [nb, H, S, D]: mean over (b, h) of |sum_j dK_j| / sqrt(sum_j |dK_j|^2)."""
    d = dk.double()
    s = d.sum(-2).norm(dim=-1)
    n = d.pow(2).sum((-1, -2)).sqrt().clamp_min(1e-300)
    return float((s / n).mean())


@torch.no_grad()
def attn_fwd(q, k, v, o, q8, k8, v8, sc, rep, sm, nb=None) -> dict:
    """M1 / M2 / M3 of one FLUX FP8 attention forward.

    q / k / v / o [B, S, H, D]: the training call's BF16 inputs and output. q8 / k8 / v8 / sc: its e4m3 copies and
    dequant scales. rep: flux_attn_fp8_probe._fwd replay of batch 0, all heads (DBGM 2): d1 = (acc, l), d2 = (raw S,
    P8, alpha), lse, bn."""
    B, S, H, D = q.shape
    nb = min(ATTN_B if nb is None else nb, B)
    dev = q.device
    s_q, s_k, s_v = (float(sc[i]) for i in range(3))
    Q, K, V, Y = _bhsd(q, nb), _bhsd(k, nb), _bhsd(v, nb), _bhsd(o, nb)
    Q8, K8, V8 = _bhsd(q8, nb) * s_q, _bhsd(k8, nb) * s_k, _bhsd(v8, nb) * s_v
    r = _att(Q, K, V, sm)
    rq = _att(Q8, K8, V8, sm)
    key = _rkey(nb, H, S, D, 128).to(dev)
    out = dict(M1=dict(O=dict(tot=gain(Y, r, key), quant=gain(rq, r, key), rest=gain(Y, rq, key))))
    out["M2"] = dict(Q=tensor_cast(q, q8, s_q), K=tensor_cast(k, k8, s_k), V=tensor_cast(v, v8, s_v))
    del Q, K, V, Q8, K8
    if rep is None:
        return out
    # ---- batch 0, all heads: the kernel's own P8, alpha (frames), l
    d1, d2, BN = rep["d1"], rep["d2"], rep["bn"]
    n2 = H * S * S
    nst = S // BN
    Sraw = d2[:n2].view(H, S, S).double()
    p8 = d2[n2:2 * n2].view(H, S, S).double()
    al = d2[2 * n2:2 * n2 + H * S * nst].view(H, S, nst).double()
    rc = torch.flip(torch.cumprod(torch.flip(al, [2]), 2), [2])
    w = torch.ones_like(al)
    w[:, :, :-1] = rc[:, :, 1:]  # w_t = prod_{i > t} alpha_i: step frame -> final frame
    wf = w.repeat_interleave(BN, dim=2)
    lk = d1[H * S * D:H * S * D + H * S].view(H, S).double()  # the kernel's l (final frame, P x 2^8)
    lse0 = rep["lse"][0].double()  # [H, S] natural log
    mT = lse0 / LN2 - torch.log2(lk)  # the kernel's final row max frame (log2 units)
    qk = sm * LOG2E * s_q * s_k
    pfin = torch.exp2(Sraw * qk - mT[:, :, None])  # unquantized P x 2^8 in the final frame
    pw8 = p8 * wf  # quantized P x 2^8 in the final frame
    l8 = pw8.sum(-1)
    lem = pfin.sum(-1)
    k1 = _rkey(1, H, S, 0, 128)[0].to(dev)  # [H, S]
    k1e = k1[:, :, None].expand(H, S, S)
    out["M3"] = dict(normalizer=_rowstats(l8 / lk - 1.0, k1), l_emul_minus_kernel_rms=float((lem / lk - 1).pow(2).mean().sqrt()))
    pst = pfin / wf  # unquantized P x 2^8 in the step frame (the values the cast took)
    out["M2"]["P"] = _elem_cast(p8, pst, k1e)
    out["M2"]["P"].update(p8_max=float(p8.max()), lsum=int(os.environ.get("FLUX_FP8_ATTN_LSUM", "0") or 0))
    del pst
    v8r = _f64(v8[0]).permute(1, 0, 2)  # [H, S, D] raw codes
    ok = (pw8 @ v8r) * s_v / lk[:, :, None]  # the kernel's math with exact accumulation (normalizer l)
    okc = (pw8 @ v8r) * s_v / l8[:, :, None]  # the same with the normalizer of the e4m3 P (LSUM=1)
    k0 = key[0]
    y0, rq0 = Y[0], rq[0]
    out["M1"]["O"].update(kern=gain(ok, rq0, k0), acc=gain(y0, ok, k0), kern_lsum1=gain(okc, rq0, k0))
    out["repro_o"] = int((rep["o"][0] != o[0]).sum())
    return out


@torch.no_grad()
def attn_bwd(qkv, do, o, dq, dk, dv, q8, k8, v8, sc, cap, rep, sm, nb=None) -> dict:
    """M1 / M2 / M3 of one FLUX FP8 attention backward.

    qkv: the forward's BF16 (q, k, v) [nb, S, H, D] (stashed at the forward); do / o [B, S, H, D] the backward's BF16
    dO and the forward output; dq / dk / dv its outputs; q8 / k8 / v8 / sc the forward's e4m3 copies and scales; cap:
    the training call's do8 / sc_bwd / nl / nd; rep: flux_attn_fp8_probe._bwd replay of batch 0, all heads (DBGM 2)."""
    B, S, H, D = do.shape
    q, k, v = qkv
    nb = min(ATTN_B if nb is None else nb, q.shape[0], B)
    dev = do.device
    s_q, s_k, s_v = (float(sc[i]) for i in range(3))
    s_do = float(cap["sc_bwd"][3])
    Q, K, V, dO = _bhsd(q, nb), _bhsd(k, nb), _bhsd(v, nb), _bhsd(do, nb)
    Q8, K8, V8 = _bhsd(q8, nb) * s_q, _bhsd(k8, nb) * s_k, _bhsd(v8, nb) * s_v
    dO8 = _bhsd(cap["do8"], nb) * s_do
    r = _att_grads(Q, K, V, dO, sm)
    rq = _att_grads(Q8, K8, V8, dO8, sm)
    ys = dict(dQ=_bhsd(dq, nb), dK=_bhsd(dk, nb), dV=_bhsd(dv, nb))
    key = _rkey(nb, H, S, D, 64).to(dev)
    out = dict(M1={n: dict(tot=gain(ys[n], r[n], key), quant=gain(rq[n], r[n], key), rest=gain(ys[n], rq[n], key))
                   for n in ("dQ", "dK", "dV")})
    out["M2"] = dict(dO=tensor_cast(do, cap["do8"], s_do))
    out["M3"] = dict(kinv=dict(kernel=kinv(ys["dK"]), ref=kinv(r["dK"]), quant_ref=kinv(rq["dK"]),
                               rel_dK=out["M1"]["dK"]["tot"].get("rel")))
    del Q, K, V, dO, Q8, K8, V8, dO8
    if rep is None:
        return out
    # ---- batch 0, all heads: the kernels' own e4m3 P^T, dS^T (dK / dV kernel) and dS (dQ kernel)
    d1, d2, d4 = rep["d1"], rep["d2"], rep["d4"]
    n2 = H * S * S
    pT8 = d2[:n2].view(H, S, S).double()  # P^T x 2^8 [key n, query m]
    dsT8 = d2[n2:2 * n2].view(H, S, S).double()  # dS^T x 2^8 (dequantized)
    dpT = d2[2 * n2:3 * n2].view(H, S, S).double()  # raw dP^T (code units)
    ds8 = d4[:n2].view(H, S, S).double()  # dS x 2^8 (dequantized) [query m, key n]
    dp = d4[n2:2 * n2].view(H, S, S).double()  # raw dP
    q8r, k8r, do8r = (_f64(t[0]).permute(1, 0, 2) for t in (q8, k8, cap["do8"]))  # [H, S, D] raw codes
    nl = cap["nl"][0].double()  # [H, S] = 8 - log2(e) lse
    nd = cap["nd"][0].double()  # [H, S] = -rowsum(O dO)
    qk = sm * LOG2E * s_q * s_k
    dps = s_v * s_do
    P = torch.exp2((q8r @ k8r.transpose(1, 2)) * qk + nl[:, :, None])  # P x 2^8 [m, n] (exact S)
    ds = P * (dp * dps + nd[:, :, None])  # unquantized dS x 2^8 of the dQ kernel [m, n]
    dsT = P.transpose(1, 2) * (dpT * dps + nd[:, None, :])  # unquantized dS^T x 2^8 of the dK kernel [n, m]
    k64 = _rkey(1, H, S, 0, 64)[0].to(dev)  # [H, S]
    ke = k64[:, :, None].expand(H, S, S)
    out["M2"].update(PT=_elem_cast(pT8, P.transpose(1, 2), ke), dS=_elem_cast(ds8, ds, ke),
                     dST=_elem_cast(dsT8, dsT, ke))
    sabs = ds.abs().sum(-1).clamp_min(1e-300)
    out["M3"]["identity"] = dict(pre=_rowstats(ds.sum(-1) / sabs, k64), dq_cast=_rowstats(ds8.sum(-1) / sabs, k64),
                                 dk_cast=_rowstats(dsT8.sum(-2) / sabs, k64))
    kern = dict(dQ=(sm * s_k / 256.0) * (ds8 @ k8r), dK=(sm * s_q / 256.0) * (dsT8 @ q8r), dV=(s_do / 256.0) * (pT8 @ do8r))
    k0 = key[0]
    for n in ("dQ", "dK", "dV"):
        out["M1"][n].update(kern=gain(kern[n], rq[n][0], k0), acc=gain(ys[n][0], kern[n], k0))
    out["M3"]["kinv"]["kern"] = kinv(kern["dK"][None])
    out["repro"] = int(sum(int((rep[n][0] != t[0]).sum()) for n, t in (("dq", dq), ("dk", dk), ("dv", dv))))
    return out


@torch.no_grad()
def sdpa(name, q, k, v, scale, out, d, bwd) -> dict:
    """M1 / M3 calibration of a BF16 aten SDPA call ([B, H, S, D]), batches [0, ATTN_B): the same gains vs the FP64
    reference of its own inputs, and kinv of its dK."""
    nb = min(ATTN_B, q.shape[0])
    Q, K, V = (t[:nb].double() for t in (q, k, v))
    B_, H, S, D = Q.shape
    if not bwd:
        key = _rkey(nb, H, S, D, 128).to(Q.device)
        return dict(M1=dict(O=dict(tot=gain(out[0][:nb], _att(Q, K, V, scale), key))))
    g = d.get("grad_out", d.get("grad_out_"))[:nb].double()
    r = _att_grads(Q, K, V, g, scale)
    key = _rkey(nb, H, S, D, 64).to(Q.device)
    res = dict(M1={n: dict(tot=gain(o[:nb], r[n], key)) for n, o in (("dQ", out[0]), ("dK", out[1]), ("dV", out[2]))})
    res["M3"] = dict(kinv=dict(kernel=kinv(out[1][:nb]), ref=kinv(r["dK"]), rel_dK=res["M1"]["dK"]["tot"].get("rel")))
    return res
