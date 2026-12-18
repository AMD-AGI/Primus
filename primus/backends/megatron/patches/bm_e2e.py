###############################################################################
# Bias-metrics helpers (imported by bm_metrics_patches.py; not a patch module): end-to-end checks against an
# UNQUANTIZED reference, quantization health and invariants (parts M / Q of the study). Read-only: every function takes
# clones or detached tensors and returns numbers.
#
# M1  gain(y, r) = <y, r> / <r, r> - 1 with a tile-clustered standard error (clusters = output tiles), the additive bias
#     mean(e) / rms(r) (clustered SE), cos(e, r) (how much of the error is a gain) and rel err rms.
# M1/M2/M3 attention (attn_e2e): FP32 fwd + bwd from the call's own bf16 q / k / v / sinks / dO vs the training kernel's
#     O / dQ / dK / dV / dsinks, and the BF16 Triton sink kernel on the same inputs (the BF16 floor). FP8 kernel calls
#     also: e4m3 health of Q / K / V / dO with the call's scales (saturated / underflow fractions, scale lag = amax /
#     amax implied by the scale in use), P (2^8 P) and dS (2^8 ds_mul dS; per-row / per-key-row power-of-two scales)
#     from the reference; invariants of the FP8 forward / backward emulated from the dequantized e4m3 operands:
#     normalizer consistency sum(p8) / sum(p) - 1 per row (p = exp(s8 - m) with the final row max), the softmax-gradient
#     identity residual (sum_j dS_ij + dS_sink,i) / (sum_j |dS_ij| + |dS_sink,i|) with P from the kernel's own lse and
#     delta from the kernel's O, sum_j P_bwd + P_sink,bwd - 1, and the kernel's lse vs the emulated / reference lse.
# M2  GEMM operands (mx_health): MXFP8 1x32 blocks with Turbo's exponent rule (PRIMUS_TURBO_MXQ_AMAX_FLOOR=1e-4: block
#     amax floored at 1e-4), along either dim: underflow / subnormal / saturation fractions, floored blocks, range use
#     (block amax / (448 2^e)), quant rel rms and bias.
###############################################################################
import math
import os

import torch

FP8_MAX = 448.0
MX_FLOOR = os.environ.get("PRIMUS_TURBO_MXQ_AMAX_FLOOR", "").strip().lower() == "1e-4"
CH = 1 << 24


def _e4m3(y):
    """RNE e4m3fn of y (fp32), saturating at +-448 (as the gfx1250 cvt), back to fp32"""
    return y.clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float()


@torch.no_grad()
def gain(y, r, clusters):
    """y, r: same shape, FP32/64; clusters: (view shape, reduce dims) -> per-cluster a = <y, r>, b = <r, r>, c = sum e,
    n. Returns gain, its clustered SE and z; additive bias mean(e) / rms(r) with clustered SE; cos(e, r); rel rms."""
    yd, rd = y.double(), r.double()
    e = yd - rd
    shp, dims = clusters
    a = (yd * rd).reshape(shp).sum(dims).reshape(-1)
    b = (rd * rd).reshape(shp).sum(dims).reshape(-1)
    c = e.reshape(shp).sum(dims).reshape(-1)
    nc = a.numel()
    B = b.sum()
    out = {}
    if B > 0:
        g = a.sum() / B
        u = a - g * b
        se = (u.pow(2).sum() * nc / max(nc - 1, 1)).sqrt() / B
        n = e.numel()
        rr = (B / n).sqrt()
        mb = c.sum() / n
        m_c = n / nc
        seb = ((c - mb * m_c).pow(2).sum() * nc / max(nc - 1, 1)).sqrt() / n
        ee = e.pow(2).sum()
        out = dict(gain=float(g - 1), gain_se=float(se), gain_z=float((g - 1) / se) if se > 0 else float("nan"),
                   bias=float(mb / rr), bias_se=float(seb / rr), bias_z=float(mb / seb) if seb > 0 else float("nan"),
                   cos_er=float((e * rd).sum() / (ee.sqrt() * B.sqrt())) if ee > 0 else 0.0,
                   rel_rms=float((ee / B).sqrt()), n_clusters=int(nc))
    return out


def tiles2d(t, tr=32, tc=32):
    """cluster spec for a 2-D (or [..., R, C], leading dims flattened) tensor: tr x tc tiles (trailing remainder cut)"""
    R, C = t.shape[-2], t.shape[-1]
    L = t.numel() // (R * C)
    tr, tc = min(tr, R), min(tc, C)
    return (L, R // tr, tr, C // tc, tc), (2, 4), (slice(None), slice(0, R // tr * tr), slice(0, C // tc * tc))


@torch.no_grad()
def gain2d(y, r, tr=32, tc=32):
    y2 = y.reshape(-1, y.shape[-2], y.shape[-1])
    r2 = r.reshape(-1, r.shape[-2], r.shape[-1])
    shp, dims, sl = tiles2d(y2, tr, tc)
    y2, r2 = y2[sl], r2[sl]
    return gain(y2, r2, (shp, dims))


@torch.no_grad()
def cmp_attn(x, ref, rows=64):
    """[B, S, Hc, D] (clusters: batch x 64-row block x head) or [H] (clusters: heads): gain / bias / cos / rel rms, max
    |err| and its index, per-head gain and rel rms"""
    xf, rf = x.double(), ref.double()
    e = xf - rf
    if xf.dim() == 4:
        Bn, S, Hc, D = xf.shape
        rb = rows if S % rows == 0 else 1
        d = gain(xf, rf, ((Bn, S // rb, rb, Hc, D), (2, 4)))
        num = (xf * rf).sum((0, 1, 3))
        den = (rf * rf).sum((0, 1, 3)).clamp_min(1e-300)
        d["head_gain"] = [round(float(v), 6) for v in (num / den - 1)]
        d["head_rel_rms"] = [round(float(v), 6) for v in (e.pow(2).sum((0, 1, 3)) / den).sqrt()]
        # per row (b, s, h) gain: the normalizer acts per query row
        rn = (rf * rf).sum(-1)
        ok = rn > 1e-30 * float(rn.max())
        gr = ((xf * rf).sum(-1)[ok] / rn[ok]) - 1
        d["row_gain"] = dict(mean=float(gr.mean()), sd=float(gr.std()), mean_abs=float(gr.abs().mean()),
                             p01=float(gr.quantile(0.01)) if gr.numel() < 1 << 24 else None,
                             p99=float(gr.quantile(0.99)) if gr.numel() < 1 << 24 else None)
    else:
        d = gain(xf, rf, ((xf.numel(), 1), (1,)))
    ae = e.abs()
    i = int(ae.reshape(-1).argmax())
    idx = []
    for n in reversed(e.shape):
        idx.append(i % n)
        i //= n
    idx = idx[::-1]
    d.update(max_err=float(ae.max()), max_at=idx, ref_at_max=float(rf[tuple(idx)]), x_at_max=float(xf[tuple(idx)]),
             ref_rms=float(rf.pow(2).mean().sqrt()), ref_absmax=float(rf.abs().max()), x_absmax=float(xf.abs().max()))
    return d


@torch.no_grad()
def qstats(x, deq):
    """x / deq -> e4m3 (saturating): saturation / underflow / subnormal fractions, amax, scale lag (amax / (448 deq)),
    quant rel rms and bias"""
    xf = x.float()
    y = xf / deq
    ay = y.abs()
    n = xf.numel()
    nz = xf != 0
    y8 = _e4m3(y)
    qe = (y8 * deq - xf).double()
    xr = xf.double().pow(2).sum()
    am = float(xf.abs().max())
    return dict(deq=float(deq), amax=am, lag=am / (FP8_MAX * deq) if deq > 0 else float("nan"),
                sat=float((ay > FP8_MAX).sum()) / n, sat_eq=float((ay >= FP8_MAX).sum()) / n,
                under=float(((y8 == 0) & nz).sum()) / n, sub=float(((ay < 2.0 ** -6) & nz).sum()) / n,
                q_rel_rms=float((qe.pow(2).sum() / xr).sqrt()) if xr > 0 else float("nan"),
                q_bias=float(qe.sum() / n / (xr / n).sqrt()) if xr > 0 else float("nan"))


@torch.no_grad()
def chan(x):
    """[B, S, Hc, D] -> per channel (Hc, D) over tokens: |mean| / std summary"""
    xf = x.double().reshape(-1, x.shape[-2] * x.shape[-1])
    mu = xf.mean(0)
    sd = xf.std(0)
    r = mu.abs() / sd.clamp_min(1e-30)
    return dict(r_max=float(r.max()), r_mean=float(r.mean()), r_med=float(r.median()),
                frac_ge_0p1=float((r >= 0.1).double().mean()), frac_ge_0p3=float((r >= 0.3).double().mean()),
                sd_mean=float(sd.mean()), absmu_mean=float(mu.abs().mean()))


def _pow2_le(a):
    """largest power of two r with r a <= 448 (a > 0)"""
    return torch.exp2(torch.floor(torch.log2(FP8_MAX / a.clamp_min(1e-30))))


@torch.no_grad()
def mx_health(x, dim):
    """MXFP8 1x32 blocks along dim (Turbo's exponent rule, MX_FLOOR: block amax floored at 1e-4) of a bf16 tensor"""
    t = x.detach()
    if dim != t.dim() - 1 and dim != -1:
        t = t.transpose(dim, -1)
    K = t.shape[-1]
    if K % 32:
        return {"skip": f"dim {K} % 32"}
    t = t.reshape(-1, K // 32, 32)
    acc = torch.zeros(9, dtype=torch.float64, device=t.device)
    ru_min = torch.full((), float("inf"), dtype=torch.float64, device=t.device)
    nb = 0
    step = max(1, CH // K)
    for c in t.split(step):
        cf = c.float()
        am = cf.abs().amax(-1)                                  # [rows, K/32]
        amf = am.clamp_min(1e-4) if MX_FLOOR else am
        bits = amf.view(torch.int32)
        fld = (bits >> 23) & 0xFF
        e = fld - (127 + 8) + ((bits & 0x7FFFFF) > 0x600000).to(torch.int32)
        e = torch.where(amf == 0, torch.zeros_like(e), torch.maximum(e, torch.full_like(e, -127)))
        sc = torch.exp2(e.float())[..., None]
        y = cf / sc
        y8 = _e4m3(y)
        nz = cf != 0
        qe = (y8 * sc - cf).double()
        acc[0] += cf.numel()
        acc[1] += ((y8 == 0) & nz).sum()
        acc[2] += ((y.abs() < 2.0 ** -6) & nz).sum()
        acc[3] += (y.abs() > FP8_MAX).sum()
        acc[4] += ((am < 1e-4) & (am > 0)).sum() if MX_FLOOR else 0
        acc[5] += qe.pow(2).sum()
        acc[6] += qe.sum()
        acc[7] += cf.double().pow(2).sum()
        ru = (am / (FP8_MAX * sc[..., 0])).double()
        acc[8] += ru.sum()
        ru_min = torch.minimum(ru_min, ru.min())
        nb += am.numel()
    a = acc.tolist()
    n = a[0]
    return dict(n=int(n), blocks=nb, floor=MX_FLOOR, under=a[1] / n, sub=a[2] / n, sat=a[3] / n, floored=a[4] / nb,
                range_use_mean=a[8] / nb, range_use_min=float(ru_min), amax=float(x.detach().abs().max()),
                q_rel_rms=math.sqrt(a[5] / a[7]) if a[7] > 0 else float("nan"),
                q_bias=a[6] / n / math.sqrt(a[7] / n) if a[7] > 0 else float("nan"))


@torch.no_grad()
def attn_reference(rec):
    """FP32 attention fwd + bwd from rec's bf16 q / k / v / sink / do (explicit formulas, per batch and KV group) and,
    for an FP8 call (rec['sc']), the emulated FP8 statistics. Returns (ref dict, stats dict)."""
    q, k, v, do = rec["q"], rec["k"], rec["v"], rec["do"]
    sink = rec["sink"]
    Bn, S, H, D = q.shape
    HK = k.shape[2]
    G = H // HK
    sc = rec["scale"]
    win = rec["win"]
    dev = q.device
    fp8 = rec.get("sc") is not None
    ar = torch.arange(S, device=dev)
    msk = ar[None, :] <= ar[:, None]
    if win >= 0:
        msk &= ar[None, :] >= ar[:, None] - win
    nvalid = float(msk.sum())
    o = torch.empty((Bn, S, H, D), dtype=torch.float32, device=dev)
    dq = torch.empty_like(o)
    dk = torch.zeros((Bn, S, HK, D), dtype=torch.float32, device=dev)
    dv = torch.zeros_like(dk)
    dsink = torch.zeros((H,), dtype=torch.float64, device=dev)
    z0 = torch.zeros((), device=dev)
    A = dict(p_under=0.0, p_sub=0.0, ds_amax=0.0, ds_sat_tensor=0.0, ds_under_row=0.0, ds_under_col=0.0,
             ds_under_tensor=0.0, lg_max=-1e30, lg_sd_sum=0.0, lg_sd_max=0.0, psink_sum=0.0, pmax_sum=0.0)
    if fp8:
        scq, sck, scv, scdo = (float(x) for x in rec["sc"][:4])
        ds_mul = float(rec["deq_pre"][2]) if rec.get("deq_pre") is not None else float("nan")
        lse_k = rec.get("lse")
        ok_k = rec.get("o_k")
        E = dict(nrm_r1_sum=0.0, nrm_r1_abs=0.0, nrm_r1_max=0.0, nrm_r2_sum=0.0, nrm_r2_abs=0.0,
                 id_sum=0.0, id_abs=0.0, id_max=0.0, pb_sum=0.0, pb_abs=0.0, pb_max=0.0,
                 lse_ref=[0.0, 0.0, 0.0], lse_p=[0.0, 0.0, 0.0], lse_p8=[0.0, 0.0, 0.0])
    for b in range(Bn):
        for j in range(HK):
            hs = slice(j * G, (j + 1) * G)
            qg = q[b, :, hs].float().permute(1, 0, 2)          # [G, S, D]
            kj = k[b, :, j].float()
            vj = v[b, :, j].float()
            dog = do[b, :, hs].float().permute(1, 0, 2)
            sk = sink[hs].float()[:, None].expand(G, S)
            # ---------------- FP32 reference ----------------
            s = torch.matmul(qg, kj.T).mul_(sc)
            s.masked_fill_(~msk[None], float("-inf"))
            sv = torch.where(msk[None], s, z0)
            cnt = msk.sum(-1).double()[None]
            m1 = sv.double().sum(-1) / cnt
            m2 = sv.double().pow(2).sum(-1) / cnt
            del sv
            rsd = (m2 - m1 * m1).clamp_min(0).sqrt()
            A["lg_sd_sum"] += float(rsd.sum())
            A["lg_sd_max"] = max(A["lg_sd_max"], float(rsd.mean(-1).max()))
            rmax = s.amax(-1)
            A["lg_max"] = max(A["lg_max"], float(rmax.max()))
            M = torch.maximum(rmax, sk)
            s.sub_(M[..., None]).exp_()
            Z = s.sum(-1) + torch.exp(sk - M)
            s.div_(Z[..., None])                                 # s -> P
            lse_r = M + torch.log(Z)                             # [G, S]
            ps = torch.exp(sk - M) / Z
            A["psink_sum"] += float(ps.double().sum())
            A["pmax_sum"] += float(s.amax(-1).double().sum())
            p256 = s * 256.0
            A["p_under"] += float(((p256 < 2.0 ** -10) & msk[None]).sum())
            A["p_sub"] += float(((p256 < 2.0 ** -6) & msk[None]).sum())
            del p256
            og = torch.matmul(s, vj)
            o[b, :, hs] = og.permute(1, 0, 2)
            delta = (dog * og).sum(-1)
            dP = torch.matmul(dog, vj.T)
            dP.sub_(delta[..., None]).mul_(s)                   # -> dS
            if fp8:
                ads = dP.abs()
                A["ds_amax"] = max(A["ds_amax"], float(ads.max()))
                t = ads * (256.0 * ds_mul)
                A["ds_sat_tensor"] += float((t >= FP8_MAX).sum())
                nzm = (ads > 0) & msk[None]
                A["ds_under_tensor"] += float(((t < 2.0 ** -10) & nzm).sum())
                rr = _pow2_le(t.amax(-1))
                A["ds_under_row"] += float(((t * rr[..., None] < 2.0 ** -10) & nzm).sum())
                rc = _pow2_le(t.amax(-2))
                A["ds_under_col"] += float(((t * rc[:, None, :] < 2.0 ** -10) & nzm).sum())
                del t, ads, nzm
            dq[b, :, hs] = torch.matmul(dP, kj).mul_(sc).permute(1, 0, 2)
            dk[b, :, j] += torch.matmul(dP.transpose(1, 2), qg).sum(0).mul_(sc)
            dv[b, :, j] += torch.matmul(s.transpose(1, 2), dog).sum(0)
            dsink[hs] += -(ps.double() * delta.double()).sum(-1)
            del s, dP, og
            if not fp8:
                continue
            # ---------------- emulated FP8 (dequantized e4m3 operands) ----------------
            q8 = _e4m3(qg / scq) * scq
            k8 = _e4m3(kj / sck) * sck
            v8 = _e4m3(vj / scv) * scv
            s8 = torch.matmul(q8, k8.T).mul_(sc)
            s8.masked_fill_(~msk[None], float("-inf"))
            M8 = torch.maximum(s8.amax(-1), sk)
            # bwd first (needs the raw scores): P from the kernel's lse, dP from e4m3 dO / V, delta from the kernel's O
            if lse_k is not None and ok_k is not None:
                lk = lse_k[b, hs].float()                          # [G, S]
                pb = torch.exp(s8 - lk[..., None])
                psb = torch.exp(sk - lk)
                pbs = pb.sum(-1) + psb - 1
                E["pb_sum"] += float(pbs.double().sum())
                E["pb_abs"] += float(pbs.double().abs().sum())
                E["pb_max"] = max(E["pb_max"], float(pbs.abs().max()))
                do8 = _e4m3(dog / scdo) * scdo
                dk_ = ok_k[b, :, hs].float().permute(1, 0, 2)
                dlt = (dog * dk_).sum(-1)                           # the kernel's delta: rowsum(O dO), bf16 inputs
                dP8 = torch.matmul(do8, v8.T)
                dP8.sub_(dlt[..., None]).mul_(pb)                   # dS (bwd emulation)
                num = dP8.sum(-1) - psb * dlt
                den = dP8.abs().sum(-1) + (psb * dlt).abs()
                idr = num / den.clamp_min(1e-30)
                E["id_sum"] += float(idr.double().sum())
                E["id_abs"] += float(idr.double().abs().sum())
                E["id_max"] = max(E["id_max"], float(idr.abs().max()))
                del pb, dP8, do8, dk_
                for key_, lx in (("lse_ref", lse_r),):
                    dd = (lk - lx).double()
                    E[key_][0] += float(dd.sum()); E[key_][1] += float(dd.abs().sum()); E[key_][2] = max(E[key_][2], float(dd.abs().max()))
            s8.sub_(M8[..., None]).exp_()                       # p (relative to the final row max)
            sp = s8.sum(-1)
            p8s = (_e4m3(s8 * 256.0) / 256.0).sum(-1)
            ps8 = torch.exp(sk - M8)
            r1 = p8s / sp - 1
            r2 = (p8s + ps8) / (sp + ps8) - 1
            E["nrm_r1_sum"] += float(r1.double().sum()); E["nrm_r1_abs"] += float(r1.double().abs().sum())
            E["nrm_r1_max"] = max(E["nrm_r1_max"], float(r1.abs().max()))
            E["nrm_r2_sum"] += float(r2.double().sum()); E["nrm_r2_abs"] += float(r2.double().abs().sum())
            if lse_k is not None:
                lk = lse_k[b, hs].float()
                for key_, lx in (("lse_p", M8 + torch.log(sp + ps8)), ("lse_p8", M8 + torch.log(p8s + ps8))):
                    dd = (lk - lx).double()
                    E[key_][0] += float(dd.sum()); E[key_][1] += float(dd.abs().sum()); E[key_][2] = max(E[key_][2], float(dd.abs().max()))
            del s8, q8, k8, v8
    n_rows = Bn * H * S
    nv = nvalid * Bn * H
    st = dict(lg_max=A["lg_max"], lg_sd_mean=A["lg_sd_sum"] / n_rows, lg_sd_max=A["lg_sd_max"],
              psink_mean=A["psink_sum"] / n_rows, pmax_mean=A["pmax_sum"] / n_rows, valid_entries=nv)
    if fp8:
        st["quant_P"] = dict(under=A["p_under"] / nv, sub=A["p_sub"] / nv)
        st["quant_dS"] = dict(amax=A["ds_amax"], ds_mul=ds_mul, sat_tensor=A["ds_sat_tensor"] / nv,
                              under_tensor=A["ds_under_tensor"] / nv, under_row=A["ds_under_row"] / nv,
                              under_col=A["ds_under_col"] / nv)
        inv = dict(nrm_r1_mean=E["nrm_r1_sum"] / n_rows, nrm_r1_mean_abs=E["nrm_r1_abs"] / n_rows,
                   nrm_r1_max_abs=E["nrm_r1_max"], nrm_r2_mean=E["nrm_r2_sum"] / n_rows,
                   nrm_r2_mean_abs=E["nrm_r2_abs"] / n_rows)
        if lse_k is not None:
            inv.update(id_mean=E["id_sum"] / n_rows, id_mean_abs=E["id_abs"] / n_rows, id_max_abs=E["id_max"],
                       pbwd_sum_m1_mean=E["pb_sum"] / n_rows, pbwd_sum_m1_mean_abs=E["pb_abs"] / n_rows,
                       pbwd_sum_m1_max_abs=E["pb_max"])
            for key_ in ("lse_ref", "lse_p", "lse_p8"):
                inv[key_ + "_diff"] = dict(mean=E[key_][0] / n_rows, mean_abs=E[key_][1] / n_rows, max_abs=E[key_][2])
        st["inv"] = inv
    return dict(o=o, dq=dq, dk=dk, dv=dv, dsink=dsink), st
