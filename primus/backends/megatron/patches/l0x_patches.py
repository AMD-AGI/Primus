###############################################################################
# TEMPORARY (GPT-OSS FP8-attention blow-up investigation, 2026-12-18): two independent tools around the GPT-OSS FP8
# sink attention (primus_turbo.triton.attention.gptoss_sink_attn_fp8.gptoss_sink_attn_fp8, wrapped at its module
# attribute: Primus' dispatch imports it at every call).
#
# 1. In-situ check, read-only (L0X=1, needs NUMBUG_OUT; global rank 0, first micro-batch, steps L0X_STEPS, layers
#    L0X_LAYERS): the training call's own bf16 q / k / v / sinks and, from tensor hooks, its dO and the kernel's O / dQ /
#    dK / dV / dsinks are kept; after the step the attention forward + backward is recomputed from the same q / k / v /
#    sinks / dO with (i) the BF16 Triton sink kernel (gptoss_sink_attn, the BF16 arm's kernel) and (ii) an FP32 torch
#    reference (explicit formulas, per batch and KV group). l0x.jsonl per (step, layer): for O / dQ / dK / dV / dsinks
#    and each kernel (fp8 = the training kernel, bf16): rel err rms, cosine, <err, ref> / |ref|^2, max |err| and its
#    (b, row, head, col), per-head rel err rms; e4m3 saturation / underflow fractions of Q / K / V / dO (the call's own
#    scales, sc), P (2^8 P) and dS (2^8 ds_mul dS, per-tensor and with the per-row / per-column power-of-two scale);
#    scales, amaxes; logit stats; V / dO per-channel |mean| / std. L0X_DUMP_STEPS / L0X_DUMP_LAYERS: torch.save of the
#    call's inputs (q, k, v, sinks, dO, scales, seed word) and outputs (O, lse, dQ, dK, dV, dsinks) to L0X_DUMP_DIR.
#    Nothing here touches a tensor the step uses: clones and hooks that return None; the recompute runs after the step.
# 2. Layer swaps (any rank; changes the training math on purpose, for the localization runs):
#    L0X_BF16_LAYERS="0,2": these layers run the BF16 Triton sink kernel (fwd + bwd) instead of FP8.
#    L0X_F8FWD_LAYERS="0": forward value from the FP8 kernel (no grad), backward from the BF16 kernel's own graph.
# Layers are 0-based (Fp8AttnState layer = layer_number - 1). Steps are 1-based ("a-b[:stride]" or "n", comma list).
###############################################################################
import json
import math
import os
import time

import torch

from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0

OUT = os.environ.get("NUMBUG_OUT", "")
RANK0 = os.environ.get("RANK", "0") == "0"


def _ints(s):
    return {int(x) for x in s.split(",") if x.strip() != ""}


def _steps(s):
    out = set()
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        rng, _, stride = part.partition(":")
        a, _, b = rng.partition("-")
        a = int(a)
        b = int(b) if b else a
        out.update(range(a, b + 1, int(stride) if stride else 1))
    return out


PROBE_ON = os.environ.get("L0X", "0") == "1" and bool(OUT)
LAYERS = _ints(os.environ.get("L0X_LAYERS", "0,1,2,8"))
STEPS = _steps(os.environ.get("L0X_STEPS", "600-1000:10,840-900"))
DUMP_STEPS = _steps(os.environ.get("L0X_DUMP_STEPS", ""))
DUMP_LAYERS = _ints(os.environ.get("L0X_DUMP_LAYERS", "0"))
DUMP_DIR = os.environ.get("L0X_DUMP_DIR", os.path.join(OUT, "l0dump") if OUT else "")
BF16_LAYERS = _ints(os.environ.get("L0X_BF16_LAYERS", ""))
F8FWD_LAYERS = _ints(os.environ.get("L0X_F8FWD_LAYERS", ""))
FP8_MAX = 448.0


def _on(ctx: PatchContext) -> bool:
    return PROBE_ON or bool(BF16_LAYERS) or bool(F8FWD_LAYERS)


class _FwdValueBwdOther(torch.autograd.Function):
    """value = v (no grad), gradient -> g_src's graph (FP8 forward + BF16 backward)"""

    @staticmethod
    def forward(ctx, g_src, v):
        return v.detach().clone(memory_format=torch.preserve_format)

    @staticmethod
    def backward(ctx, g):
        return g, None


@torch.no_grad()
def _cmp(x, ref, head_dim=2):
    """x vs FP32/64 ref (same shape): rel err rms, cosine, <e, ref>/|ref|^2, max |e| (+ index), per-head rel rms"""
    xf = x.double()
    rf = ref.double()
    e = xf - rf
    rr = rf.pow(2).sum()
    d = dict(rel_rms=float((e.pow(2).sum() / rr).sqrt()) if rr > 0 else float("nan"),
             err_energy=float(e.pow(2).sum() / rr) if rr > 0 else float("nan"),
             cos=float((xf * rf).sum() / (xf.pow(2).sum().sqrt() * rr.sqrt())) if rr > 0 else float("nan"),
             proj=float((e * rf).sum() / rr) if rr > 0 else float("nan"),
             ref_rms=float((rr / rf.numel()).sqrt()), ref_absmax=float(rf.abs().max()),
             x_absmax=float(xf.abs().max()))
    ae = e.abs()
    i = int(ae.argmax())
    idx = []
    for n in reversed(e.shape):
        idx.append(i % n)
        i //= n
    idx = idx[::-1]
    d.update(max_err=float(ae.reshape(-1).max()), max_at=idx, ref_at_max=float(rf[tuple(idx)]),
             x_at_max=float(xf[tuple(idx)]))
    if e.dim() > 1 and e.dim() > head_dim:   # (sum over an empty dim list reduces everything)
        dims = [k for k in range(e.dim()) if k != head_dim]
        ph = (e.pow(2).sum(dims) / rf.pow(2).sum(dims).clamp_min(1e-300)).sqrt()
        d["head_rel_rms"] = [round(float(v), 6) for v in ph]
    return d


@torch.no_grad()
def _qstats(x, deq):
    """x / deq -> e4m3 (saturating at 448): saturation / underflow fractions, amax, over-range, quant rel rms"""
    xf = x.float()
    y = xf / deq
    ay = y.abs()
    n = xf.numel()
    nz = (xf != 0)
    y8 = y.clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float()
    qe = (y8 * deq - xf).double()
    xr = xf.double().pow(2).sum()
    return dict(deq=float(deq), amax=float(xf.abs().max()), over=float(xf.abs().max() / (FP8_MAX * deq)),
                sat=float((ay >= FP8_MAX).sum()) / n, sat_n=int((ay > FP8_MAX).sum()),
                under=float(((y8 == 0) & nz).sum()) / n, sub=float(((ay < 2.0 ** -6) & nz).sum()) / n,
                q_rel_rms=float((qe.pow(2).sum() / xr).sqrt()) if xr > 0 else float("nan"),
                q_bias=float(qe.sum() / xr.sqrt() / math.sqrt(n)) if xr > 0 else float("nan"))


@torch.no_grad()
def _chan(x):
    """[B, S, Hc, D] -> per channel (Hc, D) over tokens: |mean| / std summary"""
    xf = x.double().reshape(-1, x.shape[-2] * x.shape[-1])
    mu = xf.mean(0)
    sd = xf.std(0)
    r = (mu.abs() / sd.clamp_min(1e-30))
    return dict(r_max=float(r.max()), r_mean=float(r.mean()), r_med=float(r.median()),
                frac_ge_0p1=float((r >= 0.1).double().mean()), frac_ge_0p3=float((r >= 0.3).double().mean()),
                sd_mean=float(sd.mean()), absmu_mean=float(mu.abs().mean()))


def _pow2_le(a):
    """largest power of two r with r a <= 448 (a > 0)"""
    return torch.exp2(torch.floor(torch.log2(FP8_MAX / a.clamp_min(1e-30))))


def _r(x, n=5):
    return [float(f"{float(v):.{n}g}") for v in x]


@torch.no_grad()
def _mech_summary(mh, mk, dq_e, dk_e, rs, d3):
    """per-head δ-mechanism stats (see _reference) + the all-head totals"""
    n = mh["n"].clamp_min(1)
    ns = mh["n_sharp"]
    e_ratio = mh["e_imp"] / mh["t_true"].clamp_min(1e-300)
    head = dict(pmax_mean=_r(mh["pm"] / n, 4), frac_pm90=_r(mh["pm90"] / n, 4), frac_pm99=_r(mh["pm99"] / n, 4),
                a_mean=_r(mh["a"] / n), b_mean=_r(mh["b"] / n), frac_b_gt_a=_r(mh["b_gt_a"] / n, 4),
                ds_imp_energy_ratio=_r(e_ratio), frac_rows_r_gt1=_r(mh["r_gt1"] / n, 4),
                frac_sharp_rows_r_gt1=_r(mh["r_gt1_sharp"] / ns.clamp_min(1), 4),
                dd_rms=_r((mh["dd2"] / n).sqrt()),
                imp_proj=_r(mh["imp_dot_true"] / mh["t_true"].clamp_min(1e-300)),
                dq_imp_rel=_r((mh["dq_imp"] / dq_e.clamp_min(1e-300)).sqrt()),
                dk_imp_rel=_r((mk["dk_imp"] / dk_e.clamp_min(1e-300)).sqrt()))
    sharp = (mh["pm"] / n) > 0.9
    tot = dict(d3=d3, n_sharp_heads=int(sharp.sum()),
               ds_imp_energy_ratio=float(mh["e_imp"].sum() / mh["t_true"].sum().clamp_min(1e-300)),
               ds_imp_energy_ratio_sharp_heads=float(mh["e_imp"][sharp].sum() / mh["t_true"][sharp].sum().clamp_min(1e-300))
               if bool(sharp.any()) else None,
               ds_imp_energy_ratio_max=float(e_ratio.max()), ds_imp_energy_ratio_argmax=int(e_ratio.argmax()),
               frac_rows_r_gt1=float(mh["r_gt1"].sum() / n.sum()),
               frac_sharp_rows_r_gt1=float(mh["r_gt1_sharp"].sum() / ns.sum().clamp_min(1)),
               frac_b_gt_a=float(mh["b_gt_a"].sum() / n.sum()),
               dq_imp_rel=float((mh["dq_imp"].sum() / dq_e.sum().clamp_min(1e-300)).sqrt()),
               dk_imp_rel=float((mk["dk_imp"].sum() / dk_e.sum().clamp_min(1e-300)).sqrt()),
               sharp_row_r_quantiles=_r(torch.quantile(rs[::max(1, rs.numel() >> 23)].double(), torch.tensor([0.5, 0.9, 0.99], dtype=torch.float64)), 4)
               if rs.numel() else None)
    return dict(head=head, total=tot)


@torch.no_grad()
def _reference(rec):
    """FP32 attention fwd + bwd from rec's q / k / v / sink / do (explicit formulas) + P / dS statistics"""
    q, k, v, do = rec["q"], rec["k"], rec["v"], rec["do"]
    sink = rec["sink"]
    B, S, H, D = q.shape
    HK = k.shape[2]
    G = H // HK
    sc = rec["scale"]
    win = rec["win"]
    dev = q.device
    ar = torch.arange(S, device=dev)
    msk = ar[None, :] <= ar[:, None]
    if win >= 0:
        msk &= ar[None, :] >= ar[:, None] - win
    nm = float(msk.sum()) * G
    o = torch.empty((B, S, H, D), dtype=torch.float32, device=dev)
    dq = torch.empty_like(o)
    dk = torch.zeros((B, S, HK, D), dtype=torch.float32, device=dev)
    dv = torch.zeros_like(dk)
    dsink = torch.zeros((H,), dtype=torch.float64, device=dev)
    ds_mul = float(rec["deq_pre"][2])
    acc = dict(p_n=0.0, p_under=0.0, p_sub=0.0, ds_amax=0.0, ds_sat_tensor=0.0, ds_under_row=0.0, ds_under_col=0.0,
               ds_under_tensor=0.0, lg_max=-1e30, lg_sd_sum=0.0, lg_sd_max=0.0, psink_mean=0.0, pmax_mean=0.0)
    # δ-mechanism stats (needs the kernel's O and its dO scale sc[3]): the kernel's dS uses δ = rowsum(O dO) of the
    # bf16 dO while dP = dO8 V^T uses the e4m3 dO8, so its dS carries P_ij (δ8 - δ)_i, δ8 = rowsum(O deq(dO8))
    d3 = float(rec["sc"][3]) if rec.get("sc") is not None and rec.get("o_k") is not None else 0.0
    mech = d3 > 0 and math.isfinite(d3)
    if mech:
        Z = lambda n: torch.zeros(n, dtype=torch.float64, device=dev)  # noqa: E731
        mh = {kk: Z(H) for kk in ("n", "pm", "pm90", "pm99", "a", "b", "b_gt_a", "e_imp", "t_true", "r_gt1",
                                  "n_sharp", "r_gt1_sharp", "dd2", "imp_dot_true", "dq_imp")}
        mk = {"dk_imp": Z(HK)}
        rs_all = []
        o_k = rec["o_k"]
    for b in range(B):
        for j in range(HK):
            hs = slice(j * G, (j + 1) * G)
            qg = q[b, :, hs].float().permute(1, 0, 2)          # [G, S, D]
            kj = k[b, :, j].float()                             # [S, D]
            vj = v[b, :, j].float()
            s = torch.matmul(qg, kj.T).mul_(sc)                 # [G, S, S]
            s.masked_fill_(~msk[None], float("-inf"))
            # logit stats over the valid entries
            sv = torch.where(msk[None], s, torch.zeros((), device=dev))
            cnt = msk.sum(-1).double()[None]
            m1 = sv.double().sum(-1) / cnt
            m2 = sv.double().pow(2).sum(-1) / cnt
            del sv
            rsd = (m2 - m1 * m1).clamp_min(0).sqrt()
            acc["lg_sd_sum"] += float(rsd.sum())
            acc["lg_sd_max"] = max(acc["lg_sd_max"], float(rsd.mean(-1).max()))
            rmax = s.amax(-1)
            acc["lg_max"] = max(acc["lg_max"], float(rmax.max()))
            sk = sink[hs].float()[:, None].expand(G, S)
            M = torch.maximum(rmax, sk)
            s.sub_(M[..., None]).exp_()
            Z = s.sum(-1) + torch.exp(sk - M)
            s.div_(Z[..., None])                                 # s -> P
            ps = torch.exp(sk - M) / Z                          # [G, S]
            acc["psink_mean"] += float(ps.double().sum())
            acc["pmax_mean"] += float(s.amax(-1).double().sum())
            pv = s[:, msk] if False else None  # noqa: F841  (kept simple: full-tensor counts below)
            p256 = s * 256.0
            acc["p_under"] += float(((p256 < 2.0 ** -10) & msk[None]).sum())
            acc["p_sub"] += float(((p256 < 2.0 ** -6) & msk[None]).sum())
            acc["p_n"] += nm / HK / B * 0 + float(msk.sum()) * G
            del p256
            og = torch.matmul(s, vj)                            # [G, S, D]
            o[b, :, hs] = og.permute(1, 0, 2)
            dog = do[b, :, hs].float().permute(1, 0, 2)         # [G, S, D]
            delta = (dog * og).sum(-1)                          # [G, S]
            dP = torch.matmul(dog, vj.T)                        # [G, S, S]
            dP.sub_(delta[..., None]).mul_(s)                   # -> dS
            ads = dP.abs()
            a = float(ads.max())
            acc["ds_amax"] = max(acc["ds_amax"], a)
            t = ads * (256.0 * ds_mul)                           # per-tensor e4m3 units
            acc["ds_sat_tensor"] += float((t >= FP8_MAX).sum())
            nzm = (ads > 0) & msk[None]
            acc["ds_under_tensor"] += float(((t < 2.0 ** -10) & nzm).sum())
            rr = _pow2_le(t.amax(-1))                           # per query row (dQ product)
            acc["ds_under_row"] += float(((t * rr[..., None] < 2.0 ** -10) & nzm).sum())
            rc = _pow2_le(t.amax(-2))                           # per key row (dK product: dS^T)
            acc["ds_under_col"] += float(((t * rc[:, None, :] < 2.0 ** -10) & nzm).sum())
            del t, ads, nzm
            if mech:
                okg = o_k[b, :, hs].float().permute(1, 0, 2)          # kernel O [G, S, D]
                d8 = (dog * (1.0 / d3)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float() * d3
                dd = (okg * d8).sum(-1) - (okg * dog).sum(-1)       # δ8 - δ (fp32 row sums) [G, S]
                pm, pt = s.max(-1)                                  # max P per row and its key
                vt = vj.norm(dim=-1)[pt]                            # |V_t| at the argmax key
                a_ = (1.0 - pm) * dog.norm(dim=-1) * vt             # true dS scale in a sharp row
                b_ = (d8 - dog).norm(dim=-1) * vt                   # dO cast error through V_t
                e_imp = dd.pow(2) * s.pow(2).sum(-1)                # |P_i. (δ8 - δ)_i|^2: implied dS error energy
                t_true = dP.pow(2).sum(-1)                          # |dS_i.|^2 (true)
                r = (e_imp / t_true.clamp_min(1e-30)).sqrt()
                sh = pm > 0.9
                for kk, x in (("n", torch.ones_like(pm)), ("pm", pm), ("pm90", sh), ("pm99", pm > 0.99), ("a", a_),
                              ("b", b_), ("b_gt_a", b_ > a_), ("e_imp", e_imp), ("t_true", t_true), ("r_gt1", r > 1),
                              ("n_sharp", sh), ("r_gt1_sharp", (r > 1) & sh), ("dd2", dd.pow(2)),
                              ("imp_dot_true", dd * (dP * s).sum(-1))):
                    mh[kk][hs] += x.double().sum(-1)
                rs_all.append(r[sh].float().cpu())
                pdd = s * dd[..., None]                             # implied dS error (up to sign)
                mh["dq_imp"][hs] += torch.matmul(pdd, kj).mul_(sc).double().pow(2).sum((1, 2))
                mk["dk_imp"][j] += torch.matmul(pdd.transpose(1, 2), qg).sum(0).mul_(sc).double().pow(2).sum()
                del okg, d8, dd, pm, pt, vt, a_, b_, e_imp, t_true, r, sh, pdd
            dq[b, :, hs] = torch.matmul(dP, kj).mul_(sc).permute(1, 0, 2)
            dk[b, :, j] += torch.matmul(dP.transpose(1, 2), qg).sum(0).mul_(sc)
            dv[b, :, j] += torch.matmul(s.transpose(1, 2), dog).sum(0)
            dsink[hs] += -(ps.double() * delta.double()).sum(-1)
            del s, dP, og, dog
    n_rows = B * H * S
    acc["lg_sd_mean"] = acc.pop("lg_sd_sum") / n_rows
    acc["psink_mean"] /= n_rows
    acc["pmax_mean"] /= n_rows
    pn = acc.pop("p_n")
    for kk in ("p_under", "p_sub", "ds_sat_tensor", "ds_under_tensor", "ds_under_row", "ds_under_col"):
        acc[kk] /= pn
    acc["ds_mul"] = ds_mul
    acc["valid_entries"] = pn
    if mech:
        acc["mech"] = _mech_summary(mh, mk, dq.double().pow(2).sum((0, 1, 3)), dk.double().pow(2).sum((0, 1, 3)),
                                    torch.cat(rs_all) if rs_all else torch.zeros(0), d3)
    return dict(o=o, dq=dq, dk=dk, dv=dv, dsink=dsink), acc


@register_patch(
    "l0x.fp8attn",
    backend="megatron",
    phase="before_train",
    description="TEMPORARY: GPT-OSS FP8 attention in-situ check (L0X=1) and layer swaps (L0X_BF16_LAYERS / L0X_F8FWD_LAYERS)",
    condition=_on,
    priority=88,
)
def patch_l0x(ctx: PatchContext):
    import megatron.training.training as mt
    from primus_turbo.triton.attention import gptoss_sink_attn as B16
    from primus_turbo.triton.attention import gptoss_sink_attn_fp8 as F8

    orig_fn = F8.gptoss_sink_attn_fp8
    S = {"step": 0, "probe": False, "calls": {}, "pend": [], "errs": set()}
    if PROBE_ON and RANK0:
        os.makedirs(OUT, exist_ok=True)
        if DUMP_STEPS and DUMP_DIR:
            os.makedirs(DUMP_DIR, exist_ok=True)

    def err(where, e):
        k = f"{where}: {e!r}"[:300]
        if k not in S["errs"]:
            S["errs"].add(k)
            log_rank_0(f"[l0x] error {k}")
        if RANK0 and OUT:
            with open(os.path.join(OUT, "l0x.jsonl"), "a") as f:
                f.write(json.dumps({"step": S["step"], "kind": "error", "error": k}) + "\n")

    def wrapped(q, k, v, sink=None, softmax_scale=None, window_size=(-1, 0), out_sbhd=False, state=None):
        layer = state.seed.layer if state is not None and getattr(state, "seed", None) is not None else None
        if layer in BF16_LAYERS:
            return B16.gptoss_sink_attn(q, k, v, sink, softmax_scale, window_size, out_sbhd=out_sbhd)
        if layer in F8FWD_LAYERS:
            ob = B16.gptoss_sink_attn(q, k, v, sink, softmax_scale, window_size, out_sbhd=out_sbhd)
            with torch.no_grad():
                of = orig_fn(q, k, v, sink, softmax_scale, window_size, out_sbhd=out_sbhd, state=state)
            return _FwdValueBwdOther.apply(ob, of)
        grad = torch.is_grad_enabled() and q.requires_grad
        first = grad and S["calls"].get(layer, 0) == 0
        if grad:
            S["calls"][layer] = S["calls"].get(layer, 0) + 1
        if not (PROBE_ON and RANK0 and S["probe"] and first and layer in LAYERS):
            return orig_fn(q, k, v, sink, softmax_scale, window_size, out_sbhd=out_sbhd, state=state)
        rec = None
        try:
            scale = float(softmax_scale) if softmax_scale is not None else q.shape[-1] ** -0.5
            win = int(window_size[0]) if int(window_size[0]) >= 0 else -1
            rec = dict(layer=int(layer), win=win, ws=[int(x) for x in window_size], scale=scale, step=S["step"],
                       q=q.detach().clone(), k=k.detach().clone(), v=v.detach().clone(),
                       sink=sink.detach().clone() if sink is not None else None,
                       q_stride=list(q.stride()), k_stride=list(k.stride()), v_stride=list(v.stride()),
                       deq_pre=state.deq.detach().clone() if state.deq is not None else None,
                       ctr_pre=state.seed.ctr.clone() if state.seed.ctr is not None else None)
            F8.CAP = {}
        except Exception as e:  # noqa: BLE001
            err("pre", e)
            rec = None
        try:
            o = orig_fn(q, k, v, sink, softmax_scale, window_size, out_sbhd=out_sbhd, state=state)
        finally:
            cap, F8.CAP = F8.CAP, None
        if rec is None:
            return o
        try:
            rec["sc_t"] = cap.get("sc")         # live: the backward fills sc[3] (dO scale)
            rec["lse"] = cap["lse"].detach().clone() if "lse" in cap else None
            rec["o_k"] = o.detach().clone()
            rec["word"] = state.seed.word.clone() if state.seed.word is not None else None

            def hk(name):
                def h(g):
                    try:
                        if g is not None:
                            rec[name] = g.detach().clone()
                    except Exception as e:  # noqa: BLE001
                        err("hook_" + name, e)
                    return None
                return h

            o.register_hook(hk("do"))
            q.register_hook(hk("dq_k"))
            k.register_hook(hk("dk_k"))
            v.register_hook(hk("dv_k"))
            if sink is not None and sink.requires_grad:
                sink.register_hook(hk("dsink_k"))
            rec["state"] = state
            S["pend"].append(rec)
        except Exception as e:  # noqa: BLE001
            err("post", e)
        return o

    F8.gptoss_sink_attn_fp8 = wrapped

    def process(rec):
        t0 = time.time()
        if rec.get("do") is None or rec.get("dq_k") is None:
            err("process", RuntimeError(f"layer {rec['layer']}: missing grads {[k for k in ('do', 'dq_k', 'dk_k', 'dv_k', 'dsink_k') if rec.get(k) is None]}"))
            return
        st = rec.pop("state")
        sc = rec.pop("sc_t")
        rec["sc"] = sc.detach().clone() if sc is not None else None
        rec["deq_post"] = st.deq.detach().clone()
        ref, acc = _reference(rec)
        # BF16 Triton sink kernel from the same inputs
        ql = rec["q"].clone().requires_grad_()
        kl = rec["k"].clone().requires_grad_()
        vl = rec["v"].clone().requires_grad_()
        sl = rec["sink"].clone().requires_grad_() if rec["sink"] is not None else None
        with torch.enable_grad():
            ob = B16.gptoss_sink_attn(ql, kl, vl, sl, rec["scale"], tuple(rec["ws"]))
            ob.backward(rec["do"])
        out = {"step": rec["step"], "layer": rec["layer"], "win": rec["win"], "kind": "l0x"}
        for kn, vals in (("fp8", (rec["o_k"], rec["dq_k"], rec["dk_k"], rec["dv_k"], rec.get("dsink_k"))),
                         ("bf16", (ob.detach(), ql.grad, kl.grad, vl.grad, sl.grad if sl is not None else None))):
            d = {}
            for nm_, x, r in zip(("O", "dQ", "dK", "dV", "dsink"), vals, (ref["o"], ref["dq"], ref["dk"], ref["dv"], ref["dsink"])):
                if x is not None:
                    d[nm_] = _cmp(x, r, head_dim=2 if x.dim() == 4 else 0)
            out[kn] = d
        # FP8 kernel vs the BF16 kernel (the BF16 arm's numbers on the same inputs)
        out["fp8_vs_bf16"] = {nm_: {kk: vv for kk, vv in _cmp(a, b_).items() if kk in ("rel_rms", "cos", "proj")}
                              for nm_, a, b_ in (("O", rec["o_k"], ob.detach()), ("dQ", rec["dq_k"], ql.grad),
                                                 ("dK", rec["dk_k"], kl.grad), ("dV", rec["dv_k"], vl.grad))}
        scv = rec["sc"].tolist() if rec["sc"] is not None else [float("nan")] * 8
        dpre = rec["deq_pre"].tolist() if rec["deq_pre"] is not None else [float("nan")] * 8
        quant = {}
        for nm_, x, dq_ in (("Q", rec["q"], scv[0]), ("K", rec["k"], scv[1]), ("V", rec["v"], scv[2]),
                            ("dO", rec["do"], scv[3])):
            try:
                quant[nm_] = _qstats(x, dq_)
            except Exception as e:  # noqa: BLE001
                quant[nm_] = {"error": repr(e)[:200]}
        quant["P"] = dict(under=acc.pop("p_under"), sub=acc.pop("p_sub"), note="2^8 P in e4m3: under = 2^8 P < 2^-10 among valid entries")
        quant["dS"] = dict(amax=acc.pop("ds_amax"), ds_mul=acc.pop("ds_mul"), sat_tensor=acc.pop("ds_sat_tensor"),
                           under_tensor=acc.pop("ds_under_tensor"), under_row=acc.pop("ds_under_row"),
                           under_col=acc.pop("ds_under_col"),
                           note="units 2^8 ds_mul dS; row / col: per-row (dQ) / per-key-row (dK) power-of-two scale")
        out["quant"] = quant
        out["scales"] = dict(sc=scv[:4], deq_pre=dpre, deq_post=rec["deq_post"].tolist(),
                             word=int(rec["word"].item()) if rec["word"] is not None else None)
        out["mech"] = acc.pop("mech", None)
        out["ref"] = acc
        out["chan"] = {"V": _chan(rec["v"]), "dO": _chan(rec["do"])}
        out["sink"] = dict(mean=float(rec["sink"].float().mean()), max=float(rec["sink"].float().max()),
                           min=float(rec["sink"].float().min())) if rec["sink"] is not None else None
        if rec["step"] in DUMP_STEPS and rec["layer"] in DUMP_LAYERS and DUMP_DIR:
            base = os.path.join(DUMP_DIR, f"L{rec['layer']}_s{rec['step']}")
            meta = dict(step=rec["step"], layer=rec["layer"], ws=rec["ws"], scale=rec["scale"],
                        q_stride=rec["q_stride"], k_stride=rec["k_stride"], v_stride=rec["v_stride"],
                        env={kk: vv for kk, vv in os.environ.items() if kk.startswith(("GPTOSS_FP8_ATTN", "A4_", "NUMBUG_SCHEME", "NUMBUG_SEED", "PRIMUS_GPTOSS"))},
                        sc_layout="[Q, K, V, dO dequant scales, seed word (int32 bits), -, -, -]",
                        deq_layout="[Q deq, dO deq, dS quant mult, -, K deq, V deq, -, -] (deq_pre = this call's)")
            torch.save(dict(meta=meta, q=rec["q"], k=rec["k"], v=rec["v"], sink=rec["sink"], do=rec["do"],
                            sc=rec["sc"], deq_pre=rec["deq_pre"], deq_post=rec["deq_post"], word=rec["word"],
                            ctr_pre=rec["ctr_pre"]), base + "_in.pt")
            torch.save(dict(meta=meta, o=rec["o_k"], lse=rec["lse"], dq=rec["dq_k"], dk=rec["dk_k"], dv=rec["dv_k"],
                            dsink=rec.get("dsink_k")), base + "_out.pt")
            out["dump"] = base
        out["time_s"] = time.time() - t0
        with open(os.path.join(OUT, "l0x.jsonl"), "a") as f:
            f.write(json.dumps(out) + "\n")

    orig_ts = mt.train_step

    def train_step(*a, iteration=None, **kw):
        args = get_args(ctx)
        it = args.curr_iteration if iteration is None else iteration
        S["step"] = it + 1
        S["probe"] = PROBE_ON and RANK0 and (it + 1) in STEPS
        S["calls"] = {}
        S["pend"] = []
        try:
            ret = orig_ts(*a, iteration=iteration, **kw)
        finally:
            S["probe"] = False
        if S["pend"]:
            pend, S["pend"] = S["pend"], []
            torch.cuda.synchronize()
            for rec in pend:
                try:
                    process(rec)
                except Exception as e:  # noqa: BLE001
                    err("process", e)
            del pend
            torch.cuda.synchronize()
        return ret

    mt.train_step = train_step
    log_rank_0(f"[l0x] FP8 attention wrapper: probe {PROBE_ON} layers {sorted(LAYERS)} steps {len(STEPS)} "
               f"dump {sorted(DUMP_STEPS)} L{sorted(DUMP_LAYERS)} -> {DUMP_DIR}; bf16 layers {sorted(BF16_LAYERS)}; "
               f"fp8-fwd/bf16-bwd layers {sorted(F8FWD_LAYERS)}")
