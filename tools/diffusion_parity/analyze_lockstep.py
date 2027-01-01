#!/usr/bin/env python3
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
"""Lockstep analysis (CPU, standard library only): reads lockstep (metrics.jsonl) and census (census.json) runs and prints
the report tables.

    analyze_lockstep.py [--r1 <run dir 1>] [--r2 <run dir 2>] [--r4 <run dir 4>] [--census <census dir>]
    analyze_lockstep.py --perturb <baseline dir> <perturbation dir> [--perturb-fallback]   # perturbation check, one look at K = steps
    analyze_lockstep.py --own-sampler <run dir>                           # own-sampler lockstep

Variants: hf (H, the diffusers path), native_sdpa (N), native_perturbed (N~, the floor),
native_sdpa_eff (N', informative: same forward kernel, backward differs = F_bwd).
  BASE  P1 mean_r(H,N) <= 1%, P2 |offset| <= 0.5%, P3 max_r <= 5%.
  STRICT S1 mean_r(H,N) <= 3*max(F~ mean_r, 1e-3);  S2 |dL_eval(H) - dL_eval(N)| <= 3*|dL_eval(N~) - dL_eval(N)| + 1e-4*L_eval(N, step 0)
         (single evaluator, own theta0 per variant); S3 = the census per-group gradient metrics (M2), read with --census.
  D(K) (update distance) is report-only. A run against its repeat (F0) is checked on identical samples.
Check codes (H1-H4, P1-P3, S1-S3, F0, A1-A3, M1-M3, D0) are defined in README.md next to this file.
Runs that did not finish (meta.status != ok, mismatches, steps_done != args.steps) are refused.
"""
import argparse
import json
import math
import os
import statistics
import sys

NPRIME = "native_sdpa_eff"
FLOOR = "native_perturbed"
ABS_MIN_R = 1e-3
EVAL_ABS = 1e-4
P1, P2, P3 = 0.01, 0.005, 0.05
S_FACTOR = 3.0
INCONCLUSIVE_FLOOR = 0.005
H3_R1, H3_COS_FAIL, H3_COS_OK = 2e-3, 0.9995, 0.9999


class Refused(Exception):
    pass


def load(run):
    rows = [json.loads(line) for line in open(os.path.join(run, "metrics.jsonl"))]
    meta = json.load(open(os.path.join(run, "meta.json")))
    if meta.get("status") != "ok":
        raise Refused(f"{run}: meta.status = {meta.get('status')!r}")
    if meta.get("mismatches", 0) != 0:
        raise Refused(f"{run}: {meta['mismatches']} input mismatches")
    want = meta["args"]["steps"]
    if meta.get("steps_done") != want:
        raise Refused(f"{run}: steps_done {meta.get('steps_done')} != args.steps {want}")
    steps = {}
    for r in rows:
        if r.get("kind") == "step":
            steps.setdefault(r["variant"], {})[r["step"]] = r
    for a, v in steps.items():
        if sorted(v) != list(range(1, want + 1)):
            raise Refused(f"{run}: variant {a} has steps {min(v)}..{max(v)} ({len(v)} rows), want 1..{want}")
    return {"rows": rows, "meta": meta, "steps": steps, "dir": run, "K": want}


def pearson(x, y):
    n = len(x)
    if n < 2:
        return float("nan")
    mx, my = sum(x) / n, sum(y) / n
    sx, sy = math.sqrt(sum((a - mx) ** 2 for a in x)), math.sqrt(sum((b - my) ** 2 for b in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx > 0 and sy > 0 else float("nan")


def pct(vals, q):
    s = sorted(vals)
    return s[max(min(len(s) - 1, int(math.ceil(q * len(s))) - 1), 0)] if s else float("nan")


def pair_metrics(sa, sb, K):
    ks = [k for k in range(1, K + 1) if k in sa and k in sb]
    la, lb = [sa[k]["loss"] for k in ks], [sb[k]["loss"] for k in ks]
    r = [abs(a - b) / abs(b) for a, b in zip(la, lb)]
    s = [(a - b) / abs(b) for a, b in zip(la, lb)]
    rg = [
        abs(sa[k]["grad_norm"] - sb[k]["grad_norm"]) / abs(sb[k]["grad_norm"])
        for k in ks
        if sb[k]["grad_norm"]
    ]
    # a zero-weight step has a zero gradient in every variant (own-sampler lockstep)
    rg = rg or [float("nan")]
    half = s[len(s) // 2 :]
    return {
        "K": len(ks),
        "mean_r": sum(r) / len(r),
        "p95_r": pct(r, 0.95),
        "max_r": max(r),
        "offset": sum(half) / len(half) if half else float("nan"),
        "median_rg": statistics.median(rg),
        "corr": pearson(la, lb),
        "r1": r[0],
    }


def update_dist(run, a, b, K):
    for r in run["rows"]:
        if r.get("kind") == "drift" and r["a"] == a and r["b"] == b and r["step"] == K:
            return r["drift"]
    return float("nan")


def eval_losses(run):
    out = {}
    for r in run["rows"]:
        if r.get("kind") == "eval":
            out.setdefault(r["variant"], {})[r["step"]] = r["loss"]
    return out


def hard_checks(run):
    """H1 (consistency of the logged rows; the real H1 is the in-process abort, already required by load()), H2-H4."""
    st = run["steps"]
    variants = list(st)
    out = {"H1": True, "H2": True, "H4": True, "notes": []}
    for k in range(1, run["K"] + 1):
        ref = st[variants[0]][k]
        for a in variants[1:]:
            row = st[a][k]
            for key in ("xt_sha1", "target_sha1", "noise_sha1", "sigma", "sample_id"):
                if row.get(key) != ref.get(key):
                    out["H1"] = False
                    out["notes"].append(f"step {k}: {key} differs between {variants[0]} and {a}")
            if row["lr"] != ref["lr"] or row["lr_used"] != ref["lr_used"]:
                out["H2"] = False
                out["notes"].append(f"step {k}: lr differs between {variants[0]} and {a}")
    for a in variants:
        for k, row in st[a].items():
            if not (math.isfinite(row["loss"]) and math.isfinite(row["grad_norm"])):
                out["H4"] = False
                out["notes"].append(f"step {k}: non-finite value in {a}")
    if any(r.get("kind") == "abort" for r in run["rows"]):
        out["H4"] = False
    t0 = {r["variant"]: r for r in run["rows"] if r.get("kind") == "t0"}
    h3 = {r["variant"]: r for r in run["rows"] if r.get("kind") == "h3"}
    ok = True
    for a, r in t0.items():
        cos, rel = r["output_cosine"], h3.get(a, {}).get("r1", float("nan"))
        if cos < H3_COS_FAIL or not rel <= H3_R1:
            ok = False
        elif cos < H3_COS_OK:
            out["notes"].append(
                f"H3 {a}: cosine {cos:.6f} in [{H3_COS_FAIL}, {H3_COS_OK}); judged with the gradient census"
            )
    out["H3"] = ok and bool(t0)
    out["t0"] = {
        a: (r["output_cosine"], max(r["block_max_rel"]), h3.get(a, {}).get("r1")) for a, r in t0.items()
    }
    return out


def f0_same_samples(run, run2, variant, K):
    for k in range(1, K + 1):
        a, b = run["steps"][variant][k], run2["steps"][variant][k]
        for key in ("sample_id", "xt_sha1", "target_sha1", "sigma"):
            if a[key] != b[key]:
                raise Refused(
                    f"F0 {variant}: step {k} {key} differs between {run['dir']} and {run2['dir']} (not the same batches)"
                )


def evaluate(run, run2=None):
    K, st = run["K"], run["steps"]
    res = {"K": K, "hard": hard_checks(run), "pairs": {}, "f0": {}}
    if "hf" in st and "native_sdpa" in st:
        res["pairs"]["H vs N"] = (
            pair_metrics(st["hf"], st["native_sdpa"], K),
            update_dist(run, "hf", "native_sdpa", K),
        )
    if FLOOR in st and "native_sdpa" in st:
        res["pairs"]["N~ vs N (floor F~)"] = (
            pair_metrics(st[FLOOR], st["native_sdpa"], K),
            update_dist(run, FLOOR, "native_sdpa", K),
        )
    if NPRIME in st and "native_sdpa" in st:
        res["pairs"]["N' vs N (F_bwd, informative)"] = (
            pair_metrics(st[NPRIME], st["native_sdpa"], K),
            update_dist(run, NPRIME, "native_sdpa", K),
        )
    if run2 is not None:
        for variant in st:
            if variant in run2["steps"] and run2["K"] >= K:
                f0_same_samples(run, run2, variant, K)
                res["f0"][f"{variant} run vs run (F0)"] = pair_metrics(st[variant], run2["steps"][variant], K)
    h = res["pairs"].get("H vs N")
    if not h:
        return res
    m = h[0]
    F = res["pairs"].get("N~ vs N (floor F~)")
    f0m = [v["mean_r"] for v in res["f0"].values()]
    star_r = max([ABS_MIN_R] + ([F[0]["mean_r"]] if F else []) + f0m)
    ev = eval_losses(run)
    s2 = None
    if all(a in ev for a in ("hf", "native_sdpa", FLOOR)) and K in ev["hf"] and 0 in ev["native_sdpa"]:
        dl = {a: ev[a][K] - ev[a][0] for a in ("hf", "native_sdpa", FLOOR)}
        lhs, floor = abs(dl["hf"] - dl["native_sdpa"]), abs(dl[FLOOR] - dl["native_sdpa"])
        s2 = {
            "dL": dl,
            "lhs": lhs,
            "rhs": S_FACTOR * floor + EVAL_ABS * ev["native_sdpa"][0],
            "L0": ev["native_sdpa"][0],
        }
    res["eval"] = s2
    res["star"] = {"mean_r": star_r}
    res["rules"] = {
        "P1 mean_r <= 1%": m["mean_r"] <= P1,
        "P2 |offset| <= 0.5%": abs(m["offset"]) <= P2,
        "P3 max_r <= 5%": m["max_r"] <= P3,
        f"S1 mean_r <= 3F~* ({S_FACTOR * star_r:.2e})": m["mean_r"] <= S_FACTOR * star_r,
        "S2 |dL_eval(H)-dL_eval(N)| <= 3|dL_eval(N~)-dL_eval(N)|+1e-4 L0": (
            s2 is not None and s2["lhs"] <= s2["rhs"]
        ),
    }
    hd = res["hard"]
    floors = ([F[0]["mean_r"]] if F else []) + f0m
    if not (hd["H1"] and hd["H2"] and hd["H4"]):
        v = "STOP (hard precondition H1/H2/H4 failed)"
    elif not hd["H3"]:
        v = "FAIL-EARLY (H3)"
    elif any(f >= INCONCLUSIVE_FLOOR for f in floors):
        v = "INCONCLUSIVE (floor >= 0.5%)"
    else:
        base = all(x for k, x in res["rules"].items() if k.startswith("P"))
        strict = all(x for k, x in res["rules"].items() if k.startswith("S"))
        v = (
            "PASS-STRICT (S3 = census M2, check separately)"
            if base and strict
            else ("PASS-BASE only" if base else "FAIL-DRIFT")
        )
    res["verdict"] = v
    return res


def fmt(x):
    return (
        "n/a"
        if x is None or (isinstance(x, float) and math.isnan(x))
        else (f"{x:.3e}" if isinstance(x, float) else str(x))
    )


def render(res):
    out = [
        f"### K = {res['K']}",
        "",
        "| Pair | K | mean_r | p95_r | max_r | offset (signed) | median rg | D(K) update dist (report-only) | corr |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, (m, D) in res["pairs"].items():
        out.append(
            f"| {name} | {m['K']} | {fmt(m['mean_r'])} | {fmt(m['p95_r'])} | {fmt(m['max_r'])} | {fmt(m['offset'])} | {fmt(m['median_rg'])} | {fmt(D)} | {fmt(m['corr'])} |"
        )
    for name, m in res["f0"].items():
        out.append(
            f"| {name} | {m['K']} | {fmt(m['mean_r'])} | {fmt(m['p95_r'])} | {fmt(m['max_r'])} | {fmt(m['offset'])} | {fmt(m['median_rg'])} | n/a | {fmt(m['corr'])} |"
        )
    hd = res["hard"]
    out += ["", f"Hard: H1 {hd['H1']}  H2 {hd['H2']}  H3 {hd['H3']}  H4 {hd['H4']}"]
    out += [
        f"  T0 {a}: output cosine {c:.6f}, worst block rel {fmt(b)}, step-1 r(1) {fmt(r)}"
        for a, (c, b, r) in hd["t0"].items()
    ]
    out += [f"  {n}" for n in hd["notes"]]
    if res.get("eval"):
        e = res["eval"]
        out.append(
            f"Eval loss (single evaluator): L0(N) {e['L0']:.6f}; dL "
            + ", ".join(f"{a} {v:+.3e}" for a, v in e["dL"].items())
            + f"; S2 lhs {e['lhs']:.3e} vs rhs {e['rhs']:.3e}"
        )
    if "rules" in res:
        out += [
            "",
            "Rules: " + "; ".join(f"{k} [{'x' if v else ' '}]" for k, v in res["rules"].items()),
            f"Verdict (K={res['K']}): {res['verdict']}",
        ]
    return "\n".join(out)


def render_census(d):
    out = ["## Gradient census", ""]
    v = d["verdict"]
    for k in ("M1", "M2"):
        if k in v:
            out.append(
                f"{k}: {'PASS' if v[k]['pass'] else 'FAIL'}  {v[k].get('worst', '')}  {v[k]['failures'][:8]}"
            )
    if v.get("M1", {}).get("worst_tensor_rel"):  # a census file of an older run has none
        out.append(f"M1 worst per-tensor relative error: {v['M1']['worst_tensor_rel']} (information only)")
    for dr in d["draws"]:
        out += [
            "",
            f"### draw {dr['label']} (sigma {dr['sigma']:.3f})",
            f"runs: "
            + "; ".join(
                f"{k} loss {r['loss']:.8f} {r['seconds']:.1f}s {r['peak_gb']:.0f}GB"
                for k, r in dr["runs"].items()
            ),
        ]
        m1 = dr["m1"]
        out.append(
            f"M1 H_fp32 vs N_fp32: loss rel {m1['loss_rel']:.2e}, out cos {m1['out_cos']:.8f}, max block rel {max(m1['block_rel']):.2e}, min tensor cos {m1['grads']['min_tensor_cos']}, global grad rel {m1['grads']['global']['rel']:.2e}"
            + (
                f", max tensor rel {m1['grads']['max_tensor_rel']} (information only)"
                if "max_tensor_rel" in m1["grads"]  # a census file of an older run has none
                else ""
            )
        )
        if "m2" in dr:
            for k, r in dr["m2"].items():
                g = r["grads"]["global"]
                out.append(
                    f"{k} vs N_fp32: loss rel {r['loss_rel']:.2e}, global grad cos {g['cos']:.5f} rel {g['rel']:.4f} ds {g['ds']:.4f} sign {g['sign_agree']:.4f}; max fwd block rel vs own fp32 {max(r['block_rel_vs_own_fp32']):.4f}"
                )
            out.append(
                "per-block rel, blocks 17-24 (H_bf16 vs N_bf16 | H_bf16 vs H_fp32 | N_bf16 vs N_fp32 | H_fp32 vs N_fp32):"
            )
            hn, hh, nn, f = (
                dr["h_vs_n_bf16"]["block_rel"],
                dr["m2"]["H_bf16_a"]["block_rel_vs_own_fp32"],
                dr["m2"]["N_bf16_a"]["block_rel_vs_own_fp32"],
                m1["block_rel"],
            )
            out += [f"  b{i}: {hn[i]:.4f} | {hh[i]:.4f} | {nn[i]:.4f} | {f[i]:.2e}" for i in range(17, 25)]
            sub = dr["h_vs_n_bf16"]["sub_rel"]
            ops = ("attn1", "attn2", "ffn", "q_norm", "k_norm")
            out.append("sub-op rel H_bf16 vs N_bf16, blocks 17-24 (columns " + ", ".join(ops) + "):")
            out += [
                f"  b{i}: " + " ".join(f"{sub.get(f'b{i}/{o}', float('nan')):.4f}" for o in ops)
                for i in range(17, 25)
            ]
            fl = dr["m3"]
            out.append(
                "floors M3 (global grad rel / loss rel): "
                + "; ".join(
                    f"{k} {r['grads']['global']['rel']:.3e}/{r['loss_rel']:.2e}" for k, r in fl.items()
                )
            )
        out.append(
            "massive activations (N_fp32): "
            + "; ".join(
                f"b{i} top|x| {m['top_abs'][0]:.0f} rms {m['rms']:.2f}"
                for i, m in sorted(m1["massive_activations"].items(), key=lambda kv: int(kv[0]))
            )
        )
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------ perturbation check
#: two-sided 5% critical values of Student t by degrees of freedom (n - 1 of the native cloud)
T_CRIT_95 = {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447}
# A2 as amended before any perturbation check data existed (the original 1e-5 rule is withdrawn).
PERTURB_A2A_MAX_RATIO = (
    0.5 + 2.0**-16
)  #: max |theta~ - theta| / ulp_bf16(theta): half an ulp plus the fp32 add rounding
PERTURB_A2A_FRAC_MIN = 0.99  #: fraction of elements changed
PERTURB_A2A_RMS, PERTURB_A2A_RMS_TOL = 0.2887, 0.003  #: rms of U(-1/2, 1/2) is 1/sqrt(12)
PERTURB_A2A_SHIFT_SD = (
    2.1069  #: sd of param_sum(N~) - param_sum(N) = sqrt(sum ulp^2 / 12) over the snapshot weights
)
PERTURB_A2A_Z_MAX = 4.0
PERTURB_A2B_MAX_REL = 1e-3  #: 0 < |L_eval(N~, 0) - L_eval(N, 0)| / L_eval(N, 0) <= this
PERTURB_L_EVAL_N0 = 0.08984541489432256  #: L_eval(N, 0) of baseline
PERTURB_A1_STEP_KEYS = (
    "loss",
    "grad_norm",
    "xt_sha1",
    "noise_sha1",
    "target_sha1",
    "sample_id",
    "sigma",
    "lr",
    "lr_used",
)
PERTURB_A1_EVAL_STEPS = (0, 10, 50, 100, 200)
PERTURB_SEED_VARIANT = "native_perturbed_s"


def cloud_stats(dl_h, cloud):
    """``z_H = (dL(H) - mean) / (s * sqrt(1 + 1/n))`` over a native cloud (n values, s with n - 1 df), the shift
    ``delta = dL(H) - mean`` and its 95% prediction interval. ``z`` is None when n < 3 or s == 0."""
    n = len(cloud)
    mean = sum(cloud) / n
    sd = math.sqrt(sum((c - mean) ** 2 for c in cloud) / (n - 1)) if n > 1 else float("nan")
    scale = sd * math.sqrt(1 + 1 / n)
    out = {"n": n, "mean": mean, "sd": sd, "delta": dl_h - mean, "z": None, "crit": T_CRIT_95.get(n - 1)}
    if n >= 3 and scale > 0:
        out["z"] = (dl_h - mean) / scale
        if out["crit"] is not None:
            out["lo"], out["hi"] = out["delta"] - out["crit"] * scale, out["delta"] + out["crit"] * scale
            out["frac"] = out["delta"] / mean if mean else float("nan")
            out["frac_lo"], out["frac_hi"] = (
                (out["lo"] / mean, out["hi"] / mean) if mean else (float("nan"),) * 2
            )
    return out


def _a2b(out, variant, l0_variant, l0_n=PERTURB_L_EVAL_N0, max_rel=PERTURB_A2B_MAX_REL):
    rel = abs(l0_variant - l0_n) / abs(l0_n)
    out["notes"].append(f"A2b {variant}: |L_eval(0) - L_eval(N, 0)| / L_eval(N, 0) = {rel:.3e}")
    if not (0 < rel <= max_rel):
        out["notes"].append(
            f"A2b: {variant} relative step-0 eval difference {rel:.3e} not in (0, {max_rel:.0e}]"
        )
        return False
    return True


def a2a_check(notes, variant, row):
    """The structural A2a checks of one logged ``a2a`` row; appends the numbers and any failure to ``notes``."""
    z = row["param_sum_shift"] / PERTURB_A2A_SHIFT_SD
    notes.append(
        f"A2a {variant}: max ratio {row['max_ratio']:.6f} (<= {PERTURB_A2A_MAX_RATIO:.6f}), changed {row['frac_changed']:.4f} "
        f"(>= {PERTURB_A2A_FRAC_MIN}), rms {row['rms_ratio']:.5f} ({PERTURB_A2A_RMS} +- {PERTURB_A2A_RMS_TOL}), "
        f"param_sum shift {row['param_sum_shift']:+.4f} (z = {z:+.2f}, |z| <= {PERTURB_A2A_Z_MAX})"
    )
    checks = {
        "max ratio": row["max_ratio"] <= PERTURB_A2A_MAX_RATIO,
        "fraction changed": row["frac_changed"] >= PERTURB_A2A_FRAC_MIN,
        "rms": abs(row["rms_ratio"] - PERTURB_A2A_RMS) <= PERTURB_A2A_RMS_TOL,
        "param_sum shift": row["param_sum_shift"] != 0 and abs(z) <= PERTURB_A2A_Z_MAX,
    }
    bad = [k for k, v in checks.items() if not v]
    if bad:
        notes.append(f"A2a: {variant} fails {bad}")
    return not bad


def perturb_preconditions(r4, perturb):
    """A1 (H bitwise equal to the baseline's H), A2 as amended (H1, H2, H4 hold; A2a structural statistics of each new N~ variant
    and A2b gross eval sanity), A3 (finite dL, cloud sd > 0 is checked by the caller). Returns {"A1": bool, "A2": bool, "notes": [...]}.
    """
    out = {"A1": True, "A2": True, "notes": []}
    if r4["K"] != perturb["K"]:
        out["A1"] = False
        out["notes"].append(f"K differs: baseline {r4['K']} vs perturbation run {perturb['K']}")
        return out
    h4, h2 = r4["steps"].get("hf"), perturb["steps"].get("hf")
    if not h4 or not h2:
        out["A1"] = False
        out["notes"].append("no hf variant in one of the runs")
        return out
    for k in range(1, r4["K"] + 1):
        for key in PERTURB_A1_STEP_KEYS:
            if h4[k].get(key) != h2[k].get(key):
                out["A1"] = False
                out["notes"].append(
                    f"A1: step {k} {key} differs between baseline and the perturbation run (hf)"
                )
    e4, e2 = eval_losses(r4).get("hf", {}), eval_losses(perturb).get("hf", {})
    for k in PERTURB_A1_EVAL_STEPS:
        if k <= r4["K"] and e4.get(k) != e2.get(k):
            out["A1"] = False
            out["notes"].append(
                f"A1: eval step {k} differs between baseline and the perturbation run (hf): {e4.get(k)} vs {e2.get(k)}"
            )
    hd = hard_checks(perturb)
    for h in ("H1", "H2", "H4"):
        if not hd[h]:
            out["A2"] = False
            out["notes"].append(f"A2: {h} failed in PERTURB: {hd['notes'][:3]}")
    a2a = {r["variant"]: r for r in perturb["rows"] if r.get("kind") == "a2a"}
    for a, ev in sorted(eval_losses(perturb).items()):
        if not a.startswith(PERTURB_SEED_VARIANT):
            continue
        out["notes"].append(f"{a}: step-0 eval {ev[0]:.8f}")
        out["A2"] = _a2b(out, a, ev[0]) and out["A2"]
        row = a2a.get(a)
        if row is None:
            out["A2"] = False
            out["notes"].append(f"A2a: no a2a start row for {a}")
        else:
            out["A2"] = a2a_check(out["notes"], a, row) and out["A2"]
    # the baseline's own N~ (seed 10008, a member of the cloud): A2b on its step-0 eval and the param_sum z from its start rows
    e4 = eval_losses(r4).get(FLOOR, {})
    if 0 in e4:
        out["A2"] = _a2b(out, "baseline " + FLOOR, e4[0]) and out["A2"]
    ps = {r["variant"]: r["param_sum"] for r in r4["rows"] if r.get("kind") == "start"}
    if FLOOR in ps and "native_sdpa" in ps:
        z = (ps[FLOOR] - ps["native_sdpa"]) / PERTURB_A2A_SHIFT_SD
        out["notes"].append(f"baseline {FLOOR}: param_sum shift z = {z:+.2f}")
        if not (ps[FLOOR] != ps["native_sdpa"] and abs(z) <= PERTURB_A2A_Z_MAX):
            out["A2"] = False
            out["notes"].append(
                f"A2a: baseline {FLOOR} param_sum shift z = {z:+.2f} outside +-{PERTURB_A2A_Z_MAX}"
            )
    return out


def perturb_evaluate(r4, perturb, fallback=False):
    """The perturbation check test: one look at K, cloud = the baseline's N and N~ (seed 10008) plus the perturbation run's new N~ draws."""
    K = r4["K"]
    ev4, ev2 = eval_losses(r4), eval_losses(perturb)
    new = sorted(a for a in ev2 if a.startswith(PERTURB_SEED_VARIANT))
    res = {"K": K, "new_variants": new, "pre": perturb_preconditions(r4, perturb), "fallback": fallback}

    def dl(ev, variant, step):
        return ev[variant][step] - ev[variant][0]

    try:
        cloud = {"native_sdpa": dl(ev4, "native_sdpa", K), FLOOR: dl(ev4, FLOOR, K)}
        cloud.update({a: dl(ev2, a, K) for a in new})
        dl_h = dl(ev2, "hf", K)
    except KeyError as e:
        res["verdict"], res["why"] = "INVALID", f"missing eval row {e}"
        return res
    res["cloud"], res["dL_H"] = cloud, dl_h
    finite = all(math.isfinite(v) for v in list(cloud.values()) + [dl_h])
    st = cloud_stats(dl_h, list(cloud.values()))
    res["stat"] = st
    n_want = 4 if fallback else 5
    res["pre"]["A3"] = finite and st["sd"] > 0 if st["n"] > 1 else False
    if st["n"] != n_want:
        res["verdict"], res["why"] = (
            "INVALID",
            f"cloud has n = {st['n']}, the {'fallback' if fallback else 'primary'} design needs {n_want}",
        )
    elif not (res["pre"]["A1"] and res["pre"]["A2"] and res["pre"]["A3"]):
        res["verdict"] = "INVALID"
        res["why"] = "precondition(s) failed: " + ", ".join(
            k for k in ("A1", "A2", "A3") if not res["pre"][k]
        )
    else:
        res["verdict"] = "WITHIN FLOOR" if abs(st["z"]) <= st["crit"] else "H-SPECIFIC"
    # report-only secondaries (cannot change the verdict)
    sec = {}
    for k in sorted(set(ev2["hf"]) - {0}):
        variants = [
            a
            for a in ["native_sdpa", FLOOR] + new
            if k in (ev4 if a in ("native_sdpa", FLOOR) else ev2).get(a, {})
        ]
        vals = [dl(ev4 if a in ("native_sdpa", FLOOR) else ev2, a, k) for a in variants]
        if len(vals) >= 3:
            sec[k] = (dl(ev2, "hf", k), cloud_stats(dl(ev2, "hf", k), vals))
    res["looks"] = sec
    window = [k for k in (100, 125, 150, 175, 200) if k in ev2["hf"] and all(k in ev2[a] for a in new)]
    if len(window) == 5 and len(new) >= 3:
        mean_dl = lambda ev, a: sum(dl(ev, a, k) for k in window) / len(window)  # noqa: E731
        res["window_mean"] = cloud_stats(mean_dl(ev2, "hf"), [mean_dl(ev2, a) for a in new])
    st2, st4 = perturb["steps"], r4["steps"]
    res["train"] = {}
    for a in new:
        res["train"][f"{a} vs hf"] = (pair_metrics(st2[a], st2["hf"], K), update_dist(perturb, a, "hf", K))
    for i, a in enumerate(new):
        for b in new[i + 1 :]:
            res["train"][f"{a} vs {b}"] = (pair_metrics(st2[a], st2[b], K), float("nan"))
    res["train_r4_floor"] = pair_metrics(st4[FLOOR], st4["native_sdpa"], K)
    return res


def render_perturb(res):
    out = [f"## perturbation check (K = {res['K']}, {'fallback n = 4' if res['fallback'] else 'n = 5'})", ""]
    pre = res["pre"]
    out.append(f"Preconditions: A1 {pre['A1']}  A2 {pre['A2']}  A3 {pre.get('A3')}")
    out += [f"  {n}" for n in pre["notes"]]
    if "cloud" in res:
        out += ["", "| member | dL_eval(K) |", "|---|---|"]
        out += [f"| {a} | {v:+.6e} |" for a, v in res["cloud"].items()]
        out.append(f"| hf (H) | {res['dL_H']:+.6e} |")
        st = res["stat"]
        out += [
            "",
            f"cloud mean {fmt(st['mean'])}, sd {fmt(st['sd'])} ({st['n'] - 1} df), t crit {st['crit']}",
        ]
        if st.get("z") is not None:
            out.append(f"z_H = {st['z']:+.4f}; delta = {st['delta']:+.3e}")
            if "lo" in st:
                out.append(
                    f"95% interval on H's shift: [{st['lo']:+.3e}, {st['hi']:+.3e}]; as a fraction of mean(C): "
                    f"{st['frac']:+.2%} [{st['frac_lo']:+.2%}, {st['frac_hi']:+.2%}]"
                )
    out.append(f"Verdict: {res['verdict']}" + (f" ({res['why']})" if res.get("why") else ""))
    if res.get("looks"):
        out += [
            "",
            "Report-only looks (cloud = whichever N~/N variants have an eval row at the look; n shown):",
            "| step | dL(H) | n | z_H |",
            "|---|---|---|---|",
        ]
        out += [f"| {k} | {fmt(d)} | {s['n']} | {fmt(s['z'])} |" for k, (d, s) in res["looks"].items()]
    if res.get("window_mean"):
        w = res["window_mean"]
        out.append(f"z_H on the mean over looks 100-200 (new draws only, n = {w['n']}): {fmt(w['z'])}")
    if res.get("train"):
        out += [
            "",
            "| pair (training loss) | K | mean_r | max_r | offset (signed) | D(K) |",
            "|---|---|---|---|---|---|",
        ]
        for name, (m, D) in res["train"].items():
            out.append(
                f"| {name} | {m['K']} | {fmt(m['mean_r'])} | {fmt(m['max_r'])} | {fmt(m['offset'])} | {fmt(D)} |"
            )
        out.append(f"baseline floor F~ = mean_r(N~ 10008, N) = {fmt(res['train_r4_floor']['mean_r'])}")
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------ own-sampler lockstep
W_MIN = 0.05  #: steps with a loss weight below this are excluded from the weighted-loss rules
REPEAT_BAND = 0.10  #: a rule within 10% of its bound makes one repeat run eligible


def load_own_sampler(run):
    """Like :func:`load`, but a D0 abort is a result (FAIL-D0), not a refusal."""
    meta = json.load(open(os.path.join(run, "meta.json")))
    rows = [json.loads(line) for line in open(os.path.join(run, "metrics.jsonl"))]
    if str(meta.get("status", "")).startswith("abort: D0"):
        return {
            "rows": rows,
            "meta": meta,
            "dir": run,
            "K": meta["args"]["steps"],
            "d0_abort": meta["status"],
        }
    r = load(run)
    r["d0_abort"] = None
    return r


def own_sampler_evaluate(run):
    d0_rows = [r for r in run["rows"] if r.get("kind") == "d0"]
    bad = [r for r in d0_rows if not r["ok"]]
    res = {"K": run["K"], "d0_checks": len(d0_rows), "d0_bad": bad}
    if run["d0_abort"] or bad:
        res["verdict"] = "FAIL-D0 (stopped; no rules scored)"
        res["why"] = run["d0_abort"] or f"{len(bad)} mismatching D0 rows"
        return res
    n_variants = len(run["steps"]) - 1
    if len(d0_rows) != run["K"] * n_variants:
        res["verdict"] = "FAIL-D0 (incomplete gate: %d of %d D0 checks logged)" % (
            len(d0_rows),
            run["K"] * n_variants,
        )
        return res
    ev = evaluate(run)  # unweighted loss rows: P1-P3, S1, S2 exactly as baseline
    res["eval"] = ev
    hd = ev["hard"]
    rules = ev["rules"]
    # weighted loss (report; steps of w < W_MIN excluded)
    w = {}
    for r in run["rows"]:
        if r.get("kind") == "step_w":
            w[(r["variant"], r["step"])] = r
    keep = {k for k in range(1, run["K"] + 1) if all(w[(a, k)]["weight"] >= W_MIN for a in run["steps"])}
    wsteps = {
        a: {k: {**v, "loss": w[(a, k)]["loss_weighted"]} for k, v in st.items() if k in keep}
        for a, st in run["steps"].items()
    }
    res["w_excluded"] = run["K"] - len(keep)
    res["weighted"] = {}
    if keep:
        for name, a, b in (("H vs N", "hf", "native_sdpa"), ("N~ vs N", FLOOR, "native_sdpa")):
            res["weighted"][name] = pair_metrics(wsteps[a], wsteps[b], run["K"])
        m = res["weighted"]["H vs N"]
        res["weighted_rules"] = {
            "P1 mean_r <= 1%": m["mean_r"] <= P1,
            "P2 |offset| <= 0.5%": abs(m["offset"]) <= P2,
            "P3 max_r <= 5%": m["max_r"] <= P3,
        }
    mm = ev["pairs"]["H vs N"][0]
    bounds = {
        "P1": (mm["mean_r"], P1),
        "P2": (abs(mm["offset"]), P2),
        "P3": (mm["max_r"], P3),
        "S1": (mm["mean_r"], S_FACTOR * ev["star"]["mean_r"]),
    }
    if ev.get("eval"):
        bounds["S2"] = (ev["eval"]["lhs"], ev["eval"]["rhs"])
    res["near_bound"] = sorted(k for k, (x, b) in bounds.items() if abs(x - b) <= REPEAT_BAND * b)
    steps_h = run["steps"]["hf"]
    res["timesteps"] = (
        min(w[("hf", k)]["timestep"] for k in steps_h),
        max(w[("hf", k)]["timestep"] for k in steps_h),
    )
    if not (hd["H1"] and hd["H2"] and hd["H4"]):
        res["verdict"] = "STOP (hard precondition H1/H2/H4 failed)"
    elif not hd["H3"]:
        res["verdict"] = "FAIL-EARLY (H3)"
    elif all(rules.values()):
        res["verdict"] = "PASS (D0 and P1-P3, S1, S2)"
    else:
        res["verdict"] = "FAIL (" + ", ".join(k.split()[0] for k, v in rules.items() if not v) + ")"
    if res["near_bound"]:
        res["verdict"] += (
            "; rule(s) within 10% of the bound: "
            + ", ".join(res["near_bound"])
            + " (one repeat run is eligible)"
        )
    return res


def render_own_sampler(res):
    out = [
        f"## own-sampler lockstep (K = {res['K']})",
        "",
        f"D0 checks logged: {res['d0_checks']}, mismatching: {len(res['d0_bad'])}",
    ]
    if "eval" in res:
        out += ["", "Unweighted loss (primary):", render(res["eval"])]
        out.append(f"Model timestep range drawn: {res['timesteps'][0]:.1f} .. {res['timesteps'][1]:.1f}")
        out.append(f"Weighted loss (report; {res['w_excluded']} steps with w < {W_MIN} excluded):")
        for name, m in res["weighted"].items():
            out.append(
                f"  {name}: mean_r {fmt(m['mean_r'])}, p95_r {fmt(m['p95_r'])}, max_r {fmt(m['max_r'])}, offset {fmt(m['offset'])}, median rg {fmt(m['median_rg'])}"
            )
        out.append(
            "  weighted rules: "
            + "; ".join(f"{k} [{'x' if v else ' '}]" for k, v in res.get("weighted_rules", {}).items())
        )
    out.append(f"Verdict: {res['verdict']}" + (f" ({res['why']})" if res.get("why") else ""))
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("--r1", "--r2", "--r4", "--census", "--own-sampler"):
        ap.add_argument(k)
    ap.add_argument("--perturb", nargs=2, metavar=("BASELINE_DIR", "PERTURB_DIR"))
    ap.add_argument("--perturb-fallback", action="store_true", help="PERTURBb: two new seeds, cloud n = 4")
    a = ap.parse_args(argv)
    if not any((a.r1, a.r4, a.census, a.perturb, a.own_sampler)):
        ap.error("give --r1, --r4, --census, --perturb or --own-sampler")
    try:
        if a.perturb:
            print(
                render_perturb(
                    perturb_evaluate(load(a.perturb[0]), load(a.perturb[1]), fallback=a.perturb_fallback)
                )
            )
        if a.own_sampler:
            print(render_own_sampler(own_sampler_evaluate(load_own_sampler(a.own_sampler))))
        runs = {k: load(v) for k, v in (("R1", a.r1), ("R2", a.r2), ("baseline", a.r4)) if v}
        for name in ("R1", "baseline"):
            if name in runs:
                print(f"## {name} ({runs[name]['dir']})\n")
                print(render(evaluate(runs[name], runs.get("R2") if name == "R1" else None)), "\n")
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    if a.census:
        print(render_census(json.load(open(os.path.join(a.census, "census.json")))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
