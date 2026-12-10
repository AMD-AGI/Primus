###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""WorldMirror benchmark scorer. Reads <run>/stage1/metrics.jsonl and <run>/stage2/metrics.jsonl (and
<run>/logs/phase.log for wall times) and writes <run>/score.json. Standard library only.

Scores (each is the mean of the last W held-out evals; W=10, i.e. the last 100 steps at eval every 10):
  stage1.geometry_score  held-out loss_all minus the two confidence terms (loss_conf_depth, loss_conf_point). Lower is better.
                         = 5*(R + T + 0.5*FL) + depth(reg+grad) + point(reg+grad) + normal   (verified exact on ref2)
  stage2.nvs_psnr        held-out novel-view PSNR on target views, dB. Higher is better. SSIM and LPIPS reported too.
Convergence evidence:
  plateau   mean of the last 20% of held-out evals vs the mean of the preceding 20% (relative change, percent)
  train     mean train loss over the last 200 steps (stage 2: loss_all; stage 1: conf-free geometry loss)
usage: score_worldmirror.py <run_dir> [--seed N] [--window 10]
"""
import json
import math
import os
import re
import sys
from datetime import datetime


def load(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return [r for r in rows if r.get("type") == "train"], [r for r in rows if r.get("type") == "eval"]


def mean(v):
    return sum(v) / len(v)


def tail_mean(rows, f, n):
    return mean([f(r) for r in rows[-n:]])


def plateau(rows, f):
    ev = [r for r in rows if r["step"] > 0]
    k = max(len(ev) // 5, 1)
    last = mean([f(r) for r in ev[-k:]])
    prev = mean([f(r) for r in ev[-2 * k : -k]])
    rel = 100.0 * (prev - last) / abs(prev) if prev else float("nan")
    return {
        "last_20pct_mean": last,
        "previous_20pct_mean": prev,
        "relative_change_pct": rel,
        "flat_within_5pct": abs(rel) < 5.0,
    }


def geometry(r, p=""):
    return r[p + "loss_all"] - r[p + "loss_conf_depth"] - r[p + "loss_conf_point"]


def stage_checks(train, ev, steps_expected):
    finite = all(math.isfinite(v) for r in train + ev for v in r.values() if isinstance(v, (int, float)))
    return {
        "train_steps_logged": len(train),
        "last_train_step": train[-1]["step"] if train else None,
        "last_eval_step": ev[-1]["step"] if ev else None,
        "evals_logged": len(ev),
        "skipped_steps": max((r.get("skipped", 0) for r in train), default=0),
        "all_values_finite": finite,
        "complete": bool(train) and train[-1]["step"] == steps_expected,
    }


def wall_times(phase_log):
    out = {}
    if not os.path.exists(phase_log):
        return out
    ts = {}
    for line in open(phase_log, errors="ignore"):
        m = re.match(r"\[(\d{4}-\d\d-\d\d_\d\d:\d\d:\d\d)\] (stage\d) (start|done)", line)
        if m:
            ts[(m.group(2), m.group(3))] = datetime.strptime(m.group(1), "%Y-%m-%d_%H:%M:%S")
        m = re.match(r"\[(\d{4}-\d\d-\d\d_\d\d:\d\d:\d\d)\] bench start", line)
        if m:
            ts[("bench", "start")] = datetime.strptime(m.group(1), "%Y-%m-%d_%H:%M:%S")
        m = re.match(r"\[(\d{4}-\d\d-\d\d_\d\d:\d\d:\d\d)\] done\.", line)
        if m:
            ts[("bench", "done")] = datetime.strptime(m.group(1), "%Y-%m-%d_%H:%M:%S")
    for st in ("stage1", "stage2", "bench"):
        a, b = ts.get((st, "start")), ts.get((st, "done"))
        if a and b:
            out[f"{st}_wall_min"] = round((b - a).total_seconds() / 60, 2)
    return out


def main():
    run = sys.argv[1]
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else None
    W = int(sys.argv[sys.argv.index("--window") + 1]) if "--window" in sys.argv else 10
    t1, e1 = load(f"{run}/stage1/metrics.jsonl")
    t2, e2 = load(f"{run}/stage2/metrics.jsonl")
    s1_steps, s2_steps = t1[-1]["step"], t2[-1]["step"]
    comp = lambda r: {  # noqa: E731
        "camera_5x(R+T+0.5FL)": 5 * (r["eval_loss_R"] + r["eval_loss_T"] + 0.5 * r["eval_loss_FL"]),
        "depth_reg+grad": r["eval_loss_reg_depth"] + r["eval_loss_grad_depth"],
        "point_reg+grad": r["eval_loss_reg_point"] + r["eval_loss_grad_point"],
        "normal": r["eval_loss_normal"],
    }
    c = [comp(r) for r in e1[-W:]]
    score = {
        "seed": seed,
        "window_evals": W,
        "stage1": {
            "geometry_score": tail_mean(e1, lambda r: geometry(r, "eval_"), W),
            "geometry_score_components": {k: mean([x[k] for x in c]) for k in c[0]},
            "heldout_total_loss_raw": tail_mean(e1, lambda r: r["eval_loss_all"], W),
            "train_geometry_loss_last200": tail_mean(t1, geometry, 200),
            "plateau": plateau(e1, lambda r: geometry(r, "eval_")),
            "steps": s1_steps,
            "checks": stage_checks(t1, e1, s1_steps),
        },
        "stage2": {
            "nvs_psnr": tail_mean(e2, lambda r: r["eval_nvs_psnr"], W),
            "nvs_ssim": tail_mean(e2, lambda r: r["eval_nvs_ssim"], W),
            "nvs_lpips": tail_mean(e2, lambda r: r["eval_nvs_lpips"], W),
            "heldout_total_loss": tail_mean(e2, lambda r: r["eval_loss_all"], W),
            "train_loss_all_last200": tail_mean(t2, lambda r: r["loss_all"], 200),
            "plateau_psnr": plateau(e2, lambda r: r["eval_nvs_psnr"]),
            "plateau_heldout_total_loss": plateau(e2, lambda r: r["eval_loss_all"]),
            "steps": s2_steps,
            "checks": stage_checks(t2, e2, s2_steps),
        },
        "timing": {
            "stage1_step_time_sum_min": round(sum(r["step_time_s"] for r in t1) / 60, 2),
            "stage2_step_time_sum_min": round(sum(r["step_time_s"] for r in t2) / 60, 2),
            "stage1_median_step_s": sorted(r["step_time_s"] for r in t1[1:])[len(t1[1:]) // 2],
            "stage2_median_step_s": sorted(r["step_time_s"] for r in t2[1:])[len(t2[1:]) // 2],
            **wall_times(f"{run}/logs/phase.log"),
        },
    }
    with open(f"{run}/score.json", "w") as f:
        json.dump(score, f, indent=2)
    print(json.dumps(score, indent=2))


if __name__ == "__main__":
    main()
