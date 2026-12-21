###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""WorldMirror benchmark scorer. Reads <run>/stage1/metrics.jsonl and <run>/stage2/metrics.jsonl (and
<run>/logs/phase.log for wall times) and writes <run>/score.json. Standard library only.

Scores (each is the mean of the last W held-out evals; W=10, i.e. the last 100 steps at eval every 10):
  stage1.geometry_score  held-out loss_all minus the two confidence terms (loss_conf_depth, loss_conf_point). Lower is better.
                         = 5*(R + T + 0.5*FL) + depth(reg+grad) + point(reg+grad) + normal
  stage2.nvs_psnr        held-out novel-view PSNR on target views, dB. Higher is better. SSIM and LPIPS reported too.
Convergence evidence:
  plateau   mean of the last 20% of held-out evals vs the mean of the preceding 20% (relative change, percent)
  train     mean train loss over the last 200 steps (stage 2: loss_all; stage 1: conf-free geometry loss)
A stage without a quality target is complete when its log reaches the expected step count (--stage1-steps,
--stage2-steps). A stage with one is complete only if it met the target (its last run_stop row has status success;
converged_step/converged_samples say when); an aborted stage is not complete.
A score whose metric is missing from the log is null. If a step was logged twice (a resumed run), the last row counts.
usage: score_worldmirror.py <run_dir> [--seed N] [--window 10] [--stage1-steps 1500] [--stage2-steps 400]
"""

import argparse
import json
import math
import os
import re
from datetime import datetime


def load(path):
    rows = {}
    last_stop = None
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    row = json.loads(line)
                    if row.get("type") == "run_stop":
                        last_stop = row  # the latest in the file, not the highest step
                    else:
                        rows[(row.get("type"), row.get("step"))] = row
    ordered = sorted(rows.values(), key=lambda r: r.get("step", 0))
    return (
        [r for r in ordered if r.get("type") == "train"],
        [r for r in ordered if r.get("type") == "eval"],
        last_stop,
    )


def values(rows, f):
    """f(row) for every row that has the keys f reads."""
    out = []
    for r in rows:
        try:
            out.append(f(r))
        except KeyError:
            continue
    return out


def mean(v):
    return sum(v) / len(v) if v else None


def median(v):
    v = sorted(v)
    return v[len(v) // 2] if v else None


def tail_mean(rows, f, n):
    return mean(values(rows, f)[-n:])


def plateau(rows, f):
    ev = values([r for r in rows if r["step"] > 0], f)
    k = max(len(ev) // 5, 1)
    last = mean(ev[-k:])
    prev = mean(ev[-2 * k : -k]) if len(ev) >= 2 * k else None
    rel = 100.0 * (prev - last) / abs(prev) if last is not None and prev else None
    return {
        "last_20pct_mean": last,
        "previous_20pct_mean": prev,
        "relative_change_pct": rel,
        "flat_within_5pct": abs(rel) < 5.0 if rel is not None else None,
    }


def geometry(r, p=""):
    return r[p + "loss_all"] - r[p + "loss_conf_depth"] - r[p + "loss_conf_point"]


def stage_checks(train, ev, steps_expected, run_stop=None):
    finite = all(math.isfinite(v) for r in train + ev for v in r.values() if isinstance(v, (int, float)))
    last_step = max([r["step"] for r in train + ev], default=None)
    converged = bool(run_stop and run_stop.get("status") == "success")
    return {
        "run_stop_status": run_stop.get("status") if run_stop else None,
        "converged_step": run_stop.get("step") if converged else None,
        "converged_samples": run_stop.get("samples") if converged else None,
        "train_steps_logged": len(train),
        "last_train_step": train[-1]["step"] if train else None,
        "last_eval_step": ev[-1]["step"] if ev else None,
        "evals_logged": len(ev),
        "steps_expected": steps_expected,
        "skipped_steps": max((r.get("skipped", 0) for r in train), default=0),
        "all_values_finite": finite,
        # With a quality target (a run_stop row) the stage is complete only if it met the target.
        "complete": converged if run_stop else (last_step is not None and last_step >= steps_expected),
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


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--window", type=positive_int, default=10, help="held-out evals averaged per score")
    parser.add_argument("--stage1-steps", type=positive_int, default=1500)
    parser.add_argument("--stage2-steps", type=positive_int, default=400)
    args = parser.parse_args()
    run, W = args.run, args.window
    t1, e1, stop1 = load(f"{run}/stage1/metrics.jsonl")
    t2, e2, stop2 = load(f"{run}/stage2/metrics.jsonl")
    if not (t1 or e1) or not (t2 or e2):
        parser.error(f"{run}: stage1/metrics.jsonl and stage2/metrics.jsonl must both have rows")
    comp = lambda r: {  # noqa: E731
        "camera_5x(R+T+0.5FL)": 5 * (r["eval_loss_R"] + r["eval_loss_T"] + 0.5 * r["eval_loss_FL"]),
        "depth_reg+grad": r["eval_loss_reg_depth"] + r["eval_loss_grad_depth"],
        "point_reg+grad": r["eval_loss_reg_point"] + r["eval_loss_grad_point"],
        "normal": r["eval_loss_normal"],
    }
    c = values(e1, comp)[-W:]
    score = {
        "seed": args.seed,
        "window_evals": W,
        "stage1": {
            "geometry_score": tail_mean(e1, lambda r: geometry(r, "eval_"), W),
            "geometry_score_components": {k: mean([x[k] for x in c]) for k in (c[0] if c else {})},
            "heldout_total_loss_raw": tail_mean(e1, lambda r: r["eval_loss_all"], W),
            "train_geometry_loss_last200": tail_mean(t1, geometry, 200),
            "plateau": plateau(e1, lambda r: geometry(r, "eval_")),
            "steps": args.stage1_steps,
            "checks": stage_checks(t1, e1, args.stage1_steps, stop1),
        },
        "stage2": {
            "nvs_psnr": tail_mean(e2, lambda r: r["eval_nvs_psnr"], W),
            "nvs_ssim": tail_mean(e2, lambda r: r["eval_nvs_ssim"], W),
            "nvs_lpips": tail_mean(e2, lambda r: r["eval_nvs_lpips"], W),
            "heldout_total_loss": tail_mean(e2, lambda r: r["eval_loss_all"], W),
            "train_loss_all_last200": tail_mean(t2, lambda r: r["loss_all"], 200),
            "plateau_psnr": plateau(e2, lambda r: r["eval_nvs_psnr"]),
            "plateau_heldout_total_loss": plateau(e2, lambda r: r["eval_loss_all"]),
            "steps": args.stage2_steps,
            "checks": stage_checks(t2, e2, args.stage2_steps, stop2),
        },
        "timing": {
            "stage1_step_time_sum_min": round(sum(values(t1, lambda r: r["step_time_s"])) / 60, 2),
            "stage2_step_time_sum_min": round(sum(values(t2, lambda r: r["step_time_s"])) / 60, 2),
            "stage1_median_step_s": median(values(t1[1:], lambda r: r["step_time_s"])),
            "stage2_median_step_s": median(values(t2[1:], lambda r: r["step_time_s"])),
            **wall_times(f"{run}/logs/phase.log"),
        },
    }
    with open(f"{run}/score.json", "w") as f:
        json.dump(score, f, indent=2)
    print(json.dumps(score, indent=2))


if __name__ == "__main__":
    main()
