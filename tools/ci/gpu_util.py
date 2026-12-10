###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Samples a CI GPU workload's GPU utilization and checks it against SaFE's low-utilization rules.

    gpu_util.py sample <dir>
        In the workload: every 10 s appends each GPU's utilization (%) and used VRAM (MiB) to
        <dir>/samples.csv, and each finished minute's mean over all GPUs to <dir>/minutes.csv.
    gpu_util.py analyze <file> [--job <id> | --current-job] [--rule <percent>:<minutes> ...]
        Prints a Markdown report. <file> is samples.csv, minutes.csv, or a GitHub job log, whose
        "📈" lines (printed by safe_job.py) hold minutes.csv. --job reads the job's step times with
        `gh api`, --current-job from the Actions API with GITHUB_TOKEN.

SaFE (Average mode) stops a workload when, for a whole window, the mean over its GPUs stays below a
threshold in every 1-minute sample; the defaults are crusoe-primus-turbo-dev's two rules.
"""

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone

INTERVAL = 10
RULES = ["11:30", "30:60"]


def _value(field):
    value = field.get("value") if isinstance(field, dict) else field
    return float(value)


def read_gpus():
    """[(utilization %, used VRAM MiB), ...] per GPU, from amd-smi or else rocm-smi."""
    try:
        out = subprocess.run(
            ["amd-smi", "metric", "-u", "-m", "--json"], capture_output=True, text=True, timeout=60
        ).stdout
        data = json.loads(out)
        gpus = data["gpu_data"] if isinstance(data, dict) else data
        return [(_value(g["usage"]["gfx_activity"]), _value(g["mem_usage"]["used_vram"])) for g in gpus]
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        pass
    out = subprocess.run(
        ["rocm-smi", "--showuse", "--showmeminfo", "vram", "--json"],
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout
    cards = json.loads(out)
    return [
        (float(c["GPU use (%)"]), float(c["VRAM Total Used Memory (B)"]) / 2**20)
        for name, c in sorted(cards.items(), key=lambda kv: int(re.sub(r"\D", "", kv[0]) or 0))
        if name.startswith("card")
    ]


def sample(directory):
    os.makedirs(directory, exist_ok=True)
    samples_path, minutes_path = (os.path.join(directory, f) for f in ("samples.csv", "minutes.csv"))
    minute, rows = None, []
    with open(samples_path, "a", buffering=1) as samples, open(minutes_path, "a", buffering=1) as minutes:
        if not os.path.getsize(minutes_path):
            minutes.write("minute,mean_util,max_gpu_util,samples,used_vram_gib\n")
        while True:
            now = time.time()
            try:
                gpus = read_gpus()
            except Exception as e:  # keep sampling through a failed read
                print(f"{int(now)} read failed: {e}", file=sys.stderr, flush=True)
                gpus = []
            if gpus:
                if not os.path.getsize(samples_path):
                    samples.write(
                        ",".join(
                            ["time"]
                            + [f"util{i}" for i in range(len(gpus))]
                            + [f"vram{i}" for i in range(len(gpus))]
                        )
                        + "\n"
                    )
                samples.write(
                    ",".join([str(int(now))] + [f"{u:g}" for u, _ in gpus] + [f"{m:.0f}" for _, m in gpus])
                    + "\n"
                )
            if minute is not None and int(now // 60) != minute and rows:
                minutes.write(_minute_row(minute, rows) + "\n")
                rows = []
            minute = int(now // 60)
            if gpus:
                rows.append(gpus)
            time.sleep(max(1.0, INTERVAL - (time.time() - now)))


def _summarize(rows):
    """(mean util over the GPUs, busiest GPU's util, used VRAM GiB) of one minute's samples."""
    means = [sum(u for u, _ in gpus) / len(gpus) for gpus in rows]
    peak = max(u for gpus in rows for u, _ in gpus)
    vram = sum(sum(m for _, m in gpus) for gpus in rows) / len(rows) / 1024
    return sum(means) / len(means), peak, vram


def _minute_row(minute, rows):
    mean, peak, vram = _summarize(rows)
    return f"{minute * 60},{mean:.1f},{peak:g},{len(rows)},{vram:.0f}"


def load_minutes(path):
    """{minute start (epoch s): (mean util over the GPUs, busiest GPU's util, used VRAM GiB)}."""
    with open(path, errors="replace") as f:
        lines = f.read().splitlines()
    if lines and lines[0].startswith("time,"):
        by_minute = {}
        for row in list(csv.reader(lines))[1:]:
            n = (len(row) - 1) // 2
            gpus = list(zip((float(x) for x in row[1 : 1 + n]), (float(x) for x in row[1 + n :])))
            by_minute.setdefault(int(row[0]) // 60 * 60, []).append(gpus)
        return {t: _summarize(rows) for t, rows in by_minute.items()}
    minutes = {}
    for line in lines:
        m = re.search(r"(?:^|📈 )(\d{10}),([\d.]+),([\d.]+),(\d+),([\d.]+)\s*$", line)
        if m:
            minutes[int(m.group(1))] = (float(m.group(2)), float(m.group(3)), float(m.group(5)))
    return minutes


def _parse_ts(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp() if s else None


def load_steps(args):
    if args.job:
        out = subprocess.run(
            ["gh", "api", f"repos/{args.repo}/actions/jobs/{args.job}"], capture_output=True, text=True
        ).stdout
        steps = json.loads(out or "{}").get("steps", [])
    elif args.current_job:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from runtime_summary import fetch_steps

        steps = fetch_steps(
            os.environ["GITHUB_REPOSITORY"],
            os.environ["GITHUB_RUN_ID"],
            os.environ.get("GITHUB_JOB", ""),
            os.environ.get("RUNNER_NAME", ""),
            os.environ["GITHUB_TOKEN"],
        )
    else:
        return []
    return [
        (s["name"], _parse_ts(s.get("started_at")), _parse_ts(s.get("completed_at")) or math.inf)
        for s in steps
        if s.get("started_at") and s.get("conclusion") != "skipped"
    ]


def step_at(steps, t):
    names = [name for name, start, end in steps if start < t + 60 and end > t]
    return names[-1] if names else ""


def analyze(args):
    minutes = load_minutes(args.file)
    if not minutes:
        print(f"No GPU utilization samples in {args.file}")
        return
    steps = load_steps(args)
    first = min(minutes)
    clock = lambda t: datetime.fromtimestamp(t, timezone.utc).strftime("%H:%M")  # noqa: E731
    print(f"## GPU utilization ({len(minutes)} minutes from {clock(first)} UTC)\n")
    print("| UTC | min | mean of GPUs % | busiest GPU % | VRAM GiB | step |\n|---|---|---|---|---|---|")
    for t in sorted(minutes):
        mean, peak, vram = minutes[t]
        print(
            f"| {clock(t)} | {(t - first) // 60:.0f} | {mean:.1f} | {peak:g} | {vram:.0f} | {step_at(steps, t)} |"
        )
    if steps:
        print("\n| step | minutes | mean % | highest minute % |\n|---|---|---|---|")
        for name, start, end in steps:
            values = [minutes[t][0] for t in minutes if start < t + 60 and end > t]
            if values:
                print(f"| {name} | {len(values)} | {sum(values) / len(values):.1f} | {max(values):.1f} |")
    print("\nSaFE rules: idle when every minute of the window is below the threshold.\n")
    for rule in args.rule:
        threshold, window = (float(x) for x in rule.split(":"))
        runs, run = [], []
        for t in range(first, max(minutes) + 60, 60):
            if t in minutes and minutes[t][0] < threshold:
                run.append(t)
            else:
                runs, run = runs + [run], []
        runs.append(run)
        hits = [r for r in runs if len(r) >= window]
        verdict = (
            "; ".join(
                f"{clock(r[0])}-{clock(r[-1] + 60)} ({len(r)} min, stop due at {clock(r[0] + window * 60)})"
                for r in hits
            )
            or "none"
        )
        longest = max(runs, key=len)
        print(
            f"- below {threshold:g}% for {window:g} min: {verdict}; longest run below it {len(longest)} min"
            + (f" from {clock(longest[0])}" if longest else "")
        )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("sample").add_argument("dir")
    report = sub.add_parser("analyze")
    report.add_argument("file")
    report.add_argument("--job", help="GitHub Actions job id whose step times to show")
    report.add_argument("--current-job", action="store_true")
    report.add_argument("--repo", default="AMD-AGI/Primus")
    report.add_argument("--rule", action="append", help="<percent>:<minutes>, default " + " ".join(RULES))
    args = parser.parse_args()
    if args.command == "sample":
        sample(args.dir)
    else:
        args.rule = args.rule or RULES
        analyze(args)


if __name__ == "__main__":
    main()
