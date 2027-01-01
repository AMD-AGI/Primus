#!/usr/bin/env python3
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
"""Convert existing run artifacts into the stored-curve format of ``parity_gate.py`` (CPU only, standard library).

Two sources:

``--run-dir`` (repeatable)  a run directory: per-step loss and step time from ``out/run_summary.json``
                            (``steps[]``), per-step peak allocated memory from the ``[diffusers] step N ...
                            mem_peak_allocated_gb=`` lines of ``log.txt``, the commit from ``wrapper_meta.txt``
                            (``git_sha``), the config from ``run_summary.json`` (``config_hash_no_paths``). Several
                            run directories give the per-step **median** of each series (the "median of three
                            runs"); the largest per-step loss spread between the runs goes into the metadata.
``--losses-jsonl``          the step-callback ``losses_*.jsonl`` files (``{"step", "loss", ...}``, loss may be a
                            string): a loss-only curve (no step time, no memory), so the time and memory criteria
                            report NOT RUN against it. Needs ``--model``, ``--config`` and ``--commit`` (the file
                            holds none of them).

    curves_from_runs.py --run-dir runs/r1 --run-dir runs/r2 --run-dir runs/r3 \\
        --model wan2.1-14b --hardware "8x MI355X" --label "40-step stand-in" --out reference_curves/x.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
from typing import Any, Dict, List, Optional, Sequence

from diffusion_parity import parity_gate as pg

_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_STEP_LINE = re.compile(r"\[diffusers\] step (\d+) .*?\bmem_peak_allocated_gb=([0-9.]+)")


def _read(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def _meta_value(run_dir: str, key: str) -> Optional[str]:
    path = os.path.join(run_dir, "wrapper_meta.txt")
    if not os.path.exists(path):
        return None
    for line in _read(path).splitlines():
        if line.startswith(key + "="):
            return line.split("=", 1)[1].strip()
    return None


def log_peak_mem(log_text: str) -> Dict[int, float]:
    """Per-step peak allocated GiB from the rank-0 trainer lines (the last line of a step wins)."""
    out: Dict[int, float] = {}
    for line in _ANSI.sub("", log_text).splitlines():
        m = _STEP_LINE.search(line)
        if m:
            out[int(m.group(1))] = float(m.group(2))
    return out


def read_run_dir(run_dir: str) -> Dict[str, Any]:
    summary_path = os.path.join(run_dir, "out", "run_summary.json")
    if not os.path.exists(summary_path):
        raise pg.CurveError(f"{run_dir}: no out/run_summary.json (run did not finish?)")
    summary = json.loads(_read(summary_path))
    steps = summary.get("steps") or []
    if len(steps) != summary.get("steps_completed", len(steps)):
        raise pg.CurveError(
            f"{run_dir}: run_summary has {len(steps)} steps, steps_completed={summary.get('steps_completed')}"
        )
    log_path = os.path.join(run_dir, "log.txt")
    mem = log_peak_mem(_read(log_path)) if os.path.exists(log_path) else {}
    return {
        "loss": [float(s["loss"]) for s in steps],
        "step_ms": [float(s["step_time_ms"]) for s in steps],
        "mem": [mem.get(int(s["step"])) for s in steps],
        "config": summary.get("config_hash_no_paths"),
        "commit": _meta_value(run_dir, "git_sha"),
    }


def read_losses_jsonl(path: str) -> List[float]:
    recs: Dict[int, float] = {}
    for line in _read(path).splitlines():
        if line.strip():
            r = json.loads(line)
            recs[int(r["step"])] = float(r["loss"])
    if sorted(recs) != list(range(1, len(recs) + 1)):
        raise pg.CurveError(f"{path}: steps are not 1..N")
    return [recs[i] for i in sorted(recs)]


def curve_from_run_dirs(run_dirs: Sequence[str], metadata: Dict[str, Any]) -> Dict[str, Any]:
    runs = [read_run_dir(d) for d in run_dirs]
    n = {len(r["loss"]) for r in runs}
    if len(n) != 1:
        raise pg.CurveError(f"run directories have different step counts: {sorted(n)}")
    configs = {r["config"] for r in runs}
    if len(configs) != 1:
        raise pg.CurveError(f"run directories have different configs: {sorted(map(str, configs))}")
    n = n.pop()
    steps, spread = [], 0.0
    for i in range(n):
        losses = [r["loss"][i] for r in runs]
        loss = statistics.median(losses)
        spread = max(spread, (max(losses) - min(losses)) / max(abs(loss), 1e-12))
        mems = [r["mem"][i] for r in runs]
        steps.append(
            {
                "step": i + 1,
                "loss": loss,
                "step_ms": statistics.median(r["step_ms"][i] for r in runs),
                "peak_mem_gib": None if any(m is None for m in mems) else statistics.median(mems),
            }
        )
    commits = sorted({str(r["commit"]) for r in runs})
    meta = {
        "config": runs[0]["config"],
        "commit": ",".join(commits),
        "n_runs": len(runs),
        "source": [os.path.abspath(d) for d in run_dirs],
        "max_loss_spread_between_runs": spread,
        "step_ms": "per-step median over runs; step 1 includes compile",
        "peak_mem_gib": "torch max memory allocated, rank 0",
        **metadata,
    }
    return {"schema_version": pg.SCHEMA_VERSION, "metadata": meta, "steps": steps}


def curve_from_losses_jsonl(path: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
    losses = read_losses_jsonl(path)
    meta = {"source": [os.path.abspath(path)], "n_runs": 1, "note": "loss only", **metadata}
    steps = [{"step": i + 1, "loss": v, "step_ms": None, "peak_mem_gib": None} for i, v in enumerate(losses)]
    return {"schema_version": pg.SCHEMA_VERSION, "metadata": meta, "steps": steps}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", action="append", default=[])
    ap.add_argument("--losses-jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--hardware", required=True, help='for example "8x MI355X"')
    ap.add_argument("--label", default="", help="free text; say when a curve is a short stand-in")
    ap.add_argument(
        "--config", help="config hash (required with --losses-jsonl; read from run_summary otherwise)"
    )
    ap.add_argument("--commit", help="required with --losses-jsonl")
    ap.add_argument("--note", default="")
    a = ap.parse_args(argv)
    if bool(a.run_dir) == bool(a.losses_jsonl):
        ap.error("give either --run-dir (one or more) or --losses-jsonl")
    meta: Dict[str, Any] = {"model": a.model, "hardware": a.hardware, "label": a.label}
    if a.note:
        meta["note"] = a.note
    try:
        if a.run_dir:
            curve = curve_from_run_dirs(a.run_dir, {**meta, **({"config": a.config} if a.config else {})})
        else:
            if not (a.config and a.commit):
                ap.error("--losses-jsonl needs --config and --commit")
            curve = curve_from_losses_jsonl(a.losses_jsonl, {**meta, "config": a.config, "commit": a.commit})
        pg.write_curve(a.out, curve)
    except pg.CurveError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    print(f"wrote {a.out}: {len(curve['steps'])} steps, {curve['metadata']['n_runs']} run(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
