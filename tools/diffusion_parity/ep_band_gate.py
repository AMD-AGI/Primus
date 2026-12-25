#!/usr/bin/env python3
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
"""The EP trainer gate, judged against the measured EP1 run-to-run band (CPU only, standard library).

Two identical EP1 runs (same commit, config, data, seed) already differ in gradient norm at the first steps (bf16 autocast,
``scatter_add_`` atomics and top-k ties), so a fixed first-step tolerance can sit below the run-to-run noise of the setup.
The band gate compares the per-step ``|gn ratio - 1|`` of a candidate against the ref-vs-ref spread.

Inputs: two EP1 runs ``band_a`` and ``band_b`` (the band), the reference run the candidates are compared with (``--ref``,
default ``band_a``), and the candidates, all as trainer ``log.txt`` files (``[diffusers] step N loss=.. grad_norm=..``) or
run directories.

Criteria per candidate (all must hold):

``loss1``    step-1 loss relative difference <= 1e-3.
``gn_first`` gradient norm, steps 1..K (default K = 5): the median of ``|ratio - 1|`` <= ``--band-factor`` times
             ``max(1e-3, ref-vs-ref median over the same steps)``. The median, not each step: five steps of one ref pair
             are five samples, so a single step is not a gate; the tail is
             covered by ``gn_band``.
``gn_band``  gradient norm, all common steps: median, p95 and max of ``|ratio - 1|`` each <= ``--band-factor`` (default 1.5)
             times the ref-vs-ref median, p95 and max over the same steps.
``loss_step`` per-step loss relative difference <= 0.01 (default) at every step.
``loss_win`` mean loss over each 50-step window (``--window``): relative difference <= 0.005 (default).

A non-finite loss or gradient norm in a candidate is a FAIL (``finite``); one in the band or reference runs is ``NO RESULT``.
A candidate whose step set differs from the reference's or the band runs' (a truncated or extended run), or with fewer
than 2 common steps, has no result (``NO RESULT``).

Exit codes: 0 every candidate PASSes, 1 at least one candidate FAILs, 2 no candidate FAILs but at least one has
``NO RESULT``, 3 a log could not be read. (A command-line usage error exits 2 from ``argparse``.)

    ep_band_gate.py --band-a RUN --band-b RUN [--ref RUN] --cand NAME=RUN [--cand ...] [--first-k 5] [--band-factor 1.5] [--json]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_STEP = re.compile(r"\[diffusers\] step (\d+) (.*)")
_KV = re.compile(r"(\w+)=([-+]?inf|[-+]?nan|[-+0-9.eE]+)", re.I)


def parse_log(path):
    """``{step: {key: float}}`` from a trainer log (or a run directory holding ``log.txt``)."""
    if os.path.isdir(path):
        path = os.path.join(path, "log.txt")
    out = {}
    with open(path, errors="replace") as f:
        for line in f:
            m = _STEP.search(_ANSI.sub("", line))
            if m:
                out[int(m[1])] = {k: float(v) for k, v in _KV.findall(m[2])}
    return out


def _rel(a, b):
    return abs(a - b) / max(abs(b), 1e-12)


def _p95(xs):
    s = sorted(xs)
    return s[min(len(s) - 1, int(0.95 * len(s)))]


def _stats(xs):
    return {"median": statistics.median(xs), "p95": _p95(xs), "max": max(xs)}


def _complete(curve):
    """The steps of a curve that carry both a loss and a gradient norm."""
    return {s for s, v in curve.items() if "loss" in v and "grad_norm" in v}


def _common(*curves):
    steps = _complete(curves[0])
    for c in curves[1:]:
        steps &= _complete(c)
    return sorted(steps)


def _non_finite(curve):
    """The steps whose loss or gradient norm is NaN or infinite."""
    return sorted(
        s for s, v in curve.items() if any(k in v and not math.isfinite(v[k]) for k in ("loss", "grad_norm"))
    )


def band(band_a, band_b, steps):
    return _stats([_rel(band_b[s]["grad_norm"], band_a[s]["grad_norm"]) for s in steps])


def judge(
    ref,
    band_a,
    band_b,
    cand,
    first_k=5,
    band_factor=1.5,
    loss1_tol=1e-3,
    loss_step_tol=0.01,
    loss_win_tol=0.005,
    window=50,
    floor=1e-3,
):
    """Return ``{"status": PASS|FAIL|NO RESULT, "criteria": {...}, "numbers": {...}}`` for one candidate."""
    bad = _non_finite(cand)
    if bad:  # a run that logged NaN or inf is a failed run, whatever the other criteria say
        return {
            "status": "FAIL",
            "criteria": {"finite": False},
            "numbers": {
                "reason": f"non-finite loss or gradient norm at {len(bad)} step(s), first at step {bad[0]}"
            },
        }
    for name, curve in (("reference", ref), ("band_a", band_a), ("band_b", band_b)):
        bad = _non_finite(curve)
        if bad:
            return {
                "status": "NO RESULT",
                "criteria": {},
                "numbers": {"reason": f"non-finite loss or gradient norm in the {name} run at step {bad[0]}"},
            }
    steps = _common(ref, band_a, band_b, cand)
    if any(_complete(c) != _complete(cand) for c in (ref, band_a, band_b)):
        return {
            "status": "NO RESULT",
            "criteria": {},
            "numbers": {"reason": "the candidate's step set differs from the reference's or the band runs'"},
        }
    if len(steps) < 2 or steps[0] != 1:
        return {"status": "NO RESULT", "criteria": {}, "numbers": {"reason": f"common steps {len(steps)}"}}
    gn = {s: _rel(cand[s]["grad_norm"], ref[s]["grad_norm"]) for s in steps}
    ls = {s: _rel(cand[s]["loss"], ref[s]["loss"]) for s in steps}
    bd = band(band_a, band_b, steps)
    k = [s for s in steps if s <= first_k]
    bk = statistics.median(_rel(band_b[s]["grad_norm"], band_a[s]["grad_norm"]) for s in k)
    first_lim = band_factor * max(floor, bk)
    first_med = statistics.median(gn[s] for s in k)
    cs = _stats(list(gn.values()))
    wins = []
    for lo in range(steps[0], steps[-1] + 1, window):
        w = [s for s in steps if lo <= s < lo + window]
        if len(w) == window:
            wins.append(
                _rel(statistics.mean(cand[s]["loss"] for s in w), statistics.mean(ref[s]["loss"] for s in w))
            )
    if not wins:  # no full window: the windowed loss cannot be judged, which is not a FAIL
        return {
            "status": "NO RESULT",
            "criteria": {},
            "numbers": {"reason": f"{len(steps)} common steps, fewer than one window of {window}"},
        }
    crit = {
        "loss1": ls[1] <= loss1_tol,
        "gn_first": first_med <= first_lim,
        "gn_band": all(cs[q] <= band_factor * max(floor, bd[q]) for q in ("median", "p95", "max")),
        "loss_step": max(ls.values()) <= loss_step_tol,
        "loss_win": max(wins) <= loss_win_tol,
    }
    nums = {
        "steps": len(steps),
        "loss1_rel": ls[1],
        "gn1_rel": gn[1],
        "gn_first_median": first_med,
        "gn_first_limit": first_lim,
        "gn_band_ref": bd,
        "gn_cand": cs,
        "loss_step_max": max(ls.values()),
        "loss_window_rel": wins,
    }
    return {"status": "PASS" if all(crit.values()) else "FAIL", "criteria": crit, "numbers": nums}


def _at_least_one(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return value


def _positive(text):
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError("must be > 0")
    return value


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--band-a", required=True)
    ap.add_argument("--band-b", required=True)
    ap.add_argument("--ref", help="run the candidates are compared with (default: --band-a)")
    ap.add_argument("--cand", action="append", required=True, metavar="NAME=RUN")
    ap.add_argument("--first-k", type=_at_least_one, default=5)
    ap.add_argument("--band-factor", type=_positive, default=1.5)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    try:
        ba, bb = parse_log(a.band_a), parse_log(a.band_b)
        ref = parse_log(a.ref) if a.ref else ba
        cands = {}
        for c in a.cand:
            name, _, path = c.partition("=")
            cands[name] = parse_log(path)
    except (OSError, ValueError) as e:
        print(f"bad input: {e}", file=sys.stderr)
        return 3
    res = {n: judge(ref, ba, bb, c, first_k=a.first_k, band_factor=a.band_factor) for n, c in cands.items()}
    if a.json:
        print(json.dumps(res, indent=1, default=float))
    else:
        for n, r in res.items():
            print(
                f"{n}: {r['status']}  "
                + " ".join(f"{k}={'ok' if v else 'FAIL'}" for k, v in r["criteria"].items())
            )
            if not r["criteria"]:
                print(f"   {r['numbers'].get('reason', '')}")
            elif "gn1_rel" not in r["numbers"]:
                print(f"   {r['numbers'].get('reason', '')}")
            else:
                m = r["numbers"]
                print(
                    f"   gn1 {m['gn1_rel']:.2e} first-{a.first_k} median {m['gn_first_median']:.2e} (limit {m['gn_first_limit']:.2e}); "
                    f"gn med/p95/max cand {m['gn_cand']['median']:.2e}/{m['gn_cand']['p95']:.2e}/{m['gn_cand']['max']:.2e} "
                    f"band {m['gn_band_ref']['median']:.2e}/{m['gn_band_ref']['p95']:.2e}/{m['gn_band_ref']['max']:.2e}; "
                    f"loss1 {m['loss1_rel']:.1e} step max {m['loss_step_max']:.1e} windows {[f'{w:.1e}' for w in m['loss_window_rel']]}"
                )
    if any(r["status"] == "FAIL" for r in res.values()):
        return 1
    return 2 if any(r["status"] == "NO RESULT" for r in res.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
