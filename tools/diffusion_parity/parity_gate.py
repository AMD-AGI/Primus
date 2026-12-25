#!/usr/bin/env python3
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
"""The convergence / performance gate of a migrated diffusion model, run on stored curves (CPU only, standard library).

The parity gate has five criteria per model. This tool decides the curve-based ones, from a **stored reference
curve** and a **candidate curve** of the same format, and prints PASS / FAIL with the numbers:

``loss``    mean relative difference of the per-step loss over all steps <= 1 % (default), and the same for the final
            10 % of the steps (the "no drift" part: a curve that diverges late fails even when the mean is small).
``time``    |median step time (candidate) / (reference) - 1| <= 2 % (default), over the steps after the warm-up skip
            (default 10: step 1 holds the compile / first-touch cost and is never timed). The gate asks for the median of three runs on the same node: build the reference
            and the candidate with ``curves_from_runs.py`` from three run directories (per-step median).
``memory``  |peak memory (candidate) / (reference) - 1| <= 5 % (peak = maximum over all steps, torch allocated GiB).
``blocks``  fp32 block forward/backward relative error <= 1e-4 (``tensor_parity``), read from the candidate's
            ``parity.block_fp32_rel_err`` when present.
``cosine``  full-model bf16 cosine > 0.9999, read from ``parity.full_bf16_cosine`` when present.

A criterion without data on either side is reported ``NOT RUN`` (never PASS); the exit code is 1 when anything FAILs
(or, with ``--strict``, is NOT RUN), 2 when the curves are not comparable (different model, config or hardware, bad
file), 0 otherwise. A length mismatch FAILs the ``steps`` criterion and the others are NOT RUN: a short run is not
silently compared on its prefix.

Curve file (JSON)::

    {"schema_version": 1,
     "metadata": {"model": ..., "config": <config hash>, "commit": ..., "hardware": ..., "label": ..., ...},
     "steps": [{"step": 1, "loss": 1.43, "step_ms": 29252.7, "peak_mem_gib": 202.9}, ...]}

``step_ms`` and ``peak_mem_gib`` may be null (a loss-only curve). ``metadata.model``, ``config`` and ``hardware`` must
be equal in both files (``MetadataMismatch`` otherwise); ``commit`` and the rest may differ (that is the point).

    parity_gate.py --reference ref.json --candidate cand.json [--loss-tol 0.01] [--time-tol 0.02] [--mem-tol 0.05]
                   [--time-skip-steps 10] [--strict] [--json]
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

try:
    from diffusion_parity.finite import worst_max
except ModuleNotFoundError:  # run as a script (``python parity_gate.py``): the module next to this file
    from finite import worst_max

SCHEMA_VERSION = 1
REQUIRED_META = ("model", "config", "commit", "hardware")
COMPARABLE_META = ("model", "config", "hardware")  # must be equal for the curves to be comparable

DEFAULT_LOSS_TOL = 0.01
DEFAULT_TIME_TOL = 0.02
DEFAULT_MEM_TOL = 0.05
DEFAULT_TIME_SKIP = 10
DEFAULT_BLOCK_RTOL = 1e-4
DEFAULT_COSINE_MIN = 0.9999
TAIL_FRACTION = 0.1

PASS, FAIL, NOT_RUN = "PASS", "FAIL", "NOT RUN"


class CurveError(ValueError):
    """The curve file is malformed."""


class MetadataMismatch(CurveError):
    """The reference and candidate describe different models, configs or hardware."""


# ----------------------------------------------------------------------------- the curve format
def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate_curve(curve: Dict[str, Any], where: str = "curve") -> Dict[str, Any]:
    """Check a loaded curve; return it. Steps must be 1..N in order with a finite loss."""
    if not isinstance(curve, dict) or curve.get("schema_version") != SCHEMA_VERSION:
        raise CurveError(f"{where}: schema_version must be {SCHEMA_VERSION}")
    meta = curve.get("metadata")
    if not isinstance(meta, dict):
        raise CurveError(f"{where}: missing metadata")
    missing = [k for k in REQUIRED_META if not meta.get(k)]
    if missing:
        raise CurveError(f"{where}: metadata is missing {missing}")
    steps = curve.get("steps")
    if not isinstance(steps, list) or not steps:
        raise CurveError(f"{where}: no steps")
    for i, rec in enumerate(steps, start=1):
        if not isinstance(rec, dict) or rec.get("step") != i:
            raise CurveError(f"{where}: steps must be 1..N in order (position {i})")
        if not _finite(rec.get("loss")):
            raise CurveError(f"{where}: step {i} has no finite loss")
        for key in ("step_ms", "peak_mem_gib"):
            v = rec.get(key)
            if v is not None and not (_finite(v) and v > 0):
                raise CurveError(f"{where}: step {i} {key}={v!r} must be a positive number or null")
    return curve


def load_curve(path: str, expect: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Read and validate a stored curve. ``expect`` (``{"model": ..., "config": ...}``) is checked against the
    metadata, so a gate wired to a model and config cannot read another model's reference by accident."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            curve = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise CurveError(f"{path}: cannot read ({e})") from e
    validate_curve(curve, path)
    for key, want in (expect or {}).items():
        got = curve["metadata"].get(key)
        if got != want:
            raise MetadataMismatch(f"{path}: metadata {key} is {got!r}, expected {want!r}")
    return curve


def write_curve(path: str, curve: Dict[str, Any]) -> None:
    validate_curve(curve, path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(curve, f, indent=1)
        f.write("\n")


def check_comparable(ref: Dict[str, Any], cand: Dict[str, Any]) -> None:
    diffs = [
        f"{k}: reference {ref['metadata'].get(k)!r} vs candidate {cand['metadata'].get(k)!r}"
        for k in COMPARABLE_META
        if ref["metadata"].get(k) != cand["metadata"].get(k)
    ]
    if diffs:
        raise MetadataMismatch("curves are not comparable: " + "; ".join(diffs))


# ----------------------------------------------------------------------------- the criteria
@dataclass
class Result:
    name: str
    status: str
    detail: str
    value: Optional[float] = None
    limit: Optional[float] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "criterion": self.name,
            "status": self.status,
            "value": self.value,
            "limit": self.limit,
            "detail": self.detail,
        }


def _rel_diffs(ref: Sequence[float], cand: Sequence[float]) -> List[float]:
    return [abs(c - r) / max(abs(r), 1e-12) for r, c in zip(ref, cand)]


def check_steps(ref: Dict[str, Any], cand: Dict[str, Any]) -> Result:
    nr, nc = len(ref["steps"]), len(cand["steps"])
    if nr != nc:
        return Result("steps", FAIL, f"reference has {nr} steps, candidate {nc}", float(nc), float(nr))
    return Result("steps", PASS, f"{nr} steps in both", float(nc), float(nr))


def check_loss(ref: Dict[str, Any], cand: Dict[str, Any], tol: float = DEFAULT_LOSS_TOL) -> Result:
    """Step 1 is compared like any other step: same seed and data give the same first loss (it is not a timing step)."""
    d = _rel_diffs([s["loss"] for s in ref["steps"]], [s["loss"] for s in cand["steps"]])
    mean = sum(d) / len(d)
    tail_n = max(1, int(len(d) * TAIL_FRACTION))
    tail = sum(d[-tail_n:]) / tail_n
    ok = mean <= tol and tail <= tol
    return Result(
        "loss",
        PASS if ok else FAIL,
        f"mean rel diff {mean:.3e} over {len(d)} steps, final {tail_n} steps {tail:.3e}, max {max(d):.3e}, limit {tol:.3e}",
        max(mean, tail),
        tol,
    )


def _column(curve: Dict[str, Any], key: str, skip: int = 0) -> Optional[List[float]]:
    vals = [s.get(key) for s in curve["steps"][skip:]]
    return None if not vals or any(v is None for v in vals) else vals


def check_time(
    ref: Dict[str, Any], cand: Dict[str, Any], tol: float = DEFAULT_TIME_TOL, skip: int = DEFAULT_TIME_SKIP
) -> Result:
    """Median step time over the steps after the first ``skip`` (step 1 is compile / first touch). Needs one timed step
    after the skip; the skip is reduced to leave at least half of a short curve."""
    n = min(len(ref["steps"]), len(cand["steps"]))
    skip = max(1, min(skip, n // 2))
    r, c = _column(ref, "step_ms", skip), _column(cand, "step_ms", skip)
    if r is None or c is None:
        return Result("time", NOT_RUN, "step_ms missing in the reference or the candidate")
    mr, mc = statistics.median(r), statistics.median(c)
    rel = mc / mr - 1.0
    return Result(
        "time",
        PASS if abs(rel) <= tol else FAIL,
        f"median step {mc:.1f} ms vs reference {mr:.1f} ms ({rel:+.2%}), steps {skip + 1}.., limit +-{tol:.1%}",
        rel,
        tol,
    )


def check_memory(ref: Dict[str, Any], cand: Dict[str, Any], tol: float = DEFAULT_MEM_TOL) -> Result:
    r, c = _column(ref, "peak_mem_gib"), _column(cand, "peak_mem_gib")
    if r is None or c is None:
        return Result("memory", NOT_RUN, "peak_mem_gib missing in the reference or the candidate")
    pr, pc = max(r), max(c)
    rel = pc / pr - 1.0
    return Result(
        "memory",
        PASS if abs(rel) <= tol else FAIL,
        f"peak {pc:.2f} GiB vs reference {pr:.2f} GiB ({rel:+.2%}), limit +-{tol:.0%}",
        rel,
        tol,
    )


def tensor_parity(ref: Any, cand: Any) -> Dict[str, float]:
    """Relative error (max |c - r| / max |r|) and cosine of two tensors or flat sequences (torch tensors accepted).

    The caller stores the numbers in the candidate's ``metadata.parity`` as ``block_fp32_rel_err`` (fp32 block
    forward/backward) and ``full_bf16_cosine`` (bf16 full model)."""
    r = ref.detach().double().flatten().tolist() if hasattr(ref, "detach") else [float(x) for x in ref]
    c = cand.detach().double().flatten().tolist() if hasattr(cand, "detach") else [float(x) for x in cand]
    if len(r) != len(c) or not r:
        raise ValueError(f"tensor sizes differ: {len(r)} vs {len(c)}")
    # worst_max: a nan element is the result (``max`` over a generator would skip it), and the gate then fails it
    scale = worst_max(*(abs(x) for x in r)) or 1.0
    rel = worst_max(*(abs(a - b) for a, b in zip(r, c))) / scale
    nr, nc = math.sqrt(sum(x * x for x in r)), math.sqrt(sum(x * x for x in c))
    cos = sum(a * b for a, b in zip(r, c)) / (nr * nc) if nr and nc else 0.0
    return {"rel_err": rel, "cosine": cos}


def check_parity_fields(cand: Dict[str, Any]) -> List[Result]:
    p = cand["metadata"].get("parity") or {}
    out = []
    rel = p.get("block_fp32_rel_err")
    out.append(
        Result("blocks", NOT_RUN, "no parity.block_fp32_rel_err in the candidate metadata")
        if rel is None
        else Result(
            "blocks",
            PASS if rel <= DEFAULT_BLOCK_RTOL else FAIL,
            f"fp32 block rel err {rel:.3e}, limit {DEFAULT_BLOCK_RTOL:.0e}",
            rel,
            DEFAULT_BLOCK_RTOL,
        )
    )
    cos = p.get("full_bf16_cosine")
    out.append(
        Result("cosine", NOT_RUN, "no parity.full_bf16_cosine in the candidate metadata")
        if cos is None
        else Result(
            "cosine",
            PASS if cos > DEFAULT_COSINE_MIN else FAIL,
            f"bf16 full-model cosine {cos:.6f}, need > {DEFAULT_COSINE_MIN}",
            cos,
            DEFAULT_COSINE_MIN,
        )
    )
    return out


def run_gate(
    ref: Dict[str, Any],
    cand: Dict[str, Any],
    loss_tol: float = DEFAULT_LOSS_TOL,
    time_tol: float = DEFAULT_TIME_TOL,
    mem_tol: float = DEFAULT_MEM_TOL,
    time_skip: int = DEFAULT_TIME_SKIP,
) -> List[Result]:
    check_comparable(ref, cand)
    steps = check_steps(ref, cand)
    if steps.status == FAIL:
        skipped = [
            Result(n, NOT_RUN, "step counts differ; not compared on a prefix")
            for n in ("loss", "time", "memory")
        ]
        return [steps, *skipped, *check_parity_fields(cand)]
    return [
        steps,
        check_loss(ref, cand, loss_tol),
        check_time(ref, cand, time_tol, time_skip),
        check_memory(ref, cand, mem_tol),
        *check_parity_fields(cand),
    ]


def overall(results: Sequence[Result], strict: bool = False) -> str:
    if any(r.status == FAIL for r in results):
        return FAIL
    if strict and any(r.status == NOT_RUN for r in results):
        return FAIL
    return PASS


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--reference", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--loss-tol", type=float, default=DEFAULT_LOSS_TOL)
    ap.add_argument("--time-tol", type=float, default=DEFAULT_TIME_TOL, help="0.01 for MLPerf Flux")
    ap.add_argument("--mem-tol", type=float, default=DEFAULT_MEM_TOL)
    ap.add_argument("--time-skip-steps", type=int, default=DEFAULT_TIME_SKIP)
    ap.add_argument("--strict", action="store_true", help="a NOT RUN criterion fails the gate")
    ap.add_argument("--json", action="store_true", help="print the results as JSON")
    a = ap.parse_args(argv)
    try:
        ref, cand = load_curve(a.reference), load_curve(a.candidate)
        results = run_gate(ref, cand, a.loss_tol, a.time_tol, a.mem_tol, a.time_skip_steps)
    except CurveError as e:
        print(f"NOT COMPARABLE: {e}", file=sys.stderr)
        return 2
    verdict = overall(results, a.strict)
    if a.json:
        print(json.dumps({"verdict": verdict, "results": [r.as_dict() for r in results]}, indent=1))
    else:
        rm, cm = ref["metadata"], cand["metadata"]
        print(f"reference: {rm['model']} {rm.get('label', '')} commit {rm['commit']}")
        print(f"candidate: {cm['model']} {cm.get('label', '')} commit {cm['commit']}")
        for r in results:
            print(f"  {r.status:8s} {r.name:8s} {r.detail}")
        print(f"GATE {verdict}")
    return 0 if verdict == PASS else 1


if __name__ == "__main__":
    sys.exit(main())
