###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Golden-value regression helpers of the diffusers path (``test_golden_gpu.py``): per-step ``loss`` and ``grad_norm`` of
a short training run, stored as JSON next to the tests and compared on every run.

Standard library only (no torch, no pytest), so the compare / write logic is unit-tested on CPU.

* A golden file is ``golden/<case>_gfx950.json`` (only a gfx950 value exists). It holds the per-step values and a
  header (case, config, seed, the attention backend the config pins, torch / ROCm / Primus-Turbo / triton /
  diffusers / transformers / aiter versions, GPU architecture string). The header is for the reviewer: the values decide pass or fail, and a mismatch message prints
  both headers, so "the image moved" can be told from "the code changed".
* The tolerance is fixed when the golden is made, from ``REPEATS`` fresh-process repeats of the case
  (:func:`regenerate`): all repeats bit-equal -> ``exact`` (compared with ``==``); otherwise ``band`` with a per-step,
  per-metric relative tolerance of 2 x the relative spread of the repeats, at least ``FLOOR_RTOL`` and at most
  ``CAP_RTOL`` (the 2e-2 of the smoke tests' resume check). A case that needs more is :class:`NotGoldenable`.
* Regeneration is ``pytest <e2e dir> -m gpu --update-golden`` (a pytest option, see ``../conftest.py``), in the CI
  image with the CI step's environment (``HSA_NO_SCRATCH_RECLAIM=1 TORCH_DISABLE_NATIVE_JIT=1`` exported): the values
  depend on the torch / ROCm / kernel stack, so a golden made on another image fails the first CI run. Commit the
  JSON; its diff is the review artifact.
* The trace has ``loss`` on every step and ``grad_norm`` when the loop reports it (the sync-free loop does, one step late):
  a trace without ``grad_norm`` has a golden of ``loss`` only (the golden file holds the metrics its trace had).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"
ARCH = "gfx950"
SCHEMA = 1
#: fresh-process repeats a golden is made from
REPEATS = 5
#: the tolerance of a band: at least this, at most the 2e-2 of the resume check in test_smoke_gpu.py
FLOOR_RTOL = 1e-6
CAP_RTOL = 2e-2
METRICS = ("loss", "grad_norm")
STEPS = 20
#: header keys that describe how the golden was made, not the stack: never compared with the current run
INFO_KEYS = ("repeats",)

#: ``{step: {metric: value}}``
Trace = Dict[int, Dict[str, float]]

_E2E = "tests/integration_tests/backends/diffusion/diffusers/e2e"


@dataclass(frozen=True)
class Case:
    """One golden case. ``kind`` is a smoke kind (``flux`` / ``wan`` / ``qwen_image``: the tiny random-init models of
    ``examples/diffusion/configs/smoke``) or ``config`` (a YAML run as it is)."""

    id: str  #: file stem of the golden and the pytest id
    label: str  #: short name in reports (``G1`` ... ``G6``)
    kind: str
    config: str  #: repo-relative path of the YAML the case runs
    gpus: int
    covers: str


CASES: Dict[str, Case] = {
    c.id: c
    for c in (
        Case(
            "g1_flux_tiny",
            "G1",
            "flux",
            "examples/diffusion/configs/smoke/tiny_flux_diffusers-smoke.yaml",
            1,
            "Flux default path: loss, backward, gradient norm, AdamW update",
        ),
        Case(
            "g2_wan_tiny",
            "G2",
            "wan",
            "examples/diffusion/configs/smoke/tiny_wan_diffusers-smoke.yaml",
            1,
            "Wan path",
        ),
        Case(
            "g3_qwen_image_tiny",
            "G3",
            "qwen_image",
            "examples/diffusion/configs/smoke/tiny_qwen_image_diffusers-smoke.yaml",
            1,
            "Qwen-Image path",
        ),
        Case(
            "g4_flux_mx6_reduced",
            "G4",
            "config",
            f"{_E2E}/golden/golden_flux_mx6_reduced.yaml",
            1,
            "Turbo MXFP6 forward / MXFP4 backward linears and the Inductor compile path (reduced Flux at real width)",
        ),
        Case(
            "g5_flux_tiny_fsdp2",
            "G5",
            "flux",
            "examples/diffusion/configs/smoke/tiny_flux_diffusers-smoke.yaml",
            2,
            "FSDP2 over 2 ranks: sharded engine, gradient reduce-scatter, global gradient norm",
        ),
        Case(
            "g6_flux_tiny_accum_warmup",
            "G6",
            "config",
            f"{_E2E}/golden/golden_flux_tiny_accum_warmup.yaml",
            1,
            "Gradient accumulation (2 micro-batches), a linear learning-rate warm-up and weight decay on the default path",
        ),
    )
}


class GoldenError(Exception):
    """A golden file that cannot be used (missing, malformed)."""


class GoldenMissing(GoldenError):
    """No golden file for the case: the message says how to make it."""


class NotGoldenable(GoldenError):
    """The repeats of a case spread wider than ``CAP_RTOL``: no stable golden can be made from them."""


# ----------------------------------------------------------------------------------------------- files


def golden_path(case: str, directory: Optional[Path] = None) -> Path:
    return Path(directory if directory is not None else GOLDEN_DIR) / f"{case}_{ARCH}.json"


#: Cases whose golden file is not committed yet. The GPU test marks them ``weekly``, so the slim CI tier skips them instead
#: of failing on the missing file; the full tier still runs them and fails with the regeneration command. Recording the file
#: (``--update-golden`` in the CI image, see ``regenerate_command``) takes the case out of this set.
UNRECORDED = frozenset({"g4_flux_mx6_reduced"})

#: What the CI step exports before it runs the tests: the regeneration needs the same environment.
CI_ENV = "HSA_NO_SCRATCH_RECLAIM=1 TORCH_DISABLE_NATIVE_JIT=1"


def regenerate_command(case: str) -> str:
    return f"{CI_ENV} pytest {_E2E}/test_golden_gpu.py -m gpu --update-golden -k {case}"


def _fnum(x: Any, what: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise GoldenError(f"{what}: {x!r} is not a number")
    return float(x)


def _metrics_of(trace: Mapping[int, Mapping[str, float]]) -> "tuple[str, ...]":
    """The metrics a trace holds (read from its first step), in ``METRICS`` order."""
    first = trace[min(trace)] if trace else {}
    return tuple(m for m in METRICS if m in first)


@dataclass
class Golden:
    case: str
    mode: str  #: "exact" | "band"
    header: Dict[str, Any]
    steps: Trace
    #: band only: ``{step: {metric: relative tolerance}}``
    rtol: Dict[int, Dict[str, float]]

    @property
    def metrics(self) -> "tuple[str, ...]":
        """The metrics this golden holds: ``loss``, and ``grad_norm`` when its trace had it."""
        return _metrics_of(self.steps)

    def tolerance(self, step: int, metric: str) -> float:
        return 0.0 if self.mode == "exact" else self.rtol[step][metric]


def dumps(golden: Golden) -> str:
    """The file text: one line per step, floats as Python ``repr`` (exact, readable in a diff)."""
    lines = [
        "{",
        f'  "schema": {SCHEMA},',
        f'  "case": {json.dumps(golden.case)},',
        f'  "mode": "{golden.mode}",',
    ]
    lines.append('  "header": {')
    items = [f"    {json.dumps(k)}: {json.dumps(v)}" for k, v in golden.header.items()]
    lines.append(",\n".join(items))
    lines.append("  },")
    lines.append('  "steps": {')
    rows = []
    for step in sorted(golden.steps):
        row = {m: golden.steps[step][m] for m in golden.metrics}
        if golden.mode == "band":
            row.update({f"{m}_rtol": golden.rtol[step][m] for m in golden.metrics})
        rows.append(f'    "{step}": {json.dumps(row)}')
    lines.append(",\n".join(rows))
    lines += ["  }", "}"]
    return "\n".join(lines) + "\n"


def loads(text: str, source: str = "<string>") -> Golden:
    try:
        doc = json.loads(text)
        if doc["schema"] != SCHEMA:
            raise GoldenError(f"{source}: schema {doc['schema']!r}, this code reads {SCHEMA}")
        mode = doc["mode"]
        if mode not in ("exact", "band"):
            raise GoldenError(f"{source}: mode {mode!r} is neither exact nor band")
        steps: Trace = {}
        rtol: Dict[int, Dict[str, float]] = {}
        for key, row in doc["steps"].items():
            step = int(key)
            held = [m for m in METRICS if m in row]
            if "loss" not in held or (steps and held != list(_metrics_of(steps))):
                raise GoldenError(
                    f"{source} step {step}: has {held}, expected loss on every step and one metric set"
                )
            steps[step] = {m: _fnum(row[m], f"{source} step {step} {m}") for m in held}
            if mode == "band":
                rtol[step] = {m: _fnum(row[f"{m}_rtol"], f"{source} step {step} {m}_rtol") for m in held}
        if not steps:
            raise GoldenError(f"{source}: no steps")
        return Golden(doc["case"], mode, dict(doc["header"]), steps, rtol)
    except GoldenError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise GoldenError(f"{source}: malformed golden file ({type(exc).__name__}: {exc})") from exc


def load_golden(case: str, directory: Optional[Path] = None) -> Golden:
    """The golden of ``case``; :class:`GoldenMissing` (with the regeneration command) when there is none."""
    path = golden_path(case, directory)
    if not path.is_file():
        raise GoldenMissing(
            f"no golden file for {case}: {path} does not exist. Make it in the CI image, with the CI step's "
            f"environment, using `{regenerate_command(case)}` (fresh-process repeats, then commit the JSON)"
        )
    return loads(path.read_text(), str(path))


def write_golden(golden: Golden, directory: Optional[Path] = None) -> Path:
    path = golden_path(golden.case, directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps(golden))
    return path


# ----------------------------------------------------------------------------------------------- traces


def trace_from_metrics(metrics: Mapping[int, Mapping[str, float]], steps: int = STEPS) -> Trace:
    """The golden trace of a run's ``{step: metrics}``: steps 1..``steps``, ``loss`` on every step, finite. ``grad_norm``
    is kept when the first step has it and must then be on every step (the sync-free loop reports it, one step late); a
    trace without it is ``loss`` only."""
    if sorted(metrics) != list(range(1, steps + 1)):
        raise ValueError(f"expected steps 1..{steps}, got {sorted(metrics)}")
    held = _metrics_of(metrics)
    if "loss" not in held:
        raise ValueError("step 1 has no loss")
    trace: Trace = {}
    for step in sorted(metrics):
        missing = [m for m in held if m not in metrics[step]]
        if missing:
            raise ValueError(f"step {step} has no {missing}, which step 1 has")
        trace[step] = {m: float(metrics[step][m]) for m in held}
        bad = [m for m in held if not math.isfinite(trace[step][m])]
        if bad:
            raise ValueError(f"step {step}: non-finite {bad}: {trace[step]}")
    return trace


def dump_trace(trace: Trace) -> str:
    """A trace as JSON text (the worker's output file)."""
    return json.dumps({str(s): trace[s] for s in sorted(trace)}, indent=1) + "\n"


def load_trace(text: str) -> Trace:
    return {int(s): {m: float(v[m]) for m in METRICS if m in v} for s, v in json.loads(text).items()}


# ----------------------------------------------------------------------------------------------- tolerance


def decide(case: str, header: Mapping[str, Any], repeats: Sequence[Trace]) -> Golden:
    """The golden of ``case`` from fresh-process repeats: ``exact`` when all are bit-equal, else a ``band``.

    Band value of a step and metric: the median of the repeats; tolerance: 2 x (max - min) / |median|, at least
    ``FLOOR_RTOL``. A step and metric needing more than ``CAP_RTOL`` makes the case :class:`NotGoldenable`.
    """
    if len(repeats) < 2:
        raise ValueError(f"a golden needs at least 2 repeats, got {len(repeats)}")
    steps = sorted(repeats[0])
    for i, r in enumerate(repeats):
        if sorted(r) != steps:
            raise ValueError(f"repeat {i} has steps {sorted(r)}, repeat 0 has {steps}")
    metrics = _metrics_of(repeats[0])
    for i, r in enumerate(repeats):
        if _metrics_of(r) != metrics:
            raise ValueError(f"repeat {i} has metrics {list(_metrics_of(r))}, repeat 0 has {list(metrics)}")
    if all(r[s][m] == repeats[0][s][m] for r in repeats for s in steps for m in metrics):
        return Golden(case, "exact", dict(header), {s: dict(repeats[0][s]) for s in steps}, {})
    values: Trace = {}
    rtol: Dict[int, Dict[str, float]] = {}
    too_wide: List[str] = []
    for s in steps:
        values[s], rtol[s] = {}, {}
        for m in metrics:
            xs = sorted(r[s][m] for r in repeats)
            median = xs[len(xs) // 2] if len(xs) % 2 else 0.5 * (xs[len(xs) // 2 - 1] + xs[len(xs) // 2])
            spread = xs[-1] - xs[0]
            need = 0.0 if spread == 0 else (spread / abs(median) if median != 0 else math.inf)
            tol = max(FLOOR_RTOL, 2 * need)
            if tol > CAP_RTOL:
                too_wide.append(f"step {s} {m}: spread {need:.3g} -> rtol {tol:.3g}")
            values[s][m], rtol[s][m] = median, tol
    if too_wide:
        raise NotGoldenable(
            f"{case} is not golden-able: {len(too_wide)} step/metric values need a tolerance above the cap "
            f"{CAP_RTOL:g} ({len(repeats)} repeats): "
            + "; ".join(too_wide[:5])
            + (" ..." if len(too_wide) > 5 else "")
        )
    return Golden(case, "band", dict(header), values, rtol)


def regenerate(
    case: str,
    header: Mapping[str, Any],
    run_once: Callable[[int], Trace],
    repeats: int = REPEATS,
    directory: Optional[Path] = None,
) -> "tuple[Path, Golden]":
    """Make ``repeats`` runs of the case with ``run_once(i)`` (each in a fresh process: the caller's job), decide
    exact or band, and write the golden. Raises :class:`NotGoldenable` (nothing is written)."""
    traces = [run_once(i) for i in range(repeats)]
    golden = decide(case, {**header, "repeats": repeats}, traces)
    return write_golden(golden, directory), golden


# ----------------------------------------------------------------------------------------------- devices


def pin_device(env: Mapping[str, str], index: int, count: int) -> Dict[str, str]:
    """The visibility variables that pin a one-GPU worker to the ``index``-th of the ``count`` devices the caller sees,
    so the repeats of a golden run on different devices (an exact golden is then exact across devices). A variable the
    caller already sets keeps its own list and is narrowed to one entry; with none set, ``HIP_VISIBLE_DEVICES`` is the
    position in the caller's view."""
    out: Dict[str, str] = {}
    for name in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        ids = [x for x in env.get(name, "").split(",") if x]
        if ids:
            out[name] = ids[index % len(ids)]
    if not out:
        out["HIP_VISIBLE_DEVICES"] = str(index % max(1, count))
    return out


# ----------------------------------------------------------------------------------------------- comparison


@dataclass(frozen=True)
class Mismatch:
    step: int
    metric: str  #: "" for a step-set difference
    got: float
    want: float
    rtol: float
    note: str = ""

    def line(self) -> str:
        if self.note:
            return self.note
        rel = abs(self.got - self.want) / abs(self.want) if self.want else math.inf
        bound = "exact" if self.rtol == 0 else f"rtol {self.rtol:.3g}"
        return f"step {self.step} {self.metric}: got {self.got!r}, golden {self.want!r} (rel diff {rel:.3g}, allowed {bound})"


def compare(trace: Trace, golden: Golden) -> List[Mismatch]:
    """The values of ``trace`` outside the golden's tolerance (exact ``==``, or ``|got - want| <= rtol x |want|``);
    empty when the run matches."""
    out: List[Mismatch] = []
    got_steps, want_steps = set(trace), set(golden.steps)
    if got_steps != want_steps:
        miss, extra = sorted(want_steps - got_steps), sorted(got_steps - want_steps)
        out.append(
            Mismatch(0, "", math.nan, math.nan, 0.0, f"steps differ: missing {miss}, unexpected {extra}")
        )
    for step in sorted(got_steps & want_steps):
        for m in golden.metrics:
            if m not in trace[step]:
                out.append(
                    Mismatch(
                        step, m, math.nan, golden.steps[step][m], 0.0, f"step {step}: the run has no {m}"
                    )
                )
                continue
            got, want, tol = trace[step][m], golden.steps[step][m], golden.tolerance(step, m)
            if golden.mode == "exact":
                ok = got == want
            else:
                ok = math.isfinite(got) and abs(got - want) <= tol * abs(want)
            if not ok:
                out.append(Mismatch(step, m, got, want, tol))
    return out


def metric_summary(mismatches: Sequence[Mismatch], steps: int, metrics: Sequence[str] = METRICS) -> str:
    """One line per run: how many steps of each metric differ, and by what factor of the golden, so a scaling bug
    (every step off by the same ratio) reads differently from numerics drift (a few steps, ratios near 1)."""
    parts = []
    for metric in metrics:
        bad = [m for m in mismatches if m.metric == metric]
        if not bad:
            parts.append(f"{metric} 0/{steps} differ")
            continue
        ratios = [m.got / m.want for m in bad if m.want and math.isfinite(m.got)]
        if ratios:
            lo, hi = min(ratios), max(ratios)
            factor = f"got/golden {lo:.4g}" if lo == hi else f"got/golden {lo:.4g} .. {hi:.4g}"
            parts.append(f"{metric} {len(bad)}/{steps} differ ({factor})")
        else:
            parts.append(f"{metric} {len(bad)}/{steps} differ")
    return "; ".join(parts)


def header_diff(got: Mapping[str, Any], want: Mapping[str, Any]) -> List[str]:
    """Both headers key by key, a ``!=`` mark where they differ (the keys of either)."""
    keys = [k for k in list(want) + [k for k in got if k not in want] if k not in INFO_KEYS]
    lines = []
    for k in keys:
        a, b = got.get(k, "-"), want.get(k, "-")
        lines.append(f"  {'  ' if a == b else '!='} {k}: now {a!r}, golden {b!r}")
    return lines


def failure_message(
    case: str, golden: Golden, mismatches: Sequence[Mismatch], header_now: Mapping[str, Any], shown: int = 8
) -> str:
    """What a failing comparison prints: the mismatches, both headers, and the two ways out."""
    head = [
        f"{case}: {len(mismatches)} value(s) outside the golden ({golden.mode} mode, "
        f"{len(golden.steps)} steps x {len(golden.metrics)} metrics):",
        f"  per metric: {metric_summary(mismatches, len(golden.steps), golden.metrics)}",
    ]
    head += [f"  {m.line()}" for m in mismatches[:shown]]
    if len(mismatches) > shown:
        head.append(f"  ... and {len(mismatches) - shown} more")
    head.append(
        "headers (!= marks what differs: the image or a pin moved when versions differ, else the code did):"
    )
    head += header_diff(header_now, golden.header)
    head.append(
        "the values decide, not the header. If the change is intended (an image move, a kernel / recipe / optimizer "
        f"change), regenerate in the CI image, with the CI step's environment, using `{regenerate_command(case)}` "
        "and commit the new JSON in the same change."
    )
    return "\n".join(head)


def _package_version(*names: str) -> str:
    """The installed version of the first of ``names`` found (read from the package metadata: nothing is imported)."""
    from importlib import metadata

    for name in names:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return "unavailable"


def environment_header() -> Dict[str, Any]:
    """Versions of the stack the run used (best effort: a missing package reads ``unavailable``)."""
    h: Dict[str, Any] = {}
    try:
        import torch

        h["torch"] = torch.__version__
        h["rocm"] = getattr(torch.version, "hip", None) or "none"
        h["gcn_arch"] = (
            torch.cuda.get_device_properties(0).gcnArchName if torch.cuda.is_available() else "no device"
        )
    except Exception:  # noqa: BLE001
        h.update(torch="unavailable", rocm="unavailable", gcn_arch="unavailable")
    try:
        import primus_turbo

        h["primus_turbo"] = getattr(primus_turbo, "__version__", "unknown")
        h["primus_turbo_commit"] = getattr(primus_turbo, "__git_commit__", "unknown")
    except Exception:  # noqa: BLE001
        h.update(primus_turbo="unavailable", primus_turbo_commit="unavailable")
    try:
        import triton

        h["triton"] = triton.__version__
    except Exception:  # noqa: BLE001
        h["triton"] = "unavailable"
    # the model code and kernels of a run come from these: a pin bump shows up here, not only as "the code changed"
    h["diffusers"] = _package_version("diffusers")
    h["transformers"] = _package_version("transformers")
    h["aiter"] = _package_version("amd-aiter", "aiter")
    return h


def attention_backend(params: Mapping[str, Any]) -> str:
    """The attention backend a case's config pins (``primus_diffusion_attention.backend``), ``unset`` when it does
    not: the backend then follows the code default and the machine, and a change of the default moves the values.
    """
    return str((params.get("primus_diffusion_attention") or {}).get("backend", "unset"))


def case_header(case: Case, seed: int, steps: int = STEPS, attention: str = "unset") -> Dict[str, Any]:
    """Case part (config, seed, steps, GPUs, attention backend) then the stack part of :func:`environment_header`."""
    return {
        "case": case.id,
        "config": case.config,
        "seed": seed,
        "steps": steps,
        "gpus": case.gpus,
        "attention_backend": attention,
        **environment_header(),
    }
