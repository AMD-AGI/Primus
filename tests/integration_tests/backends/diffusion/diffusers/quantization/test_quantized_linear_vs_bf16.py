###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Checks the FP8 / MXFP8 / MXFP4 linear swaps, against BF16, on one GPU.

Each case runs in a fresh process (``gate_worker.py``): a Primus-Turbo kernel fault (``hipErrorIllegalAddress``)
kills the CUDA context of that process only, fails that case, and cannot poison the others. This file holds the
tolerances and asserts on the numbers the worker prints.

Each model is built twice from the same seed: a BF16 reference (fp32 master weights under bf16
autocast, the production configuration) and a copy swapped to Primus-Turbo linears by the real hook
path. The gate then checks

* forward: cosine similarity and relative error of the prediction,
* backward: cosine of the input gradient and of the weight gradients of the swapped linears,
* training: a fixed-seed run through ``DiffusersEngine`` whose loss tracks BF16 step by step.

Tolerances (``FP8_TOL``, ``FP4_TOL``) sit a factor of 2 to 10 beyond the error measured on gfx950 and well inside
what a broken swap (wrong scale, wrong layout, lost gradient) produces. A mode Turbo cannot run on this GPU
or shape is skipped with the reason, never passed.

Models: ``tiny-wan`` and ``tiny-qwen`` are the shared fixtures (dims 16..64: FP8 and MXFP8 eligible, not
MXFP4, whose GEMMs need 256-aligned features). ``gate-wan`` is the same TinyWan class at width 256 so MXFP4
has linears to swap; its 5-token text context also exercises the zero padding of the weight gradient.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("diffusers")

from ..hardware import hardware_skip  # noqa: E402
from .gate_worker import MODELS, MODES, SKIP_EXIT  # noqa: E402

pytestmark = [pytest.mark.gpu, pytest.mark.gfx950]

ROOT = Path(__file__).resolve().parents[6]
WORKER = Path(__file__).with_name("gate_worker.py")
TIMEOUT_S = 900

#: per mode: min forward cosine, max forward relative error, min input-grad cosine, min weight-grad cosine
#: (all swapped linears together), max relative loss gap of the training run (mean over the last 10 steps)
FP8_TOL = dict(
    fwd_cos=0.995, fwd_rel=0.1, dx_cos=0.99, dw_cos=0.98, loss_gap=0.01
)  # measured: 0.9989, 0.047, 0.998, 0.997, 0.0009
FP4_TOL = dict(
    fwd_cos=0.99, fwd_rel=0.1, dx_cos=0.99, dw_cos=0.9, loss_gap=0.02
)  # measured: 0.9996, 0.027, 0.9996, 0.976, 0.0023
TOL = {m: (FP4_TOL if m.startswith("mxfp4") else FP8_TOL) for m in MODES}

#: (mode, model) pairs the installed Primus-Turbo cannot run, found while building this gate (none today).
TURBO_FAULTS: dict = {}


def _run_worker(mode, model_name, opts):
    """A fresh interpreter (spawn, not fork) per case; options travel as JSON argv. Returns (code, stdout, stderr)."""
    cmd = [sys.executable, str(WORKER), mode, model_name, json.dumps(opts)]
    env = dict(os.environ, PYTHONPATH=f"{ROOT}:{os.environ.get('PYTHONPATH', '')}")
    try:
        proc = subprocess.run(
            cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=TIMEOUT_S, start_new_session=True
        )
    except subprocess.TimeoutExpired as exc:
        pytest.fail(f"{mode}/{model_name}: worker timed out after {TIMEOUT_S}s\n{(exc.stderr or '')[-2000:]}")
    return proc.returncode, proc.stdout, proc.stderr


@pytest.mark.parametrize("model_name", list(MODELS))
@pytest.mark.parametrize("mode", list(MODES))
def test_quantized_linear_vs_bf16(mode, model_name):
    opts, models = MODES[mode]
    if model_name not in models:
        pytest.skip(f"{mode} is gated on {models}: {model_name} has no 256-aligned linears")
    if (mode, model_name) in TURBO_FAULTS:
        pytest.skip(f"known Primus-Turbo fault: {TURBO_FAULTS[(mode, model_name)]}")
    tol = TOL[mode]
    code, out, err = _run_worker(mode, model_name, opts)
    skips = [ln for ln in out.splitlines() if ln.startswith("GATE_SKIP")]
    if code == SKIP_EXIT and skips:  # the capability probe: this Turbo / GPU cannot run the mode at all
        hardware_skip(skips[0][len("GATE_SKIP ") :])  # --require-gpu: a failure (see conftest docstring)
    tail = "\n".join(ln for ln in err.splitlines() if "deprecated" not in ln.lower())[-3000:]
    assert code == 0, f"{mode}/{model_name}: worker exit code {code}\n{tail}"
    lines = [ln for ln in out.splitlines() if ln.startswith("GATE ")]
    assert len(lines) == 1, f"{mode}/{model_name}: no GATE line in the worker output\n{out[-1500:]}\n{tail}"
    print(lines[0], flush=True)  # the measured numbers (pytest -rP)
    m = json.loads(lines[0][len("GATE ") :])
    assert m["swapped"] > 0
    assert m["fwd_cos"] >= tol["fwd_cos"] and m["fwd_rel"] <= tol["fwd_rel"], (m["fwd_cos"], m["fwd_rel"])
    assert m["dx_cos"] >= tol["dx_cos"], m["dx_cos"]
    assert m["dw_cos"] >= tol["dw_cos"], m["dw_cos"]
    assert m["loss_gap_last10"] <= tol["loss_gap"], m
