###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The Wan lockstep trajectory on a GPU in bf16 autocast (tiny random Wan, 20 steps): H (the real trainer path) against
the native variant on identical inputs. The native model needs CUDA autocast, so the bf16 case cannot run on CPU."""

import json
import os

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from diffusion_parity import wan_trajectory as wt  # noqa: E402
from diffusion_parity.tests.wan_traj_helpers import make_tiny_run  # noqa: E402

from tests.integration_tests.backends.diffusion.diffusers.hardware import (  # noqa: E402
    require_gpus,
)

pytestmark = pytest.mark.gpu

STEPS = 20


def _rows(out, kind):
    with open(os.path.join(str(out), "metrics.jsonl")) as fh:
        return [r for r in map(json.loads, fh) if r.get("kind") == kind]


def _mean_r(rows, a, b):
    la = {r["step"]: r["loss"] for r in rows if r["variant"] == a}
    lb = {r["step"]: r["loss"] for r in rows if r["variant"] == b}
    assert sorted(la) == sorted(lb) == list(range(1, STEPS + 1))
    return sum(abs(la[k] - lb[k]) / lb[k] for k in lb) / len(lb)


def test_tiny_wan_lockstep_hf_vs_native_bf16(tmp_path):
    require_gpus(1)
    weights, data = make_tiny_run(tmp_path / "run")
    variants = "hf,native_sdpa,native_perturbed"  # N (FLASH) and the perturbed-rounding floor variant N~
    out = tmp_path / "out"
    args = wt.parse_args(
        [
            "--weights",
            weights,
            "--data",
            data,
            "--steps",
            str(STEPS),
            "--seed",
            "3",
            "--variants",
            variants,
            "--warmup",
            "10",
            "--out",
            str(out),
        ]
    )
    meta = wt.run(
        args, enforce_h3=False
    )  # H3 is the real-weights gate; a random tiny model is not a forward-parity case
    assert meta["status"] == "ok", meta.get("traceback") or meta["status"]
    assert meta["mismatches"] == 0 and meta["steps_done"] == STEPS
    rows = _rows(out, "step")
    # H1/H2 held at every step (the harness aborts otherwise); the loss agrees within 1%
    assert _mean_r(rows, "hf", "native_sdpa") < 0.01
    assert _mean_r(rows, "native_perturbed", "native_sdpa") < 0.01
    assert all(
        r["lr"] == next(h["lr"] for h in rows if h["variant"] == "hf" and h["step"] == r["step"])
        for r in rows
    )
    assert meta["peak_mem_gb_process"] > 0 and meta["t0"]["native_sdpa"]["output_cosine"] > 0.99
