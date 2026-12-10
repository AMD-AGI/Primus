###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Mesh and wrapping on GPUs: FSDP2 / HSDP / DP x CP through the engine equal the single-device run.

Each case launches ``dist_worker.py`` under torchrun on N GPUs. The worker trains a few steps and compares
the loss and every weight with a plain single-device reference that sees the same samples (so a missing
gradient reduction, a wrong divide factor or an unsummed CP partial gradient fails it).
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from ..hardware import require_gpus  # noqa: E402

ROOT = Path(__file__).resolve().parents[6]
WORKER = ROOT / "tests/unit_tests/backends/diffusion/diffusers/distributed/dist_worker.py"

CASES = [
    # id, world, dims (dp_replicate, cp; the shard dimension is the remainder), heads
    ("fsdp2x2", 2, {}, 2),
    ("fsdp4", 4, {}, 2),
    ("hsdp2x2", 4, {"dp_replicate": 2}, 2),
    ("cp2", 2, {"cp": 2}, 4),
    ("cp4", 4, {"cp": 4}, 4),
    ("fsdp2_cp2", 4, {"cp": 2}, 4),
    ("hsdp2_cp2", 8, {"dp_replicate": 2, "cp": 2}, 4),
    ("fsdp8", 8, {}, 2),
]
VARIANTS = [  # id, world, dims, heads, variant
    ("fsdp2_autocast", 2, {}, 2, "autocast"),
    ("hsdp2_cp2_autocast", 8, {"dp_replicate": 2, "cp": 2}, 4, "autocast"),
    ("fsdp2_lora", 2, {}, 2, "lora"),
    ("hsdp2_cp2_resume", 8, {"dp_replicate": 2, "cp": 2}, 4, "resume"),
]


def _param(case):
    # 8-GPU cases are `weekly`: the PR-tier run keeps to 2 and 4 GPUs (PRIMUS_CI_FULL=1 runs all).
    return pytest.param(*case, id=case[0], marks=[pytest.mark.weekly] if case[1] >= 8 else [])


@pytest.mark.gpu
@pytest.mark.multi_gpu
@pytest.mark.parametrize(
    "name,world,dims,heads,variant", [_param(c + ("plain",)) for c in CASES] + [_param(v) for v in VARIANTS]
)
def test_matches_single_device(name, world, dims, heads, variant):
    require_gpus(world)
    env = dict(os.environ, PYTHONPATH=f"{ROOT}:{os.environ.get('PYTHONPATH', '')}")
    kw = {"dp_replicate": dims.get("dp_replicate", 1), "cp": dims.get("cp", 1)}
    cmd = [
        sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={world}",
        "--master_port", str(29600 + world), str(WORKER), json.dumps(kw), "4", str(heads), variant,
    ]  # fmt: skip
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    errors = [
        ln for ln in proc.stderr.splitlines() if "Error" in ln or "assert" in ln or "rank" in ln.lower()
    ]
    assert "DIST_WORKER_OK" in proc.stdout, "\n".join(errors[:12] + proc.stderr.splitlines()[-6:])
