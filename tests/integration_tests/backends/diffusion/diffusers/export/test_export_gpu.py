###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Weight export under FSDP2 on 2 GPUs (RCCL): per-tensor gather, stock reload with identical outputs, LoRA
adapter export, and DPO with the adapter-off reference on a sharded LoRA model.

Each case launches ``export_worker.py`` under torchrun.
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
WORKER = ROOT / "tests/unit_tests/backends/diffusion/diffusers/export/export_worker.py"

CASES = [
    # id, world, dims, variant
    ("fsdp2", 2, {}, "plain"),
    ("fsdp2_ac", 2, {}, "ac"),
    ("fsdp2_lora", 2, {}, "lora"),
    ("fsdp2_dpo", 2, {}, "dpo"),
    ("fsdp2_rank0", 2, {}, "rank0"),
    ("hsdp2x2", 4, {"dp_replicate": 2}, "plain"),
]


@pytest.mark.gpu
@pytest.mark.multi_gpu
@pytest.mark.parametrize("name,world,dims,variant", CASES, ids=[c[0] for c in CASES])
def test_sharded_export(name, world, dims, variant):
    require_gpus(world)
    env = dict(os.environ, PYTHONPATH=f"{ROOT}:{os.environ.get('PYTHONPATH', '')}")
    cmd = [
        sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={world}",
        "--master_port", str(29700 + world), str(WORKER), json.dumps(dims), variant,
    ]  # fmt: skip
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    errors = [ln for ln in proc.stderr.splitlines() if "Error" in ln or "assert" in ln]
    assert "EXPORT_WORKER_OK" in proc.stdout, "\n".join(errors[:12] + proc.stderr.splitlines()[-6:])
