###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Checkpoint retention on 2 GPUs (NCCL training group, gloo checkpoint group): async saves with ``keep_last_n=1``,
a crash that leaves the newest save incomplete, the restart that resumes from the latest complete one, and the FSDP
dtype export. The worker is the one the CPU tests spawn on gloo (``retention_worker.py``), under torchrun here."""

import os
import sys
import tempfile
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from ..hardware import require_gpus  # noqa: E402
from ..launch import run_group  # noqa: E402

ROOT = Path(__file__).resolve().parents[6]
WORKER = ROOT / "tests/unit_tests/backends/diffusion/diffusers/resilience/retention_worker.py"


def _torchrun(mode, steps, out):
    cmd = [
        sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
        str(WORKER), mode, str(steps), out,
    ]  # fmt: skip
    env = dict(os.environ, PYTHONPATH=f"{ROOT}:{os.environ.get('PYTHONPATH', '')}")
    proc = run_group(cmd, env=env, timeout=600, cwd=str(ROOT))
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    assert "RETENTION_WORKER_OK" in proc.stdout


@pytest.mark.gpu
@pytest.mark.multi_gpu(2)
def test_two_gpus_async_retention_crash_restart_and_dtype():
    require_gpus(2)
    from primus.backends.diffusion.diffusers.resilience.restart import (
        quarantine_partial,
    )

    with tempfile.TemporaryDirectory() as out:
        _torchrun("retain", 5, out)
    with tempfile.TemporaryDirectory() as out:
        _torchrun("crash", 8, out)
        quarantine_partial(out)
        assert any(n.endswith(".partial") for n in os.listdir(out))
        _torchrun("resume", 8, out)
    with tempfile.TemporaryDirectory() as out:
        _torchrun("dtype", 0, out)
