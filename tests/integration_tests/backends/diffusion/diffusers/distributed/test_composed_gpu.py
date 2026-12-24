###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The full hook chain on 2 GPUs with the real Primus-Turbo linears and attention (``composed_worker.py``).

* ``resume``: quantization + LoRA + activation checkpointing + FSDP2 (+ Ulysses CP 2), a checkpoint save and a
  resume into a rebuilt chain.
* ``cpgrad``: the LoRA gradients under CP 2 + FSDP equal those of the single-device chain on the same batch.

The workers run in their own process group (new session) that is killed on a timeout, so a hung collective cannot leave
orphaned workers behind. Per-rank phase lines are in the failure message. The NCCL flight-recorder variables are
set for the subprocess only (torch settings, not Primus options).
"""

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from ..hardware import require_gpus  # noqa: E402
from ..launch import run_group  # noqa: E402

ROOT = Path(__file__).resolve().parents[6]
WORKER = ROOT / "tests/unit_tests/backends/diffusion/diffusers/distributed/composed_worker.py"
TIMEOUT_S = 600

DET = {"deterministic": True}
CASES = {
    "resume_fp8_fsdp2": dict(mode="resume", linear="fp8", heads=2, cp=1, attention="sdpa"),
    "resume_fp8_fsdp2_cp2": dict(mode="resume", linear="fp8", heads=4, cp=2, attention="flash", **DET),
    "resume_mxfp8_fsdp2_cp2": dict(
        mode="resume", linear="mxfp8", heads=4, cp=2, attention="flash", wide=True, **DET
    ),
    "resume_mxfp4_fsdp2": dict(mode="resume", linear="mxfp4", heads=4, cp=1, attention="sdpa", wide=True),
    "cpgrad_bf16_cp2": dict(mode="cpgrad", linear="bf16", heads=4, cp=2, attention="flash"),
    # tensorwise FP8 takes its amax per sequence shard under CP, so the gradients differ by quantization noise
    "cpgrad_fp8_cp2": dict(
        mode="cpgrad", linear="fp8", heads=4, cp=2, attention="flash", tol_rel=0.05, tol_ratio=0.05
    ),
}


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_case(spec, tmp_path, timeout=TIMEOUT_S):
    """Launch the 2-rank worker; returns ``(returncode or None on timeout, stdout, stderr)``."""
    env = dict(
        os.environ,
        PYTHONPATH=f"{ROOT}:{os.environ.get('PYTHONPATH', '')}",
        TORCH_NCCL_TRACE_BUFFER_SIZE="2000",  # flight recorder, dumped when a collective times out
        TORCH_NCCL_DUMP_ON_TIMEOUT="1",
        TORCH_NCCL_DEBUG_INFO_TEMP_FILE=str(tmp_path / "nccl_trace_rank_"),
    )
    cmd = [
        sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=2",
        "--master_port", str(_free_port()), str(WORKER), json.dumps(spec), str(tmp_path),
    ]  # fmt: skip
    try:
        proc = run_group(cmd, env=env, timeout=timeout)
    except subprocess.TimeoutExpired as exc:  # run_group killed the whole group: torchrun and both workers
        return None, exc.stdout or "", exc.stderr or ""
    return proc.returncode, proc.stdout, proc.stderr


def failure_text(code, err):
    lines = [ln for ln in err.splitlines() if "deprecated" not in ln]
    keep = [ln for ln in lines if ln.startswith("[composed") or ln.startswith("[rank")]
    head = "TIMEOUT: workers killed" if code is None else f"exit code {code}"
    return head + "\n" + "\n".join((keep or lines)[-60:])


@pytest.mark.gpu
@pytest.mark.gfx950
@pytest.mark.multi_gpu(2)
@pytest.mark.parametrize("name", list(CASES))
def test_composed_chain(name, tmp_path):
    require_gpus(2)
    code, out, err = run_case(CASES[name], tmp_path)
    assert code == 0 and "COMPOSED_WORKER_OK" in out, failure_text(code, err)
    # the measured numbers (pytest -rP shows them): resume diffs, gradient ratios, which attention kernels served
    print("\n".join(ln for ln in err.splitlines() if ln.startswith("[composed") and "rank0" in ln))
