###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Golden-value regression of the diffusers path (gfx950): 20 steps of six short cases, ``loss`` and ``grad_norm`` of
every step compared with the JSON next to this file (``golden/<case>_gfx950.json``, see ``golden.py`` for the file
format and the tolerance rule).

* G1-G3: the tiny Flux / Wan / Qwen-Image smoke configs, 1 GPU.
* G4: a reduced Flux (2 + 4 blocks at the real width) with MXFP6 forward / MXFP4 backward Turbo linears and the Inductor
  compile in its deterministic mode, 1 GPU, with cold Inductor and Triton caches.
  A case listed in ``golden.UNRECORDED`` (no golden file yet) carries the ``weekly`` mark, so the slim CI tier skips it;
  recording the file takes the case out of that set and drops the mark.
* G5: the G1 model with FSDP2 over 2 ranks, in a worker process group (as ``distributed/test_composed_gpu.py``).
* G6: the G1 model with gradient accumulation 2 (two different micro-batches per step), a 5-step linear warm-up and
  weight decay 0.1, 1 GPU: the case that runs accumulation and a learning-rate schedule.

Every case runs in a fresh worker process (``golden_worker.py``), for the comparison and for ``--update-golden``
alike, so the values a golden is made from and the values it is compared with come the same way. A change of the
numbers fails the case with the differing values and both headers. ``--update-golden`` (pytest option) makes the
goldens instead of comparing: every selected case is run ``golden.REPEATS`` times, one-GPU repeats rotating over the
visible GPUs, the tolerance (exact or band) is decided from the repeats and the JSON is written. A case whose repeats
spread wider than the cap fails as not golden-able and writes nothing. Make the goldens in the CI image with the CI
step's environment (the values depend on the stack).
"""

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from ..hardware import require_gpus, require_peft, require_turbo  # noqa: E402
from ..launch import run_group  # noqa: E402
from . import golden  # noqa: E402
from . import smoke_support as sm  # noqa: E402

ROOT = sm.ROOT
WORKER = Path(__file__).resolve().with_name("golden_worker.py")
TIMEOUT_S = {
    "g4_flux_mx6_reduced": 1800
}  # a cold Inductor compile of 6 blocks; the rest are seconds to minutes
DEFAULT_TIMEOUT_S = 900


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _case_params(case: golden.Case) -> dict:
    return sm.config_params(ROOT / case.config, Path("."), golden.STEPS)


def launch_worker(case: golden.Case, workdir: Path, index: int = 0) -> golden.Trace:
    """The case in a fresh process (torchrun for 2 ranks); its trace. A one-GPU case is pinned to the ``index``-th
    visible GPU (the repeats of ``--update-golden`` rotate, so an exact golden is exact across devices). The worker's
    process group is killed on a timeout, so a hung collective leaves no orphans."""
    workdir.mkdir(parents=True, exist_ok=True)
    out = workdir / "trace.json"
    # the Inductor and Triton compile caches are torch settings for this subprocess only (not Primus options): a compiled
    # case starts from cold caches every time. The FlyDSL and aiter JIT caches are the environment's and stay shared.
    caches = {
        "TORCHINDUCTOR_CACHE_DIR": str(workdir / "inductor"),
        "TRITON_CACHE_DIR": str(workdir / "triton"),
    }
    # the config's env block is set before the worker's torch import (empty for the smoke configs)
    env = dict(os.environ, **caches, **sm.env_block(ROOT / case.config))
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(ROOT), os.environ.get("PYTHONPATH", "")) if p)
    if case.gpus == 1:
        pin = golden.pin_device(os.environ, index, torch.cuda.device_count())
        env.update(pin)
        print(f"{case.id}: {workdir.name} pinned to {pin}")  # shown with -rA: the devices the repeats used
    args = [case.id, str(workdir / "run"), str(out)]
    if case.gpus > 1:
        cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={case.gpus}",
               "--master_port", str(_free_port()), str(WORKER), *args]  # fmt: skip
    else:
        cmd = [sys.executable, str(WORKER), *args]
    timeout = TIMEOUT_S.get(case.id, DEFAULT_TIMEOUT_S)
    try:
        proc = run_group(cmd, env=env, cwd=ROOT, timeout=timeout)  # kills the whole group on a timeout
    except subprocess.TimeoutExpired as exc:
        tail = "\n".join((exc.stderr or "").splitlines()[-60:])
        raise AssertionError(
            f"{case.id}: worker failed (TIMEOUT after {timeout} s: workers killed)\n{tail}"
        ) from None
    if proc.returncode != 0 or not out.is_file():
        raise AssertionError(
            f"{case.id}: worker failed (exit code {proc.returncode})\n"
            + "\n".join(proc.stderr.splitlines()[-60:])
        )
    return golden.load_trace(out.read_text())


def _params(case: golden.Case):
    marks = [pytest.mark.gpu, pytest.mark.gfx950]
    if case.gpus > 1:
        marks.append(pytest.mark.multi_gpu(case.gpus))
    if case.id in golden.UNRECORDED:
        marks.append(pytest.mark.weekly)  # no golden file yet: out of the slim tier until it is recorded
    return pytest.param(case.id, id=case.id, marks=marks)


@pytest.mark.parametrize("case_id", [_params(c) for c in golden.CASES.values()])
def test_golden(case_id, tmp_path, request):
    case = golden.CASES[case_id]
    require_gpus(case.gpus)
    require_peft()
    if case.id == "g4_flux_mx6_reduced":
        require_turbo()
    params = _case_params(case)
    header = golden.case_header(
        case, int(params["training"]["seed"]), attention=golden.attention_backend(params)
    )

    if request.config.getoption("--update-golden"):
        path, made = golden.regenerate(
            case.id, header, lambda i: launch_worker(case, tmp_path / f"repeat{i}", i)
        )  # NotGoldenable fails the test and writes nothing
        print(
            f"{case.id}: golden written to {path} (mode {made.mode}, {golden.REPEATS} fresh-process repeats)"
        )
        return

    try:
        want = golden.load_golden(case.id)
    except golden.GoldenMissing as exc:
        pytest.fail(str(exc), pytrace=False)
    mismatches = golden.compare(launch_worker(case, tmp_path / "worker"), want)
    if mismatches:
        pytest.fail(golden.failure_message(case.id, want, mismatches, header), pytrace=False)
