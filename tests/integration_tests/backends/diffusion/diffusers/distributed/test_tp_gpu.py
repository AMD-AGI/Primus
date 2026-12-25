###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Tiny-model GPU checks of tensor parallelism against the non-TP run, one collected test per cell of the support matrix.

Every test launches ``tp_gpu_diag.py`` (or ``tp_reshard_gpu_worker.py``) under ``torchrun`` in its own process group and reads
the ``DIAG`` lines it prints. The worker compares the sharded engine with a one-process-per-rank reference that has no mesh,
no FSDP and no compile, on the same samples:

* tiny Wan, Flux and Qwen-Image at tp 2 and tp 4 (fp32), and at tp 2 under bf16 autocast;
* HSDP: dp_replicate 2 x tp 2 on 4 GPUs;
* ``primus_diffusion_compile`` (Inductor, ``fullgraph``) under tp 2;
* the opt-in sequence parallelism (``parallelism.tp_sequence_parallel``, Wan) under tp 2;
* a checkpoint saved at tp 2 and loaded at tp 1 (and tp 4) through DCP: the gathered weights AND the gathered Adam state are
  bitwise equal.

Bounds (fp32 / bf16): the loss and the gradient norm of steps 1-4 within 1e-3 / 3e-2 of the reference, every gradient
within the same 1e-3 / 3e-2 per parameter (relative error; a parameter whose reference gradient norm is tiny is judged by its
absolute error against the whole model's gradient norm, and the run prints which ones), the TP replicas equal (0.0) after
every step. Every test also requires that every parameter got a gradient on both sides and that the gradient VALUES match, not
only the names. See ``tp_gpu_diag.py``.

The tests are marked ``gpu`` (and ``multi_gpu``): they skip without GPUs unless ``--require-gpu`` is given. They are not
``weekly``.
"""

import json
import os
import signal
import socket
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from ..hardware import require_gpus  # noqa: E402

ROOT = Path(__file__).resolve().parents[6]
HERE = Path(__file__).resolve().parent
DIAG = HERE / "tp_gpu_diag.py"
RESHARD = HERE / "tp_reshard_gpu_worker.py"
TIMEOUT_S = 1200
MODELS = ("wan", "flux", "qwen")


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _torchrun(script, args, nproc, timeout=TIMEOUT_S):
    """Launch ``script`` on ``nproc`` ranks in its own process group (killed on a timeout, so a hung collective cannot leave
    workers behind); returns ``(returncode or None on timeout, stdout, stderr)``."""
    env = dict(os.environ, PYTHONPATH=f"{ROOT}:{os.environ.get('PYTHONPATH', '')}")
    cmd = [
        sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={nproc}",
        "--master_port", str(_free_port()), str(script), *args,
    ]  # fmt: skip
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
        cwd=ROOT,
    )
    try:
        out, err = proc.communicate(timeout=timeout)
        return proc.returncode, out, err
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        out, err = proc.communicate()
        return None, out, err
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def _failure_text(code, out, err):
    head = "TIMEOUT: workers killed" if code is None else f"exit code {code}"
    keep = [ln for ln in out.splitlines() if ln.startswith("DIAG")] + [
        ln for ln in err.splitlines() if "deprecated" not in ln
    ][-40:]
    return head + "\n" + "\n".join(ln[:2000] for ln in keep)


def run_diag(dtype, model, cases, nproc):
    """Run the diagnostic; returns the per-case result dicts. Fails the test on a timeout, a crash or a failed case."""
    code, out, err = _torchrun(DIAG, ["--dtype", dtype, "--model", model, "--cases", ",".join(cases)], nproc)
    results = [
        json.loads(ln[ln.index("{") :]) for ln in out.splitlines() if ln.startswith("DIAG ") and "{" in ln
    ]
    assert code == 0 and "DIAG_RESULT PASS" in out, _failure_text(code, out, err)
    assert [r["case"] for r in results] == list(cases), [r["case"] for r in results]
    for r in results:
        assert not r["failures"], (r["case"], r["failures"])
        assert r["ok"], r["case"]
        # not vacuous: every parameter that must get a gradient got one on both sides, and the values were compared
        assert r["n_expected"] > 0, r
        assert r["n_grads_tp"] >= r["n_expected"] and r["n_grads_ref"] >= r["n_expected"], r
        assert r["n_compared"] >= r["n_expected"] // 2, (
            "too few gradients compared",
            r["n_compared"],
            r["n_expected"],
        )
        # the parameters judged on absolute error (tiny reference gradient) stay a small minority, so a model-wide gradient
        # error cannot hide in that route
        assert len(r["tiny"]) <= 0.1 * r["n_expected"], (len(r["tiny"]), r["n_expected"], r["tiny"][:5])
        if (
            r["replica"][0] is not None and r["case"] != "tp2_nosync"
        ):  # a TP case: the replicas are bitwise equal
            assert r["replica"] == [0.0] * 4, r["replica"]
    # the DIAG lines, and the TINY lines that name the parameters judged on absolute error instead of relative error
    print("\n".join(ln for ln in out.splitlines() if ln.startswith(("DIAG ", "TINY"))))
    return results


@pytest.mark.gpu
@pytest.mark.multi_gpu(2)
@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
@pytest.mark.parametrize("model", MODELS)
def test_tp2_matches_one_device(model, dtype):
    require_gpus(2)
    run_diag(dtype, model, ["tp2"], 2)


@pytest.mark.gpu
@pytest.mark.multi_gpu(4)
@pytest.mark.parametrize("model", MODELS)
def test_tp4_matches_one_device(model):
    require_gpus(4)
    run_diag("fp32", model, ["tp4"], 4)


@pytest.mark.gpu
@pytest.mark.multi_gpu(4)
@pytest.mark.parametrize("model", MODELS)
def test_hsdp2_x_tp2_matches_one_device(model):
    require_gpus(4)
    run_diag("fp32", model, ["hsdp2_tp2"], 4)


@pytest.mark.gpu
@pytest.mark.multi_gpu(2)
@pytest.mark.parametrize("model", MODELS)
def test_tp2_with_inductor_compile_matches_the_eager_one_device_run(model):
    require_gpus(2)
    results = run_diag("fp32", model, ["tp2_compile"], 2)
    assert results[0]["graphs"][0] >= {"wan": 1, "qwen": 1, "flux": 2}[model], results[0][
        "graphs"
    ]  # it compiled


@pytest.mark.gpu
@pytest.mark.multi_gpu(2)
def test_tp2_with_sequence_parallelism_matches_the_one_device_run():
    require_gpus(2)
    results = run_diag("fp32", "wan", ["tp2_sp"], 2)
    assert results[0]["n_partial"] > 0, results[0]  # the sequence-parallel plan was in effect


@pytest.mark.gpu
@pytest.mark.multi_gpu(2)
@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
def test_wan_controls_replica_sync_off_and_the_no_tp_layouts(dtype):
    """The perturbation control (the replica gradient sync switched off) and the two no-TP layouts, on the tiny Wan: the
    same checks as the TP cases, so a defect in the comparison itself shows here first."""
    require_gpus(2)
    run_diag(dtype, "wan", ["tp2_nosync", "ctrl_hsdp", "ctrl_shard2"], 2)


def _reshard(tmp_path, load_world):
    """Save at tp 2 (2 ranks), load at ``load_world`` (the tp degree = the world size)."""
    code, out, err = _torchrun(RESHARD, ["save", "--dir", str(tmp_path)], 2)
    assert code == 0 and "RESHARD_SAVE_OK tp=2" in out, _failure_text(code, out, err)
    code, out, err = _torchrun(RESHARD, ["load", "--dir", str(tmp_path)], load_world)
    assert code == 0 and f"RESHARD_LOAD_OK tp={load_world}" in out, _failure_text(code, out, err)


@pytest.mark.gpu
@pytest.mark.multi_gpu(2)
def test_dcp_checkpoint_saved_at_tp2_loads_at_tp1_with_bitwise_equal_weights_and_adam_state(tmp_path):
    require_gpus(2)
    _reshard(tmp_path, 1)


@pytest.mark.gpu
@pytest.mark.multi_gpu(4)
def test_dcp_checkpoint_saved_at_tp2_loads_at_tp4_with_bitwise_equal_weights_and_adam_state(tmp_path):
    require_gpus(4)
    _reshard(tmp_path, 4)
