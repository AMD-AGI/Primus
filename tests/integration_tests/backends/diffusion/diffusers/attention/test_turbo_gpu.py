###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""GPU checks for the Turbo attention path: kernels vs SDPA, and Ulysses CP at 2 and 4 GPUs vs 1 GPU."""

import json
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from ..hardware import require_gpus, require_turbo  # noqa: E402
from ..launch import run_group  # noqa: E402

ROOT = Path(__file__).resolve().parents[6]
WORKER = Path(__file__).with_name("cp_worker.py")


def _turbo():
    require_turbo()


@pytest.mark.gpu
@pytest.mark.parametrize("mode, tol", [("flash", 2e-2), ("fp8", 1e-1)])
def test_kernel_forward_backward_matches_sdpa(mode, tol):
    _turbo()
    from primus.backends.diffusion.diffusers.attention.base import SDPAProcessor
    from primus.backends.diffusion.diffusers.attention.turbo import TurboProcessor

    torch.manual_seed(0)
    q, k, v = (
        torch.randn(2, 512, 8, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3)
    )
    ref_in = [t.detach().clone().float().requires_grad_(True) for t in (q, k, v)]
    ref = SDPAProcessor()(*ref_in)
    out = TurboProcessor(mode, deterministic=True)(q, k, v)
    g = torch.randn_like(out)
    out.backward(g)
    ref.backward(g.float())

    def rel(a, b):
        return ((a.float() - b).norm() / b.norm()).item()

    assert rel(out, ref) < tol
    for got, want in zip((q.grad, k.grad, v.grad), (t.grad for t in ref_in)):
        assert rel(got, want) < tol * 2


@pytest.mark.gpu
def test_diffusers_dispatch_uses_turbo_and_matches_native():
    _turbo()
    from diffusers.models.attention_dispatch import dispatch_attention_fn

    from primus.backends.diffusion.diffusers.attention import diffusers_backend as db

    q, k, v = (torch.randn(1, 256, 8, 128, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    native = dispatch_attention_fn(q, k, v, backend="native")
    assert db.install_turbo_attention("flash", configured_backend="flash")
    try:
        got = dispatch_attention_fn(q, k, v, backend="flash")
    finally:
        db.uninstall_turbo_attention()
    assert ((got.float() - native.float()).norm() / native.float().norm()).item() < 2e-2


def _run_cp(world, backend, tmp_path, cp=None):
    cp = cp or world
    out = tmp_path / f"cp{cp}_{world}_{backend}.json"
    env = dict(
        os.environ,
        BACKEND=backend,
        CP_DEGREE=str(cp),
        PYTHONPATH=f"{ROOT}:{os.environ.get('PYTHONPATH', '')}",
    )
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        f"--nproc_per_node={world}",
        "--master_port",
        str(29500 + world),
        str(WORKER),
        str(out),
    ]
    run_group(cmd, env=env, cwd=ROOT, timeout=600, capture_output=False).check_returncode()
    return json.loads(out.read_text())


@pytest.mark.gpu
@pytest.mark.multi_gpu(4)
def test_dp_times_cp_mesh(tmp_path):
    """DP=2 x CP=2 on 4 GPUs: the worker builds the main mesh ``(dp_replicate, dp_shard, ring, ulysses)`` and sets it first
    (the CP groups are axes of that mesh; the hook refuses a world larger than the CP group without it)."""
    require_gpus(4)
    r = _run_cp(4, "sdpa", tmp_path, cp=2)
    assert r["out_max_abs"] / max(r["out_ref_absmean"], 1e-6) < 0.05, r
    assert r["gw_sum_max_abs"] / max(r["gw_ref_absmean"], 1e-6) < 0.1, r


@pytest.mark.gpu
@pytest.mark.parametrize("sq, sk", [(100, 128), (128, 100)])
def test_fp8_unaligned_lengths(sq, sk):
    """Unaligned queries are padded (exact); unaligned keys run the bf16 Primus-Turbo kernel (the FP8 kernel cannot take them)."""
    _turbo()
    from diffusers.models.attention_dispatch import dispatch_attention_fn

    from primus.backends.diffusion.diffusers.attention import diffusers_backend as db

    q = torch.randn(1, sq, 8, 128, device="cuda", dtype=torch.bfloat16)
    k, v = (torch.randn(1, sk, 8, 128, device="cuda", dtype=torch.bfloat16) for _ in range(2))
    native = dispatch_attention_fn(q, k, v, backend="native")
    assert db.install_turbo_attention("fp8", configured_backend="flash")
    try:
        got = dispatch_attention_fn(q, k, v, backend="flash")
    finally:
        db.uninstall_turbo_attention()
    assert ((got.float() - native.float()).norm() / native.float().norm()).item() < 0.1


@pytest.mark.gpu
@pytest.mark.multi_gpu
@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("backend", ["sdpa", "flash"])
def test_ulysses_cp_matches_single_device(world, backend, tmp_path):
    if backend != "sdpa":
        _turbo()
    require_gpus(world)
    r = _run_cp(world, backend, tmp_path)
    scale = max(r["out_ref_absmean"], 1e-6)
    assert r["out_max_abs"] / scale < 0.05, r
    assert abs(r["loss_cp"] - r["loss_ref"]) / abs(r["loss_ref"]) < 0.02, r  # loss scaling under CP
    assert r["gx_max_abs"] / max(r["gx_ref_absmean"], 1e-6) < 0.1, r
    assert r["gw_sum_max_abs"] / max(r["gw_ref_absmean"], 1e-6) < 0.1, r
