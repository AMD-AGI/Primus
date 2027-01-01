###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Per-parameter gradients of tiny Wan under CP2 (gloo CPU) against the 1-rank gradients, with the trainer's loss.

Covers the parameters whose gradients are sums over replicated activations (cross-attention to replicated text, patch
embedding, norms, ``scale_shift_table``, condition embedder) and bf16 autocast rounding."""

import socket

import pytest

torch = pytest.importorskip("torch")
import torch.multiprocessing as mp  # noqa: E402

# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("diffusers")

from tests.unit_tests.backends.diffusion.diffusers.attention import (  # noqa: E402
    cp_wan_grad_worker as worker,
)

GROUPS = (
    "scale_shift_table",
    "patch_embedding",
    "condition_embedder",
    "attn2",
    "attn1",
    "ffn",
    "norm",
    "proj_out",
)


def _spawn(tmp_path, mode, path, world=2):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(worker.run, args=(world, port, str(tmp_path), mode, path), nprocs=world, join=True)
    return [torch.load(tmp_path / f"wangrad_{mode}_{path}_{r}.pt") for r in range(world)]


def _rel(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def per_param_errors(r):
    return {n: _rel(r["grads"][n], r["fp32_grads"][n]) for n in r["fp32_grads"]}


@pytest.mark.parametrize("path", ["plain", "fsdp"])
def test_wan_cp2_fp32_gradients_equal_one_rank_per_parameter(tmp_path, path):
    for r in _spawn(tmp_path, "fp32", path):
        assert set(r["grads"]) == set(r["fp32_grads"]), "different parameters received gradients"
        assert r["loss"] == pytest.approx(r["ref_loss"], rel=1e-5)
        bad = {n: e for n, e in per_param_errors(r).items() if e > 1e-4}
        assert not bad, f"per-parameter grad error vs 1 rank (rel Frobenius): {bad}"
        total = sum(float(g.norm()) ** 2 for g in r["grads"].values()) ** 0.5
        total_ref = sum(float(g.norm()) ** 2 for g in r["fp32_grads"].values()) ** 0.5
        assert total == pytest.approx(total_ref, rel=1e-5)


@pytest.mark.parametrize("path", ["plain", "fsdp"])
def test_wan_cp2_bf16_gradient_error_is_no_larger_than_one_rank_bf16(tmp_path, path):
    """bf16 autocast: the CP gradient may differ from the fp32 truth only by about as much as the 1-rank bf16 gradient
    does (a systematic CP bias would show as a global norm off by more than the 1-rank bf16 error)."""
    for r in _spawn(tmp_path, "bf16", path):
        cp_err = per_param_errors(r)
        ref_err = {n: _rel(r["ref_grads"][n], r["fp32_grads"][n]) for n in r["fp32_grads"]}
        for g in GROUPS:
            names = [n for n in cp_err if g in n]
            assert not names or max(cp_err[n] for n in names) <= 3 * max(ref_err[n] for n in names) + 1e-2, g
        total = sum(float(x.norm()) ** 2 for x in r["grads"].values()) ** 0.5
        total_ref = sum(float(x.norm()) ** 2 for x in r["ref_grads"].values()) ** 0.5
        assert total == pytest.approx(total_ref, rel=2e-2)
