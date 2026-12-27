###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Per-parameter gradients of tiny Wan under CP (gloo CPU: Ulysses 2, ring 2, Ulysses 2 x ring 2) against the 1-rank gradients, with the trainer's loss.

Covers the parameters whose gradients are sums over replicated activations (cross-attention to replicated text, patch
embedding, norms, ``scale_shift_table``, condition embedder) and bf16 autocast rounding. Attention is the native
SDPA-equivalent math on CPU (the ring layouts through test-only log-sum-exp stand-ins); the Primus-Turbo kernels do not
run here."""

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


LAYOUTS = [(2, 1), (1, 2), (2, 2)]
LAYOUT_IDS = ["ulysses2", "ring2", "u2xr2"]


def _spawn(tmp_path, mode, path, ulysses=2, ring=1, mutant=None):
    world = ulysses * ring
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(
        worker.run,
        args=(world, port, str(tmp_path), mode, path, ulysses, ring, mutant),
        nprocs=world,
        join=True,
    )
    return [
        torch.load(tmp_path / f"wangrad_{mode}_{path}_u{ulysses}r{ring}{mutant or ''}_{r}.pt")
        for r in range(world)
    ]


def _rel(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def per_param_errors(r):
    return {n: _rel(r["grads"][n], r["fp32_grads"][n]) for n in r["fp32_grads"]}


@pytest.mark.parametrize("ulysses,ring", LAYOUTS, ids=LAYOUT_IDS)
@pytest.mark.parametrize("path", ["plain", "fsdp"])
def test_wan_cp_fp32_gradients_equal_one_rank_per_parameter(tmp_path, path, ulysses, ring):
    for r in _spawn(tmp_path, "fp32", path, ulysses, ring):
        assert set(r["grads"]) == set(r["fp32_grads"]), "different parameters received gradients"
        assert r["loss"] == pytest.approx(r["ref_loss"], rel=1e-5)
        bad = {n: e for n, e in per_param_errors(r).items() if e > 1e-4}
        assert not bad, f"per-parameter grad error vs 1 rank (rel Frobenius): {bad}"
        total = sum(float(g.norm()) ** 2 for g in r["grads"].values()) ** 0.5
        total_ref = sum(float(g.norm()) ** 2 for g in r["fp32_grads"].values()) ** 0.5
        assert total == pytest.approx(total_ref, rel=1e-5)


@pytest.mark.parametrize("ulysses,ring", LAYOUTS, ids=LAYOUT_IDS)
@pytest.mark.parametrize("path", ["plain", "fsdp"])
def test_wan_cp_bf16_gradient_error_is_no_larger_than_one_rank_bf16(tmp_path, path, ulysses, ring):
    """bf16 autocast: the CP gradient may differ from the fp32 truth only by about as much as the 1-rank bf16 gradient
    does (a systematic CP bias would show as a global norm off by more than the 1-rank bf16 error)."""
    for r in _spawn(tmp_path, "bf16", path, ulysses, ring):
        cp_err = per_param_errors(r)
        ref_err = {n: _rel(r["ref_grads"][n], r["fp32_grads"][n]) for n in r["fp32_grads"]}
        for g in GROUPS:
            names = [n for n in cp_err if g in n]
            assert not names or max(cp_err[n] for n in names) <= 3 * max(ref_err[n] for n in names) + 1e-2, g
        total = sum(float(x.norm()) ** 2 for x in r["grads"].values()) ** 0.5
        total_ref = sum(float(x.norm()) ** 2 for x in r["ref_grads"].values()) ** 0.5
        assert total == pytest.approx(total_ref, rel=2e-2)


def _fails_the_fp32_check(r):
    """True when the fp32 per-parameter check of ``test_wan_cp_fp32_gradients_equal_one_rank_per_parameter`` fails."""
    return (
        set(r["grads"]) != set(r["fp32_grads"])
        or r["loss"] != pytest.approx(r["ref_loss"], rel=1e-5)
        or any(e > 1e-4 for e in per_param_errors(r).values())
    )


@pytest.mark.parametrize("ulysses,ring", [(2, 1), (2, 2)], ids=["ulysses2", "u2xr2"])
def test_wan_cp_gradient_check_catches_a_wrong_divide_factor(tmp_path, ulysses, ring):
    """Control: with the FSDP divide factor set to the world size instead of the DP size, every parameter's gradient is
    off by 1 - 1/world, and the check must say so."""
    for r in _spawn(tmp_path, "fp32", "fsdp", ulysses, ring, mutant="divide"):
        errors = per_param_errors(r)
        assert errors and min(errors.values()) > 0.4, errors


def test_wan_cp_gradient_check_catches_a_log2_ring_log_sum_exp(tmp_path):
    """Control: a ring merge fed a log2-based log-sum-exp runs but gives wrong gradients; the fp32 check must fail on
    every rank (no exception is expected, so a broken harness fails this test instead of passing it)."""
    results = _spawn(tmp_path, "fp32", "plain", 1, 2, mutant="lse_base2")
    assert all(_fails_the_fp32_check(r) for r in results)


def test_wan_cp_ring_log_sum_exp_in_the_wrong_layout_is_rejected(tmp_path):
    """Control: a log-sum-exp in the wrong layout makes the merge fail on a shape mismatch in the worker, and only
    that error counts (a port collision or import error raises something else and fails the test)."""
    with pytest.raises(
        mp.ProcessRaisedException, match=r"The size of tensor a \(\d+\) must match the size of tensor b"
    ):
        _spawn(tmp_path, "fp32", "plain", 1, 2, mutant="lse_layout")
