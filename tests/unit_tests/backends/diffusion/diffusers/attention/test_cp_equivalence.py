###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Context parallelism on tiny Flux and Qwen-Image over gloo CPU ranks: CP2 / CP4, Ulysses and ring, forward output and
parameter gradients (summed over the CP ranks, as the FSDP reduce does) against one process, fp32."""

import socket

import pytest

torch = pytest.importorskip("torch")
import torch.multiprocessing as mp  # noqa: E402

# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("diffusers")

from tests.unit_tests.backends.diffusion.diffusers.attention import (  # noqa: E402
    cp_equivalence_worker as worker,
)


def _spawn(tmp_path, kind, ulysses, ring, dp=1):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    n = dp * ulysses * ring
    mp.spawn(worker.run, args=(n, port, str(tmp_path), kind, ulysses, ring, dp), nprocs=n, join=True)
    return [torch.load(tmp_path / f"{kind}_{ulysses}x{ring}_dp{dp}_{r}.pt") for r in range(n)]


def _check(results, degree):
    for r in results:
        # CP really ran: the degree is applied, the reference pass used no CP attention, the CP pass used it in every block
        assert r["degree"] == degree
        assert r["cp_attention_calls_ref"] == 0 and r["cp_attention_calls"] > 0
        # the full-sequence output is gathered on every rank
        torch.testing.assert_close(r["out"], r["ref_out"], rtol=1e-4, atol=1e-5)
        assert r["no_grad_keys"] == []  # the same parameters get gradients with and without CP
        assert r["grads"], "no gradients were produced"
        for name, ref in r["ref_grads"].items():
            torch.testing.assert_close(r["grads"][name], ref, rtol=1e-3, atol=1e-5, msg=name)


@pytest.mark.parametrize("kind", ["flux", "qwen"])
@pytest.mark.parametrize(
    "ulysses,ring", [(2, 1), (4, 1), (1, 2), (2, 2)], ids=["ulysses2", "ulysses4", "ring2", "u2xr2"]
)
def test_cp_matches_one_process(tmp_path, kind, ulysses, ring):
    results = _spawn(tmp_path, kind, ulysses, ring)
    _check(results, ulysses * ring)
    # all ranks agree
    for r in results[1:]:
        torch.testing.assert_close(r["out"], results[0]["out"], rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["qwen_mask", "qwen_mask_uneven"])
@pytest.mark.parametrize("ulysses", [2, 4])
def test_qwen_padded_prompt_mask_under_ulysses_matches_one_process(tmp_path, kind, ulysses):
    """A real latents cache: zero-padded text and a mask with a padded tail in row 1. ``qwen_mask_uneven`` has 6 text tokens,
    which the model pads to 8 with mask zeros under Ulysses 4; the reference runs the unpadded 6."""
    results = _spawn(tmp_path, kind, ulysses, 1)
    _check(results, ulysses)
    for r in results[1:]:
        torch.testing.assert_close(r["out"], results[0]["out"], rtol=0, atol=0)


@pytest.mark.parametrize("ulysses", [2, 4])
def test_qwen_unmasked_uneven_text_is_padded_and_masked_under_ulysses(tmp_path, ulysses):
    """A batch whose prompts all have 6 tokens reaches the model with no mask (the adapter drops an all-ones mask); 6 does not
    divide by 4, so the model pads the text and builds the mask itself instead of refusing the batch mid-run.
    """
    results = _spawn(tmp_path, "qwen_unmasked_uneven", ulysses, 1)
    _check(results, ulysses)
    for r in results[1:]:
        torch.testing.assert_close(r["out"], results[0]["out"], rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["flux", "qwen"])
def test_dp2_x_cp2_builds_the_dp_ring_ulysses_mesh_and_matches_one_process(tmp_path, kind):
    """World 4: the main mesh is ``(dp, ring, ulysses)`` (world > cp). The two DP ranks read different batches
    and each matches its own 1-process reference, and the two ranks of a CP group agree exactly. A mesh with dp as the
    innermost axis would put ranks that read different batches in one CP group, which this layout check would catch.
    """
    results = _spawn(tmp_path, kind, 2, 1, dp=2)
    _check(results, 2)
    for a, b in ((0, 1), (2, 3)):  # a CP group agrees
        torch.testing.assert_close(results[a]["out"], results[b]["out"], rtol=0, atol=0)
    assert not torch.allclose(
        results[0]["out"], results[2]["out"]
    )  # the DP ranks really read different samples
