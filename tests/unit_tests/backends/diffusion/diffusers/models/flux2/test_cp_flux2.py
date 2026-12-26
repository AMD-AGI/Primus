###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""FLUX.2 context parallelism over gloo CPU ranks: the stock ``_cp_plan`` at Ulysses 2 and 4 against one process, forward
output and parameter gradients (summed over the CP ranks, as the FSDP reduce does), fp32. Method: every rank runs the
full forward/backward as the reference, then the same batch with context parallelism enabled."""

import socket

import pytest

torch = pytest.importorskip("torch")
import torch.multiprocessing as mp  # noqa: E402

pytest.importorskip("diffusers")

from tests.unit_tests.backends.diffusion.diffusers.models.flux2 import (  # noqa: E402
    cp_worker as worker,
)


def _spawn(tmp_path, ulysses):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(worker.run, args=(ulysses, port, str(tmp_path), ulysses), nprocs=ulysses, join=True)
    return [torch.load(tmp_path / f"flux2_u{ulysses}_{r}.pt") for r in range(ulysses)]


@pytest.mark.parametrize("ulysses", [2, 4])
def test_flux2_cp_matches_one_process(tmp_path, ulysses):
    results = _spawn(tmp_path, ulysses)
    for r in results:
        # CP really ran: the degree is applied, the reference pass used no CP attention, the CP pass used it
        assert r["degree"] == ulysses
        assert r["cp_attention_calls_ref"] == 0 and r["cp_attention_calls"] > 0
        torch.testing.assert_close(
            r["out"], r["ref_out"], rtol=1e-4, atol=1e-5
        )  # the output is gathered on every rank
        assert r["no_grad_keys"] == []
        assert r["grads"], "no gradients were produced"
        for name, ref in r["ref_grads"].items():
            torch.testing.assert_close(r["grads"][name], ref, rtol=1e-3, atol=1e-5, msg=name)
    for r in results[1:]:
        torch.testing.assert_close(r["out"], results[0]["out"], rtol=0, atol=0)
