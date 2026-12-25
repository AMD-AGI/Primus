###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""FSDP2 x context parallelism on tiny Flux / Qwen-Image over gloo CPU ranks, through the real ``apply_fsdp``: the reduce
group must contain the CP ranks and the divide factor must be the data-parallel size, so the gradients equal the 1-process
gradients (sum over CP shards, mean over DP ranks) and one SGD step gives the same parameters."""

import socket

import pytest

torch = pytest.importorskip("torch")
import torch.multiprocessing as mp  # noqa: E402

# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("diffusers")

from tests.unit_tests.backends.diffusion.diffusers.attention import (  # noqa: E402
    cp_fsdp_worker as worker,
)


def _spawn(tmp_path, kind, dp, cp):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    n = dp * cp
    mp.spawn(worker.run, args=(n, port, str(tmp_path), kind, dp, cp), nprocs=n, join=True)
    return [torch.load(tmp_path / f"fsdp_{kind}_{dp}x{cp}_{r}.pt") for r in range(n)]


@pytest.mark.parametrize("kind,dp,cp", [("flux", 2, 2), ("qwen", 1, 2)], ids=["flux_dp2xcp2", "qwen_cp2"])
def test_fsdp_x_cp_gradients_and_step_match_one_process(tmp_path, kind, dp, cp):
    results = _spawn(tmp_path, kind, dp, cp)
    for r in results:
        assert r["degree"] == cp
        assert r["grads"], "no gradients were produced"
        for name, ref in r["ref_grads"].items():
            torch.testing.assert_close(r["grads"][name], ref, rtol=1e-4, atol=1e-6, msg=f"grad {name}")
        for name, ref in r["ref_params"].items():
            torch.testing.assert_close(r["params"][name], ref, rtol=1e-4, atol=1e-6, msg=f"param {name}")
    # the full parameters agree on every rank, CP ranks included
    for r in results[1:]:
        for name, p in results[0]["params"].items():
            torch.testing.assert_close(r["params"][name], p, rtol=0, atol=0, msg=name)
    # each DP rank's logged loss is its own sample's full-sequence loss, equal across its CP group
    for a in range(0, len(results), cp):
        assert all(results[a + i]["loss"] == results[a]["loss"] for i in range(cp))
