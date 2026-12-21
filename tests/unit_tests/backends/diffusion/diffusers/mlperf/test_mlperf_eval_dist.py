###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Two-rank (gloo, CPU) validation: the global sample-weighted mean, the same value on both ranks (so every rank takes
the same stop decision), and the expected-count check failing on every rank."""

import socket

import pytest

torch = pytest.importorskip("torch")
import torch.multiprocessing as mp  # noqa: E402

from tests.unit_tests.backends.diffusion.diffusers.mlperf import (  # noqa: E402
    dist_worker,
)


def _spawn(tmp_path, case):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(dist_worker.run, args=(2, port, str(tmp_path), case), nprocs=2, join=True)
    return [torch.load(tmp_path / f"{case}_{r}.pt") for r in range(2)]


def test_two_rank_mean_is_the_global_sample_weighted_mean_and_identical(tmp_path):
    (s0, v0), (s1, v1) = _spawn(tmp_path, "mean")
    # per-sample value i, batches of 6 with a short tail per rank: weighting by batch size gives mean(0..63) = 31.5;
    # an unweighted mean of batch means (or of per-rank means) would not
    assert s0 == s1 == "ok" and v0 == v1 == pytest.approx(31.5, abs=1e-6)
    ids = list(range(32))
    batch_means = [sum(ids[i : i + 6]) / len(ids[i : i + 6]) for i in range(0, 32, 6)]
    assert sum(batch_means) / len(batch_means) != pytest.approx(
        15.5
    )  # the test can tell weighted from unweighted


def test_a_wrong_expected_count_raises_on_every_rank(tmp_path):
    (s0, m0), (s1, m1) = _spawn(tmp_path, "wrong_count")
    assert s0 == s1 == "raised" and "consumed 64 samples; expected 63" in m0 and m0 == m1
