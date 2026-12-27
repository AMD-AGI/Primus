###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The sync-free loop over two gloo ranks (CPU): the packed collective carries the loss mean, the memory maximum and the
flags; a rank-local exception issues no collective."""

import socket

import pytest

torch = pytest.importorskip("torch")
import torch.multiprocessing as mp  # noqa: E402

from tests.unit_tests.backends.diffusion.diffusers.sync_free import (  # noqa: E402
    dist_worker,
)


def _spawn(tmp_path, case):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(dist_worker.run, args=(2, port, str(tmp_path), case), nprocs=2, join=True)
    return [torch.load(tmp_path / f"{case}_{r}.pt") for r in range(2)]


def test_loss_is_the_data_parallel_mean_on_every_rank_one_collective_per_window(tmp_path):
    r0, r1 = _spawn(tmp_path, "mean")
    for r in (r0, r1):
        assert r["sf"] == r["want"]  # the fp64 mean of both ranks' own losses
        # and within about 2 fp32 ulp (rel=2**-23) of the sync loop, which logs the mean through an fp32 all-reduce
        assert r["sf"] == pytest.approx(r["sync_loop"], rel=2**-23, abs=0)
        assert r["launched"] == 3  # 6 steps, windows of 2: three packed collectives
    assert r0["sf"] == r1["sf"] and r0["aux"] == r1["aux"]
    # the norm is taken as global (FSDP makes it so); without FSDP each replica's own norm differs and rank 0's is reported
    assert r0["grad_norm_is_rank0s"] and r1["grad_norm_is_rank0s"]


def test_memory_rides_the_packed_collective_as_a_max(tmp_path):
    for r in _spawn(tmp_path, "memory"):
        assert r["mem"] == 15.0 and r["loss"] == 0.5


def test_a_rank_local_exception_issues_no_collective_and_drops_the_pending_metrics(tmp_path):
    for r in _spawn(tmp_path, "raise"):
        assert r["raised"] and "data failure" in r["msg"]
        assert r["collectives_after_abort"] == 0
        assert r["pending"] == [] and r["history"] == [
            1,
            2,
            3,
        ]  # step 4 was still in flight: dropped, not flushed


def test_every_rank_writes_its_own_census_record_with_the_save_in_the_save_bucket(tmp_path):
    import json

    res = _spawn(tmp_path, "census")
    recs = []
    for r in range(2):
        with open(tmp_path / "census" / f"sync_census_rank{r}.json") as f:
            recs.append(json.load(f))
    for r, rec in enumerate(recs):
        assert rec["schema"] == 1 and rec["rank"] == r and rec["world"] == 2 and rec["mode"] == "count"
        assert "save" in rec["tags"]["3"] and "save" in rec["tags"]["6"]  # the bucket of the step that saved
        assert "save" not in rec["tags"]["4"]
        assert "train_end" in rec["per_step"] and rec["steady_state_skip2_excl_tags"] == res[r]["steady"] == 0
        # a window of 2 steps is one packed read on this rank
        assert rec["allowed"]["lagged_metrics"] >= 3
    assert recs[0]["per_step"].keys() == recs[1]["per_step"].keys()
