###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The attention call counts as a step metric (``primus_diffusion_metrics.attention_calls``): off by default, per-step reset,
min / max over ranks (two gloo ranks), the keys and the sync-free refusal. The registration in the metrics callback is tested in
trainer/test_trainer.py (a real tiny run)."""

import os
import socket
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

import torch.multiprocessing as mp  # noqa: E402

from primus.backends.diffusion.diffusers.attention import (  # noqa: E402
    diffusers_backend as db,
)
from primus.backends.diffusion.diffusers.metrics.attention_calls import (  # noqa: E402
    AttentionCallsCallback,
    reduce_counts,
)
from primus.backends.diffusion.diffusers.metrics.config import SECTION  # noqa: E402

KEYS = {
    "attn_calls_usp_fwd_min",
    "attn_calls_usp_fwd_max",
    "attn_calls_usp_bwd_min",
    "attn_calls_usp_bwd_max",
    "attn_calls_fallback_max",
}


@pytest.fixture(autouse=True)
def _counting_off():
    db.set_call_counting(False)
    db.reset_call_counts()
    yield
    db.set_call_counting(False)
    db.reset_call_counts()


def _bump(fwd=0, bwd=0, fallback=0):
    """Stand-in for a step's attention calls: the override's own counter."""
    db._counts["usp_fwd"] += fwd
    db._counts["usp_bwd"] += bwd
    db._counts["fallback"] += fallback


def test_off_by_default_adds_nothing_and_leaves_counting_off(fresh_options):
    cb = AttentionCallsCallback.from_options(
        reduce=lambda v: pytest.fail("a collective with the feature off")
    )
    m = {}
    cb.on_train_begin(SimpleNamespace(sync_free=False))
    cb.on_step_begin(None, 1)
    cb.on_step_end(None, 1, m)
    cb.on_train_end(None)
    assert not cb.enabled and m == {} and db._counting is False


def test_the_option_is_declared_and_turns_it_on(fresh_options):
    fresh_options.load({SECTION: {"attention_calls": True}})
    fresh_options.validate()
    assert AttentionCallsCallback.from_options().enabled


def test_one_rank_reports_equal_min_and_max_per_step_and_resets_each_step():
    cb = AttentionCallsCallback(enabled=True, reduce=list)
    cb.on_train_begin(SimpleNamespace(sync_free=False))
    assert db._counting is True
    for step in (1, 2, 3):
        cb.on_step_begin(None, step)
        _bump(fwd=64, bwd=32)  # a G2b-shaped step
        m = {}
        cb.on_step_end(None, step, m)
        assert m == {
            "attn_calls_usp_fwd_min": 64.0,
            "attn_calls_usp_fwd_max": 64.0,
            "attn_calls_usp_bwd_min": 32.0,
            "attn_calls_usp_bwd_max": 32.0,
            "attn_calls_fallback_max": 0.0,
        }
    cb.on_train_end(None)
    assert db._counting is False


def test_calls_before_a_step_begin_are_not_in_the_step():
    cb = AttentionCallsCallback(enabled=True, reduce=list)
    cb.on_train_begin(SimpleNamespace(sync_free=False))
    _bump(fwd=5, fallback=1)  # e.g. a validation sample between steps
    cb.on_step_begin(None, 1)
    _bump(fwd=2)
    m = {}
    cb.on_step_end(None, 1, m)
    assert m["attn_calls_usp_fwd_max"] == 2.0 and m["attn_calls_fallback_max"] == 0.0


def test_the_reduction_is_one_element_wise_maximum_and_the_minima_ride_on_negated_values():
    seen = []

    def reduce(v):  # two ranks: this one (64 / 32 / 0) and a straggler that fell back once (62 / 31 / 2)
        seen.append(list(v))
        other = [62.0, 31.0, 2.0, -62.0, -31.0]
        return [max(a, b) for a, b in zip(v, other)]

    out = reduce_counts({"usp_fwd": 64, "usp_bwd": 32, "fallback": 0}, reduce)
    assert seen == [[64.0, 32.0, 0.0, -64.0, -32.0]]  # one collective
    assert out == {
        "attn_calls_usp_fwd_min": 62.0,
        "attn_calls_usp_fwd_max": 64.0,
        "attn_calls_usp_bwd_min": 31.0,
        "attn_calls_usp_bwd_max": 32.0,
        "attn_calls_fallback_max": 2.0,
    }
    assert set(out) == KEYS


def test_the_sync_free_loop_is_refused():
    cb = AttentionCallsCallback(enabled=True, reduce=list)
    with pytest.raises(ValueError, match="sync-free"):
        cb.on_train_begin(SimpleNamespace(sync_free=True))
    assert db._counting is False


def test_an_abort_turns_counting_off():
    cb = AttentionCallsCallback(enabled=True, reduce=list)
    cb.on_train_begin(SimpleNamespace(sync_free=False))
    cb.on_train_abort(None)
    assert db._counting is False


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _two_rank_worker(rank, world, port, outdir):
    import torch.distributed as dist

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        cb = AttentionCallsCallback(enabled=True)  # the real max_over_ranks
        cb.on_train_begin(SimpleNamespace(sync_free=False))
        cb.on_step_begin(None, 1)
        if rank == 0:
            _bump(fwd=64, bwd=32)
        else:
            _bump(fwd=63, bwd=32, fallback=1)  # one call fell back on this rank
        m = {}
        cb.on_step_end(None, 1, m)
        assert m == {
            "attn_calls_usp_fwd_min": 63.0,
            "attn_calls_usp_fwd_max": 64.0,
            "attn_calls_usp_bwd_min": 32.0,
            "attn_calls_usp_bwd_max": 32.0,
            "attn_calls_fallback_max": 1.0,
        }, m
        open(os.path.join(outdir, f"ok{rank}"), "w").close()
    finally:
        dist.destroy_process_group()


def test_min_and_max_over_two_gloo_ranks(tmp_path):
    mp.spawn(_two_rank_worker, args=(2, _free_port(), str(tmp_path)), nprocs=2, join=True)
    assert (tmp_path / "ok0").exists() and (tmp_path / "ok1").exists()
