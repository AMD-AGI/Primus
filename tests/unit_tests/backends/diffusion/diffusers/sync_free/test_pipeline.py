###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``LaggedMetrics``: the packed collective, the event-gated read, the lag, the drop (CPU; the world is faked)."""

import math

import pytest

torch = pytest.importorskip("torch")

from primus.backends.diffusion.diffusers.sync_free import (  # noqa: E402
    LaggedMetrics,
    SyncCensus,
)
from primus.backends.diffusion.diffusers.sync_free.pipeline import Record  # noqa: E402


class LagEvents:
    """Events that complete when the NEXT event is recorded: exactly one step of lag."""

    def __init__(self):
        self.made = []

    def __call__(self):
        ev = types_event(self)
        self.made.append(ev)
        return ev


class types_event:
    def __init__(self, owner):
        self.owner, self.done, self.synced = owner, False, 0

    def record(self):
        for e in self.owner.made:
            if e is not self:
                e.done = True

    def query(self):
        return self.done

    def synchronize(self):
        self.synced += 1
        self.done = True


def rec(step, loss=1.0, gn=2.0, ok=True, dev=None, skipped=False):
    return Record(
        step,
        {"lr": 0.1},
        torch.tensor(loss, dtype=torch.float64),
        None if skipped else torch.tensor(gn),
        None if skipped else torch.tensor(ok),
        {k: torch.tensor(v) for k, v in (dev or {}).items()},
        skipped,
    )


def push(lag, r):
    lag.record(r)
    lag.commit()


def test_a_step_is_read_one_step_late_and_never_blocks():
    ev = LagEvents()
    lag = LaggedMetrics(make_event=ev)
    push(lag, rec(1, loss=3.0))
    assert lag.poll() == []  # its event is pending: nothing is read, nothing blocks
    assert ev.made[0].synced == 0
    push(lag, rec(2, loss=4.0))
    got = lag.poll()  # step 2's event recorded: step 1's copy is behind it
    assert [r.step for r in got] == [1] and got[0].loss == 3.0 and got[0].metrics["loss"] == 3.0
    assert got[0].grad_norm == 2.0 and not got[0].skipped and ev.made[0].synced == 0
    assert [r.step for r in lag.flush()] == [2] and ev.made[1].synced == 1  # a boundary blocks


def test_keep_one_blocks_until_a_single_window_is_left():
    ev = LagEvents()
    lag = LaggedMetrics(make_event=ev)
    push(lag, rec(1))
    push(lag, rec(2))
    push(lag, rec(3))
    got = lag.poll(keep=1)
    assert [r.step for r in got] == [1, 2] and lag.in_flight == 1


def test_interval_packs_a_window_into_one_launch():
    ev = LagEvents()
    lag = LaggedMetrics(interval=3, make_event=ev)
    for s in range(1, 8):
        push(lag, rec(s, loss=float(s)))
    assert lag.launched == 2 and lag.pending_steps == [
        1,
        2,
        3,
        4,
        5,
        6,
        7,
    ]  # 7 is in the unsent partial window
    got = lag.flush()
    assert [r.step for r in got] == [1, 2, 3, 4, 5, 6, 7] and [r.loss for r in got] == [1, 2, 3, 4, 5, 6, 7]
    assert lag.launched == 3


def test_a_dropped_step_and_a_nonfinite_norm_are_flagged():
    lag = LaggedMetrics()
    push(lag, rec(1, gn=float("nan"), ok=False))
    push(lag, rec(2, skipped=True))
    push(lag, rec(3))
    a, b, c = lag.flush()
    assert a.skipped and a.nonfinite and a.metrics["skipped"] == 1.0 and math.isnan(a.grad_norm)
    assert b.skipped and not b.nonfinite and b.host_skipped and math.isnan(b.metrics["grad_norm"])
    assert not c.skipped and "skipped" not in c.metrics


def test_device_metrics_and_extras_are_merged_into_the_step_dict():
    lag = LaggedMetrics()
    lag.add_extra_keys("mem")
    r = rec(1, dev={"sigma_mean": 0.5})
    lag.record(r)
    lag.contribute({"mem": 7.0})
    lag.commit()
    push(lag, rec(2, dev={"sigma_mean": 0.25}))  # no extra on this step
    a, b = lag.flush()
    assert a.metrics["sigma_mean"] == 0.5 and a.metrics["mem"] == 7.0 and "mem" not in b.metrics
    with pytest.raises(KeyError):
        lag.record(rec(3))
        lag.contribute({"undeclared": 1.0})


def test_two_ranks_one_packed_collective_mean_loss_max_memory():
    """Rank 0's view; rank 1's slot is filled by the fake collective, as a real all-reduce would."""
    other = {"loss": 5.0, "mem": 9.0}
    calls = []

    def all_reduce(full):  # the peer writes its own slot of the zero tensor, then the sum is taken
        calls.append(tuple(full.shape))
        n, k = full.shape[1], full.shape[2]
        peer = torch.zeros(n, k, dtype=torch.float64)
        peer[:, 0], peer[:, 1], peer[:, 2], peer[:, 3] = other["loss"], 2.0, 1.0, 1.0  # loss, gn, ok, weight
        peer[:, 4] = other["mem"]
        full[1] = peer

    lag = LaggedMetrics(rank=0, world=2, is_source=True, all_reduce=all_reduce)
    lag.add_extra_keys("mem")
    lag.record(rec(1, loss=1.0))
    lag.contribute({"mem": 3.0})
    lag.commit()
    (r,) = lag.flush()
    assert len(calls) == 1  # ONE collective carried loss, grad norm, flag and the memory maximum
    assert r.loss == 3.0 and r.metrics["mem"] == 9.0  # mean of 1 and 5; max of 3 and 9


def test_only_one_rank_per_context_parallel_group_counts_in_the_loss_mean():
    def all_reduce(full):
        peer = torch.zeros(full.shape[1], full.shape[2], dtype=torch.float64)
        peer[:, 0], peer[:, 1], peer[:, 2], peer[:, 3] = (
            7.0,
            2.0,
            1.0,
            0.0,
        )  # a CP peer: same sample, weight 0
        full[1] = peer

    lag = LaggedMetrics(rank=0, world=2, is_source=True, all_reduce=all_reduce)
    push(lag, rec(1, loss=1.0))
    assert lag.flush()[0].loss == 1.0


def test_one_rank_nonfinite_makes_the_step_skipped_everywhere():
    def all_reduce(full):
        peer = torch.zeros(full.shape[1], full.shape[2], dtype=torch.float64)
        peer[:, 0], peer[:, 1], peer[:, 2], peer[:, 3] = 1.0, 2.0, 0.0, 1.0
        full[1] = peer

    lag = LaggedMetrics(rank=0, world=2, all_reduce=all_reduce)
    push(lag, rec(1))
    assert lag.flush()[0].nonfinite


def test_drop_forgets_everything_and_issues_no_collective():
    calls = []
    lag = LaggedMetrics(world=2, all_reduce=lambda f: calls.append(1))
    push(lag, rec(1))
    lag.record(rec(2))
    n = len(calls)
    lag.drop()
    assert lag.pending_steps == [] and lag.in_flight == 0 and lag.flush() == [] and len(calls) == n


def test_changing_objective_metric_keys_inside_a_window_is_an_error():
    lag = LaggedMetrics(interval=2)
    push(lag, rec(1, dev={"a": 1.0}))
    with pytest.raises(ValueError, match="metric keys changed"):
        push(lag, rec(2, dev={"b": 1.0}))


def test_the_pipeline_itself_makes_no_host_read_before_the_resolve():
    lag = LaggedMetrics(make_event=LagEvents())
    with SyncCensus(count_cpu=True) as census:
        for s in range(1, 6):
            push(lag, rec(s))
            lag.poll()
        census_before_flush = census.total()
        lag.flush()
    assert census_before_flush == 0, census.summary()
    assert census.allowed["lagged_metrics"] == 5  # the reads are the sanctioned boundary ones


# ------------------------------------------------------------------ poll(keep=N) is deterministic
def _filled(n, make_event):
    lag = LaggedMetrics(make_event=make_event)
    for i in range(1, n + 1):
        push(lag, rec(i, loss=float(i)))
    return lag


class NeverDone(types_event):
    """An event the GPU never finished by itself: only ``synchronize`` completes it."""

    def record(self):
        pass


def test_keep_resolves_exactly_all_but_n_windows_whatever_the_events_say():
    from primus.backends.diffusion.diffusers.sync_free.pipeline import _HostEvent

    for factory in (lambda: _HostEvent(), LagEvents(), lambda: NeverDone(None)):
        lag = _filled(4, factory)
        assert [r.step for r in lag.poll(keep=1)] == [1, 2, 3]  # never 4, even if its event is complete
        assert lag.in_flight == 1
        assert [r.step for r in lag.poll(keep=1)] == []
        push(lag, rec(5))
        assert [r.step for r in lag.poll(keep=1)] == [4]
        assert [r.step for r in lag.poll(keep=0)] == [5]


def test_keep_never_asks_the_event_whether_it_is_done_and_waits_on_the_old_ones():
    ev = LagEvents()
    lag = _filled(3, ev)
    queried = []
    for e in ev.made:
        orig = e.query
        e.query = lambda orig=orig: queried.append(1) or orig()
    got = lag.poll(keep=1)
    assert [r.step for r in got] == [1, 2] and queried == []
    assert [e.synced for e in ev.made] == [1, 1, 0]  # a blocking wait on exactly the resolved windows


def test_without_keep_the_poll_still_follows_the_event():
    ev = LagEvents()
    lag = _filled(3, ev)
    assert [r.step for r in lag.poll()] == [1, 2]  # step 3's event is pending
    assert [e.synced for e in ev.made] == [0, 0, 0]
