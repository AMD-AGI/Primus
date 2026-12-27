###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_pp.virtual.timing: replay``: the schedule simulator (closed forms, torch's own simulator, the idle gaps), the host
and the device wait (fakes: no GPU here) and the runner that inserts the gaps before its receives."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.distributed as dist  # noqa: E402

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    slice_runner as sr,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures.torch_caps import (  # noqa: E402
    requires_torch_pipelining,
)


def _uniform(tf=1.0, tb=2.0, V=1):
    """The cost of one chunk when a stage costs ``tf`` forward and ``tb`` backward (``I`` and ``W`` half of ``B`` each)."""
    cost = {"F": tf, "B": tb, "I": tb / 2, "W": tb / 2}
    return lambda kind, stage: cost[kind] / V


# ------------------------------------------------------------------------------------------------ closed forms


@requires_torch_pipelining
@pytest.mark.parametrize("ratio", [(1.0, 1.0), (1.0, 2.0), (3.0, 5.0)])
@pytest.mark.parametrize("pp", [2, 4, 8])
@pytest.mark.parametrize("micro", [8, 16, 32])
def test_1f1b_idle_fraction_is_the_closed_form_on_every_rank(pp, micro, ratio):
    """Uniform costs: the idle time of every rank is ``(p - 1)(tf + tb)`` of a step of ``(M + p - 1)(tf + tb)``."""
    sim = sr.simulate_schedule("1f1b", pp, 1, micro, _uniform(*ratio))
    want = (pp - 1) / (micro + pp - 1)
    assert [abs(sim.idle_fraction(r) - want) for r in range(pp)] == pytest.approx([0.0] * pp, abs=1e-9)
    assert sim.makespan == pytest.approx((micro + pp - 1) * sum(ratio), abs=1e-9)


@requires_torch_pipelining
@pytest.mark.parametrize("ratio", [(1.0, 1.0), (1.0, 2.0)])
@pytest.mark.parametrize("V", [2, 4])
@pytest.mark.parametrize("pp", [2, 4])
@pytest.mark.parametrize("micro", [4, 8, 16, 32])
def test_interleaved_idle_fraction_is_the_closed_form_on_every_rank(pp, V, micro, ratio):
    """Uniform costs, ``V`` chunks of ``1/V`` of a stage: the idle time of every rank is ``(p - 1)(tf + tb) / V``."""
    sim = sr.simulate_schedule("interleaved", pp, V, micro, _uniform(*ratio, V=V))
    idle = (pp - 1) / V
    want = idle / (micro + idle)
    assert [abs(sim.idle_fraction(r) - want) for r in range(pp)] == pytest.approx([0.0] * pp, abs=1e-9)


@requires_torch_pipelining
@pytest.mark.parametrize("pp", [2, 4])
@pytest.mark.parametrize("micro", [8, 16, 32])
def test_zbv_idles_less_than_interleaved_and_1f1b_and_less_with_more_micro_batches(pp, micro):
    zbv = sr.simulate_schedule("zbv", pp, 2, micro, _uniform(V=2))
    inter = sr.simulate_schedule("interleaved", pp, 2, micro, _uniform(V=2))
    one = sr.simulate_schedule("1f1b", pp, 1, micro, _uniform())
    for r in range(pp):
        assert zbv.idle_fraction(r) < inter.idle_fraction(r) < one.idle_fraction(r)
    if micro > 8:
        smaller = sr.simulate_schedule("zbv", pp, 2, micro // 2, _uniform(V=2))
        assert max(zbv.idle_fraction(r) for r in range(pp)) < min(smaller.idle_fraction(r) for r in range(pp))


@requires_torch_pipelining
@pytest.mark.parametrize("pp", [2, 4])
def test_p2p_latency_delays_each_rank_start_by_one_hop_per_stage_and_never_shortens_the_step(pp):
    base = sr.simulate_schedule("1f1b", pp, 1, 8, _uniform())
    slow = sr.simulate_schedule("1f1b", pp, 1, 8, _uniform(), p2p=0.25)
    for r in range(pp):
        assert slow.ranks[r][0].start == pytest.approx(
            r * (1.0 + 0.25), abs=1e-9
        )  # the first forward reaches rank r after r hops
        assert base.ranks[r][0].start == pytest.approx(r * 1.0, abs=1e-9)
    assert slow.makespan > base.makespan
    assert all(
        slow.busy(r) == pytest.approx(base.busy(r), abs=1e-9) for r in range(pp)
    )  # the latency is idle time, not work


# ------------------------------------------------------------------------------------------------ torch's own simulator


def _torch_grid(schedule, pp, V, micro):
    """What torch's ``_simulate_comms_compute`` makes of the lowered action lists: per rank the step of every action."""
    from torch.distributed.pipelining.schedules import _simulate_comms_compute

    lists = sr._comm_lists(schedule, pp, V, micro)
    rank_of = sr.stage_ranks(pp, V, schedule)
    grid = _simulate_comms_compute({r: list(v) for r, v in lists.items()}, lambda s: rank_of[s], pp * V)
    return {
        r: {
            (a.computation_type.value, a.stage_index, a.microbatch_index): step
            for step, a in enumerate(row)
            if a is not None
        }
        for r, row in grid.items()
    }, {r: sum(1 for a in row if a is None) for r, row in grid.items()}


@requires_torch_pipelining
@pytest.mark.parametrize(
    "schedule,pp,V",
    [("zbv", 2, 2), ("zbv", 4, 2), ("interleaved", 2, 2), ("interleaved", 4, 2), ("1f1b", 4, 1)],
)
@pytest.mark.parametrize("micro", [4, 8, 16])
def test_the_lockstep_simulation_starts_every_action_at_the_step_torch_simulator_does(schedule, pp, V, micro):
    """The same engine with torch's model of time (every action of the lowered list, sends and receives included, is one step; a
    receive waits for the matching send to have started) puts each action at the step of torch's own ``_simulate_comms_compute``: the
    start of every action and so the idle steps of every rank are torch's, for ZBV and for the schedules that have a closed form.
    """
    if schedule == "1f1b" and micro < pp:
        pytest.skip("1f1b needs M >= pp")
    steps, nones = _torch_grid(schedule, pp, V, micro)
    sim = sr.simulate_schedule(schedule, pp, V, micro, lockstep=True)
    for r in range(pp):
        assert {a.action: a.start for a in sim.ranks[r]} == {k: float(v) for k, v in steps[r].items()}
        last = max(a.end for a in sim.ranks[r])
        assert last - len(sim.ranks[r]) == nones[r]  # the idle steps (None entries) of the rank are torch's
    assert sim.makespan == max(max(v.values()) for v in steps.values()) + 1


# ------------------------------------------------------------------------------------------------ gaps


@requires_torch_pipelining
@pytest.mark.parametrize(
    "schedule,pp,V",
    [("1f1b", 4, 1), ("interleaved", 4, 2), ("zbv", 4, 2), ("zbv", 2, 2), ("interleaved", 2, 4)],
)
def test_gaps_come_only_before_actions_that_receive_and_add_up_to_the_idle_time(schedule, pp, V):
    micro = 8
    rank_of = sr.stage_ranks(pp, V, schedule)
    costs = lambda kind, s: {"F": 1.0, "B": 2.0, "I": 1.1, "W": 0.9}[kind] * (1.0 + 0.07 * s)  # noqa: E731
    sim = sr.simulate_schedule(schedule, pp, V, micro, costs, p2p=0.05)
    for r in range(pp):
        gaps = sim.gaps(r)
        assert gaps, "every rank of a pipeline waits for a neighbour somewhere"
        assert all(sr.receives(a, pp * V, rank_of) for a in gaps)
        tail = sim.makespan - sim.ranks[r][-1].end
        assert sum(gaps.values()) + tail == pytest.approx(sim.idle(r), abs=1e-9)
        # the rank's compute actions are exactly torch's order
        assert [a.action for a in sim.ranks[r]] == sr.torch_pipeline_order(schedule, pp, V, micro, r)


@requires_torch_pipelining
def test_the_v_turn_hand_over_inside_a_rank_has_no_gap():
    """In the V placement the last stage of rank 0 follows stage ``2p - 2`` of rank 1 (a receive) but rank ``p - 1`` holds stages
    ``p - 1`` and ``p`` side by side: its forward of ``p`` after ``p - 1`` is a local hand-over."""
    pp = 4
    sim = sr.simulate_schedule("zbv", pp, 2, 8, _uniform(V=2))
    turn = pp - 1  # the rank that holds the stages pp - 1 and pp
    assert sr.stage_ranks(pp, 2, "zbv")[turn] == sr.stage_ranks(pp, 2, "zbv")[turn + 1] == pp - 1
    assert not any(a[1] == turn + 1 and a[0] == "F" for a in sim.gaps(pp - 1))
    assert not any(a[1] == turn and a[0] in ("I", "B") for a in sim.gaps(pp - 1))


@requires_torch_pipelining
def test_the_simulation_is_deterministic_for_a_seed_and_the_seed_only_matters_with_jitter():
    kw = dict(schedule="zbv", pp=4, V=2, microbatches=8, costs=_uniform(V=2))
    a = sr.simulate_schedule(**kw, jitter=0.1, seed=3)
    b = sr.simulate_schedule(**kw, jitter=0.1, seed=3)
    c = sr.simulate_schedule(**kw, jitter=0.1, seed=4)
    assert a.ranks == b.ranks and a.makespan == b.makespan
    assert a.ranks != c.ranks
    assert sr.simulate_schedule(**kw, seed=1).ranks == sr.simulate_schedule(**kw, seed=2).ranks
    assert sr.simulate_schedule(**kw).ranks == sr.simulate_schedule(**kw, jitter=0.0, seed=9).ranks


@requires_torch_pipelining
def test_the_simulator_refuses_what_it_cannot_run():
    with pytest.raises(ValueError, match="needs costs"):
        sr.simulate_schedule("zbv", 2, 2, 4)
    with pytest.raises(ValueError, match="jitter must be >= 0"):
        sr.simulate_schedule("zbv", 2, 2, 4, _uniform(V=2), jitter=-0.1)
    with pytest.raises(ValueError, match="negative"):
        sr.simulate_schedule("zbv", 2, 2, 4, lambda kind, stage: -1.0)
    with pytest.raises(ValueError, match="1f1b needs microbatches >= pp"):
        sr.simulate_schedule("1f1b", 4, 1, 2, _uniform())


def test_the_cost_table_is_the_median_per_kind_and_stage_and_fills_the_stages_it_did_not_see_with_the_mean():
    times = [
        (("F", 1, 0), 1.0),
        (("F", 1, 1), 5.0),
        (("F", 1, 2), 3.0),
        (("B", 1, 0), 4.0),
        (("F", 5, 0), 7.0),
        (("UNSHARD", 1, None), 99.0),
    ]
    table = sr.cost_table(times, 8)
    assert table[("F", 1)] == 3.0 and table[("F", 5)] == 7.0 and table[("B", 1)] == 4.0
    assert table[("F", 0)] == table[("F", 7)] == 5.0  # the mean of the stages that have it (3 and 7)
    assert table[("B", 6)] == 4.0
    assert not any(k[0] == "UNSHARD" for k in table)


# ------------------------------------------------------------------------------------------------ the waits


def test_the_host_waiter_sleeps_on_the_cpu_and_not_for_nothing():
    slept = []
    waiter = sr.HostWaiter(sleep=slept.append)
    waiter.prepare()
    waiter.wait(0.0)
    waiter.wait(0.25)
    assert slept == [0.25]


class _FakeDevice:
    """A device whose sleep op takes ``cycles / rate`` seconds of its own clock; events stamp that clock (ms)."""

    def __init__(self, rate=2_000_000_000.0):
        self.rate, self.now, self.ops = rate, 0.0, []

    def sleep_op(self, cycles):
        self.ops.append(cycles)
        self.now += cycles / self.rate

    def event(self):
        dev = self

        class Event:
            def record(self):
                self.t = dev.now

            def synchronize(self):
                pass

            def elapsed_time(self, other):
                return (other.t - self.t) * 1000.0

        return Event()


def test_the_device_waiter_calibrates_the_sleep_op_once_and_waits_on_the_device_not_the_host():
    dev = _FakeDevice()
    waiter = sr.DeviceWaiter("cuda", sleep_op=dev.sleep_op, event=dev.event)
    rate = waiter.prepare()
    assert rate == pytest.approx(dev.rate, rel=1e-9)
    ops = len(dev.ops)
    assert waiter.prepare() == rate and len(dev.ops) == ops  # once per run
    waiter.wait(0.5)
    assert dev.ops[-1] == int(round(0.5 * dev.rate))
    waiter.wait(0.0)
    assert len(dev.ops) == ops + 1  # nothing was enqueued for no gap
    assert waiter.measure(0.125) == pytest.approx(0.125, rel=1e-6)
    assert not hasattr(waiter, "sleep")  # no host sleep on this path


def test_the_device_waiter_calibrates_by_itself_before_the_first_wait():
    dev = _FakeDevice(rate=1.0e9)
    waiter = sr.DeviceWaiter("cuda", sleep_op=dev.sleep_op, event=dev.event)
    waiter.wait(0.01)
    assert waiter.cycles_per_second == pytest.approx(1.0e9, rel=1e-9) and dev.ops[-1] == int(
        round(0.01 * 1.0e9)
    )


def test_the_runner_picks_a_device_wait_on_cuda_and_a_host_wait_on_the_cpu():
    cfg = sr.SliceConfig.from_mapping(
        dict(pp=2, V=1, rank=1, schedule="1f1b", microbatches=4, timing="replay")
    )
    cpu = sr.SliceRunner.__new__(sr.SliceRunner)
    cpu.device = torch.device("cpu")
    cpu.cfg = cfg
    cpu._init_replay(sr.ReplayTiming(), None)
    assert isinstance(cpu._waiter, sr.HostWaiter)
    gpu = sr.SliceRunner.__new__(sr.SliceRunner)
    gpu.device = torch.device("cuda")
    gpu.cfg = cfg
    gpu._init_replay(sr.ReplayTiming(), None)
    assert isinstance(gpu._waiter, sr.DeviceWaiter) and gpu._waiter.cycles_per_second is None


# ------------------------------------------------------------------------------------------------ the runner


@pytest.fixture
def world_of_one(tmp_path):
    # a file rendezvous: a port picked with bind(0) and closed again can be claimed by a test running in parallel before this one binds it
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'rendezvous'}", rank=0, world_size=1)
    try:
        from primus.backends.diffusion.diffusers import components

        components.load_all()
        yield
    finally:
        options.load({})
        dist.destroy_process_group()


class _FakeClock:
    """A host clock that only the fake sleep advances."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def _runner(world, rank, schedule="1f1b", pp=2, V=1, micro=4, timing="replay", **kw):
    from tests.unit_tests.backends.diffusion.diffusers.distributed import (
        slice_worker as sw,
    )

    spec = dict(model="wan", schedule=schedule, M=micro, layers=pp * V)
    sw._load_options(spec)
    cfg = sr.SliceConfig.from_mapping(
        dict(pp=pp, V=V, rank=rank, schedule=schedule, microbatches=micro, timing=timing)
    )
    model = sw._build(spec, cfg)
    runner = sr.SliceRunner(cfg, model, loss_fn=sw.loss_fn, carry_meta=sw._carry_meta(spec), **kw)
    arg_mbs, kwarg_mbs = sw._inputs(spec, model, cfg)
    return runner, arg_mbs, kwarg_mbs, cfg


def _all_costs(pp, V, schedule, tf=0.04, tb=0.08):
    kinds = ("F", "I", "W") if schedule == "zbv" else ("F", "B")
    one = {"F": tf, "B": tb, "I": tb / 2, "W": tb / 2}
    return {(k, s): one[k] * (1.0 + 0.1 * s) for k in kinds for s in range(pp * V)}


@requires_torch_pipelining
@pytest.mark.parametrize(
    "schedule,pp,V,rank", [("1f1b", 2, 1, 1), ("1f1b", 2, 1, 0), ("interleaved", 2, 2, 1), ("zbv", 2, 2, 1)]
)
def test_the_runner_asks_for_the_simulators_gap_before_each_receive_and_nowhere_else(
    world_of_one, schedule, pp, V, rank
):
    clock = _FakeClock()
    waiter = sr.HostWaiter(sleep=clock.sleep, clock=clock)
    costs = _all_costs(pp, V, schedule)
    runner, arg_mbs, kwarg_mbs, cfg = _runner(
        world_of_one, rank, schedule, pp, V, replay=sr.ReplayTiming(costs=costs), waiter=waiter
    )
    sim = sr.simulate_schedule(schedule, pp, V, cfg.microbatches, lambda k, s: costs[(k, s)])
    want = sim.gaps(rank)
    assert runner.simulation.ranks == sim.ranks and runner._plan == want

    result = runner.step(arg_mbs, kwarg_mbs)
    assert result.replayed and [a for a, _, _ in result.gaps] == [a for a in result.trace if a in want]
    assert {a: req for a, req, _ in result.gaps} == want
    assert [got for _, _, got in result.gaps] == pytest.approx(
        [req for _, req, _ in result.gaps], abs=1e-9
    )  # the fake clock saw the sleeps
    assert sum(want.values()) == pytest.approx(clock.now, abs=1e-9)


@requires_torch_pipelining
def test_the_gaps_are_not_part_of_an_action_time(world_of_one):
    """A real host sleep (small costs): the step takes at least the sum of the gaps, the recorded action times do not contain it."""
    import time

    waiter = sr.HostWaiter()
    costs = _all_costs(2, 1, "1f1b", tf=0.05, tb=0.1)
    runner, arg_mbs, kwarg_mbs, cfg = _runner(
        world_of_one, 1, replay=sr.ReplayTiming(costs=costs), waiter=waiter
    )
    asked = sum(runner._plan.values())
    assert asked >= 0.05 - 1e-9
    t0 = time.perf_counter()
    result = runner.step(arg_mbs, kwarg_mbs)
    wall = time.perf_counter() - t0
    assert wall >= asked
    assert sum(t for _, t in result.times) <= wall - 0.9 * asked
    assert sum(got for _, _, got in result.gaps) == pytest.approx(asked, rel=0.2)


@requires_torch_pipelining
def test_every_gap_comes_before_a_receive_of_that_action(world_of_one, monkeypatch):
    clock = _FakeClock()
    waiter = sr.HostWaiter(sleep=clock.sleep, clock=clock)
    log = []
    original_sleep = waiter.sleep
    waiter.sleep = lambda seconds: (log.append("gap"), original_sleep(seconds))[1]
    for name in ("recv_forward", "recv_backward"):
        original = getattr(sr.SyntheticNeighbours, name)
        monkeypatch.setattr(
            sr.SyntheticNeighbours,
            name,
            lambda self, stage, mb, _o=original, _n=name: (log.append(_n), _o(self, stage, mb))[1],
        )
    costs = _all_costs(2, 1, "1f1b")
    runner, arg_mbs, kwarg_mbs, cfg = _runner(
        world_of_one, 1, replay=sr.ReplayTiming(costs=costs), waiter=waiter
    )
    result = runner.step(arg_mbs, kwarg_mbs)
    assert result.gaps
    for i, entry in enumerate(log):
        if entry == "gap":
            assert log[i + 1] in ("recv_forward", "recv_backward")  # the gap, then the receive it waits for
    assert log.count("gap") == len(result.gaps)


@requires_torch_pipelining
def test_without_costs_the_first_step_measures_them_and_the_next_step_has_the_gaps(world_of_one):
    clock = _FakeClock()
    waiter = sr.HostWaiter(sleep=clock.sleep, clock=clock)
    runner, arg_mbs, kwarg_mbs, cfg = _runner(world_of_one, 1, replay=sr.ReplayTiming(), waiter=waiter)
    assert runner._plan is None and runner.simulation is None
    first = runner.step(arg_mbs, kwarg_mbs)
    assert not first.replayed and first.gaps == [] and clock.now == 0.0
    assert runner.simulation is not None
    table = sr.cost_table(first.times, cfg.n_stages)
    sim = sr.simulate_schedule("1f1b", 2, 1, 4, lambda k, s: table[(k, s)])
    assert runner._plan == sim.gaps(1) and runner._plan
    second = runner.step(arg_mbs, kwarg_mbs)
    assert second.replayed and {a: req for a, req, _ in second.gaps} == runner._plan
    assert clock.now == pytest.approx(sum(runner._plan.values()), abs=1e-9)
    # the gaps do not change what the step computes
    assert [float(second.losses[i]) for i in sorted(second.losses)] == [
        float(first.losses[i]) for i in sorted(first.losses)
    ]


@requires_torch_pipelining
def test_calibration_over_two_steps_pools_the_records(world_of_one):
    runner, arg_mbs, kwarg_mbs, cfg = _runner(
        world_of_one,
        1,
        replay=sr.ReplayTiming(calibration_steps=2),
        waiter=sr.HostWaiter(sleep=lambda s: None),
    )
    assert not runner.step(arg_mbs, kwarg_mbs).replayed
    assert runner._plan is None
    assert not runner.step(arg_mbs, kwarg_mbs).replayed
    assert runner._plan is not None
    assert runner.step(arg_mbs, kwarg_mbs).replayed


class _TickClock:
    """A host clock that advances ``tick`` seconds on every read: a timed action (a start and a stop) takes exactly ``tick`` seconds."""

    def __init__(self):
        self.now, self.tick = 0.0, 1.0

    def __call__(self):
        self.now += self.tick
        return self.now


def _ticking_runner(world, monkeypatch, ticks, **replay):
    """A ``timing: replay`` runner of rank 1 whose action timers read ``ticks`` (the step's own timer has no clock of its own)."""

    class _Timer(sr.ActionTimer):
        def __init__(self, device="cpu", clock=None, event=None):
            super().__init__(device, clock if clock is not None else ticks, event)

    monkeypatch.setattr(sr, "ActionTimer", _Timer)
    return _runner(
        world, 1, replay=sr.ReplayTiming(**replay), waiter=sr.HostWaiter(sleep=lambda s: None, clock=ticks)
    )


@requires_torch_pipelining
def test_the_warm_up_steps_are_not_measured_for_the_cost_table(world_of_one, monkeypatch):
    """Step 1 of a GPU run carries lazy initialisation and first launches (here: three times slower than the steps after it): the real
    run's records skip it, and so must the costs the gaps scale with."""
    want = {
        tick: sr.simulate_schedule("1f1b", 2, 1, 4, lambda k, s, t=tick: t).gaps(1) for tick in (1.0, 3.0)
    }
    assert want[1.0] and want[1.0] != want[3.0]
    plans = {}
    for warmup in (0, 1):
        clock = _TickClock()
        runner, arg_mbs, kwarg_mbs, _ = _ticking_runner(world_of_one, monkeypatch, clock, warmup_steps=warmup)
        replayed = []
        for tick in (3.0, 1.0, 1.0, 1.0):  # step 1 is the slow one
            clock.tick = tick
            replayed.append(runner.step(arg_mbs, kwarg_mbs).replayed)
            plans[warmup, len(replayed)] = runner._plan
        assert replayed == ([False, True, True, True] if warmup == 0 else [False, False, True, True])
    assert plans[0, 1] == want[3.0]  # no warm-up: the slow step is the cost table
    assert plans[1, 1] is None and plans[1, 2] == want[1.0]  # one warm-up step: the cost table is step 2's


@requires_torch_pipelining
def test_the_warm_up_comes_before_every_calibration_step(world_of_one, monkeypatch):
    clock = _TickClock()
    runner, arg_mbs, kwarg_mbs, _ = _ticking_runner(
        world_of_one, monkeypatch, clock, warmup_steps=2, calibration_steps=2
    )
    seen = []
    for tick in (9.0, 9.0, 1.0, 1.0, 1.0):
        clock.tick = tick
        seen.append((runner.step(arg_mbs, kwarg_mbs).replayed, runner._plan is not None))
    assert seen == [(False, False), (False, False), (False, False), (False, True), (True, True)]
    want = sr.simulate_schedule("1f1b", 2, 1, 4, lambda k, s: 1.0).gaps(1)
    assert runner._plan == want


@requires_torch_pipelining
def test_the_gaps_are_deterministic_for_a_seed_and_do_not_depend_on_the_host(world_of_one):
    plans = []
    for seed in (5, 5, 6):
        runner, *_ = _runner(
            world_of_one,
            1,
            replay=sr.ReplayTiming(costs=_all_costs(2, 1, "1f1b"), jitter=0.2, seed=seed),
            waiter=sr.HostWaiter(sleep=lambda s: None),
        )
        plans.append(runner._plan)
    assert plans[0] == plans[1] and plans[0] != plans[2]


@requires_torch_pipelining
def test_timing_free_runs_without_a_waiter_a_plan_or_a_gap_record(world_of_one):
    runner, arg_mbs, kwarg_mbs, cfg = _runner(world_of_one, 1, timing="free")
    assert runner.replay is None and runner._plan is None and not hasattr(runner, "_waiter")
    result = runner.step(arg_mbs, kwarg_mbs)
    assert result.gaps == [] and not result.replayed


@requires_torch_pipelining
def test_replay_keywords_without_timing_replay_are_refused_and_so_are_missing_costs(world_of_one):
    with pytest.raises(ValueError, match="for timing: replay"):
        _runner(world_of_one, 1, timing="free", replay=sr.ReplayTiming())
    with pytest.raises(ValueError, match="for timing: replay"):
        _runner(world_of_one, 1, timing="free", waiter=sr.HostWaiter())
    with pytest.raises(ValueError, match="has no cost for the action"):
        _runner(world_of_one, 1, replay=sr.ReplayTiming(costs={("F", 0): 1.0}))
    with pytest.raises(ValueError, match="p2p and jitter must be >= 0"):
        _runner(world_of_one, 1, replay=sr.ReplayTiming(p2p=-1.0))
    with pytest.raises(ValueError, match="calibration_steps must be >= 1"):
        _runner(world_of_one, 1, replay=sr.ReplayTiming(calibration_steps=0))
    with pytest.raises(ValueError, match="warmup_steps must be >= 0"):
        _runner(world_of_one, 1, replay=sr.ReplayTiming(warmup_steps=-1))
