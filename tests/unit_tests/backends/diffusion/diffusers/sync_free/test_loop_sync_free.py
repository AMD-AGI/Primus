###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The sync-free training loop against the sync loop (CPU, tiny Wan, the real objective and engine).

Equal where the design says equal: loss / grad-norm / lr history and final weights bitwise when no step is dropped, and the
same skip behaviour for an injected non-finite step. Different where the design says different (documented in
``TrainerLoop._consume``): the metrics reach the host a step late, a guard that needs the loss decides a step late, the
LR schedule advances on a dropped step.
"""

import math
import os

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.engine import (  # noqa: E402
    DiffusersEngine,
    EngineConfig,
)
from primus.backends.diffusion.diffusers.protocols import (  # noqa: E402
    BaseStepCallback,
    ExtensionPoints,
)
from primus.backends.diffusion.diffusers.resilience.spike import (  # noqa: E402
    LossSpikeGuard,
)
from primus.backends.diffusion.diffusers.sync_free import SyncCensus  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)
from tests.unit_tests.backends.diffusion.diffusers.resilience.helpers import (  # noqa: E402
    build_loop,
    make_batch,
    params,
)
from tests.unit_tests.backends.diffusion.diffusers.sync_free.test_pipeline import (  # noqa: E402
    LagEvents,
)


def engine(sync_free, ext, impl="fused", **kw):
    eng = DiffusersEngine(
        tm.tiny_wan(0),
        EngineConfig(lr=3e-3, optimizer_impl=impl, sync_free=sync_free, **kw),
        extension_points=ext,
    )
    eng.initialize()
    return eng


def loop(steps, sync_free, *, ext=None, poison=(), lag=False, interval=1, impl="fused", eng_kw=None, **kw):
    ext = ext or ExtensionPoints()

    def make(i):
        b = make_batch(i)
        if i in poison:
            b["latents"] = b["latents"] * float("nan")
        return b

    return build_loop(
        steps,
        ext=ext,
        make=make,
        engine=engine(sync_free, ext, impl, **(eng_kw or {})),
        sync_free=sync_free,
        metrics_interval=interval,
        lagged_event=LagEvents() if lag else None,
        **kw,
    )


def same_value(a, b):
    return (a == b) or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))


def same_history(h1, h2):
    assert len(h1) == len(h2)
    for a, b in zip(h1, h2):
        assert set(a) == set(b), (sorted(a), sorted(b))
        assert all(same_value(a[k], b[k]) for k in a), (a, b)


def same_weights(l1, l2):
    for n, p in params(l1.engine).items():
        assert torch.equal(p, params(l2.engine)[n]), n


# ------------------------------------------------------------------ equivalence
@pytest.mark.parametrize("interval", [1, 3])
@pytest.mark.parametrize("accum", [1, 2])
@pytest.mark.parametrize("lag", [False, True])
def test_history_and_weights_are_bitwise_the_sync_loops(interval, accum, lag):
    ref = loop(7, False, grad_accum=accum)
    sf = loop(7, True, interval=interval, lag=lag, grad_accum=accum)
    h_ref, h_sf = ref.run(resume=False), sf.run(resume=False)
    same_history(h_ref, h_sf)
    assert sf.history_steps == list(range(1, 8))
    same_weights(ref, sf)
    assert ref.engine.global_step == sf.engine.global_step == 7 and sf.engine.skipped_steps == 0


@pytest.mark.parametrize("impl", ["fused", "local_shard"])
@pytest.mark.parametrize("interval", [1, 2])
def test_an_injected_nonfinite_step_is_skipped_exactly_as_the_sync_loop_skips_it(impl, interval):
    ref = loop(8, False, poison=(3,), impl=impl)
    sf = loop(8, True, poison=(3,), impl=impl, interval=interval, lag=True)
    h_ref, h_sf = ref.run(resume=False), sf.run(resume=False)
    same_history(h_ref, h_sf)  # skipped=1.0 on step 4, grad_norm and loss NaN there, bitwise elsewhere
    assert [m.get("skipped") for m in h_sf].count(1.0) == 1 and h_sf[3]["skipped"] == 1.0
    same_weights(ref, sf)
    # Adam state (moments and step) is bitwise the sync loop's: the dropped step touched none of it
    for p, q in zip(ref.engine.module.parameters(), sf.engine.module.parameters()):
        for k in ("exp_avg", "exp_avg_sq", "step"):
            assert torch.equal(ref.engine.optimizer.state[p][k], sf.engine.optimizer.state[q][k]), k
    assert ref.engine.global_step == sf.engine.global_step == 7
    assert sf.engine.skipped_steps == 1  # the device counter, read at the end of the run


def test_the_metrics_of_step_k_reach_history_only_after_step_k_plus_1_was_enqueued():
    seen = []

    class Watch(BaseStepCallback):
        def on_step_end(self, trainer, step, metrics):
            seen.append((step, list(trainer.history_steps)))

    ext = ExtensionPoints()
    ext.add_step_callback(Watch())
    sf = loop(4, True, ext=ext, lag=True)
    sf.run(resume=False)
    # step k is resolved at the end of step k+1, after that step's callbacks ran: at on_step_end(k+1) the history
    # holds steps up to k-1
    assert seen == [(1, []), (2, []), (3, [1]), (4, [1, 2])]
    assert sf.history_steps == [1, 2, 3, 4]  # the train end flushed the last one


def test_with_no_loss_guard_the_loop_makes_no_host_read_between_steps():
    sf = loop(7, True, lag=True)
    with SyncCensus(count_cpu=True) as census:
        sf.census = census
        sf.run(resume=False)
    assert census.steady_state(skip=1) == 0, census.summary()
    assert (
        census.allowed["lagged_metrics"] == 7 and census.allowed["engine_counters"] == 1
    )  # flush reads only


def test_the_sync_loop_under_the_census_is_loud():
    ref = loop(4, False)
    with SyncCensus(count_cpu=True) as census:
        ref.census = census
        ref.run(resume=False)
    assert census.steady_state(skip=1) > 0


# ------------------------------------------------------------------ guards, lagged
class Guard:
    def __init__(self, at, action, needs_loss):
        self.at, self.action, self.needs_loss, self.seen = at, action, needs_loss, []

    def check(self, trainer, step, loss):
        self.seen.append((step, loss))
        return self.action if step == self.at else None


def test_a_guard_without_the_loss_stops_before_the_update_exactly_like_the_sync_loop():
    ext = ExtensionPoints()
    g = Guard(3, "stop", needs_loss=False)
    ext.add_step_guard(g)
    sf = loop(10, True, ext=ext, lag=True)
    sf.run(resume=False)
    assert sf.step == 2 and sf.stopped and sf.history_steps == [1, 2]
    assert all(math.isnan(l) for _, l in g.seen)  # it was never handed a real loss
    ref = loop(2, False)
    ref.run(resume=False)
    same_weights(ref, sf)


def test_a_loss_guard_stop_is_taken_at_the_lagged_step_and_the_saved_weights_are_the_next_steps(tmp_path):
    ext = ExtensionPoints()
    g = Guard(3, "stop", needs_loss=True)
    ext.add_step_guard(g)
    sf = loop(10, True, ext=ext, lag=True, out=tmp_path)
    sf.run(resume=False)
    # the loss of step 3 reached the host when step 4 had been enqueued (the loss guard holds the read to exactly one
    # step behind): step 3's update, and step 4's, are applied; the final checkpoint is step_4
    assert sf.stopped and sf.step == 4 and [s for s, _ in g.seen] == [1, 2, 3]
    assert sf.history_steps == [1, 2, 3, 4] and all(math.isfinite(l) for _, l in g.seen)
    assert os.path.exists(tmp_path / "step_4" / "COMPLETE")
    ref = loop(4, False)
    ref.run(resume=False)
    same_weights(ref, sf)  # the weights are those of a 4-step run
    assert sf.engine.global_step == 4


def test_a_loss_guard_sees_the_same_losses_as_the_sync_loop_would():
    g_sf, g_ref = Guard(99, "stop", True), Guard(99, "stop", True)
    e1, e2 = ExtensionPoints(), ExtensionPoints()
    e1.add_step_guard(g_ref)
    e2.add_step_guard(g_sf)
    h_ref = loop(6, False, ext=e1).run(resume=False)
    h_sf = loop(6, True, ext=e2, lag=True).run(resume=False)
    assert g_ref.seen == g_sf.seen == [(i + 1, h_ref[i]["loss"]) for i in range(6)] or [
        s for s, _ in g_sf.seen
    ] == [1, 2, 3, 4, 5, 6]
    assert [l for _, l in g_sf.seen] == [l for _, l in g_ref.seen]  # bitwise


def _spiky(at):
    def make(i):
        b = make_batch(i)
        if i == at:
            b["latents"] = b["latents"] * 1e3
        return b

    return make


def test_a_lagged_rollback_restores_the_checkpoint_and_skips_the_bad_window(tmp_path):
    seen = []

    def make(i):
        seen.append(i)
        return _spiky(6)(i)

    ext = ExtensionPoints()
    ext.add_step_guard(LossSpikeGuard(factor=4.0, action="rollback", min_steps=3))
    # the registered guard of the real path is an adapter with needs_loss; here the guard object itself reads the loss
    ext.step_guards[0].needs_loss = True
    sf = build_loop(
        10,
        ext=ext,
        make=make,
        out=tmp_path,
        save_steps=4,
        engine=engine(True, ext),
        sync_free=True,
        lagged_event=LagEvents(),
    )
    hist = sf.run(resume=False)
    assert sf.rollbacks == 1 and sf.step == 10
    assert sf.history_steps == list(range(1, 11)) and len(hist) == 10  # the spiky step is not in the history
    assert all(m["loss"] < 100 * hist[0]["loss"] for m in hist)  # the 1e3-scaled batch was never recorded
    assert seen.count(6) == 2  # read for the spike, read while skipping, never trained on again
    # the step after the spike was already enqueued when the rollback fired (decision one step late): it was replayed
    assert seen.count(7) == 2


def test_a_rollback_decided_at_a_save_boundary_skips_that_save(tmp_path):
    ext = ExtensionPoints()
    ext.add_step_guard(LossSpikeGuard(factor=4.0, action="rollback", min_steps=3))
    ext.step_guards[0].needs_loss = True
    saved = []

    class Saves(BaseStepCallback):
        def on_checkpoint(self, trainer, step, path):
            saved.append(step)

    ext.add_step_callback(Saves())
    sf = build_loop(
        9,
        ext=ext,
        make=_spiky(7),  # step 8 is bad; with save_steps=4 the boundary at step 8 flushes it before saving
        out=tmp_path,
        save_steps=4,
        engine=engine(True, ext),
        sync_free=True,
        lagged_event=LagEvents(),
    )
    sf.run(resume=False)
    assert sf.rollbacks == 1
    assert saved.count(8) == 1  # step 8 was saved once, after the replay; never the rejected weights
    assert os.path.exists(tmp_path / "step_8" / "COMPLETE")


def test_a_late_skip_cannot_be_undone_and_is_recorded():
    ext = ExtensionPoints()
    ext.add_step_guard(Guard(3, "skip", needs_loss=True))
    sf = loop(5, True, ext=ext, lag=True)
    hist = sf.run(resume=False)
    assert hist[2].get("skip_late") == 1.0 and "skipped" not in hist[2]
    assert sf.engine.global_step == 5  # the update was applied


# ------------------------------------------------------------------ MLPerf mode: lagged raise
def test_mlperf_mode_raises_one_step_late_with_the_weights_clean():
    sf = loop(8, True, poison=(3,), lag=True, eng_kw={"skip_nonfinite_grad": False})
    with pytest.raises(FloatingPointError, match=r"step 4, read 1 step\(s\) later"):
        sf.run(resume=False)
    assert sf.step == 5  # step 5 was enqueued before the read
    assert all(torch.isfinite(p).all() for p in sf.engine.module.parameters())  # the update was gated off
    assert sf.lagged.pending_steps == []  # dropped on the exception: no flush on an error path


def test_mlperf_mode_without_lag_raises_at_the_same_step():
    # the raise step does not depend on the event timing (poll(keep=1)): an always-complete event reads one step late too
    sf = loop(8, True, poison=(3,), eng_kw={"skip_nonfinite_grad": False})
    with pytest.raises(FloatingPointError, match=r"step 4, read 1 step\(s\) later"):
        sf.run(resume=False)
    assert sf.step == 5


# ------------------------------------------------------------------ rank agreement: the decision step ignores event timing
def _timing_variants():
    from primus.backends.diffusion.diffusers.sync_free.pipeline import _HostEvent

    # rank A: the GPU is ahead (every event already complete); rank B: one step behind
    return {"fast": lambda: _HostEvent(), "lagging": LagEvents()}


def _run_guard(action, event, tmp_path):
    ext = ExtensionPoints()
    if action == "stop":
        ext.add_step_guard(Guard(3, "stop", needs_loss=True))
        lp = loop(10, True, ext=ext, out=tmp_path)
    else:
        ext.add_step_guard(LossSpikeGuard(factor=4.0, action="rollback", min_steps=3))
        ext.step_guards[0].needs_loss = True
        lp = build_loop(
            10, ext=ext, make=_spiky(6), out=tmp_path, save_steps=4, engine=engine(True, ext), sync_free=True
        )
    lp._lagged_event = event
    lp.run(resume=False)
    return lp.step, lp.stopped, lp.rollbacks, list(lp.history_steps)


def test_two_ranks_with_different_event_timing_stop_at_the_same_step(tmp_path):
    # the review's divergence: stop at step 3 (fast) vs 4 (lagging) before the fix
    res = {k: _run_guard("stop", ev, tmp_path / k) for k, ev in _timing_variants().items()}
    assert res["fast"] == res["lagging"] == (4, True, 0, [1, 2, 3, 4])


def test_two_ranks_with_different_event_timing_roll_back_at_the_same_step(tmp_path):
    res = {k: _run_guard("rollback", ev, tmp_path / k) for k, ev in _timing_variants().items()}
    assert res["fast"] == res["lagging"] and res["fast"][2] == 1


def test_two_ranks_with_different_event_timing_raise_at_the_same_step():
    out = {}
    for k, ev in _timing_variants().items():
        sf = loop(8, True, poison=(3,), eng_kw={"skip_nonfinite_grad": False})
        sf._lagged_event = ev
        with pytest.raises(FloatingPointError) as e:
            sf.run(resume=False)
        out[k] = (sf.step, str(e.value)[:75])
    assert out["fast"] == out["lagging"] and out["fast"][0] == 5  # review: raise at 4 vs 5


def test_the_loop_ignores_keep_if_and_only_if_nothing_can_be_decided():
    seen = []

    class Spy:
        def __init__(self, lag):
            self.lag = lag

        def __getattr__(self, n):
            return getattr(self.lag, n)

        def poll(self, keep=None):
            seen.append(keep)
            return self.lag.poll(keep=keep)

    def run(ext, **kw):
        seen.clear()
        sf = loop(4, True, ext=ext, **kw)
        orig = sf._make_lagged
        sf._make_lagged = lambda: Spy(orig())
        sf.run(resume=False)
        return set(seen)

    assert run(None) == {None}  # skip on, no guard: logging only, the query path
    ext = ExtensionPoints()
    ext.add_step_guard(Guard(99, "stop", needs_loss=True))
    assert run(ext) == {1}
    assert run(None, eng_kw={"skip_nonfinite_grad": False}) == {1}  # MLPerf mode


def test_mlperf_mode_clean_run_is_the_sync_loops():
    a = loop(5, False, eng_kw={"skip_nonfinite_grad": False})
    b = loop(5, True, lag=True, eng_kw={"skip_nonfinite_grad": False})
    same_history(a.run(resume=False), b.run(resume=False))
    same_weights(a, b)


# ------------------------------------------------------------------ exceptions, exit
def test_an_exception_mid_step_drops_the_pending_metrics_and_does_not_flush():
    ext = ExtensionPoints()
    state = {}

    class Abort(BaseStepCallback):
        def on_train_abort(self, trainer):
            state["history_at_abort"] = list(trainer.history_steps)
            state["pending_at_abort"] = list(trainer.lagged.pending_steps)

    ext.add_step_callback(Abort())

    def make(i):
        if i == 4:
            raise RuntimeError("data failure")
        return make_batch(i)

    sf = build_loop(8, ext=ext, make=make, engine=engine(True, ext), sync_free=True, lagged_event=LagEvents())
    with pytest.raises(RuntimeError, match="data failure"):
        sf.run(resume=False)
    # steps 1..4 ran; step 4 is still in flight (not yet read) and is NOT resolved on the error path
    assert state["history_at_abort"] == [1, 2, 3] and sf.history_steps == [1, 2, 3]
    assert sf.lagged.pending_steps == [] and sf.lagged.in_flight == 0


def _exit_at_step_4(event):
    def make(i):
        if i == 4:
            raise SystemExit(0)
        return make_batch(i)

    ext = ExtensionPoints()
    return build_loop(
        8,
        ext=ext,
        make=make,
        engine=engine(True, ext),
        sync_free=True,
        lagged_event=event,
        metrics_interval=3,
    )


def test_system_exit_resolves_the_sent_and_complete_windows_but_not_the_partial_window():
    from primus.backends.diffusion.diffusers.sync_free.pipeline import _HostEvent

    sf = _exit_at_step_4(lambda: _HostEvent())  # the GPU already finished the sent window
    with pytest.raises(SystemExit):
        sf.run(resume=False)
    # steps 1-4 ran; the window of steps 1-3 was sent and complete: resolved at the exit; step 4 sat in the unsent
    # partial window (a collective cannot be issued from one exiting rank): dropped
    assert sf.history_steps == [1, 2, 3]


def test_system_exit_never_waits_on_a_window_that_is_not_complete():
    # an event.synchronize() here could hang on an all-reduce a peer never joins
    events = LagEvents()
    sf = _exit_at_step_4(events)
    with pytest.raises(SystemExit):
        sf.run(resume=False)
    assert events.made and all(e.synced == 0 for e in events.made)  # nothing blocked
    assert sf.history_steps == [] and sf.lagged.in_flight == 0  # the incomplete window was dropped


def test_a_failing_step_callback_is_an_exception_like_any_other():
    ext = ExtensionPoints()

    class Boom(BaseStepCallback):
        def on_step_end(self, trainer, step, metrics):
            if step == 3:
                raise ValueError("callback")

    ext.add_step_callback(Boom())
    sf = build_loop(6, ext=ext, engine=engine(True, ext), sync_free=True, lagged_event=LagEvents())
    with pytest.raises(ValueError, match="callback"):
        sf.run(resume=False)
    assert sf.lagged.in_flight == 0


# ------------------------------------------------------------------ checkpoint boundary, resume
def test_a_checkpoint_boundary_flushes_the_metrics_first_and_engine_step_is_exact(tmp_path):
    at_ckpt = []

    class Saves(BaseStepCallback):
        def on_checkpoint(self, trainer, step, path):
            at_ckpt.append((step, list(trainer.history_steps)))

    ext = ExtensionPoints()
    ext.add_step_callback(Saves())
    sf = build_loop(
        7,
        ext=ext,
        make=lambda i: (lambda b: (b.update(latents=b["latents"] * float("nan")) if i == 1 else None, b)[1])(
            make_batch(i)
        ),
        out=tmp_path,
        save_steps=3,
        engine=engine(True, ext),
        sync_free=True,
        lagged_event=LagEvents(),
    )
    sf.run(resume=False)
    assert at_ckpt[0] == (3, [1, 2, 3]) and at_ckpt[1] == (6, [1, 2, 3, 4, 5, 6])  # flushed before the save
    meta = torch.load(tmp_path / "step_3" / "trainer_state.pt", weights_only=False)
    assert (
        meta["global_step"] == 3 and meta["engine_step"] == 2 and meta["skipped_steps"] == 1
    )  # step 2 was dropped


@pytest.mark.parametrize("interval", [1, 2])
def test_resume_continues_bitwise_with_the_uninterrupted_run(tmp_path, interval):
    ExtensionPoints()
    full = loop(8, True, interval=interval, lag=True, poison=(1,))
    h_full = full.run(resume=False)

    ext1 = ExtensionPoints()
    first = build_loop(
        5,
        ext=ext1,
        make=lambda i: loop_batch(i, poison=(1,)),
        out=tmp_path,
        save_steps=2,
        engine=engine(True, ext1),
        sync_free=True,
        metrics_interval=interval,
        lagged_event=LagEvents(),
    )
    first.run(resume=False)  # step_2, step_4 and the final step_5
    ext2 = ExtensionPoints()
    second = build_loop(
        8,
        ext=ext2,
        make=lambda i: loop_batch(i, poison=(1,)),
        out=tmp_path,
        save_steps=2,
        engine=engine(True, ext2),
        sync_free=True,
        metrics_interval=interval,
        lagged_event=LagEvents(),
    )
    h_second = second.run(resume=True)
    assert second.step == 8 and second.history_steps == [6, 7, 8]
    same_history(h_full[5:], h_second)
    same_weights(full, second)
    assert full.engine.global_step == second.engine.global_step == 7 and second.engine.skipped_steps == 1


def loop_batch(i, poison=()):
    b = make_batch(i)
    if i in poison:
        b["latents"] = b["latents"] * float("nan")
    return b


# ------------------------------------------------------------------ guards
def test_the_sync_loop_is_unchanged_by_the_new_check_step_signature():
    ext = ExtensionPoints()
    g = Guard(2, "stop", needs_loss=True)
    ext.add_step_guard(g)
    ref = loop(6, False, ext=ext)
    ref.run(resume=False)
    assert ref.step == 1 and ref.stopped  # the sync loop asks every guard before the update, as before


def test_a_loop_refuses_sync_free_with_the_foreach_optimizer():
    with pytest.raises(ValueError, match="found_inf"):
        loop(3, True, impl="torch")


# ------------------------------------------------------------------ no evaluation after a non-finite step
class EvalAtMultiples(BaseStepCallback):
    """What the MLPerf callback does at an eval step: flush (the current step included), then evaluate and log."""

    def __init__(self, every):
        self.every, self.evals = every, []

    def on_step_end(self, trainer, step, metrics):
        if step % self.every == 0:
            trainer.flush_lagged_metrics(include_current=True)
            self.evals.append(step)  # EVAL_ACCURACY / RUN_STOP would be logged here


@pytest.mark.parametrize("poison_step", [4, 3])  # the eval step itself; the step before it
@pytest.mark.parametrize("lag", [False, True])
def test_a_nonfinite_step_raises_before_the_eval_at_that_step(poison_step, lag):
    ext = ExtensionPoints()
    cb = EvalAtMultiples(4)
    ext.add_step_callback(cb)
    sf = loop(8, True, ext=ext, poison=(poison_step - 1,), lag=lag, eng_kw={"skip_nonfinite_grad": False})
    with pytest.raises(FloatingPointError, match=rf"step {poison_step}\b"):
        sf.run(resume=False)
    assert cb.evals == []  # no eval (and so no EVAL_ACCURACY or RUN_STOP) after a non-finite step
    assert all(torch.isfinite(p).all() for p in sf.engine.module.parameters())


def test_a_clean_eval_step_still_evaluates_and_a_skipping_run_does_not_raise():
    ext = ExtensionPoints()
    cb = EvalAtMultiples(4)
    ext.add_step_callback(cb)
    loop(8, True, ext=ext, lag=True, eng_kw={"skip_nonfinite_grad": False}).run(resume=False)
    assert cb.evals == [4, 8]
    ext = ExtensionPoints()
    cb = EvalAtMultiples(4)
    ext.add_step_callback(cb)
    loop(8, True, ext=ext, poison=(3,), lag=True).run(
        resume=False
    )  # skip on: the dropped step is a skip, not an error
    assert cb.evals == [4, 8]


def test_the_current_step_check_is_a_boundary_not_a_violation():
    ext = ExtensionPoints()
    ext.add_step_callback(EvalAtMultiples(4))
    sf = loop(8, True, ext=ext, lag=True, eng_kw={"skip_nonfinite_grad": False})
    with SyncCensus(count_cpu=True) as census:
        sf.census = census
        sf.run(resume=False)
    assert census.steady_state(skip=1) == 0, census.summary()
    assert census.allowed["current_step_check"] == 2


# ------------------------------------------------------------------ a loss guard forces log_interval = 1
def test_a_loss_guard_forces_the_metrics_interval_to_one_and_says_so_once(caplog):
    ext = ExtensionPoints()
    ext.add_step_guard(Guard(99, "stop", needs_loss=True))
    sf = loop(6, True, ext=ext, interval=3, lag=True)
    with caplog.at_level("WARNING"):
        sf.run(resume=False)
    assert sf.metrics_interval == 1 and sf.lagged.interval == 1 and sf.lagged.launched == 6
    forced = [r for r in caplog.records if "forced to 1" in r.getMessage()]
    assert len(forced) == 1 and "log_interval 3" in forced[0].getMessage()


def test_the_guard_decides_one_step_late_whatever_the_configured_interval(tmp_path):
    ext = ExtensionPoints()
    ext.add_step_guard(Guard(3, "stop", needs_loss=True))
    sf = loop(12, True, ext=ext, interval=4, lag=True, out=tmp_path)
    sf.run(resume=False)
    assert sf.stopped and sf.step == 4  # not step 7 or 8


def test_without_a_loss_guard_or_with_a_loss_free_guard_the_interval_is_kept(caplog):
    ext = ExtensionPoints()
    ext.add_step_guard(Guard(99, "stop", needs_loss=False))
    with caplog.at_level("WARNING"):
        sf = loop(6, True, ext=ext, interval=3, lag=True)
        sf.run(resume=False)
    assert sf.metrics_interval == 3 and sf.lagged.launched == 2
    assert not [r for r in caplog.records if "forced to 1" in r.getMessage()]


# ------------------------------------------------------------------ a host-known skip does not advance the LR
def test_a_skip_the_host_knows_about_does_not_advance_the_lr_in_either_loop():
    def lrs(sf):
        ext = ExtensionPoints()
        ext.add_step_guard(Guard(3, "skip", needs_loss=False))  # decided before the update: the host knows
        lp = loop(6, sf, ext=ext, lag=sf, eng_kw={"lr_scheduler": "linear_warmup", "warmup_steps": 6})
        hist = lp.run(resume=False)
        return [m["lr"] for m in hist], hist

    ref, h_ref = lrs(False)
    got, h_sf = lrs(True)
    assert got == ref  # same schedule as the sync loop
    assert (
        got[2] == got[1] and got[1] != got[0] and got[3] != got[2]
    )  # step 3 was skipped: the LR did not advance
    assert h_sf[2]["skipped"] == 1.0 and h_ref[2]["skipped"] == 1.0
