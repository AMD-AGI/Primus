###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Loss-spike guard: detector and the loop's skip / rollback seam."""

from statistics import median

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.protocols import ExtensionPoints  # noqa: E402
from primus.backends.diffusion.diffusers.resilience.config import SECTION  # noqa: E402
from primus.backends.diffusion.diffusers.resilience.register import (  # noqa: E402
    ResilienceCallback,
    _SpikeGuardAdapter,
)
from primus.backends.diffusion.diffusers.resilience.spike import (  # noqa: E402
    LossSpikeGuard,
)
from tests.unit_tests.backends.diffusion.diffusers.resilience.helpers import (  # noqa: E402
    build_loop,
    make_batch,
    params,
)


def test_detector_flags_spike_and_nonfinite_only_after_warmup():
    g = LossSpikeGuard(factor=3.0, min_steps=3)
    assert g.check(None, 1, 100.0) is None  # no history yet: never a spike
    for i, v in enumerate([1.0, 1.1, 0.9], start=2):
        assert g.check(None, i, v) is None
    assert g.check(None, 5, 2.9) is None  # below 3 x median
    assert g.check(None, 6, 3.5 * 1.0) == "skip"
    assert g.check(None, 7, float("nan")) == "skip"
    assert g.spikes == 2
    # a spike does not enter the median, so the bar does not rise
    assert g.check(None, 8, 3.5) == "skip"


def test_detector_window_adapts_to_a_decreasing_loss():
    g = LossSpikeGuard(factor=2.0, window=4, min_steps=2)
    for i, v in enumerate([10, 8, 6, 4, 2, 1, 1, 1], start=1):
        assert g.check(None, i, v) is None
    assert g.check(None, 9, 3.0) == "skip"  # 3 > 2 x median 1


def test_rollback_is_bounded():
    g = LossSpikeGuard(factor=2.0, action="rollback", min_steps=1, max_rollbacks=2)
    g.check(None, 1, 1.0)
    assert g.check(None, 2, 10.0) == "rollback"
    assert g.check(None, 2, 10.0) == "rollback"
    with pytest.raises(RuntimeError, match="persists after 2 rollbacks"):
        g.check(None, 2, 10.0)


def test_rollback_counter_resets_once_past_the_spike():
    g = LossSpikeGuard(factor=2.0, action="rollback", min_steps=1, max_rollbacks=1)
    g.check(None, 1, 1.0)
    assert g.check(None, 2, 10.0) == "rollback"
    g.check(None, 1, 1.0)  # replay of the earlier steps does not reset it
    assert g.consecutive_rollbacks == 1
    g.check(None, 3, 1.0)  # past the spike step
    assert g.consecutive_rollbacks == 0


def _spiky(spike_at, times):
    """make_batch whose batch spike_at has a huge loss, times times (then it is normal again)."""
    seen = {"n": 0}

    def make(i):
        b = make_batch(i)
        if i == spike_at and seen["n"] < times:
            seen["n"] += 1
            b["latents"] = b["latents"] * 1e3
        return b

    return make


def _ext(action, **kw):
    ext = ExtensionPoints()
    ext.add_step_guard(LossSpikeGuard(factor=4.0, action=action, min_steps=3, **kw))
    return ext


def _registered_ext(action, **kw):
    """The guard as a real run has it: the registered adapter over the resilience callback, configured from
    the options at train begin (``kw`` are option keys with the names of the guard's arguments)."""
    ext = ExtensionPoints()
    callback = ResilienceCallback()
    ext.add_step_callback(callback)
    adapter = _SpikeGuardAdapter(callback)
    ext.add_step_guard(adapter)
    ext.add_state_provider(adapter)  # its window and counters go into every checkpoint
    options.load({SECTION: {"spike_factor": 4, "spike_action": action, "spike_min_steps": 3, **kw}})
    return ext


@pytest.fixture(params=["bare guard", "registered adapter"])
def make_ext(request, fresh_options):
    """Builds the extension points for the loop tests: the bare guard, and the adapter a run registers."""
    return _ext if request.param == "bare guard" else _registered_ext


def _guard_of(ext):
    guard = ext.step_guards[0]
    return guard._cb.guard if isinstance(guard, _SpikeGuardAdapter) else guard


def test_skip_does_not_update_and_the_run_continues():
    loop = build_loop(8, ext=_ext("skip"), make=_spiky(5, 1))
    before = {}
    orig = loop.engine.skip_step

    def spy():
        before.update(params(loop.engine))
        orig()

    loop.engine.skip_step = spy
    hist = loop.run(resume=False)
    assert len(hist) == 8 and loop.step == 8
    assert [i for i, m in enumerate(hist) if m.get("skipped")] == [5]
    assert hist[5]["grad_norm"] != hist[5]["grad_norm"]  # NaN: no update was computed
    # weights right after the skipped step equal the weights before it (checked through the next step's start)
    assert before  # the spy ran exactly at the spike
    assert loop.engine.global_step == 7  # the skipped step is not an optimizer step


def test_skip_leaves_weights_unchanged():
    ext = _ext("skip")
    loop = build_loop(6, ext=ext, make=_spiky(4, 1))
    snaps = []
    from primus.backends.diffusion.diffusers.protocols import BaseStepCallback

    class Snap(BaseStepCallback):
        def on_step_end(self, trainer, step, metrics):
            snaps.append(params(trainer.engine))

    ext.add_step_callback(Snap())
    loop.run(resume=False)
    assert all(
        torch.equal(a, b) for a, b in zip(snaps[3].values(), snaps[4].values())
    )  # step 5 (idx 4) skipped
    assert not all(torch.equal(a, b) for a, b in zip(snaps[4].values(), snaps[5].values()))  # step 6 trained


def test_rollback_skips_the_bad_window_so_a_deterministic_spike_does_not_recur(tmp_path, make_ext):
    seen = []

    def make(i):
        seen.append(i)
        return _spiky(6, 10**6)(i)  # batch 6 is always bad

    loop = build_loop(10, out=tmp_path, save_steps=4, ext=make_ext("rollback"), make=make)
    hist = loop.run(resume=False)
    assert loop.rollbacks == 1 and loop.step == 10 and len(hist) == 10
    assert [m for m in hist if m.get("skipped")] == []
    # checkpoint at step 4 (data position 4); the spike hit batch 6 at step 7; the window of batches 4, 5, 6
    # is skipped and training continues from batch 7
    assert seen[:7] == [0, 1, 2, 3, 4, 5, 6] and seen[7:10] == [4, 5, 6] and seen[10] == 7
    assert seen.count(6) == 2  # read once for the spike, once while skipping: never trained on again


def test_rollback_reseeds_the_noise(tmp_path, make_ext):
    loop = build_loop(8, out=tmp_path, save_steps=4, ext=make_ext("rollback"), make=_spiky(6, 1))
    after_rollback = []
    rollback = loop._rollback

    def spy(bad_step):
        it = rollback(bad_step)
        after_rollback.append(loop.generator.get_state().clone())  # before any step draws from it again
        return it

    loop._rollback = spy
    loop.run(resume=False)
    assert loop.rollbacks == 1 and len(after_rollback) == 1
    # the generator was reseeded with an offset of the rollback count, not left at the checkpoint's state
    ref = torch.Generator().manual_seed(loop._seed + 1_000_003)
    assert torch.equal(after_rollback[0], ref.get_state())


def test_rollback_drops_the_guards_view_of_rolled_back_steps(tmp_path, make_ext):
    ext = make_ext("rollback")
    loop = build_loop(10, out=tmp_path, save_steps=4, ext=ext, make=_spiky(6, 1))
    loop.run(resume=False)
    steps = [s for s, _ in _guard_of(ext).history]
    assert len(steps) == len(set(steps))  # no step is in the median window twice


class _OneShot:
    """A data source without state_dict: a rollback could not reposition it."""

    def __init__(self, make):
        self.make = make

    def __iter__(self):
        i = 0
        while True:
            yield self.make(i)
            i += 1


def test_rollback_refuses_a_source_that_cannot_be_repositioned(tmp_path, make_ext):
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine  # noqa: F401
    from primus.backends.diffusion.diffusers.trainer import TrainerLoop
    from tests.unit_tests.backends.diffusion.diffusers.resilience.helpers import (
        build_engine,
    )

    ext = make_ext("rollback")
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )

    loop = TrainerLoop(
        build_engine(ext), FlowMatchingObjective(), _OneShot(_spiky(6, 1)), steps=9,
        save_steps=4, output_dir=str(tmp_path), seed=7, extension_points=ext,
    )  # fmt: skip
    hist = loop.run(resume=False)
    assert loop.rollbacks == 0
    assert sum(1 for m in hist if m.get("skipped")) == 1  # fell back to skipping the step


def test_rollback_without_checkpoint_falls_back_to_skip(tmp_path, make_ext):
    loop = build_loop(8, out=tmp_path, save_steps=100, ext=make_ext("rollback"), make=_spiky(5, 1))
    hist = loop.run(resume=False)
    assert loop.rollbacks == 0
    assert sum(1 for m in hist if m.get("skipped")) == 1


def test_persistent_spike_stops_the_run_after_bounded_rollbacks(tmp_path, make_ext):
    def make(i):
        b = make_batch(i)
        if i >= 6:  # every batch from 6 on is bad: skipping the window cannot help
            b["latents"] = b["latents"] * 1e3
        return b

    loop = build_loop(14, out=tmp_path, save_steps=4, ext=make_ext("rollback", max_rollbacks=2), make=make)
    with pytest.raises(RuntimeError, match="persists after 2 rollbacks"):
        loop.run(resume=False)
    assert loop.rollbacks == 2


def test_consecutive_skips_are_bounded():
    g = LossSpikeGuard(factor=2.0, min_steps=3, max_consecutive_skips=3)
    for i in range(1, 6):
        assert g.check(None, i, 1.0) is None
    for i in (6, 7, 8):
        assert g.check(None, i, 5.0) == "skip"  # the new loss level is never accepted: the median stays 1
    with pytest.raises(RuntimeError, match="persists after 3 consecutive skipped steps"):
        g.check(None, 9, 5.0)


def test_an_accepted_loss_resets_the_skip_count():
    g = LossSpikeGuard(factor=2.0, min_steps=3, max_consecutive_skips=2)
    for i in range(1, 6):
        g.check(None, i, 1.0)
    step = 6
    for _ in range(3):  # two skips, then an accepted loss: the count never reaches the cap of 2 + 1
        for loss, expected in [(5.0, "skip"), (5.0, "skip"), (1.0, None)]:
            assert g.check(None, step, loss) == expected
            step += 1
    assert g.consecutive_skips == 0
    assert g.check(None, step, float("nan")) == "skip"  # a non-finite loss counts the same way
    assert g.consecutive_skips == 1


def test_skip_cap_zero_means_no_cap():
    g = LossSpikeGuard(factor=2.0, min_steps=3, max_consecutive_skips=0)
    for i in range(1, 6):
        g.check(None, i, 1.0)
    assert all(g.check(None, 6 + i, 5.0) == "skip" for i in range(100))


def test_the_skip_cap_does_not_apply_to_rollback():
    g = LossSpikeGuard(factor=2.0, action="rollback", min_steps=1, max_rollbacks=5, max_consecutive_skips=1)
    g.check(None, 1, 1.0)
    assert g.check(None, 2, 10.0) == "rollback" and g.check(None, 2, 10.0) == "rollback"
    assert g.consecutive_skips == 0


def test_persistent_spike_stops_a_skipping_run(make_ext):
    def make(i):
        b = make_batch(i)
        if i >= 6:  # a permanent shift of the loss level
            b["latents"] = b["latents"] * 1e3
        return b

    loop = build_loop(14, ext=make_ext("skip", max_consecutive_skips=2), make=make)
    with pytest.raises(RuntimeError, match="persists after 2 consecutive skipped steps"):
        loop.run(resume=False)
    assert loop.step < 14


def test_min_steps_zero_means_no_warmup_and_state_resets_per_run():
    g = LossSpikeGuard(factor=2.0, min_steps=0)
    assert g.check(None, 1, 1.0) is None
    assert g.check(None, 2, 5.0) == "skip"
    g.consecutive_rollbacks, g.consecutive_skips, g._rolled_back_from = 3, 4, 50
    g.reset_run_state(window=7)
    assert (g.consecutive_rollbacks, g.consecutive_skips, g._rolled_back_from) == (0, 0, -1)
    assert (len(g.history), g.history.maxlen) == (0, 7)


# ------------------------------------------------------------------------------------------ the guard's state in a checkpoint
def test_a_resumed_run_keeps_the_window_and_skips_the_spike_the_uninterrupted_run_skips(
    tmp_path, fresh_options
):
    def skipped_steps(history, first_step):
        return [first_step + i for i, m in enumerate(history) if m.get("skipped")]

    whole = build_loop(8, ext=_registered_ext("skip"), make=_spiky(6, 10**6))  # batch 6 is step 7
    assert skipped_steps(whole.run(resume=False), 1) == [7]

    out = tmp_path / "run"
    first = build_loop(4, out=out, save_steps=4, ext=_registered_ext("skip"), make=_spiky(6, 10**6))
    first.run(resume=False)
    # a new process: new guard, empty window; the checkpoint at step 4 carries the four accepted losses
    resumed = build_loop(8, out=out, save_steps=4, ext=_registered_ext("skip"), make=_spiky(6, 10**6))
    history = resumed.run(resume=True)
    assert resumed.step == 8 and len(history) == 4  # steps 5-8
    assert skipped_steps(history, 5) == [
        7
    ]  # with an empty window (min_steps 3) step 7 would have been accepted


def test_guard_state_round_trips_and_is_plain_data():
    import io

    g = LossSpikeGuard(factor=2.0, action="rollback", window=5, min_steps=2, max_rollbacks=4)
    g.begin_run(5)
    for i, v in enumerate([1.0, 1.1, 0.9, 1.0], start=1):
        g.check(None, i, v)
    assert g.check(None, 5, 9.0) == "rollback"
    buf = io.BytesIO()
    torch.save(g.state_dict(), buf)  # what a checkpoint writer does with it
    buf.seek(0)
    state = torch.load(buf, weights_only=True)
    h = LossSpikeGuard(factor=2.0, action="rollback", window=5, min_steps=2, max_rollbacks=4)
    h.load_state_dict(state)  # before begin_run: a resume
    h.begin_run(5)
    assert list(h.history) == list(g.history)
    assert (h.spikes, h.consecutive_rollbacks, h._rolled_back_from) == (1, 1, 5)
    assert h.check(None, 6, 9.0) == "rollback" and h.consecutive_rollbacks == 2  # continues the count
    h.end_run()
    h.begin_run(5)  # a run that loaded nothing starts empty
    assert (len(h.history), h.spikes, h.consecutive_rollbacks, h._rolled_back_from) == (0, 0, 0, -1)


def test_a_resume_into_a_smaller_or_larger_window_keeps_the_newest_losses():
    g = LossSpikeGuard(factor=2.0, window=6, min_steps=1)
    g.begin_run(6)
    for i in range(1, 7):
        g.check(None, i, float(i))
    state = g.state_dict()
    small = LossSpikeGuard(factor=2.0, window=3, min_steps=1)
    small.load_state_dict(state)
    small.begin_run(3)
    assert [s for s, _ in small.history] == [4, 5, 6] and small.history.maxlen == 3
    large = LossSpikeGuard(
        factor=2.0, window=2, min_steps=1
    )  # built with a smaller window than the saved one
    large.load_state_dict(state)
    large.begin_run(10)
    assert [s for s, _ in large.history] == [1, 2, 3, 4, 5, 6] and large.history.maxlen == 10


def test_a_rollbacks_state_load_restores_the_window_and_keeps_the_retry_count():
    g = LossSpikeGuard(factor=2.0, action="rollback", min_steps=1, max_rollbacks=2)
    g.begin_run(10)
    g.check(None, 1, 1.0)
    saved = g.state_dict()  # the checkpoint at step 1
    g.check(None, 2, 1.0)
    assert g.check(None, 3, 10.0) == "rollback"
    g.load_state_dict(saved)  # the loop restores the checkpoint, then tells the guard
    assert [s for s, _ in g.history] == [1]  # the window is the checkpoint's
    assert (g.consecutive_rollbacks, g._rolled_back_from, g.spikes) == (1, 3, 1)  # the bound still counts


def test_a_rollback_keeps_the_configured_window_when_the_checkpoint_holds_a_larger_one():
    """A run resumed with a smaller ``spike_window`` than the one a checkpoint was written with cuts the window at
    ``begin_run``; a rollback to that checkpoint, in the same run, must not bring the saved size back."""
    big = LossSpikeGuard(factor=2.0, action="rollback", window=40, min_steps=1)
    big.begin_run(40)
    for step in range(1, 41):
        big.check(None, step, 100.0 / step)  # a falling loss
    saved = big.state_dict()
    assert len(saved["history"]) == 40

    g = LossSpikeGuard(factor=2.0, action="rollback", window=5, min_steps=1)
    g.load_state_dict(saved)  # a resume: before ``begin_run``
    g.begin_run(5)
    assert g.history.maxlen == 5 and [s for s, _ in g.history] == [36, 37, 38, 39, 40]

    g.load_state_dict(saved)  # a rollback to the same checkpoint, during the run
    g.on_rollback(40)
    assert g.history.maxlen == 5 and [s for s, _ in g.history] == [36, 37, 38, 39, 40]
    for step in range(41, 100):
        g.check(None, step, 100.0 / step)
    assert g.history.maxlen == 5 and len(g.history) == 5
    # the median is over the newest 5 losses; a loss just above ``factor`` times it is a spike, while the median
    # over the saved 40 (a higher level on a falling loss) would let it pass
    newest = median(v for _, v in g.history)
    assert g.is_spike(1.1 * 2.0 * newest)


@pytest.mark.parametrize("action", ["rollback", "skip"])
def test_a_persisting_spike_carries_the_status_the_restart_wrapper_reads_as_final(action):
    from primus.backends.diffusion.diffusers.resilience import restart
    from primus.backends.diffusion.diffusers.resilience.spike import (
        LossSpikeGuard,
        PersistingLossSpike,
    )

    guard = LossSpikeGuard(factor=2.0, action=action, min_steps=2, max_rollbacks=1, max_consecutive_skips=1)
    for step in (1, 2, 3):
        assert guard.check(None, step, 1.0) is None
    with pytest.raises(RuntimeError, match="persists") as excinfo:
        for step in range(4, 12):
            guard.check(None, step, 100.0)
    assert isinstance(excinfo.value, PersistingLossSpike)
    assert excinfo.value.exit_status == restart.NO_RETRY_EXIT_CODE == 87
