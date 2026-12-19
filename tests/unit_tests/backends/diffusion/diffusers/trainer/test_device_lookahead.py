###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_data.device_lookahead``: the loop stages the next step's first micro-batch on the device right before
the optimizer step (CPU, tiny Flux, the real loop, engine and objective).

What the tests pin down:

* the order that is the point of the key: with it on, no batch host-to-device copy is issued between an optimizer step (which
  launches the all-gathers) and the next forward, every staging copy sits after the last backward of its step and before its
  optimizer step, and the batch the next step trains on is the staged object; with it off the batch's copies follow the
  optimizer step (the defect, as the control). On the CPU a copy is a pass-through, so a copy is told from a use of a staged
  tensor by identity: a tensor the staging returned is on the device by definition;
* nothing else moves: losses, gradient norms, parameters and generator state are bit for bit the key-off run's, the data
  cursor is the key-off cursor after every step, a checkpoint written while a batch is staged resumes to the uninterrupted
  run, the end of the data ends the run at the same step, and a rollback (sync loop and lagged sync-free loop) drops the staged
  batch;
* the refusals: ``prefetch_to_device``, a device-resident or non-streaming source, a loop without a staging stream.
"""

import logging
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers import models  # noqa: E402
from primus.backends.diffusion.diffusers.data import lookahead  # noqa: E402
from primus.backends.diffusion.diffusers.data import source as source_mod  # noqa: E402
from primus.backends.diffusion.diffusers.engine import (  # noqa: E402
    DiffusersEngine,
    EngineConfig,
)
from primus.backends.diffusion.diffusers.engine import (  # noqa: E402
    engine as engine_mod,
)
from primus.backends.diffusion.diffusers.models.flux import (  # noqa: E402
    objective as flux_obj,
)
from primus.backends.diffusion.diffusers.models.flux.model import (  # noqa: E402
    PrimusFluxTransformer,
)
from primus.backends.diffusion.diffusers.models.flux.objective import (  # noqa: E402
    FluxMLPerfObjective,
)
from primus.backends.diffusion.diffusers.protocols import (  # noqa: E402
    BaseStepCallback,
    ExtensionPoints,
)
from primus.backends.diffusion.diffusers.resilience.spike import (  # noqa: E402
    LossSpikeGuard,
)
from primus.backends.diffusion.diffusers.trainer import (  # noqa: E402
    CallableSource,
    TrainerLoop,
)
from tests.unit_tests.backends.diffusion.diffusers.data.helpers import (  # noqa: E402
    fn_source,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)

B, C, H = 4, 4, 8
TENSORS = 6  # tensors in a batch: latents, mean, logvar, encoder_hidden_states, pooled_projections, timestep


def mk_batch(i, b=B, spike=None):
    g = torch.Generator().manual_seed(100 + i)
    f = lambda *s: torch.randn(*s, generator=g).to(torch.bfloat16)  # noqa: E731
    mean = f(b, C, H, H)
    return {
        "requires_posterior_sampling": True,
        "latents": torch.zeros(b, 16, 16, dtype=torch.bfloat16),
        "mean": mean * 1e3 if i == spike else mean,
        "logvar": f(b, C, H, H) * 0.5,
        "conditioning": {"encoder_hidden_states": f(b, 6, 32), "pooled_projections": f(b, 16)},
        "timestep": torch.arange(b) % 8,
    }


def tag(batch):
    """Which dataset batch this is (the ``mean`` of batch ``i`` is the draw of seed ``100 + i``, scaled in a spike)."""
    mean = batch["mean"].cpu()
    return next(
        i
        for i in range(64)
        if torch.equal(mean, mk_batch(i)["mean"]) or torch.equal(mean, mk_batch(i, spike=i)["mean"])
    )


class Recorder(BaseStepCallback):
    """What a checkpoint (or anything else) could see at the end of every step: the data cursor and state."""

    def __init__(self):
        self.cursors, self.states = [], []

    def on_step_end(self, trainer, step, metrics):
        self.cursors.append((trainer.data.epoch, trainer.data.position))
        self.states.append(trainer.data.state_dict())


class Stop(Exception):
    pass


class StopAfterSave(BaseStepCallback):
    """Ends the run the moment the checkpoint of ``step`` is written (a kill after the save)."""

    def __init__(self, step):
        self.step = step

    def on_checkpoint(self, trainer, step, path):
        if step == self.step:
            raise Stop


def make_loop(lookahead_on, *, steps, ga=1, out=None, save_steps=0, noise_ahead=False, source=None, ext=None):
    torch.manual_seed(0)
    ext = ext or ExtensionPoints()
    engine = DiffusersEngine(
        PrimusFluxTransformer(**tm.FLUX_CONFIG),
        EngineConfig(lr=1e-3, max_grad_norm=1.0),
        extension_points=ext,
    )
    engine.initialize()
    rec = Recorder()
    ext.add_step_callback(rec)
    loop = TrainerLoop(
        engine,
        FluxMLPerfObjective(torch.float32, noise_ahead=noise_ahead),
        source or fn_source(mk_batch, n=40, prefetch=2),
        steps=steps,
        grad_accum=ga,
        save_steps=save_steps,
        output_dir=str(out) if out else None,
        seed=7,
        extension_points=ext,
        final_save=False,
        device_lookahead=lookahead_on,
    )
    loop.rec = rec
    return loop


def params(loop):
    return {n: p.detach().clone() for n, p in loop.engine.module.named_parameters()}


def same_params(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def assert_same_run(on, off):
    assert [h["loss"] for h in on.history] == [h["loss"] for h in off.history]
    assert [h["grad_norm"] for h in on.history] == [h["grad_norm"] for h in off.history]
    assert same_params(params(on), params(off))
    assert torch.equal(on.generator.get_state(), off.generator.get_state())
    assert (
        on.rec.cursors == off.rec.cursors and on.rec.states == off.rec.states
    )  # the data position after every step


# ------------------------------------------------------------------------------------------ where the copies are issued
class Spy:
    """The host-side order of the loop's events. ``h2d``: a batch copy of the engine (a tensor the staging did not return);
    ``stage``: a copy of the staging; ``use``: the engine meeting a tensor the staging returned (a pass-through, no copy).
    """

    def __init__(self, monkeypatch, loop, noise=False):
        self.events, self.on_device, self.staged, self.fb_batches, self.handed = [], [], [], [], []
        orig_stage = source_mod.to_device_async
        orig_engine = engine_mod.to_device_async

        def stage_copy(t, device, dtype=None, **kw):
            out = orig_stage(t, device, dtype, **kw)
            self.events.append("stage")
            self.on_device.append(out)  # held: an id() must not be reused while the test runs
            return out

        def engine_copy(t, device, dtype=None, record_stream=False):
            self.events.append("use" if any(t is x for x in self.on_device) else "h2d")
            return orig_engine(t, device, dtype, record_stream=record_stream)

        monkeypatch.setattr(source_mod, "to_device_async", stage_copy)
        monkeypatch.setattr(engine_mod, "to_device_async", engine_copy)
        if noise:
            orig_noise = flux_obj.to_device_async
            monkeypatch.setattr(
                flux_obj,
                "to_device_async",
                lambda *a, **k: (self.events.append("noise"), orig_noise(*a, **k))[1],
            )
        orig_stage_next = source_mod._Stream.stage_next

        def stage_next(stream, device):
            got = orig_stage_next(stream, device)
            if got and isinstance(stream._staged, tuple):
                self.staged.append(stream._staged[0])
            return got

        monkeypatch.setattr(source_mod._Stream, "stage_next", stage_next)
        orig_hand = source_mod._Stream._hand_out

        def hand_out(stream, item):
            batch = orig_hand(stream, item)
            self.handed.append((stream.src.epoch, stream.src.position, batch))
            return batch

        monkeypatch.setattr(source_mod._Stream, "_hand_out", hand_out)
        eng = loop.engine
        fb, opt, predict = eng.forward_backward_batch, eng.optimizer_step, eng.module.predict

        def forward_backward(batch, *a, **k):
            self.events.append("fb_begin")
            self.fb_batches.append(batch)
            out = fb(batch, *a, **k)
            self.events.append("fb_end")
            return out

        def optimizer_step():
            self.events.append("optimizer_step")
            return opt()

        def predicting(*a, **k):
            self.events.append("predict")
            return predict(*a, **k)

        eng.forward_backward_batch, eng.optimizer_step, eng.module.predict = (
            forward_backward,
            optimizer_step,
            predicting,
        )

    def after_optimizer(self, kind):
        """Per optimizer step that is followed by a forward: how many ``kind`` events fall between the step and the first
        ``predict`` after it."""
        counts, since = [], None
        for e in self.events:
            if e == "optimizer_step":
                since = 0
            elif e == kind and since is not None:
                since += 1
            elif e == "predict" and since is not None:
                counts.append(since)
                since = None
        return counts

    def segments(self):
        """The events of each step: everything up to and including its optimizer step."""
        out, cur = [], []
        for e in self.events:
            cur.append(e)
            if e == "optimizer_step":
                out.append(cur)
                cur = []
        return out + ([cur] if cur else [])


@pytest.mark.parametrize("prefetch", [0, 2])
@pytest.mark.parametrize("ga", [1, 2])
def test_with_the_key_on_no_batch_copy_follows_the_optimizer_step(monkeypatch, ga, prefetch):
    results = {}
    for on in (True, False):
        loop = make_loop(on, steps=4, ga=ga, source=fn_source(mk_batch, n=40, prefetch=prefetch))
        spy = Spy(monkeypatch, loop)
        loop.run(resume=False)
        results[on] = spy
        monkeypatch.undo()
    on, off = results[True], results[False]
    # off, the control: the batch's copies are issued after the optimizer step, in front of the forward of the next step
    assert off.after_optimizer("h2d") == [TENSORS] * 3 and "stage" not in off.events
    # on: none is, the first micro-batch of the next step meets tensors that are on the device already
    assert on.after_optimizer("h2d") == [0] * 3
    assert on.after_optimizer("use") == [TENSORS] * 3
    segments = on.segments()
    assert len(segments) == 4
    for k, seg in enumerate(segments):
        last_backward = max(i for i, e in enumerate(seg) if e == "fb_end")
        staged = [i for i, e in enumerate(seg) if e == "stage"]
        if (
            k < 3
        ):  # the staging of the next step: after the last backward of this step, before its optimizer step
            assert len(staged) == TENSORS and all(last_backward < i < len(seg) - 1 for i in staged)
        else:  # the last step stages nothing: there is no next step
            assert staged == []
        # a micro-batch after the first of a step is not staged: its copies follow the optimizer step, as without the key
        expected_h2d = TENSORS * (ga - 1) + (TENSORS if k == 0 else 0)
        assert seg.count("h2d") == expected_h2d, (k, seg)


def test_the_batch_the_next_step_trains_on_is_the_staged_one(monkeypatch):
    loop = make_loop(True, steps=4, ga=2)
    spy = Spy(monkeypatch, loop)
    loop.run(resume=False)
    assert len(spy.staged) == 3 and len(spy.fb_batches) == 8
    for step in range(
        1, 4
    ):  # the first micro-batch of step 1.. is the batch staged at the end of the step before
        assert spy.fb_batches[step * 2] is spy.staged[step - 1]
    assert [tag(b) for b in spy.fb_batches] == list(range(8))  # in dataset order, none skipped or repeated
    assert [(e, p) for e, p, _ in spy.handed] == [(0, k + 1) for k in range(8)]


def test_the_noise_and_the_batch_copies_both_go_out_before_the_optimizer_step(monkeypatch):
    """Together with ``noise_ahead`` nothing is queued behind the all-gathers: the early noise draw and the staging are both
    in front of the optimizer step."""
    loop = make_loop(True, steps=4, ga=1, noise_ahead=True)
    spy = Spy(monkeypatch, loop, noise=True)
    loop.run(resume=False)
    assert spy.after_optimizer("h2d") == [0] * 3 and spy.after_optimizer("noise") == [0] * 3
    for seg in spy.segments()[
        :3
    ]:  # the early noise draw is inside the forward, the staging after the backward
        assert seg.index("noise") < seg.index("fb_end") < seg.index("stage") < seg.index("optimizer_step")


# ------------------------------------------------------------------------------------------ nothing else moves
@pytest.mark.parametrize("noise_ahead", [False, True])
@pytest.mark.parametrize("ga", [1, 2])
def test_the_loop_is_bitwise_the_key_off_loop_with_the_same_cursor_after_every_step(ga, noise_ahead):
    off = make_loop(False, steps=5, ga=ga, noise_ahead=noise_ahead)
    on = make_loop(True, steps=5, ga=ga, noise_ahead=noise_ahead)
    off.run(resume=False)
    on.run(resume=False)
    assert_same_run(on, off)
    assert off.rec.cursors == [
        (0, ga * k) for k in range(1, 6)
    ]  # the cursor counts batches received, not staged


def test_the_loop_without_a_prefetch_thread_is_bitwise_the_key_off_loop():
    off = make_loop(False, steps=4, source=fn_source(mk_batch, n=40, prefetch=0))
    on = make_loop(True, steps=4, source=fn_source(mk_batch, n=40, prefetch=0))
    off.run(resume=False)
    on.run(resume=False)
    assert_same_run(on, off)


def test_the_staging_time_is_counted_as_data_wait(monkeypatch):
    import time

    orig = source_mod._Stream.stage_next

    def slow(stream, device):
        time.sleep(0.05)
        return orig(stream, device)

    monkeypatch.setattr(source_mod._Stream, "stage_next", slow)
    loop = make_loop(True, steps=3)
    waits = []

    class Wait(BaseStepCallback):
        def on_step_end(self, trainer, step, metrics):
            waits.append(trainer.last_data_wait_s)

    loop.ext.add_step_callback(Wait())
    loop.run(resume=False)
    assert waits[0] >= 0.05 and waits[1] >= 0.05  # steps 1 and 2 stage the batch of the step after them
    assert waits[2] < 0.05  # the last step stages nothing


@pytest.mark.parametrize("resume_on", [True, False])
def test_a_checkpoint_written_while_a_batch_is_staged_resumes_the_uninterrupted_run(
    tmp_path, monkeypatch, resume_on
):
    base = make_loop(False, steps=6, ga=2, out=tmp_path / "base", save_steps=2)
    base.run(resume=False)
    first = make_loop(True, steps=6, ga=2, out=tmp_path / "run", save_steps=2)
    first.ext.add_step_callback(StopAfterSave(4))
    spy = Spy(monkeypatch, first)
    with pytest.raises(
        Stop
    ):  # killed after the save at step 4: the batch of step 5 was staged and is lost with the process
        first.run(resume=False)
    assert len(spy.staged) == 4 and first.step == 4
    assert first.rec.states[3] == base.rec.states[3] and first.rec.states[3]["position"] == 8
    monkeypatch.undo()
    second = make_loop(resume_on, steps=6, ga=2, out=tmp_path / "run", save_steps=2)
    second.run(resume=True)
    assert second.step == 6 and len(second.history) == 2
    assert [h["loss"] for h in second.history] == [h["loss"] for h in base.history[4:]]
    assert same_params(params(second), params(base))
    assert torch.equal(second.generator.get_state(), base.generator.get_state())
    assert second.rec.states[-1] == base.rec.states[-1]


@pytest.mark.parametrize("ga,expect_steps", [(1, 5), (2, 2)])
def test_the_end_of_the_data_ends_the_run_at_the_same_step(ga, expect_steps, caplog):
    runs = {}
    for on in (True, False):
        loop = make_loop(on, steps=50, ga=ga, source=fn_source(mk_batch, n=5, epochs=1, prefetch=2))
        with caplog.at_level("WARNING"):
            loop.run(resume=False)
        runs[on] = loop
    assert runs[True].step == runs[False].step == expect_steps
    assert_same_run(runs[True], runs[False])
    assert "data exhausted" in caplog.text


def test_a_failed_read_surfaces_at_the_step_that_meets_it():
    def flaky(i):
        if i == 3:
            raise RuntimeError("disk gone")
        return mk_batch(i)

    steps = {}
    for on in (True, False):
        loop = make_loop(on, steps=6, source=fn_source(flaky, n=40, prefetch=2))
        with pytest.raises(RuntimeError, match="disk gone"):
            loop.run(resume=False)
        steps[on] = loop.step
    assert steps[True] == steps[False] == 3  # batches 0-2 trained, the read of batch 3 failed


@pytest.mark.parametrize("prefetch", [0, 2])
def test_a_rollback_gives_the_key_off_run(tmp_path, monkeypatch, prefetch):
    runs = {}
    for on in (True, False):
        ext = ExtensionPoints()
        ext.add_step_guard(LossSpikeGuard(factor=4.0, action="rollback", min_steps=3))
        loop = make_loop(
            on,
            steps=10,
            out=tmp_path / str(on),
            save_steps=4,
            ext=ext,
            source=fn_source(lambda i: mk_batch(i, spike=6), n=40, prefetch=prefetch),
        )
        spy = Spy(monkeypatch, loop)
        loop.run(resume=False)
        runs[on] = (loop, spy)
        monkeypatch.undo()
    (on, spy_on), (off, spy_off) = runs[True], runs[False]
    assert on.rollbacks == off.rollbacks == 1 and on.step == off.step == 10
    assert [(e, p) for e, p, _ in spy_on.handed] == [(e, p) for e, p, _ in spy_off.handed]
    assert [tag(b) for _, _, b in spy_on.handed] == [tag(b) for _, _, b in spy_off.handed]
    assert [h["loss"] for h in on.history] == [h["loss"] for h in off.history]
    assert same_params(params(on), params(off))


def _wan_engine(ext, sync_free):
    eng = DiffusersEngine(
        tm.tiny_wan(0),
        EngineConfig(lr=3e-3, optimizer_impl="fused", sync_free=sync_free),
        extension_points=ext,
    )
    eng.initialize()
    return eng


def test_a_lagged_rollback_drops_the_batch_staged_for_the_step_it_replays(tmp_path, monkeypatch):
    """The sync-free loop learns of a spike a step late: when the rollback fires, the batch of the step after the spike is
    staged on the old stream. It is dropped with that stream, and the run is the key-off run."""
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )
    from tests.unit_tests.backends.diffusion.diffusers.resilience.helpers import (
        make_batch,
    )
    from tests.unit_tests.backends.diffusion.diffusers.sync_free.test_pipeline import (
        LagEvents,
    )

    def spiky(i):
        b = make_batch(i)
        b["latents"] = b["latents"] * (1e3 if i == 6 else 1.0)
        return b

    runs = {}
    for on in (True, False):
        ext = ExtensionPoints()
        ext.add_step_guard(LossSpikeGuard(factor=4.0, action="rollback", min_steps=3))
        ext.step_guards[0].needs_loss = True  # the guard object itself reads the loss
        loop = TrainerLoop(
            _wan_engine(ext, True),
            FlowMatchingObjective(),
            fn_source(spiky, n=40, prefetch=2),
            steps=10,
            save_steps=4,
            output_dir=str(tmp_path / str(on)),
            seed=7,
            extension_points=ext,
            sync_free=True,
            lagged_event=LagEvents(),
            device_lookahead=on,
        )
        staged, handed = [], []
        orig_stage, orig_hand = source_mod._Stream.stage_next, source_mod._Stream._hand_out

        def stage_next(stream, device, orig=orig_stage, staged=staged):
            got = orig(stream, device)
            if got and isinstance(stream._staged, tuple):
                staged.append(stream._staged[0])
            return got

        def hand_out(stream, item, orig=orig_hand, handed=handed):
            batch = orig(stream, item)
            handed.append((stream.src.epoch, stream.src.position, batch))
            return batch

        monkeypatch.setattr(source_mod._Stream, "stage_next", stage_next)
        monkeypatch.setattr(source_mod._Stream, "_hand_out", hand_out)
        loop.run(resume=False)
        monkeypatch.undo()
        runs[on] = (loop, staged, handed)
    (on, staged, handed_on), (off, _, handed_off) = runs[True], runs[False]
    assert on.rollbacks == off.rollbacks == 1 and on.step == off.step == 10
    assert [(e, p) for e, p, _ in handed_on] == [(e, p) for e, p, _ in handed_off]
    assert [h["loss"] for h in on.history] == [h["loss"] for h in off.history]
    assert on.history_steps == off.history_steps == list(range(1, 11))
    # a staged batch that was never handed out: the one staged for the step the rollback replaced
    handed_objects = [b for _, _, b in handed_on]
    assert any(not any(s is h for h in handed_objects) for s in staged)
    for p, q in zip(on.engine.module.parameters(), off.engine.module.parameters()):
        assert torch.equal(p, q)


# ------------------------------------------------------------------------------------------ refusals
def test_a_loop_without_a_staging_stream_refuses_the_key():
    loop = make_loop(True, steps=3, source=CallableSource(mk_batch))
    with pytest.raises(ValueError, match="device_lookahead needs a data stream with stage_next"):
        loop.run(resume=False)
    assert loop.step == 0  # refused before any step


def test_a_source_that_builds_its_batches_on_the_device_refuses_the_key_before_any_step():
    loop = make_loop(True, steps=3, source=fn_source(mk_batch, n=40, device_batches=True))
    with pytest.raises(ValueError, match="already builds its batches on the device"):
        loop.run(resume=False)
    assert loop.step == 0


def test_the_loop_needs_the_engine_device_for_the_key():
    loop = make_loop(False, steps=1)
    engine = SimpleNamespace(config=SimpleNamespace(device=None), extension_points=ExtensionPoints())
    with pytest.raises(ValueError, match="needs the engine's device"):
        TrainerLoop(engine, loop.objective, loop.data, steps=1, device_lookahead=True)


# ------------------------------------------------------------------------------------------ the YAML key
def data_args(**section):
    return SimpleNamespace(sections={"parallelism": {}, "data": section, "training": {}})


def test_the_key_is_declared_off_by_default_and_must_be_true_or_false(fresh_options):
    models.load_all()
    fresh_options.load({})
    assert lookahead.enabled() is False
    fresh_options.load({"primus_diffusion_data": {"device_lookahead": True}})
    fresh_options.validate()  # declared: a misspelling would fail here, this spelling does not
    assert lookahead.enabled() is True
    fresh_options.load({"primus_diffusion_data": {"device_lookahead": "maybe"}})
    with pytest.raises(ValueError, match="device_lookahead must be true or false"):
        lookahead.enabled()
    fresh_options.load({"primus_diffusion_data": {"device_lookahaed": True}})
    with pytest.raises(ValueError, match="unknown primus_diffusion option"):
        fresh_options.validate()


def test_setup_refuses_the_key_with_prefetch_to_device(fresh_options):
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    models.load_all()
    fresh_options.load({"primus_diffusion_data": {"device_lookahead": True, "prefetch_to_device": True}})
    with pytest.raises(ValueError, match="two device paths"):
        DiffusersTrainer._validate_run_options(data_args(source="flux_precomputed"))
    fresh_options.load({"primus_diffusion_data": {"device_lookahead": True, "prefetch_to_device": False}})
    DiffusersTrainer._validate_run_options(data_args(source="flux_precomputed"))  # one device path: passes
    fresh_options.load({"primus_diffusion_data": {"device_lookahead": False, "prefetch_to_device": True}})
    DiffusersTrainer._validate_run_options(
        data_args(source="flux_precomputed")
    )  # the key off: nothing to refuse


def test_setup_warns_when_prefetch_to_device_cannot_move_the_copies_ahead_of_the_gathers(
    fresh_options, caplog
):
    """``prefetch_to_device`` with ``zero1_flat`` + ``rccl_sdma`` and the key off: one warning pointing to the key."""
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    models.load_all()
    flat = {"sharding": "zero1_flat"}  # all_gather_backend unset: nccl
    sdma = {**flat, "all_gather_backend": "rccl_sdma", "sdma_modules": ["transformer_blocks"]}

    def warnings_for(data, parallel):
        fresh_options.load({"primus_diffusion_data": data, "primus_diffusion_parallel": parallel})
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            DiffusersTrainer._validate_run_options(data_args(source="flux_precomputed"))
        return [r.getMessage() for r in caplog.records if "copy-engine all-gathers" in r.getMessage()]

    (message,) = warnings_for({"prefetch_to_device": True}, sdma)  # exactly one
    assert "prefetch_to_device does not move the batch copies ahead of the copy-engine all-gathers" in message
    assert "use device_lookahead" in message
    assert warnings_for({"prefetch_to_device": True, "device_lookahead": False}, sdma) == [message]
    # nothing to say: the key is on (its own refusal covers prefetch_to_device), prefetch is off, another sharding or
    # another all-gather backend (no copy-engine work behind the batch copies)
    assert warnings_for({"prefetch_to_device": False}, sdma) == []
    assert warnings_for({}, sdma) == []
    assert warnings_for({"prefetch_to_device": True}, {**sdma, "sharding": "zero3"}) == []
    assert warnings_for({"prefetch_to_device": True}, flat) == []
    assert warnings_for({"prefetch_to_device": True}, {**flat, "all_gather_backend": "nccl"}) == []


SYNTH = {"latent_c": 4, "latent_h": 4, "latent_w": 4, "text_len": 3, "text_dim": 8, "latent_t": 1}


def test_setup_refuses_the_key_with_the_synthetic_source(fresh_options):
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    models.load_all()
    args = data_args(source="synthetic_latents")
    fresh_options.load(
        {"primus_diffusion_data": {"device_lookahead": True, "synthetic": {**SYNTH, "device_resident": True}}}
    )
    with pytest.raises(ValueError, match="already lives on the GPU"):
        DiffusersTrainer._validate_run_options(args)
    fresh_options.load({"primus_diffusion_data": {"device_lookahead": True, "synthetic": dict(SYNTH)}})
    with pytest.raises(ValueError, match="does not stage batches"):
        DiffusersTrainer._validate_run_options(args)
    fresh_options.load({"primus_diffusion_data": {"synthetic": {**SYNTH, "device_resident": True}}})
    DiffusersTrainer._validate_run_options(args)  # the key off: the synthetic source is fine


def test_the_built_source_is_checked_too(fresh_options):
    fresh_options.load({"primus_diffusion_data": {"device_lookahead": True}})
    lookahead.check_source(fn_source(mk_batch, n=4))  # a BatchSource with host batches: fine
    with pytest.raises(ValueError, match="already builds its batches on the device"):
        lookahead.check_source(fn_source(mk_batch, n=4, device_batches=True))
    with pytest.raises(ValueError, match="CallableSource is not a BatchSource stream"):
        lookahead.check_source(CallableSource(mk_batch))
    fresh_options.load({})
    lookahead.check_source(CallableSource(mk_batch))  # the key off: any source
