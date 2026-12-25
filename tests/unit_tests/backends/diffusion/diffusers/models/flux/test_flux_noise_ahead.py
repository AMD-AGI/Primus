###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_flux.noise_ahead``: the next micro-batch's noise is drawn, and its host-to-device copies issued, at
the end of the current ``compute_loss`` (CPU, tiny).

What the tests pin down:

* every value the loss sees (posterior draw, noise, ``t``) and the generator state at every point a checkpoint could be
  written are bit for bit the key-off run's, over many calls, a resume, a reseed (rollback), a changed batch shape, an
  evaluation in between and a gradient accumulation;
* an independent replay of the documented draw order (``eps``, ``noise``, ``t``) from a second generator gives the same
  values (so "same as key off" is not "same bug twice");
* the copies are issued where the key says: with the key on none is issued between an optimizer step (which launches the
  all-gathers) and the next forward; with the key off all three are (the defect, as the control).
"""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers import components, models  # noqa: E402
from primus.backends.diffusion.diffusers.engine import (  # noqa: E402
    DiffusersEngine,
    EngineConfig,
)
from primus.backends.diffusion.diffusers.mlperf import (  # noqa: E402
    evaluation as mlperf_eval,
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
from primus.backends.diffusion.diffusers.objectives.factory import (  # noqa: E402
    build_objective,
)
from primus.backends.diffusion.diffusers.protocols import ExtensionPoints  # noqa: E402
from primus.backends.diffusion.diffusers.trainer import (  # noqa: E402
    CallableSource,
    TrainerLoop,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)

B, C, H = 4, 4, 8


def mk_batch(i, b=B):
    g = torch.Generator().manual_seed(100 + i)
    f = lambda *s: torch.randn(*s, generator=g).to(torch.bfloat16)  # noqa: E731
    return {
        "latents": torch.zeros(b, 16, 16, dtype=torch.bfloat16),
        "mean": f(b, C, H, H),
        "logvar": f(b, C, H, H) * 0.5,
        "conditioning": {"encoder_hidden_states": f(b, 6, 32), "pooled_projections": f(b, 16)},
        "timestep": torch.arange(b) % 8,
    }


class FakeModel:
    """Records what the objective hands to ``predict`` and when; a deterministic, parameter-free forward."""

    def __init__(self, events=None, training=True):
        self.training = training
        self.events = events if events is not None else []
        self.seen = []

    def pack_latents(self, x):
        return x.reshape(x.shape[0], -1)

    def predict(self, x, t, cond, guidance):
        self.events.append("predict")
        self.seen.append((x.clone(), t.clone()))
        return x * 0.5 + 1


def gen(seed=11):
    return torch.Generator().manual_seed(seed)


def run(obj, batches, g, model=None, between=None):
    """``compute_loss`` over ``batches``; returns the losses and the generator state after every call. ``between(k, g)``
    runs after call ``k`` (a checkpoint, a reseed, an evaluation)."""
    model = model if model is not None else FakeModel()
    losses, states = [], []
    for k, batch in enumerate(batches):
        losses.append(obj.compute_loss(model, batch, generator=g).loss)
        states.append(g.get_state().clone())
        if between is not None:
            between(k, g)
    return model, losses, states


def assert_same_run(a, b):
    (ma, la, sa), (mb, lb, sb) = a, b
    assert len(la) == len(lb) and len(ma.seen) == len(mb.seen)
    # the loss reads eps, noise and t through target and x_t
    assert all(torch.equal(x, y) for x, y in zip(la, lb))
    assert all(torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) for x, y in zip(ma.seen, mb.seen))
    # the generator state a checkpoint would save, call by call
    assert all(torch.equal(x, y) for x, y in zip(sa, sb))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_values_and_generator_state_equal_the_key_off_run_over_many_calls(dtype):
    batches = [mk_batch(i) for i in range(7)]
    off = run(FluxMLPerfObjective(dtype), batches, gen())
    obj = FluxMLPerfObjective(dtype, noise_ahead=True)
    on = run(obj, batches, gen())
    assert_same_run(on, off)
    assert (obj.early_drawn, obj.early_taken, obj.early_dropped) == (7, 6, 0)  # the last draw is never used


def test_the_values_follow_the_documented_draw_order_eps_noise_t():
    """A second generator replays eps, noise, t by hand for every call; the objective's inputs equal them bitwise."""
    batches = [mk_batch(i) for i in range(5)]
    obj = FluxMLPerfObjective(torch.bfloat16, noise_ahead=True)
    model, _, _ = run(obj, batches, gen())
    ref = gen()
    plain = FluxMLPerfObjective(torch.bfloat16)
    for (x, t), batch in zip(model.seen, batches):
        eps = torch.randn(batch["mean"].shape, generator=ref, dtype=torch.bfloat16)
        noise = torch.randn(batch["mean"].shape, generator=ref, dtype=torch.bfloat16)
        t_ref = torch.rand((B,), generator=ref, dtype=torch.float32).to(torch.bfloat16)
        labels = plain.sample_labels(batch["mean"], batch["logvar"], eps=eps)
        s = t_ref.view(-1, 1, 1, 1)
        assert torch.equal(t, t_ref)
        assert torch.equal(x, ((1 - s) * labels + s * noise).reshape(B, -1))


def _exp_in_fp32(monkeypatch, on=lambda: True):
    """What bf16 autocast does to ``torch.exp`` (CUDA runs it in float32): the labels, and so the noise drawn like
    them, become float32 (a zero1_flat run with fp32 master weights has them so: bf16 draw, float32 noise)."""
    orig = torch.exp
    monkeypatch.setattr(torch, "exp", lambda x: orig(x.float() if on() else x))


def test_noise_is_drawn_in_the_dtype_of_the_labels_when_exp_runs_in_float32(monkeypatch):
    """The early draw must be the draw the call makes in place: ``_randn_like(labels)`` has the labels' dtype, float32
    under autocast, whatever the objective's dtype. Drawing it in the objective's bf16 would be another tensor and
    another generator state."""
    _exp_in_fp32(monkeypatch)
    batches = [mk_batch(i) for i in range(6)]
    off = run(FluxMLPerfObjective(torch.bfloat16), batches, gen())
    obj = FluxMLPerfObjective(torch.bfloat16, noise_ahead=True)
    on = run(obj, batches, gen())
    assert_same_run(on, off)
    assert (obj.early_drawn, obj.early_taken, obj.early_dropped) == (6, 5, 0)
    assert all(x.dtype == torch.float32 for x, _ in on[0].seen)  # the noise really is float32 in this run
    # the draw order by hand: eps in bf16, noise in float32, then t
    ref = gen()
    plain = FluxMLPerfObjective(torch.bfloat16)
    for (x, t), batch in zip(on[0].seen, batches):
        eps = torch.randn(batch["mean"].shape, generator=ref, dtype=torch.bfloat16)
        noise = torch.randn(batch["mean"].shape, generator=ref, dtype=torch.float32)
        t_ref = torch.rand((B,), generator=ref, dtype=torch.float32).to(torch.bfloat16)
        labels = plain.sample_labels(batch["mean"], batch["logvar"], eps=eps)
        s = t_ref.view(-1, 1, 1, 1)
        assert torch.equal(x, ((1 - s) * labels + s * noise).reshape(B, -1))


def test_the_early_noise_dtype_is_part_of_what_a_call_checks_before_taking_it(monkeypatch):
    """The autocast state differs between the early draw and the call that would take it (an evaluation's context,
    say): the draw is stale and the call draws in place, bitwise the key-off run under the same states."""
    state = {"fp32": True}
    _exp_in_fp32(monkeypatch, on=lambda: state["fp32"])
    batches = [mk_batch(i) for i in range(7)]
    flips = {1: False, 3: True}  # the state in force when call k is made

    def flip(k, g):
        if k + 1 in flips:
            state["fp32"] = flips[k + 1]

    def play(noise_ahead):
        state["fp32"] = True
        obj = FluxMLPerfObjective(torch.bfloat16, noise_ahead=noise_ahead)
        return obj, run(obj, batches, gen(), between=flip)

    _, off = play(False)
    obj, on = play(True)
    assert_same_run(on, off)
    assert obj.early_dropped == 2  # the draws made before the two flips
    assert obj.early_taken == 4  # calls 2, 4, 5 and 6 take theirs; calls 1 and 3 find theirs stale


def test_real_autocast_leaves_the_key_on_run_bitwise_the_key_off_run():
    """The same with the real context (on the CPU, bf16): whatever dtype the labels get there, the two runs agree."""
    batches = [mk_batch(i) for i in range(5)]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        off = run(FluxMLPerfObjective(torch.bfloat16), batches, gen())
        obj = FluxMLPerfObjective(torch.bfloat16, noise_ahead=True)
        on = run(obj, batches, gen())
    assert_same_run(on, off)
    assert obj.early_dropped == 0 and obj.early_taken == 4


def test_the_generator_is_not_advanced_by_the_early_draw_but_by_taking_it():
    obj = FluxMLPerfObjective(torch.bfloat16, noise_ahead=True)
    g, off_g = gen(), gen()
    model = FakeModel()
    FluxMLPerfObjective(torch.bfloat16).compute_loss(FakeModel(), mk_batch(0), generator=off_g)
    obj.compute_loss(model, mk_batch(0), generator=g)
    # the next micro-batch's draws exist, and the generator is where a key-off run leaves it
    assert obj._ahead is not None
    assert torch.equal(g.get_state(), off_g.get_state())
    obj.compute_loss(model, mk_batch(1), generator=g)
    FluxMLPerfObjective(torch.bfloat16).compute_loss(FakeModel(), mk_batch(1), generator=off_g)
    assert torch.equal(g.get_state(), off_g.get_state())


def test_a_checkpoint_resume_in_the_middle_is_bitwise_the_uninterrupted_key_off_run():
    batches = [mk_batch(i) for i in range(8)]
    off = run(FluxMLPerfObjective(torch.bfloat16), batches, gen())
    saved = {}

    def checkpoint(k, g):
        if k == 3:  # what ``_RngState.state_dict`` saves after call 3
            saved["state"] = g.get_state()

    run(FluxMLPerfObjective(torch.bfloat16, noise_ahead=True), batches[:4], gen(), between=checkpoint)
    resumed = gen(seed=999)  # a fresh process: another seed, then the checkpoint's state
    resumed.set_state(saved["state"])
    fresh = FluxMLPerfObjective(torch.bfloat16, noise_ahead=True)  # no early draw survives a restart
    model, losses, states = run(fresh, batches[4:], resumed)
    assert all(torch.equal(x, y) for x, y in zip(losses, off[1][4:]))
    assert all(torch.equal(x[0], y[0]) for x, y in zip(model.seen, off[0].seen[4:]))
    assert all(torch.equal(x, y) for x, y in zip(states, off[2][4:]))


def test_a_resume_into_the_same_objective_drops_the_stale_early_draw():
    """The loop restores the generator while the objective object lives on (a rollback does): the early draw was made
    for the state before, so it must not be used."""
    batches = [mk_batch(i) for i in range(6)]
    snap = {}

    def rollback(k, g):
        if k == 1:
            snap["state"] = g.get_state()
        if k == 3:
            g.set_state(snap["state"])  # back to the state after call 1

    obj = FluxMLPerfObjective(torch.bfloat16, noise_ahead=True)
    model, losses, states = run(obj, batches, gen(), between=rollback)
    # the key-off reference with the same rewind
    off = run(FluxMLPerfObjective(torch.bfloat16), batches, gen(), between=rollback)
    assert_same_run((model, losses, states), off)


def test_a_reseed_between_steps_as_the_rollback_does_is_bitwise_the_key_off_run():
    batches = [mk_batch(i) for i in range(6)]

    def reseed(k, g):
        if k == 2:
            g.manual_seed(7 + 1_000_003)

    obj = FluxMLPerfObjective(torch.bfloat16, noise_ahead=True)
    on = run(obj, batches, gen(), between=reseed)
    off = run(FluxMLPerfObjective(torch.bfloat16), batches, gen(), between=reseed)
    assert_same_run(on, off)
    counts = (obj.early_drawn, obj.early_taken, obj.early_dropped)
    assert counts == (6, 4, 1)  # the draw before the reseed is stale


def test_a_new_batch_shape_draws_in_place_like_the_key_off_run():
    """A ragged last batch: the early draw was for the old shape, it is dropped and the shapes of the new batch are drawn
    from the unchanged generator."""
    sizes = [B, B, 2, B, B, 3]
    batches = [mk_batch(i, b) for i, b in enumerate(sizes)]
    obj = FluxMLPerfObjective(torch.bfloat16, noise_ahead=True)
    on = run(obj, batches, gen())
    off = run(FluxMLPerfObjective(torch.bfloat16), batches, gen())
    assert_same_run(on, off)
    counts = (obj.early_drawn, obj.early_taken, obj.early_dropped)
    assert counts == (6, 2, 3)  # B B | 2 | B B | 3: three draws go stale


def test_mean_and_logvar_of_different_shapes_are_never_drawn_early():
    batch = mk_batch(0)
    batch["logvar"] = batch["logvar"][:, :1]  # broadcasts against mean: the noise follows the broadcast shape
    obj = FluxMLPerfObjective(torch.bfloat16, noise_ahead=True)
    g, off_g = gen(), gen()
    obj.compute_loss(FakeModel(), batch, generator=g)
    FluxMLPerfObjective(torch.bfloat16).compute_loss(FakeModel(), batch, generator=off_g)
    assert obj._ahead is None and torch.equal(g.get_state(), off_g.get_state())


def test_an_evaluation_between_steps_neither_takes_nor_changes_the_early_draw():
    """The evaluator calls the same objective in eval mode with its own generator and ``timestep`` ids from the batch."""
    batches = [mk_batch(i) for i in range(6)]
    eval_gen = gen(5)
    eval_model = FakeModel(training=False)

    def evaluate(k, g):
        if k in (1, 3):
            obj_in_use.compute_loss(eval_model, mk_batch(50 + k), generator=eval_gen)

    obj_in_use = FluxMLPerfObjective(torch.bfloat16, noise_ahead=True)
    on = run(obj_in_use, batches, gen(), between=evaluate)
    eval_on = [(x.clone(), t.clone()) for x, t in eval_model.seen]
    eval_gen_state_on = eval_gen.get_state()

    eval_gen, eval_model = gen(5), FakeModel(training=False)
    obj_in_use = FluxMLPerfObjective(torch.bfloat16)
    off = run(obj_in_use, batches, gen(), between=evaluate)
    assert_same_run(on, off)
    assert all(
        torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(eval_on, eval_model.seen)
    )  # the evaluation's own values are the key-off ones
    assert torch.equal(eval_gen_state_on, eval_gen.get_state())


def test_an_evaluation_does_not_arm_an_early_draw():
    obj = FluxMLPerfObjective(torch.bfloat16, noise_ahead=True)
    obj.compute_loss(FakeModel(training=False), mk_batch(0), generator=gen())
    assert obj._ahead is None


def test_no_generator_never_draws_early_and_uses_the_global_rngs_as_before():
    obj = FluxMLPerfObjective(torch.bfloat16, noise_ahead=True)
    torch.manual_seed(3)
    obj.compute_loss(FakeModel(), mk_batch(0))
    a = torch.random.get_rng_state()
    torch.manual_seed(3)
    FluxMLPerfObjective(torch.bfloat16).compute_loss(FakeModel(), mk_batch(0))
    assert obj._ahead is None and torch.equal(a, torch.random.get_rng_state())


def test_a_warmup_generator_leaves_a_stale_draw_that_the_training_generator_never_takes():
    """MLPerf warm-up runs the objective on a generator of its own; the run's generator starts at another state."""
    obj = FluxMLPerfObjective(torch.bfloat16, noise_ahead=True)
    obj.compute_loss(FakeModel(), mk_batch(0), generator=gen(0))  # the warm-up call
    assert obj._ahead is not None
    batches = [mk_batch(i) for i in range(4)]
    on = run(obj, batches, gen(10007))
    off = run(FluxMLPerfObjective(torch.bfloat16), batches, gen(10007))
    assert_same_run(on, off)


def test_the_key_off_objective_holds_no_early_draw_and_draws_three_times_per_call(monkeypatch):
    calls = []
    orig = flux_obj.to_device_async
    monkeypatch.setattr(flux_obj, "to_device_async", lambda *a, **k: (calls.append(1), orig(*a, **k))[1])
    obj = FluxMLPerfObjective(torch.bfloat16)
    g = gen()
    for i in range(3):
        obj.compute_loss(FakeModel(), mk_batch(i), generator=g)
        assert obj._ahead is None and len(calls) == 3 * (i + 1)
    assert FluxMLPerfObjective().noise_ahead is False


# ------------------------------------------------------------------------------------------ a draw that raises, the record
@pytest.mark.parametrize("which", ["eps", "noise", "t"])
def test_an_early_draw_that_raises_leaves_the_generator_where_the_key_off_run_holds_it(monkeypatch, which):
    """An allocation failure in the early draw (here at its ``eps``, ``noise`` or ``t`` copy) must not leave the generator
    advanced or a half-made stash behind: the call after it draws in place and equals the key-off run."""
    batches = [mk_batch(i) for i in range(4)]
    off_g = gen()
    off_obj = FluxMLPerfObjective(torch.bfloat16)
    off_obj.compute_loss(FakeModel(), batches[0], generator=off_g)
    off_after_first = off_g.get_state().clone()
    off = run(off_obj, batches[1:], off_g)

    orig = flux_obj.to_device_async
    count = {"n": 0}

    def failing(*a, **k):
        count["n"] += 1
        if count["n"] == 3 + 1 + ("eps", "noise", "t").index(which):  # the in-place draws are calls 1-3
            raise RuntimeError("allocation failure")
        return orig(*a, **k)

    monkeypatch.setattr(flux_obj, "to_device_async", failing)
    g, obj = gen(), FluxMLPerfObjective(torch.bfloat16, noise_ahead=True)
    with pytest.raises(RuntimeError, match="allocation failure"):
        obj.compute_loss(FakeModel(), batches[0], generator=g)
    assert torch.equal(g.get_state(), off_after_first)  # not advanced, whichever of the three draws raised
    assert obj._ahead is None and (obj.early_drawn, obj.early_taken, obj.early_dropped) == (0, 0, 0)
    on = run(obj, batches[1:], g)  # the same objective carries on
    assert_same_run(on, off)
    # the first call after the failure drew in place; the next two took their early draws
    assert (obj.early_drawn, obj.early_taken, obj.early_dropped) == (3, 2, 0)


def test_the_record_of_the_early_draws_is_none_with_the_key_off_and_the_counters_with_it_on():
    batches = [mk_batch(i) for i in range(6)]
    off = FluxMLPerfObjective(torch.bfloat16)
    run(off, batches, gen())
    assert off.noise_ahead_record() is None
    obj = FluxMLPerfObjective(torch.bfloat16, noise_ahead=True)
    assert obj.noise_ahead_record() == {"early_drawn": 0, "early_taken": 0, "early_dropped": 0}
    run(obj, batches, gen())
    # a working key: every draw but the run's last is used, none is dropped
    assert obj.noise_ahead_record() == {"early_drawn": 6, "early_taken": 5, "early_dropped": 0}

    def reseed(k, g):
        if k == 2:
            g.manual_seed(5)

    stale = FluxMLPerfObjective(torch.bfloat16, noise_ahead=True)
    run(stale, batches, gen(), between=reseed)
    # a reseed drops one early draw: the record shows a run whose draws are lost
    assert stale.noise_ahead_record() == {"early_drawn": 6, "early_taken": 4, "early_dropped": 1}


def test_building_the_objective_touches_no_device_and_pins_nothing(monkeypatch, fresh_options):
    """The key is read when the objective is built, before the runtime has set the device up: building (key on or off) must
    not query the device count, initialise the device, allocate pinned memory or issue a copy."""

    models.load_all()  # the imports are not the build: only the construction is watched

    def touched(*a, **k):
        pytest.fail("the objective's build touched the device or pinned memory")

    for name in ("is_available", "device_count", "current_device", "_lazy_init", "get_device_properties"):
        monkeypatch.setattr(torch.cuda, name, touched)
    monkeypatch.setattr(torch._C, "_cuda_getDeviceCount", touched, raising=False)
    monkeypatch.setattr(torch._C, "_cuda_init", touched, raising=False)
    monkeypatch.setattr(torch.Tensor, "pin_memory", touched)
    monkeypatch.setattr(flux_obj, "to_device_async", touched)
    for on in (True, False):
        fresh_options.load({"primus_diffusion_flux": {"noise_ahead": on}})
        obj = build_objective("flux_mlperf", engine=None, sampler=None)
        zero = {"early_drawn": 0, "early_taken": 0, "early_dropped": 0}
        assert obj.noise_ahead is on and obj._ahead is None
        assert obj.noise_ahead_record() == (zero if on else None)


# ------------------------------------------------------------------------------------------ where the copies are issued
def _copies_between_optimizer_and_forward(events):
    """The host-to-device copies issued after an ``optimizer_step`` (which launches the all-gathers) and before the next
    ``predict`` (the forward), one count per optimizer step that is followed by a forward."""
    counts, since = [], None
    for e in events:
        if e == "optimizer_step":
            since = 0
        elif e == "h2d" and since is not None:
            since += 1
        elif e == "predict" and since is not None:
            counts.append(since)
            since = None
    return counts


@pytest.mark.parametrize("ahead", [True, False])
def test_the_noise_copies_are_issued_before_the_optimizer_step_only_with_the_key_on(monkeypatch, ahead):
    events = []
    orig = flux_obj.to_device_async

    def spy(*a, **k):
        events.append("h2d")
        return orig(*a, **k)

    monkeypatch.setattr(flux_obj, "to_device_async", spy)
    obj, model, g = FluxMLPerfObjective(torch.bfloat16, noise_ahead=ahead), FakeModel(events), gen()
    for step in range(5):
        obj.compute_loss(model, mk_batch(step), generator=g)
        events.append("optimizer_step")
    counts = _copies_between_optimizer_and_forward(events)
    assert len(counts) == 4
    # on: the three copies (eps, noise, t) of the next step went out before the optimizer step; off: they follow it, behind
    # the all-gathers it launched
    assert counts == ([0] * 4 if ahead else [3] * 4)
    # and with the key on they are issued after the forward of the step before: predict, 3 copies, optimizer step
    if ahead:
        assert events[:8] == ["h2d"] * 3 + ["predict"] + ["h2d"] * 3 + ["optimizer_step"]


# ------------------------------------------------------------------------------------------ the real loop
def _loop(noise_ahead, *, steps, ga, out=None, save_steps=0, seed=7):
    torch.manual_seed(0)
    model = PrimusFluxTransformer(**tm.FLUX_CONFIG)
    ext = ExtensionPoints()
    engine = DiffusersEngine(model, EngineConfig(lr=1e-3, max_grad_norm=1.0), extension_points=ext)
    engine.initialize()
    obj = FluxMLPerfObjective(torch.float32, noise_ahead=noise_ahead)
    source = CallableSource(lambda i: mk_batch(i))
    return TrainerLoop(
        engine,
        obj,
        source,
        steps=steps,
        grad_accum=ga,
        save_steps=save_steps,
        output_dir=str(out) if out else None,
        seed=seed,
        extension_points=ext,
        final_save=False,
    )


def _params(loop):
    return {n: p.detach().clone() for n, p in loop.engine.module.named_parameters()}


def _same_params(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("ga", [1, 2])
def test_the_real_loop_is_bitwise_the_key_off_loop_with_and_without_accumulation(ga):
    off, on = _loop(False, steps=4, ga=ga), _loop(True, steps=4, ga=ga)
    off.run(resume=False)
    on.run(resume=False)
    assert [h["loss"] for h in on.history] == [h["loss"] for h in off.history]
    assert [h["grad_norm"] for h in on.history] == [h["grad_norm"] for h in off.history]
    assert _same_params(_params(on), _params(off))
    assert torch.equal(on.generator.get_state(), off.generator.get_state())
    assert on.objective._ahead is not None  # the draw of the step after the last one is made and never used


def test_the_real_loop_resumes_a_key_on_checkpoint_bitwise_like_the_key_off_run(tmp_path):
    base = _loop(False, steps=4, ga=2)
    base.run(resume=False)
    first = _loop(True, steps=2, ga=2, out=tmp_path, save_steps=2)
    first.run(resume=False)
    second = _loop(True, steps=4, ga=2, out=tmp_path, save_steps=2)  # a new engine, loop and objective
    second.run(resume=True)
    assert second.step == 4 and len(second.history) == 2
    assert [h["loss"] for h in second.history] == [h["loss"] for h in base.history[2:]]
    assert _same_params(_params(second), _params(base))
    assert torch.equal(second.generator.get_state(), base.generator.get_state())


def _warmup(loop, train_steps=2):
    """The MLPerf warm-up on the loop's own engine and objective, at the shapes of ``mk_batch``."""
    mlperf_eval.warmup(
        loop.engine,
        loop.objective,
        train_batch_size=B,
        eval_batch_size=B,
        train_steps=train_steps,
        val_steps=1,
        eval_tail=1,
        text_len=6,
        latent_size=H,
    )


def test_reset_noise_ahead_forgets_the_early_draw_and_the_counters():
    obj = FluxMLPerfObjective(torch.bfloat16, noise_ahead=True)
    run(obj, [mk_batch(i) for i in range(3)], gen())
    assert obj._ahead is not None and obj.early_drawn == 3
    obj.reset_noise_ahead()
    assert obj._ahead is None
    assert obj.noise_ahead_record() == {"early_drawn": 0, "early_taken": 0, "early_dropped": 0}


def test_the_warmup_leaves_no_early_draw_and_no_count_behind():
    loop = _loop(True, steps=2, ga=1)
    _warmup(loop)
    assert loop.objective._ahead is None
    assert loop.objective.noise_ahead_record() == {"early_drawn": 0, "early_taken": 0, "early_dropped": 0}


def test_after_a_warmup_a_working_key_has_taken_every_draw_but_the_last_and_dropped_none():
    """The warm-up draws from a generator of its own, so its last early draw was dropped at the first real step: a
    working key ended with ``early_dropped`` 1 and ``early_taken`` two below ``early_drawn``."""
    loop = _loop(True, steps=4, ga=1)
    _warmup(loop)
    loop.run(resume=False)
    record = loop.objective.noise_ahead_record()
    assert record == {"early_drawn": 4, "early_taken": 3, "early_dropped": 0}
    assert record["early_taken"] == record["early_drawn"] - 1 and record["early_dropped"] == 0


def _warmed_run(noise_ahead, steps=4, ga=2):
    loop = _loop(noise_ahead, steps=steps, ga=ga)
    _warmup(loop)
    loop.run(resume=False)
    return loop


def test_clearing_the_warmup_draw_changes_no_training_value(monkeypatch):
    """The cleared draw was never taken: the run's generator is at another state. Losses, gradient norms, weights and the
    generator state after the run are bit for bit those of the run that keeps it, and those of the key-off run.
    """
    cleared = _warmed_run(True)
    monkeypatch.setattr(FluxMLPerfObjective, "reset_noise_ahead", lambda self: None)
    kept = _warmed_run(True)
    assert kept.objective.noise_ahead_record()["early_dropped"] == 1  # what the reset removes from the record
    off = _warmed_run(False)
    for other in (kept, off):
        assert [h["loss"] for h in cleared.history] == [h["loss"] for h in other.history]
        assert [h["grad_norm"] for h in cleared.history] == [h["grad_norm"] for h in other.history]
        assert _same_params(_params(cleared), _params(other))
        assert torch.equal(cleared.generator.get_state(), other.generator.get_state())


def test_the_real_loop_issues_the_copies_before_the_optimizer_step_with_the_key_on(monkeypatch):
    events = []
    orig = flux_obj.to_device_async
    monkeypatch.setattr(flux_obj, "to_device_async", lambda *a, **k: (events.append("h2d"), orig(*a, **k))[1])
    counts = {}
    for ahead in (True, False):
        events.clear()
        loop = _loop(ahead, steps=4, ga=2)
        eng = loop.engine
        opt_step, predict = eng.optimizer_step, eng.module.predict

        def stepping(opt_step=opt_step):
            events.append("optimizer_step")
            return opt_step()

        def predicting(*a, predict=predict, **k):
            events.append("predict")
            return predict(*a, **k)

        eng.optimizer_step = stepping
        eng.module.predict = predicting
        loop.run(resume=False)
        counts[ahead] = _copies_between_optimizer_and_forward(events)
    assert counts[True] == [0, 0, 0] and counts[False] == [3, 3, 3]


# ------------------------------------------------------------------------------------------ the YAML key
def test_the_yaml_key_is_declared_off_by_default_and_read_when_the_objective_is_built(fresh_options):
    models.load_all()
    fresh_options.load({"primus_diffusion_flux": {"noise_ahead": True}})
    fresh_options.validate()  # declared: a misspelling would fail here, this spelling does not
    assert build_objective("flux_mlperf", engine=None, sampler=None).noise_ahead is True
    fresh_options.load({})
    assert build_objective("flux_mlperf", engine=None, sampler=None).noise_ahead is False
    fresh_options.load({"primus_diffusion_flux": {"noise_ahead": "maybe"}})
    with pytest.raises(ValueError, match="noise_ahead must be true or false"):
        build_objective("flux_mlperf", engine=None, sampler=None)


def test_the_key_is_refused_with_an_objective_that_does_not_read_it(fresh_options):
    from primus.backends.diffusion.diffusers.trainer.trainer import (
        resolve_objective_name,
    )

    models.load_all()
    components.load_all()
    fresh_options.load({"primus_diffusion_flux": {"noise_ahead": True}})
    with pytest.raises(ValueError, match="noise_ahead is read by the flux_mlperf objective only"):
        resolve_objective_name("sft", "synthetic_latents")
    fresh_options.load(
        {
            "primus_diffusion_flux": {"noise_ahead": True},
            "primus_diffusion_objective": {"name": "flux_mlperf"},
        }
    )
    assert resolve_objective_name("pretrain", "flux_precomputed") == "flux_mlperf"
    fresh_options.load({"primus_diffusion_flux": {"noise_ahead": False}})
    assert resolve_objective_name("sft", "synthetic_latents") == "flow_matching"
