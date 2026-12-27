###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""Evaluation after the A6W4 -> FP8 switch: an evaluation pass runs inside Turbo's ``preserve_delayed_scaling`` of the schedule's
recipe, so the scales it records and steps through are taken back when it ends.

Covered: the schedule's ``eval_scope`` (a pass restores every scale, maximum and ready flag, while the pass itself moves them; the
sampler's forwards all cast with the scales of the last training step; the MLPerf evaluation's per-batch hook steps the recipe inside
the pass and only there; an exception restores too; the next training forward casts with the scale it would have used without the
evaluation; a pass before the recipe has stepped casts dynamically and resets the recipe after it; a weight load takes the recipe back
to that state; no recipe, no Turbo call) and, with the real Primus-Turbo when it imports, the same restore over the real recipe. The
extension point and the callers are in ``trainer/test_eval_scope.py``, the per-batch hook of the evaluation loop in ``mlperf``.

Primus-Turbo is the fake of ``test_a6w4_fp8_switch`` (``fixtures/fake_delayed_scaling.py``): a ``gemm_fp8`` that does what the real op
does to a registered state and nothing else (cast with the stored scale, the first call measures, record the maximum), and a recipe
whose ``step()`` turns the maxima into scales. No quantized GEMM is computed.
"""

import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
import torch.nn as nn  # noqa: E402

from primus.backends.diffusion.diffusers.quantization import turbo  # noqa: E402
from primus.backends.diffusion.diffusers.quantization.schedule import (  # noqa: E402
    FpropSwitchSchedule,
)
from primus.backends.diffusion.diffusers.quantization.swap import MARK  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    fake_delayed_scaling as fds,
)
from tests.unit_tests.backends.diffusion.diffusers.quantization import (  # noqa: E402
    test_a6w4_fp8_switch as sw,
)
from tests.unit_tests.backends.diffusion.diffusers.quantization import (  # noqa: E402
    test_mxfp6_precision as mx,
)


@pytest.fixture(autouse=True)
def _opts(fresh_options):
    yield


def a6w4_model(monkeypatch, **opts):
    """The two A6W4 linears of ``FlatModel`` with the switch on and the schedule at step 3 (the first FP8 step), recipe and states made."""
    model = sw.swapped(monkeypatch, **dict(sw.SWITCH, **opts))
    sched, trainer = FpropSwitchSchedule(), sw.trainer_for(model)
    sched.on_train_begin(trainer)
    sched.on_step_begin(trainer, 3)
    assert sched.switched
    fds.casts.clear()
    return model, sched, trainer


def train_step(model, sched, trainer, scale, step=3):
    """One FP8 training step of the first linear: a forward, then the loop's ``on_step_end`` (``recipe.step()``)."""
    model.a(x(scale))
    sched.on_step_end(trainer, step, {})


def values(model):
    """Every state as plain numbers: its scales, its recorded maxima and its ready flags."""
    return {
        n: (m.fp8_state.scale.tolist(), m.fp8_state.amax.tolist(), list(m.fp8_state.ready))
        for n, m in model.named_modules()
        if getattr(m, "fp8_state", None) is not None
    }


def x(scale, tokens=300):
    return torch.full((tokens, 1024), float(scale))


def input_scales():
    """The scale each activation cast of the log used, in call order."""
    return [c[2] for c in fds.casts if c[1] == "input"]


# ---------------------------------------------------------------- the schedule's scope
def test_a_pass_restores_every_scale_maximum_and_flag_and_the_pass_moved_them(monkeypatch):
    model, sched, trainer = a6w4_model(monkeypatch)
    train_step(model, sched, trainer, 2)  # the first FP8 step: its maxima became the scales
    model.a(x(3))  # the next step's forward is under way: a recorded maximum is pending
    before = values(model)
    assert before["a"][2] == [True, True] and before["a"][1][0] > 0
    steps = sched.recipe.steps
    with sched.eval_scope(trainer):
        model.eval()
        model.a(x(40)), model.b(x(40))
        sched.on_eval_batch_end(trainer)
        assert values(model) != before and sched.recipe.steps == steps + 1  # the restore below is not vacuous
        model.train()
    assert values(model) == before and sched.recipe.steps == steps  # bitwise: values and flags, and the count


def test_the_sampler_forwards_all_cast_with_the_scale_the_training_step_left(monkeypatch):
    """No per-batch hook (the validation sampler): every sample casts with the last training step's scales."""
    model, sched, trainer = a6w4_model(monkeypatch)
    train_step(model, sched, trainer, 2)
    fds.casts.clear()
    with sched.eval_scope(trainer):
        model.a(x(8)), model.a(x(16)), model.a(x(32))
    assert input_scales() == [pytest.approx(2 / 448)] * 3


def test_the_mlperf_batches_see_the_maxima_of_the_batch_before_through_the_per_batch_hook(monkeypatch):
    model, sched, trainer = a6w4_model(monkeypatch)
    train_step(model, sched, trainer, 2)
    before = values(model)["a"]
    fds.casts.clear()
    with sched.eval_scope(trainer):
        for scale in (8, 16, 32):
            model.a(x(scale))
            sched.on_eval_batch_end(trainer)  # what the evaluation loop calls after each batch
    first, second, third = input_scales()
    assert first == pytest.approx(2 / 448)  # the first batch casts with the scale the training step left
    assert second == pytest.approx(8 / 448) and third == pytest.approx(
        16 / 448
    )  # batch k uses batch k-1's maxima
    assert values(model)["a"] == before  # and the pass as a whole leaves nothing


def test_the_per_batch_hook_steps_only_inside_a_preserved_pass(monkeypatch):
    model, sched, trainer = a6w4_model(monkeypatch)
    sched.on_eval_batch_end(trainer)  # outside any pass: nothing to take back, so nothing stepped
    assert sched.recipe.steps == 0
    with sched.eval_scope(
        trainer
    ):  # a pass before the first step is not preserved either: it casts dynamically
        sched.on_eval_batch_end(trainer)
    assert sched.recipe.steps == 0
    train_step(model, sched, trainer, 2)
    with sched.eval_scope(trainer):
        sched.on_eval_batch_end(trainer)
        sched.on_eval_batch_end(trainer)
        assert sched.recipe.steps == 3
    assert sched.recipe.steps == 1  # the pass's steps are gone with it
    sched.on_eval_batch_end(trainer)
    assert sched.recipe.steps == 1


def test_the_next_training_forward_casts_with_the_scale_it_would_have_used_without_the_evaluation(
    monkeypatch,
):
    def run(with_eval):
        torch.manual_seed(0)  # the same weights in both runs
        model, sched, trainer = a6w4_model(monkeypatch)
        train_step(model, sched, trainer, 2)
        if with_eval:
            with sched.eval_scope(trainer):
                model.a(x(500)), sched.on_eval_batch_end(trainer)
                model.a(x(0.001)), sched.on_eval_batch_end(trainer)
        fds.casts.clear()
        train_step(model, sched, trainer, 3, step=4)
        train_step(model, sched, trainer, 5, step=5)
        return input_scales(), values(model)["a"], sched.recipe.steps

    assert run(with_eval=True) == run(with_eval=False)


def test_a_pass_before_the_first_recipe_step_casts_dynamically_and_the_recipe_is_reset_after_it(monkeypatch):
    """Turbo cannot snapshot a recipe that has not stepped: the pass casts with its own maxima, and the reset after it takes back the
    maxima it recorded, so the first training step bootstraps from its own (native drops the entry the same way).
    """
    model, sched, trainer = a6w4_model(monkeypatch)
    assert not sched._stepped
    with sched.eval_scope(trainer):
        model.a(x(9))
        assert values(model)["a"][1][0] > 0  # the pass recorded a maximum
    assert sched.recipe.resets == 1 and not fds.preserve_calls
    assert values(model)["a"][1] == [0.0, 0.0] and values(model)["a"][2] == [False, False]
    fds.casts.clear()
    model.a(x(7))
    assert input_scales() == [pytest.approx(7 / 448)]  # measured on the spot, not the evaluation's 9/448


def test_a_weight_load_takes_the_recipe_back_to_the_unstepped_pass(monkeypatch):
    model, sched, trainer = a6w4_model(monkeypatch)
    train_step(model, sched, trainer, 2)
    sched.reset_states()  # what the checkpoint provider calls after weights were loaded
    assert not sched._stepped
    with sched.eval_scope(
        trainer
    ):  # preserving a recipe that was reset would raise: the pass goes the unstepped way
        model.a(x(5))
    assert not fds.preserve_calls and sched.recipe.resets == 2


def test_an_exception_in_the_pass_restores_and_propagates(monkeypatch):
    model, sched, trainer = a6w4_model(monkeypatch)
    train_step(model, sched, trainer, 2)
    before = values(model)
    with pytest.raises(RuntimeError, match="the pass failed"):
        with sched.eval_scope(trainer):
            model.a(x(77))
            sched.on_eval_batch_end(trainer)
            raise RuntimeError("the pass failed")
    assert values(model) == before and not sched._preserving
    sched.on_eval_batch_end(trainer)  # the pass is over: the hook is inert again
    assert sched.recipe.steps == 1


def test_the_scope_holds_the_recipe_with_every_state_of_the_run_and_nothing_else(monkeypatch):
    model, sched, trainer = a6w4_model(monkeypatch)
    train_step(model, sched, trainer, 2)
    with sched.eval_scope(trainer):
        pass
    assert fds.preserve_calls == [2]  # the two A6W4 linears; the small linear that stayed bf16 has none


def test_a_second_pass_after_the_first_behaves_the_same(monkeypatch):
    model, sched, trainer = a6w4_model(monkeypatch)
    train_step(model, sched, trainer, 2)
    before = values(model)
    for _ in range(2):
        with sched.eval_scope(trainer):
            model.a(x(50))
            sched.on_eval_batch_end(trainer)
        assert values(model) == before


def test_without_the_switch_the_scope_is_a_no_op_and_needs_no_turbo_name(monkeypatch):
    sw.install(monkeypatch, missing_core=sw.CORE_NAMES)
    mx.load(**sw.A6W4)
    sched = FpropSwitchSchedule()
    sched.on_train_begin(sw.trainer_for(sw.FlatModel()))
    with sched.eval_scope(None):
        pass
    sched.on_eval_batch_end(None)
    assert not fds.preserve_calls
    with FpropSwitchSchedule().eval_scope(None):  # never started: no modules at all
        pass


def test_eval_in_bf16_runs_no_fp8_call_and_the_scope_leaves_the_recipe_alone(monkeypatch):
    model, sched, trainer = a6w4_model(monkeypatch, eval_precision="bf16")
    train_step(model, sched, trainer, 2)
    before = values(model)
    fds.casts.clear()
    with sched.eval_scope(trainer):
        model.eval()
        model.a(x(40))
        sched.on_eval_batch_end(trainer)  # not preserving: no step
        model.train()
    assert not fds.casts and not fds.preserve_calls and values(model) == before
    assert sched.recipe.steps == 1 and sched.recipe.resets == 0


def test_a_recipe_made_for_a_run_is_gone_after_the_run_and_the_scope_with_it(monkeypatch):
    model, sched, trainer = a6w4_model(monkeypatch)
    train_step(model, sched, trainer, 2)
    sched.on_train_end(trainer)
    assert model.a.fp8_state is None and sched.recipe is None
    with sched.eval_scope(trainer):
        pass
    assert not fds.preserve_calls


# ---------------------------------------------------------------- the real Turbo
def test_real_turbo_pass_restores_a_real_recipe_and_refuses_an_unstepped_one():
    """The real ``DelayedScaling`` and ``preserve_delayed_scaling`` through the schedule's scope (no GEMM: the maxima are written by hand);
    skipped where Primus-Turbo does not import or has no recipe."""
    try:
        from primus_turbo.pytorch.core import (  # noqa: F401
            DelayedScaling,
            make_forward_state,
            preserve_delayed_scaling,
        )
    except Exception as exc:  # not importable here (no GPU stack, or a Turbo without the recipe)
        pytest.skip(f"real primus_turbo not usable: {exc}")
    if getattr(sys.modules.get("primus_turbo"), "__file__", None) is None:
        pytest.skip("primus_turbo is a fake")
    lin = nn.Linear(1024, 256)
    if torch.cuda.is_available():
        lin = lin.cuda()
    lin.fp8_config = turbo.fp8_switch_config()
    setattr(lin, MARK, "mxfp6")
    holder = nn.Module()
    holder.lin = lin
    sched, trainer = FpropSwitchSchedule(), sw.trainer_for(holder)
    lin.__class__ = turbo.Float6Linear
    sw.mx.load(**sw.SWITCH)
    sched.on_train_begin(trainer)
    sched.on_step_begin(trainer, 3)
    state, recipe = lin.fp8_state, sched.recipe
    # a pass before the first step: no snapshot of an unpacked recipe, so the scope resets it afterwards
    state.amax[0].fill_(5.0)
    with sched.eval_scope(trainer):
        state.amax[0].fill_(9.0)
    assert state.amax[0].item() == 0.0 and not any(
        state._ready[:2]
    )  # the output-gradient slot is ready from the start
    # the first training step: record, step
    state.amax[0].fill_(6.0)
    state.amax[1].fill_(2.0)
    sched.on_step_end(trainer, 3, {})
    assert sched._stepped and state._ready[:2] == (True, True)
    state.amax[0].fill_(3.0)  # a recorded maximum of the next step is pending
    before = ([t.item() for t in state.scale], [t.item() for t in state.amax], state._ready)
    with sched.eval_scope(trainer):
        state.amax[0].fill_(8.0)
        recipe.step()  # the MLPerf evaluation's per-batch step
        assert state.amax[0].item() == 0.0 and state.scale[0].item() != before[0][0]
    assert ([t.item() for t in state.scale], [t.item() for t in state.amax], state._ready) == before
    # a reset inside the pass (a weight load during an evaluation) changes the layout: Turbo refuses to restore it, loudly
    with pytest.raises(RuntimeError, match="cannot be restored"):
        with sched.eval_scope(trainer):
            recipe.reset()
    sched.on_step_end(trainer, 4, {})  # the recipe is packed again by a step; the scope can hold it once more
    before = ([t.item() for t in state.scale], [t.item() for t in state.amax], state._ready)
    ptrs = [t.data_ptr() for t in state.scale]
    with pytest.raises(RuntimeError, match="boom"):
        with sched.eval_scope(trainer):
            state.amax[0].fill_(1.0)
            raise RuntimeError("boom")
    assert ([t.item() for t in state.scale], [t.item() for t in state.amax], state._ready) == before
    assert [
        t.data_ptr() for t in state.scale
    ] == ptrs  # restored in place: a compiled graph holding the tensors keeps running
