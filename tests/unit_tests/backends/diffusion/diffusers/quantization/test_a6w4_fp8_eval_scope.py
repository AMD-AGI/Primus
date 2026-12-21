###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""Evaluation after the A6W4 -> FP8 switch: the delayed scales are snapshotted before an evaluation pass and restored after it.

Covered: the schedule's ``eval_scope`` (a pass restores every state, values and ready flag, while the pass itself moves them; the forwards
of one pass see each other's updates; an exception restores too; the next training forward casts with the scale it would have used without
the evaluation; no state, no Turbo call), the setup check for ``preserve_scaling_states``, and, with the real Primus-Turbo when it imports,
the same restore over the real state class. The extension point and the callers are in ``trainer/test_eval_scope.py``.

Primus-Turbo is the fake of ``test_a6w4_fp8_switch`` with a ``gemm_fp8`` that does what the real op does to a delayed state and nothing
else: cast with the stored scale (the first call measures), then store the scale of the input it saw. No quantized GEMM is computed.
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
from tests.unit_tests.backends.diffusion.diffusers.quantization import (  # noqa: E402
    test_a6w4_fp8_switch as sw,
)
from tests.unit_tests.backends.diffusion.diffusers.quantization import (  # noqa: E402
    test_mxfp6_precision as mx,
)

used = []  # (state id, scale the call cast the activation with), in call order


def updating_gemm(a, b, trans_a=False, trans_b=True, out_dtype=None, config=None, scaling_state=None):
    """The real op's effect on a delayed state: cast with the stored scale (the first call measures it), write the next one."""
    measured = a.detach().abs().max().float() / 448.0
    if scaling_state is not None:
        cast = scaling_state.scale_inv[0].clone() if scaling_state._ready[0] else measured
        used.append((id(scaling_state), cast.item()))
        scaling_state.scale_inv[0].copy_(measured)
        scaling_state._ready = (True, True, True)
    return torch.zeros(a.shape[0], b.shape[0], dtype=out_dtype)


def install(monkeypatch, **kw):
    lp = sw.install(monkeypatch, **kw)
    if kw.get("with_gemm", True) and kw.get("state_kwarg", True):
        sys.modules["primus_turbo.pytorch.ops"].gemm_fp8 = updating_gemm
    used.clear()
    return lp


@pytest.fixture(autouse=True)
def _opts(fresh_options):
    yield


def a6w4_model(monkeypatch, **opts):
    """The two A6W4 linears of ``FlatModel`` with the switch on and the schedule at step 3 (the first FP8 step), states made."""
    model = sw.swapped(monkeypatch, **dict(sw.SWITCH, **opts))
    install(monkeypatch)  # swapped() installed the plain fake: put the updating op back
    sched, trainer = FpropSwitchSchedule(), sw.trainer_for(model)
    sched.on_train_begin(trainer)
    sched.on_step_begin(trainer, 3)
    assert sched.switched
    return model, sched, trainer


def values(model):
    """Every state as plain numbers: its three scales and its ready flags."""
    return {
        n: ([t.item() for t in m.fp8_state.scale_inv], m.fp8_state._ready)
        for n, m in model.named_modules()
        if getattr(m, "fp8_state", None) is not None
    }


def x(scale, tokens=300):
    return torch.full((tokens, 1024), float(scale))


# ---------------------------------------------------------------- the schedule's scope
def test_a_pass_restores_every_state_and_the_pass_moved_them(monkeypatch):
    model, sched, trainer = a6w4_model(monkeypatch)
    model.a(x(2)), model.b(x(2))  # the first FP8 training call: the states bootstrap and become ready
    before = values(model)
    assert all(r == (True, True, True) for _, r in before.values())
    with sched.eval_scope(trainer):
        model.eval()
        model.a(x(40)), model.b(x(40))
        assert values(model) != before  # the pass really updated the scales: the restore below is not vacuous
        model.train()
    assert values(model) == before  # bitwise: values and flags


def test_the_forwards_of_one_pass_see_each_others_updates_and_only_the_end_puts_them_back(monkeypatch):
    model, sched, trainer = a6w4_model(monkeypatch)
    model.a(x(2))
    before = values(model)["a"]
    used.clear()
    with sched.eval_scope(trainer):
        model.a(x(8))
        model.a(x(16))
        model.a(x(32))
    first, second, third = (u for _, u in used)
    assert first == before[0][0]  # the first eval batch casts with the scale the training step left
    assert second == pytest.approx(8 / 448) and third == pytest.approx(
        16 / 448
    )  # batch k uses what batch k-1 wrote
    assert values(model)["a"] == before  # and the pass as a whole leaves nothing


def test_the_next_training_forward_casts_with_the_scale_it_would_have_used_without_the_evaluation(
    monkeypatch,
):
    def run(with_eval):
        model, sched, trainer = a6w4_model(monkeypatch)
        model.a(x(2))
        if with_eval:
            with sched.eval_scope(trainer):
                model.a(x(500)), model.a(x(0.001))
        used.clear()
        model.a(x(3))
        model.a(x(5))
        return [u for _, u in used], values(model)["a"]

    assert run(with_eval=True) == run(with_eval=False)


def test_a_pass_before_the_first_fp8_training_call_leaves_the_states_unready(monkeypatch):
    """The first FP8 call bootstraps from its own amax: an evaluation in front of it must not hand it a scale (native drops the entry)."""
    model, sched, trainer = a6w4_model(monkeypatch)
    before = values(model)
    assert all(r == (False, False, True) for _, r in before.values())
    with sched.eval_scope(trainer):
        model.a(x(9))
        assert values(model)["a"][1] == (True, True, True)
    assert values(model) == before
    used.clear()
    model.a(x(7))
    assert used[0][1] == pytest.approx(7 / 448)  # measured on the spot, not the evaluation's 9/448


def test_an_exception_in_the_pass_restores_and_propagates(monkeypatch):
    model, sched, trainer = a6w4_model(monkeypatch)
    model.a(x(2)), model.b(x(2))
    before = values(model)
    with pytest.raises(RuntimeError, match="the pass failed"):
        with sched.eval_scope(trainer):
            model.a(x(77))
            raise RuntimeError("the pass failed")
    assert values(model) == before


def test_the_scope_holds_every_state_of_the_run_and_nothing_else(monkeypatch):
    model, sched, trainer = a6w4_model(monkeypatch)
    sw.preserve_calls.clear()
    with sched.eval_scope(trainer):
        pass
    assert sw.preserve_calls == [2]  # the two A6W4 linears; the small linear that stayed bf16 has none


def test_a_second_pass_after_the_first_behaves_the_same(monkeypatch):
    model, sched, trainer = a6w4_model(monkeypatch)
    model.a(x(2))
    before = values(model)
    for _ in range(2):
        with sched.eval_scope(trainer):
            model.a(x(50))
        assert values(model) == before


def test_dynamic_scaling_holds_no_state_so_the_scope_does_nothing_and_needs_no_turbo_piece(monkeypatch):
    install(monkeypatch, with_state=False, with_preserve=False, state_kwarg=False)
    model = sw.swapped(monkeypatch, **dict(sw.SWITCH, fprop_switch_scaling="dynamic"))
    install(monkeypatch, with_state=False, with_preserve=False, state_kwarg=False)
    sched, trainer = FpropSwitchSchedule(), sw.trainer_for(model)
    sched.on_train_begin(trainer)
    with sched.eval_scope(trainer):
        pass
    assert not sw.preserve_calls


def test_without_the_switch_the_scope_is_a_no_op(monkeypatch):
    install(monkeypatch)
    mx.load(**sw.A6W4)
    sched = FpropSwitchSchedule()
    sched.on_train_begin(sw.trainer_for(sw.FlatModel()))
    with sched.eval_scope(None):
        pass
    assert not sw.preserve_calls
    with FpropSwitchSchedule().eval_scope(None):  # never started: no modules at all
        pass


def test_eval_in_bf16_runs_no_fp8_call_and_the_scope_is_harmless(monkeypatch):
    model, sched, trainer = a6w4_model(monkeypatch, eval_precision="bf16")
    model.a(x(2))
    before = values(model)
    used.clear()
    with sched.eval_scope(trainer):
        model.eval()
        model.a(x(40))
        model.train()
    assert not used and values(model) == before  # eval_bf16 wins over the override: nothing moved


def test_a_state_made_for_a_run_is_gone_after_the_run_and_the_scope_with_it(monkeypatch):
    model, sched, trainer = a6w4_model(monkeypatch)
    sched.on_train_end(trainer)
    assert model.a.fp8_state is None
    sw.preserve_calls.clear()
    with sched.eval_scope(trainer):
        pass
    assert not sw.preserve_calls


# ---------------------------------------------------------------- the setup check and the real Turbo
def test_check_refuses_a_turbo_without_preserve_scaling_states_naming_the_piece(monkeypatch):
    sw.install(monkeypatch, with_preserve=False, version="9.9.9.dev1")
    with pytest.raises(RuntimeError, match=r"core\.preserve_scaling_states") as exc:
        turbo.TurboBackend().check(mx.precision(**sw.SWITCH))
    assert "fprop_switch_step" in str(exc.value) and "9.9.9.dev1" in str(exc.value)


def test_preserve_fp8_states_is_turbos_context_manager_over_the_given_states(monkeypatch):
    sw.install(monkeypatch)
    state = sw.DelayedScalingStateOnUse(None, "cpu")
    with turbo.preserve_fp8_states(iter([state])):  # any iterable of states
        state.scale_inv[0].fill_(5.0)
    assert state.scale_inv[0].item() == 1.0 and sw.preserve_calls == [1]


def test_real_turbo_pass_restores_a_real_state():
    """The real ``DelayedScalingStateOnUse`` and ``preserve_scaling_states`` through ``preserve_fp8_states`` and the schedule's scope (no
    GEMM: the pass writes the state by hand); skipped where Primus-Turbo does not import or has no state class.
    """
    try:
        from primus_turbo.pytorch.core import DelayedScalingStateOnUse as Real
        from primus_turbo.pytorch.core import preserve_scaling_states  # noqa: F401
    except Exception as exc:  # not importable here (no GPU stack, or a Turbo without the state)
        pytest.skip(f"real primus_turbo not usable: {exc}")
    if getattr(sys.modules.get("primus_turbo"), "__file__", None) is None:
        pytest.skip("primus_turbo is a fake")
    p = mx.precision(**sw.SWITCH)
    lin = nn.Linear(1024, 256)
    if torch.cuda.is_available():
        lin = lin.cuda()
    lin.fp8_config = turbo.fp8_switch_config(p)
    setattr(lin, MARK, "mxfp6")
    holder = nn.Module()
    holder.lin = lin
    sched, trainer = FpropSwitchSchedule(), sw.trainer_for(holder)
    lin.__class__ = turbo.Float6Linear
    sched.on_train_begin(trainer)
    state = lin.fp8_state
    assert isinstance(state, Real)
    state.scale_inv[0].fill_(0.25)
    state.scale_inv[1].fill_(0.5)
    state._ready = (True, True, True)
    before = ([t.item() for t in state.scale_inv], state._ready)
    ptrs = [t.data_ptr() for t in state.scale_inv]
    with sched.eval_scope(trainer):
        state.scale_inv[0].fill_(8.0)
        state.scale_inv[1].fill_(16.0)
        state.reset()
        assert not state.ready
    assert ([t.item() for t in state.scale_inv], state._ready) == before and state.ready
    with pytest.raises(RuntimeError, match="boom"):
        with sched.eval_scope(trainer):
            state.scale_inv[0].fill_(3.0)
            raise RuntimeError("boom")
    assert ([t.item() for t in state.scale_inv], state._ready) == before
    assert [
        t.data_ptr() for t in state.scale_inv
    ] == ptrs  # restored in place: a compiled graph that holds the tensors keeps running
