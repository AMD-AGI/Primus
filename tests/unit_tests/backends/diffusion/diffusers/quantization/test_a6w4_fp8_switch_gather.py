###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""The A6W4 -> FP8 switch with ``mxfp6_prequant_gather: true``: what the schedule does to the weights' gather (the format flip at step ``N``, the amax
of every FP8 step and of an evaluation pass, a resume at or after ``N``, a rollback, the check at train begin, the restore at the end of the run) and
the Turbo feature check for the gather. The schedule runs the real ``FpropSwitchSchedule`` over a model swapped by the real converter, with the gather
switch replaced by a recorder (the real one over real FSDP2 is in ``distributed/test_mx6_prequant_switch_cpu.py``; its own logic in
``distributed/test_mx6_prequant_switch.py``). Primus-Turbo is the fake of ``test_a6w4_fp8_switch``.
"""

import sys
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    mx6_prequant_switch as switch_mod,
)
from primus.backends.diffusion.diffusers.quantization import turbo  # noqa: E402
from primus.backends.diffusion.diffusers.quantization.schedule import (  # noqa: E402
    FpropSwitchSchedule,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    fake_fp8_h16_prequant as fake8,
)
from tests.unit_tests.backends.diffusion.diffusers.quantization import (  # noqa: E402
    test_a6w4_fp8_switch as sw,
)
from tests.unit_tests.backends.diffusion.diffusers.quantization import (  # noqa: E402
    test_mxfp6_precision as mx,
)

SECTION = sw.SECTION
GATHER = dict(sw.SWITCH, mxfp6_prequant_gather=True)


@pytest.fixture(autouse=True)
def _opts(fresh_options):
    yield


def install_gather_modules(monkeypatch, *, without=(), reset=True, ops=True):
    """Register the fake ``primus_turbo.pytorch.ops.fp8_prequant`` and ``primus_turbo.pytorch.dist`` next to the fake Turbo of ``test_a6w4_fp8_switch``."""
    if ops:
        module = types.ModuleType("primus_turbo.pytorch.ops.fp8_prequant")
        for name, value in vars(fake8.fake_ops(without=without)).items():
            setattr(module, name, value)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    if reset:
        dist = types.ModuleType("primus_turbo.pytorch.dist")
        dist.reset_fsdp2_gather_layout = lambda module, select, *, reshard=True: 0
        monkeypatch.setitem(sys.modules, dist.__name__, dist)


@pytest.fixture
def gather_turbo(monkeypatch):
    """The ``install`` of ``test_a6w4_fp8_switch`` (fake Turbo for the switch) with the modules of the FP8 gather added to it."""
    original = sw.install

    def install_with_gather(monkeypatch_, *a, **kw):
        lp = original(monkeypatch_, *a, **kw)
        install_gather_modules(monkeypatch_)
        return lp

    monkeypatch.setattr(sw, "install", install_with_gather)


class FakeGather:
    """Stands in for ``FP8GatherSwitch``: records the calls the schedule makes and keeps the format it was told."""

    unconverted = ()  #: names of candidates whose weight stays bf16 (the shard check of the real switch says no)

    def __init__(self, root, candidates):
        self.root, self.candidates = root, list(candidates)
        names = {id(root.get_submodule(n)) for n in self.unconverted}
        self.modules = [
            m for m in self.candidates if id(m) not in names
        ]  #: the weights gathered pre-quantized
        self.fp8 = False
        self.events = []

    def set_fp8(self, on):
        self.events.append(f"set_fp8({on})")
        self.fp8 = on

    def refresh_amax(self):
        self.events.append("refresh")

    def check_reset(self):
        self.events.append("check_reset")

    def restore(self):
        self.events.append("restore")
        self.fp8 = False


@pytest.fixture
def fake_gather(monkeypatch):
    made = []
    monkeypatch.setattr(FakeGather, "unconverted", ())

    def for_model(cls, root, candidates):
        made.append(FakeGather(root, candidates))
        return made[-1]

    monkeypatch.setattr(switch_mod.FP8GatherSwitch, "for_model", classmethod(for_model))
    return made


def _run(model, steps, start=0):
    """Train begin at ``start``, then ``on_step_begin`` for every step of ``steps``; returns the schedule."""
    sched, trainer = FpropSwitchSchedule(), sw.trainer_for(model, start)
    sched.on_train_begin(trainer)
    for step in steps:
        sched.on_step_begin(trainer, step)
    return sched, trainer


# ---------------------------------------------------------------- the schedule
def test_the_gather_flips_at_the_switch_step_refreshes_every_fp8_step_and_is_restored_at_the_end(
    monkeypatch, gather_turbo, fake_gather
):
    model = sw.swapped(monkeypatch, **GATHER)
    sched, trainer = FpropSwitchSchedule(), sw.trainer_for(model)
    sched.on_train_begin(trainer)
    (gather,) = fake_gather
    assert gather.root is model and gather.candidates == [
        model.a,
        model.b,
    ]  # the A6W4 linears, not the one left in bf16
    assert gather.events == ["check_reset"]  # nothing changes at step 0: the reset is only tried
    for step in (0, 1, 2):
        sched.on_step_begin(trainer, step)
    assert gather.events == ["check_reset"] and not gather.fp8  # A6W4 payloads: nothing to do per step
    sched.on_step_begin(trainer, 3)
    assert (
        gather.events == ["check_reset", "set_fp8(True)"] and gather.fp8
    )  # the flip measures the amax itself
    for step in (4, 5, 6):
        sched.on_step_begin(trainer, step)
    assert gather.events[2:] == ["refresh"] * 3
    sched.on_train_end(trainer)
    assert gather.events[-1] == "restore" and sched._gather is None


def test_the_precompile_scope_gathers_fp8_payloads_inside_and_a6w4_again_after_it(
    monkeypatch, gather_turbo, fake_gather
):
    """The warm-up pass of the switched steps gathers FP8 payloads (the flip measures the amax, FSDP2 builds the new layout) and puts the
    A6W4 payloads back when it ends; the run then flips at the switch step as if the scope had not been."""
    model = sw.swapped(monkeypatch, **GATHER)
    sched, trainer = _run(model, [])
    (gather,) = fake_gather
    assert gather.events == ["check_reset"]
    with sched.precompile_scope(trainer) as active:
        assert active is True and gather.fp8 and gather.events[1:] == ["set_fp8(True)"]
    assert not gather.fp8 and gather.events[1:] == ["set_fp8(True)", "set_fp8(False)"]
    for step in (0, 1, 2):
        sched.on_step_begin(trainer, step)
    assert gather.events[3:] == []  # A6W4 payloads: nothing to do per step
    sched.on_step_begin(trainer, 3)
    assert gather.fp8 and gather.events[3:] == ["set_fp8(True)"]
    sched.on_train_end(trainer)


def test_the_precompile_scope_puts_the_gather_back_when_the_pass_raises(
    monkeypatch, gather_turbo, fake_gather
):
    model = sw.swapped(monkeypatch, **GATHER)
    sched, trainer = _run(model, [])
    (gather,) = fake_gather
    with pytest.raises(ValueError, match="in the pass"):
        with sched.precompile_scope(trainer):
            raise ValueError("in the pass")
    assert not gather.fp8 and gather.events[-1] == "set_fp8(False)" and model.a.fprop_override is None


@pytest.mark.parametrize("step", [3, 4, 9])
def test_a_resume_at_or_after_the_switch_step_starts_in_fp8_without_a_check(
    monkeypatch, gather_turbo, fake_gather, step
):
    model = sw.swapped(monkeypatch, **GATHER)
    sched, trainer = FpropSwitchSchedule(), sw.trainer_for(model, step)
    sched.on_train_begin(trainer)
    (gather,) = fake_gather
    assert (
        gather.events == ["set_fp8(True)"] and gather.fp8
    )  # the format change is the reset (and the measurement) already
    sched.on_step_begin(trainer, step)
    assert gather.events == [
        "set_fp8(True)",
        "refresh",
    ]  # the step measures again: the checkpoint's weights are what the first FP8 gather sees


@pytest.mark.parametrize("step", [0, 2])
def test_a_resume_below_the_switch_step_only_checks(monkeypatch, gather_turbo, fake_gather, step):
    model = sw.swapped(monkeypatch, **GATHER)
    FpropSwitchSchedule().on_train_begin(sw.trainer_for(model, step))
    assert fake_gather[0].events == ["check_reset"]


def test_a_rollback_below_the_switch_step_gathers_a6w4_again_and_flips_again(
    monkeypatch, gather_turbo, fake_gather
):
    model = sw.swapped(monkeypatch, **GATHER)
    sched, trainer = _run(model, [0, 1, 2, 3, 4, 5])
    (gather,) = fake_gather
    del gather.events[:]
    sched.on_step_begin(trainer, 1)  # a loss-spike rollback to the checkpoint of step 1
    assert gather.events == ["set_fp8(False)"] and not gather.fp8
    sched.on_step_begin(trainer, 2)
    assert gather.events == ["set_fp8(False)"]
    sched.on_step_begin(trainer, 3)
    assert gather.events == ["set_fp8(False)", "set_fp8(True)"]


def test_an_evaluation_pass_refreshes_the_amax_on_entry_whether_or_not_the_recipe_has_stepped(
    monkeypatch, gather_turbo, fake_gather
):
    """The pass runs after an optimizer step whose weights the last refresh has not seen: the refresh is the first thing the scope does, before
    the recipe is preserved (a recipe that has stepped) and also when it cannot be (one that has not: the pass casts dynamically and resets it).
    """
    model = sw.swapped(monkeypatch, **GATHER)
    sched, trainer = _run(model, [0, 1, 2, 3])
    (gather,) = fake_gather
    for stepped in (False, True):
        if stepped:
            sched.on_step_end(trainer, 3, {})
        assert sched._stepped is stepped
        before = list(gather.events)
        with sched.eval_scope(trainer):
            assert gather.events == before + ["refresh"]  # on entry, before the pass's first forward
    sched.on_train_end(trainer)


def test_a_gathered_weight_gets_the_activation_only_state_and_a_bf16_one_both_operands(
    monkeypatch, gather_turbo, fake_gather
):
    """A weight that arrives from the FSDP2 gather as an ``FP8H16PrequantizedWeight`` carries its own scale: Turbo's op takes it with a state made
    for the input only, and refuses it with any other. A linear whose weight gathers as bf16 casts it with a state scale, so its state has both.
    """
    monkeypatch.setattr(FakeGather, "unconverted", ("b",))
    model = sw.swapped(monkeypatch, **GATHER)
    sched = FpropSwitchSchedule()
    sched.on_train_begin(sw.trainer_for(model))
    assert model.a.fp8_state.operands == ("input",)  # gathered pre-quantized
    assert model.b.fp8_state.operands == ("input", "weight")  # gathered as bf16
    assert sw.fds.DelayedScaling.instances[-1].states == [
        model.a.fp8_state,
        model.b.fp8_state,
    ]  # one recipe steps both
    sched.on_train_end(sw.trainer_for(model))


def test_every_state_has_both_operands_without_the_gather(monkeypatch):
    model = sw.swapped(monkeypatch, **sw.SWITCH)
    FpropSwitchSchedule().on_train_begin(sw.trainer_for(model))
    assert model.a.fp8_state.operands == model.b.fp8_state.operands == ("input", "weight")


def test_the_recipe_steps_with_the_gather_and_the_amax_refresh_does_not_touch_it(
    monkeypatch, gather_turbo, fake_gather
):
    """The weight's amax is the gather's own (a collective on the shard group, once per optimizer step); the recipe's ``step()`` is the schedule's
    ``on_step_end``. Neither calls the other."""
    model = sw.swapped(monkeypatch, **GATHER)
    sched, trainer = _run(model, [0, 1, 2, 3])
    (gather,) = fake_gather
    before = list(gather.events)
    sched.on_step_end(trainer, 3, {})
    assert sched.recipe.steps == 1 and gather.events == before
    sched.on_step_begin(trainer, 4)
    assert gather.events == before + ["refresh"] and sched.recipe.steps == 1
    sched.on_train_end(trainer)


def test_the_gather_is_not_made_without_the_key(monkeypatch, fake_gather):
    model = sw.swapped(monkeypatch, **sw.SWITCH)
    sched, trainer = _run(model, [0, 3, 4])
    assert not fake_gather and sched._gather is None
    with sched.eval_scope(trainer):
        pass
    sched.on_train_end(trainer)


def test_a_model_with_no_prequantized_shard_is_refused_at_train_begin(monkeypatch, gather_turbo):
    """The gather key is on, but no A6W4 linear holds an FSDP2 shard (the gather hook did not apply to this model)."""
    model = sw.swapped(monkeypatch, **GATHER)
    with pytest.raises(RuntimeError, match="no A6W4 linear holds a pre-quantized FSDP2 shard"):
        FpropSwitchSchedule().on_train_begin(sw.trainer_for(model))


def test_a_check_that_fails_stops_the_run_before_the_first_step(monkeypatch, gather_turbo, fake_gather):
    model = sw.swapped(monkeypatch, **GATHER)
    monkeypatch.setattr(
        FakeGather,
        "check_reset",
        lambda self: (_ for _ in ()).throw(RuntimeError("this torch's FSDP2 cannot reset")),
    )
    with pytest.raises(RuntimeError, match="cannot reset"):
        FpropSwitchSchedule().on_train_begin(sw.trainer_for(model))


def test_a_new_run_starts_from_the_a6w4_format_even_after_one_that_ended_in_fp8(
    monkeypatch, gather_turbo, fake_gather
):
    model = sw.swapped(monkeypatch, **GATHER)
    sched, trainer = _run(model, [0, 3, 4])
    old = fake_gather[0]
    sched.on_train_begin(sw.trainer_for(model))  # the previous run never reached on_train_end
    assert old.events[-1] == "restore"  # the first thing a new run does is put the old gather back
    assert fake_gather[1].events == ["check_reset"]  # and the new one starts at step 0 in A6W4


# ---------------------------------------------------------------- the Turbo feature check
def test_check_with_the_gather_needs_the_fp8_surface_and_the_reset_and_passes_with_them(monkeypatch):
    sw.install(monkeypatch)
    install_gather_modules(monkeypatch)
    turbo.TurboBackend().check(mx.precision(**GATHER))
    assert len(sw.fp8_calls) == 2  # the FP8 setup calls still run


@pytest.mark.parametrize(
    "kw, lacks",
    [
        (dict(ops=False), "primus_turbo.pytorch.ops.fp8_prequant"),
        (dict(reset=False), "primus_turbo.pytorch.dist"),
        (dict(without=("FP8H16ShardPacker",)), "lacks ops.fp8_prequant.FP8H16ShardPacker"),
        (dict(without=("fp8_weight_amax",)), "lacks ops.fp8_prequant.fp8_weight_amax"),
    ],
)
def test_check_with_the_gather_refuses_a_turbo_without_a_piece_naming_key_piece_and_version(
    monkeypatch, kw, lacks
):
    sw.install(monkeypatch, version="9.9.9.dev1")
    install_gather_modules(monkeypatch, **kw)
    if kw.get("ops") is False:
        monkeypatch.delitem(sys.modules, "primus_turbo.pytorch.ops.fp8_prequant", raising=False)
    if kw.get("reset") is False:
        monkeypatch.delitem(sys.modules, "primus_turbo.pytorch.dist", raising=False)
    with pytest.raises(RuntimeError, match=lacks) as exc:
        turbo.TurboBackend().check(mx.precision(**GATHER))
    assert "9.9.9.dev1" in str(exc.value)
    assert f"{SECTION}.fprop_switch_step" in str(exc.value) or "primus_turbo 9.9.9.dev1" in str(exc.value)


def test_check_without_the_gather_does_not_look_for_the_fp8_surface(monkeypatch):
    sw.install(monkeypatch)
    for name in ("primus_turbo.pytorch.ops.fp8_prequant", "primus_turbo.pytorch.dist"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    turbo.TurboBackend().check(mx.precision(**sw.SWITCH))


def test_check_with_the_gather_refuses_a_make_forward_state_without_operands(monkeypatch):
    """The gathered weight needs the activation-only state: a Turbo whose ``make_forward_state`` has no ``operands`` is refused at setup."""
    sw.install(monkeypatch, version="9.9.9.dev1")
    install_gather_modules(monkeypatch)
    core = sys.modules["primus_turbo.pytorch.core"]
    full = core.make_forward_state

    def without_operands(recipe, config, device=None):
        return full(recipe, config, device)

    monkeypatch.setattr(core, "make_forward_state", without_operands)
    with pytest.raises(RuntimeError, match=r"make_forward_state\(operands=\)") as exc:
        turbo.TurboBackend().check(mx.precision(**GATHER))
    assert "9.9.9.dev1" in str(exc.value)
