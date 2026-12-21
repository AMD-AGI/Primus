###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""The warm-up precompile scope of the trainer: the optional ``precompile_scope(trainer)`` member of a step callback, entered by
``ExtensionPoints.precompile_scope`` / ``TrainerLoop.precompile_scope`` around ONE extra warm-up pass (priority order on entry, reverse on exit,
unwinding when the pass or a later scope raises), yielding whether any callback put the model in the forward of later steps. The schedule's own scope
is in ``quantization/test_a6w4_fp8_switch.py``, the warm-up's second pass in ``mlperf/test_run.py``.
"""

import contextlib
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("diffusers")

from primus.backends.diffusion.diffusers.protocols import (  # noqa: E402
    BaseStepCallback,
    ExtensionPoints,
)
from primus.backends.diffusion.diffusers.trainer import TrainerLoop  # noqa: E402


@pytest.fixture(autouse=True)
def _opts(fresh_options):
    yield


class _Scoped(BaseStepCallback):
    def __init__(self, name, log, priority=100, active=True, fail_on_enter=False):
        self.name, self.log, self.priority = name, log, priority
        self.active, self.fail_on_enter = active, fail_on_enter

    @contextlib.contextmanager
    def precompile_scope(self, trainer):
        if self.fail_on_enter:
            raise RuntimeError(f"{self.name} refused")
        self.log.append(f"enter {self.name}")
        try:
            yield self.active
        finally:
            self.log.append(f"exit {self.name}")


def test_ext_precompile_scope_enters_in_priority_order_and_leaves_in_reverse():
    log, ext = [], ExtensionPoints()
    ext.add_step_callback(_Scoped("late", log, priority=100))
    ext.add_step_callback(BaseStepCallback())  # no precompile_scope: skipped
    ext.add_step_callback(_Scoped("early", log, priority=50))
    with ext.precompile_scope(object()) as active:
        log.append("pass")
    assert active is True
    assert log == ["enter early", "enter late", "pass", "exit late", "exit early"]


@pytest.mark.parametrize(
    "flags, expected", [((False, False), False), ((False, True), True), ((True, False), True), ((), False)]
)
def test_the_scope_yields_true_when_any_callback_put_the_model_in_the_later_forward(flags, expected):
    log, ext = [], ExtensionPoints()
    for i, flag in enumerate(flags):
        ext.add_step_callback(_Scoped(f"cb{i}", log, priority=10 + i, active=flag))
    with ext.precompile_scope(object()) as active:
        assert active is expected


def test_ext_precompile_scope_unwinds_what_was_entered_when_the_pass_or_a_later_scope_raises():
    log, ext = [], ExtensionPoints()
    ext.add_step_callback(_Scoped("a", log, priority=10))
    ext.add_step_callback(_Scoped("b", log, priority=20, fail_on_enter=True))
    with pytest.raises(RuntimeError, match="b refused"):
        with ext.precompile_scope(object()):
            log.append("pass")
    assert log == ["enter a", "exit a"]  # a was entered, b raised on entry, the pass never ran, a was left
    log.clear()
    ext2 = ExtensionPoints()
    ext2.add_step_callback(_Scoped("a", log))
    with pytest.raises(ValueError, match="in the pass"):
        with ext2.precompile_scope(object()):
            raise ValueError("in the pass")
    assert log == ["enter a", "exit a"]


def test_no_scoped_callback_is_a_plain_scope_that_is_not_active():
    with ExtensionPoints().precompile_scope(object()) as active:
        assert active is False


def test_the_loop_hands_itself_and_its_extension_points_to_the_scope():
    log, ext, seen = [], ExtensionPoints(), []

    class Recording(_Scoped):
        @contextlib.contextmanager
        def precompile_scope(self, trainer):
            seen.append(trainer)
            with super().precompile_scope(trainer) as active:
                yield active

    ext.add_step_callback(Recording("p", log))
    fake_loop = SimpleNamespace(ext=ext)
    with TrainerLoop.precompile_scope(fake_loop) as active:  # the method only reads ``self.ext``
        log.append("pass")
    assert active is True and seen == [fake_loop] and log == ["enter p", "pass", "exit p"]


def test_the_loop_fires_on_warmup_step_end_to_the_callbacks_that_have_it():
    ext, seen = ExtensionPoints(), []

    class PerStep(BaseStepCallback):
        def on_warmup_step_end(self, trainer):
            seen.append(trainer)

    ext.add_step_callback(PerStep())
    ext.add_step_callback(BaseStepCallback())  # no per-step hook: skipped
    fake_loop = SimpleNamespace(ext=ext)
    TrainerLoop.warmup_step_end(fake_loop)
    assert seen == [fake_loop]
