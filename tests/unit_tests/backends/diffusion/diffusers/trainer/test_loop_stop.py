###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``check_step`` may return ``"stop"``: the loop drops that step's gradients, ends cleanly and still saves,
exports and fires ``on_train_end``. Without a stopping guard nothing changes (CPU, tiny Wan)."""

import os

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.protocols import (  # noqa: E402
    BaseStepCallback,
    ExtensionPoints,
)
from tests.unit_tests.backends.diffusion.diffusers.resilience.helpers import (  # noqa: E402
    build_loop,
    params,
)


class StopAt:
    def __init__(self, step, action="stop"):
        self.step, self.action, self.seen = step, action, []

    def check(self, trainer, step, loss):
        self.seen.append(step)
        return self.action if step == self.step else None


class Constant:
    def __init__(self, action):
        self.action = action

    def check(self, trainer, step, loss):
        return self.action


class Events(BaseStepCallback):
    def __init__(self):
        self.log = []

    def on_step_end(self, trainer, step, metrics):
        self.log.append(("step_end", step))

    def on_train_end(self, trainer):
        self.log.append(("train_end", trainer.step))


def test_check_step_priority_is_stop_then_rollback_then_skip():
    ext = ExtensionPoints()
    assert ext.check_step(None, 1, 0.0) is None
    for guards, want in (
        (["skip"], "skip"),
        (["skip", "rollback"], "rollback"),
        (["skip", "stop", "rollback"], "stop"),
        ([None, "stop"], "stop"),
    ):
        ext = ExtensionPoints()
        for a in guards:
            ext.add_step_guard(Constant(a))
        assert ext.check_step(None, 1, 0.0) == want


def test_stop_drops_the_gradients_of_that_step_and_ends_cleanly():
    ext = ExtensionPoints()
    guard = StopAt(3)
    events = Events()
    ext.add_step_guard(guard)
    ext.add_step_callback(events)
    loop = build_loop(10, ext=ext)
    history = loop.run(resume=False)
    # steps 1 and 2 ran; step 3 computed its gradients, the guard stopped before the update
    assert loop.step == 2 and len(history) == 2 and loop.stopped
    assert guard.seen == [1, 2, 3]
    assert events.log == [("step_end", 1), ("step_end", 2), ("train_end", 2)]
    assert all(p.grad is None for p in loop.engine.module.parameters())  # gradients dropped
    reference = build_loop(2)
    reference.run(resume=False)
    for n, p in params(loop.engine).items():  # the weights are exactly those after step 2
        assert torch.equal(p, params(reference.engine)[n]), n


def test_stop_still_saves_the_final_checkpoint_and_exports(tmp_path):
    ext = ExtensionPoints()
    ext.add_step_guard(StopAt(4))
    exported = []
    loop = build_loop(10, out=tmp_path, ext=ext, final_export=exported.append)
    loop.run(resume=False)
    assert loop.step == 3 and loop.stopped
    assert os.path.exists(tmp_path / "step_3" / "COMPLETE")  # the final save
    assert os.path.isdir(tmp_path / "final") and exported == [str(tmp_path / "export")]


def test_without_a_stopping_guard_the_loop_is_unchanged():
    plain = build_loop(5)
    h_plain = plain.run(resume=False)
    ext = ExtensionPoints()
    ext.add_step_guard(StopAt(99))  # never fires
    guarded = build_loop(5, ext=ext)
    h_guarded = guarded.run(resume=False)
    assert not plain.stopped and not guarded.stopped
    assert plain.step == guarded.step == 5
    assert [m["loss"] for m in h_plain] == [m["loss"] for m in h_guarded]
    for n, p in params(plain.engine).items():
        assert torch.equal(p, params(guarded.engine)[n]), n


def test_stop_outranks_a_skip_asked_in_the_same_step():
    ext = ExtensionPoints()
    ext.add_step_guard(StopAt(2, "skip"))
    ext.add_step_guard(StopAt(2, "stop"))
    loop = build_loop(6, ext=ext)
    loop.run(resume=False)
    assert loop.step == 1 and loop.stopped
