###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""The evaluation-pass scope of the trainer: the optional ``eval_scope(trainer)`` member of a step callback, entered by ``ExtensionPoints.eval_scope`` /
``TrainerLoop.eval_scope`` around ONE pass (priority order on entry, reverse on exit, unwinding when the pass or a later scope raises), and the pass-level
caller that wraps all its samples in one scope: the validation sampler. The MLPerf evaluation is covered in ``mlperf/test_run.py``.
"""

import contextlib
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
import torch.nn as nn  # noqa: E402

from primus.backends.diffusion.diffusers.protocols import (  # noqa: E402
    BaseStepCallback,
    ExtensionPoints,
)
from primus.backends.diffusion.diffusers.trainer import TrainerLoop  # noqa: E402


@pytest.fixture(autouse=True)
def _opts(fresh_options):
    yield


# ---------------------------------------------------------------- the extension point and the loop
class _Scoped(BaseStepCallback):
    def __init__(self, name, log, priority=100, fail_on_enter=False):
        self.name, self.log, self.priority, self.fail_on_enter = name, log, priority, fail_on_enter

    @contextlib.contextmanager
    def eval_scope(self, trainer):
        if self.fail_on_enter:
            raise RuntimeError(f"{self.name} refused")
        self.log.append(f"enter {self.name}")
        try:
            yield
        finally:
            self.log.append(f"exit {self.name}")


def test_ext_eval_scope_enters_in_priority_order_and_leaves_in_reverse():
    log, ext = [], ExtensionPoints()
    ext.add_step_callback(_Scoped("late", log, priority=100))
    ext.add_step_callback(BaseStepCallback())  # no eval_scope: skipped
    ext.add_step_callback(_Scoped("early", log, priority=50))
    with ext.eval_scope(object()):
        log.append("pass")
    assert log == ["enter early", "enter late", "pass", "exit late", "exit early"]


def test_ext_eval_scope_unwinds_what_was_entered_when_the_pass_or_a_later_scope_raises():
    log, ext = [], ExtensionPoints()
    ext.add_step_callback(_Scoped("a", log, priority=10))
    ext.add_step_callback(_Scoped("b", log, priority=20, fail_on_enter=True))
    with pytest.raises(RuntimeError, match="b refused"):
        with ext.eval_scope(object()):
            log.append("pass")
    assert log == ["enter a", "exit a"]  # a was entered, b raised on entry, the pass never ran, a was left
    log.clear()
    ext2 = ExtensionPoints()
    ext2.add_step_callback(_Scoped("a", log))
    with pytest.raises(ValueError, match="in the pass"):
        with ext2.eval_scope(object()):
            raise ValueError("in the pass")
    assert log == ["enter a", "exit a"]


def test_no_scoped_callback_is_a_plain_context():
    with ExtensionPoints().eval_scope(object()):
        pass


def test_the_loop_hands_itself_and_its_extension_points_to_the_scope():
    log, ext = [], ExtensionPoints()
    seen = []

    class Recording(_Scoped):
        @contextlib.contextmanager
        def eval_scope(self, trainer):
            seen.append(trainer)
            with super().eval_scope(trainer):
                yield

    ext.add_step_callback(Recording("p", log))
    fake_loop = SimpleNamespace(ext=ext)
    with TrainerLoop.eval_scope(fake_loop):  # the method only reads ``self.ext``
        log.append("pass")
    assert seen == [fake_loop] and log == ["enter p", "pass", "exit p"]


def test_the_loop_fires_on_eval_batch_end_to_the_callbacks_that_have_it():
    ext, seen = ExtensionPoints(), []

    class PerBatch(BaseStepCallback):
        def on_eval_batch_end(self, trainer):
            seen.append(trainer)

    ext.add_step_callback(PerBatch())
    ext.add_step_callback(BaseStepCallback())  # no per-batch hook: skipped
    fake_loop = SimpleNamespace(ext=ext)
    TrainerLoop.eval_batch_end(fake_loop)
    assert seen == [fake_loop]


# ---------------------------------------------------------------- the callers
class _Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1))

    def predict(self, latents, timestep, conditioning):  # the sampler's model function; never called here
        raise AssertionError("the fake engine does not run it")


def test_validation_sampling_runs_all_its_samples_inside_one_scope():
    from primus.backends.diffusion.diffusers.generate import validation as val

    log, ext = [], ExtensionPoints()
    ext.add_step_callback(_Scoped("scale-state", log))

    class Engine:
        module = _Predictor()

        def sample_with(self, sampler, noise, cond, **kw):
            log.append("sample")
            return SimpleNamespace(latents=torch.zeros(1, 2, 3))

        def is_mp_src_rank_with_outputs(self):
            return False

    trainer = SimpleNamespace(
        engine=Engine(),
        last_batch={"latents": torch.zeros(2, 2, 3), "conditioning": {"c": torch.zeros(2, 4)}},
    )
    trainer.ext = ext
    trainer.eval_scope = lambda: ext.eval_scope(trainer)
    cb = val.ValidationSampler()
    cb.cfg, cb._fixed = val.ValidationConfig(every_n_steps=1, num_samples=2, num_steps=1), None
    out = cb.validate(trainer, 1)
    assert len(out) == 2
    assert log == ["enter scale-state", "sample", "sample", "exit scale-state"]
    assert cb.calls == [1]


def test_a_failing_validation_sample_still_leaves_the_scope():
    from primus.backends.diffusion.diffusers.generate import validation as val

    log, ext = [], ExtensionPoints()
    ext.add_step_callback(_Scoped("scale-state", log))

    class Engine:
        module = _Predictor()

        def sample_with(self, *a, **k):
            raise RuntimeError("sampler failed")

    trainer = SimpleNamespace(
        engine=Engine(),
        last_batch={"latents": torch.zeros(1, 2, 3), "conditioning": {"c": torch.zeros(1, 4)}},
    )
    trainer.eval_scope = lambda: ext.eval_scope(trainer)
    cb = val.ValidationSampler()
    cb.cfg, cb._fixed = val.ValidationConfig(every_n_steps=1, num_samples=1, num_steps=1), None
    with pytest.raises(RuntimeError, match="sampler failed"):
        cb.validate(trainer, 1)
    assert log == ["enter scale-state", "exit scale-state"]
