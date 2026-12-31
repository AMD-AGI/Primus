###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Unit tests for the training_log first-iteration reset patch.

``_FakeTrainingLog`` reproduces the accumulator logic of Megatron's
``training_log`` (core_v0.19.2): sum the loss into ``total_loss_dict``, print
the average over the advanced iterations on a log step or the first
iteration, and reset only when ``not is_first_iteration``. With a writer
module it also writes like ``training_log``: the ``iteration-time`` scalar only
when ``not is_first_iteration``, the loss on every printed iteration.
"""

from types import SimpleNamespace

import pytest

from primus.backends.megatron.patches.training_log import (
    first_iteration_reset_patch as patch_mod,
)
from primus.core.patches.context import PatchContext


class _FakeTrainingLog:
    def __init__(self, log_interval, writer_module=None):
        self.args = SimpleNamespace(log_interval=log_interval, log_timers_to_tensorboard=True)
        self.printed = {}
        self.writer_module = writer_module

    def __call__(
        self,
        loss_dict,
        total_loss_dict,
        learning_rate,
        iteration,
        loss_scale,
        report_memory_flag,
        skipped_iter,
        grad_norm,
        params_norm,
        num_zeros_in_grad,
        max_attention_logit,
        pg_collection=None,
        is_first_iteration=False,
    ):
        should_reset = not is_first_iteration
        total_loss_dict["advanced iterations"] = total_loss_dict.get("advanced iterations", 0) + 1
        for key, val in loss_dict.items():
            total_loss_dict[key] = total_loss_dict.get(key, 0.0) + val
        if iteration % self.args.log_interval == 0 or is_first_iteration:
            n = total_loss_dict["advanced iterations"]
            self.printed[iteration] = {
                k: v / n for k, v in total_loss_dict.items() if k != "advanced iterations"
            }
            if self.writer_module is not None:
                writer = self.writer_module.get_tensorboard_writer()
                wandb_writer = self.writer_module.get_wandb_writer()
                if self.args.log_timers_to_tensorboard and not is_first_iteration:
                    writer.add_scalar("iteration-time", 0.5, iteration)
                    wandb_writer.log({"iteration-time": 0.5}, iteration)
                loss = self.printed[iteration]["reduced_train_loss"]
                writer.add_scalar("lm loss", loss, iteration)
                wandb_writer.log({"lm loss": loss}, iteration)
            if should_reset:
                for key in total_loss_dict:
                    total_loss_dict[key] = 0 if key == "advanced iterations" else 0.0
        return report_memory_flag


def _run(training_log, first_iteration, losses):
    """Drive training_log like Megatron's train(): positional args, is_first_iteration as keyword."""
    total_loss_dict = {}
    for i, loss in enumerate(losses):
        training_log(
            {"reduced_train_loss": loss},
            total_loss_dict,
            1e-6,
            first_iteration + i,
            1.0,
            True,
            0,
            2.5,
            None,
            None,
            None,
            pg_collection=None,
            is_first_iteration=(i == 0),
        )


# Synthetic per-iteration losses at iterations 16, 17, 18 (exact in binary floating point).
_LOSSES = [1.75, 1.5, 1.875]


def test_unpatched_second_iteration_averages_first():
    """The bug: with log_interval 1, iteration N+2 after a resume logs mean(N+1, N+2)."""
    fake = _FakeTrainingLog(log_interval=1)
    _run(fake, 16, _LOSSES)
    assert fake.printed[17]["reduced_train_loss"] == pytest.approx((_LOSSES[0] + _LOSSES[1]) / 2)
    assert fake.printed[17]["reduced_train_loss"] != pytest.approx(_LOSSES[1])


@pytest.mark.parametrize("first_iteration", [1, 16])
def test_log_interval_one_logs_each_iteration(first_iteration):
    fake = _FakeTrainingLog(log_interval=1)
    _run(patch_mod.wrap_training_log(fake, lambda: fake.args), first_iteration, _LOSSES)
    logged = [fake.printed[first_iteration + i]["reduced_train_loss"] for i in range(len(_LOSSES))]
    assert logged == pytest.approx(_LOSSES)


def test_reset_when_the_call_is_replayed_with_every_argument_positional():
    """Another wrapper may replay the call with BoundArguments.args and an empty kwargs (is_first_iteration
    positional): the reset must still apply."""
    fake = _FakeTrainingLog(log_interval=1)
    wrapped = patch_mod.wrap_training_log(fake, lambda: fake.args)
    total_loss_dict = {}
    for i, loss in enumerate(_LOSSES):
        call = (
            {"reduced_train_loss": loss},
            total_loss_dict,
            1e-6,
            16 + i,
            1.0,
            True,
            0,
            2.5,
            None,
            None,
            None,
        )
        bound = patch_mod._bind_training_log_args(call, {"pg_collection": None, "is_first_iteration": i == 0})
        wrapped(*bound.args, **bound.kwargs)
    assert [fake.printed[16 + i]["reduced_train_loss"] for i in range(3)] == pytest.approx(_LOSSES)


def test_bind_rejects_calls_that_do_not_fit():
    assert patch_mod._bind_training_log_args((1, 2), {}) is None
    assert (
        patch_mod._bind_training_log_args(({}, {}, 0.0, "x", 1.0, True, 0, 0, None, None, None), {}) is None
    )


def test_first_iteration_off_log_step_keeps_full_window():
    """log_interval 5, resumed at 15: iteration 16 is printed but not reset; iteration 20 covers 16..20."""
    fake = _FakeTrainingLog(log_interval=5)
    losses = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    _run(patch_mod.wrap_training_log(fake, lambda: fake.args), 16, losses)
    assert fake.printed[16]["reduced_train_loss"] == pytest.approx(1.0)
    assert fake.printed[20]["reduced_train_loss"] == pytest.approx(3.0)
    assert 21 not in fake.printed


def test_first_iteration_on_log_step_resets():
    """log_interval 5, resumed at 19: iteration 20 is a log step, so 21..25 is a fresh window."""
    fake = _FakeTrainingLog(log_interval=5)
    losses = [10.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    _run(patch_mod.wrap_training_log(fake, lambda: fake.args), 20, losses)
    assert fake.printed[20]["reduced_train_loss"] == pytest.approx(10.0)
    assert fake.printed[25]["reduced_train_loss"] == pytest.approx(3.0)


class _Writer:
    """Records TensorBoard ``add_scalar`` and WandB ``log`` calls as (tag, iteration)."""

    def __init__(self):
        self.calls = []

    def add_scalar(self, tag, value, iteration):
        self.calls.append((tag, iteration))

    def log(self, data, iteration):
        self.calls.extend((tag, iteration) for tag in data)

    def flush(self):
        return "flushed"


def _writer_module():
    tb, wb = _Writer(), _Writer()
    module = SimpleNamespace(get_tensorboard_writer=lambda: tb, get_wandb_writer=lambda: wb)
    return module, tb, wb


@pytest.mark.parametrize("first_iteration", [1, 16])
def test_first_iteration_time_stays_off_the_dashboards(first_iteration):
    """The reset does not write the first iteration's iteration-time (start-up time), as Megatron does not."""
    module, tb, wb = _writer_module()
    getters = (module.get_tensorboard_writer, module.get_wandb_writer)
    fake = _FakeTrainingLog(log_interval=1, writer_module=module)
    _run(patch_mod.wrap_training_log(fake, lambda: fake.args, module), first_iteration, _LOSSES)
    later = [first_iteration + i for i in range(1, len(_LOSSES))]
    for writer in (tb, wb):
        assert ("iteration-time", first_iteration) not in writer.calls
        assert [it for tag, it in writer.calls if tag == "iteration-time"] == later
        assert [it for tag, it in writer.calls if tag == "lm loss"] == [first_iteration] + later
    # The writers are filtered only for that call.
    assert (module.get_tensorboard_writer, module.get_wandb_writer) == getters


def test_unpatched_first_iteration_writes_no_iteration_time():
    """What the patch preserves: Megatron itself skips iteration-time on the first iteration."""
    module, tb, _ = _writer_module()
    fake = _FakeTrainingLog(log_interval=1, writer_module=module)
    _run(fake, 16, _LOSSES)
    assert [it for tag, it in tb.calls if tag == "iteration-time"] == [17, 18]


def test_filtered_writers_pass_everything_else_through():
    module, tb, wb = _writer_module()
    module.get_wandb_writer = lambda: None  # WandB off
    with patch_mod._without_iteration_time(module):
        writer = module.get_tensorboard_writer()
        writer.add_scalar("iteration-time", 1.0, 3)
        writer.add_scalar("throughput", 2.0, 3)
        assert writer.flush() == "flushed"
        assert module.get_wandb_writer() is None
    assert tb.calls == [("throughput", 3)]
    wrapped = patch_mod._WandbWithoutIterationTime(wb)
    wrapped.log({"iteration-time": 1.0}, 4)
    wrapped.log({"iteration-time": 1.0, "lm loss": 2.0}, 5)
    assert wb.calls == [("lm loss", 5)]


def test_megatron_training_log_matches_the_fake():
    """Pin the Megatron behaviour the fake reproduces and the wrapper relies on.

    A Megatron bump that changes the reset rule, the position of ``iteration`` or the
    ``is_first_iteration`` keyword fails here instead of leaving the patch silently stale.
    """
    import ast
    import importlib.util
    from pathlib import Path

    # Read the source rather than import it: importing megatron.training needs a GPU stack.
    spec = importlib.util.find_spec("megatron")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("Megatron-LM is not importable")
    # ``megatron`` is a namespace package that can span several directories (e.g.
    # megatron-energon installs megatron/energon into site-packages), so use the one that
    # holds Megatron-LM's training.py rather than the first.
    candidates = [Path(p) / "training" / "training.py" for p in spec.submodule_search_locations]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        pytest.skip("Megatron-LM's megatron/training/training.py is not on the path")
    text = path.read_text()
    (fn,) = [
        node
        for node in ast.parse(text).body
        if isinstance(node, ast.FunctionDef) and node.name == "training_log"
    ]
    params = [arg.arg for arg in fn.args.args]
    assert params[3] == "iteration"
    assert "is_first_iteration" in params
    # The wrapper binds the call against its own copy of the signature.
    assert params == list(patch_mod._TRAINING_LOG_SIGNATURE.parameters)
    source = ast.get_source_segment(text, fn)
    assert "should_reset = not is_first_iteration" in source
    assert "iteration % args.log_interval == 0 or is_first_iteration" in source
    # The writers come from module-level getters (which the wrapper filters), and the only other use of the
    # flag is the iteration-time skip the wrapper reproduces.
    assert "writer = get_tensorboard_writer()" in source
    assert "wandb_writer = get_wandb_writer()" in source
    assert "if args.log_timers_to_tensorboard and not is_first_iteration:" in source
    assert "writer.add_scalar('iteration-time'" in source
    assert "wandb_writer.log({'iteration-time'" in source


def test_patch_wraps_megatron_training_log_once(monkeypatch):
    import sys

    fake = _FakeTrainingLog(log_interval=1)
    module = SimpleNamespace(training_log=fake, get_args=lambda: fake.args)
    megatron = SimpleNamespace(training=SimpleNamespace(training=module))
    monkeypatch.setitem(sys.modules, "megatron", megatron)
    monkeypatch.setitem(sys.modules, "megatron.training", megatron.training)
    monkeypatch.setitem(sys.modules, "megatron.training.training", module)
    monkeypatch.setattr(patch_mod, "log_rank_0", lambda *a, **k: None)

    ctx = PatchContext(backend="megatron", phase="before_train")
    patch_mod.patch_training_log_first_iteration_reset(ctx)
    wrapped = module.training_log
    patch_mod.patch_training_log_first_iteration_reset(ctx)
    assert module.training_log is wrapped

    _run(module.training_log, 16, _LOSSES)
    assert fake.printed[17]["reduced_train_loss"] == pytest.approx(_LOSSES[1])
