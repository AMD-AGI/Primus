###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``DiffusersTrainer.train``: an exception that carries an ``exit_status`` ends the process with it (the restart
wrapper reads the status), after the trainer's own cleanup, which the runtime does not run for a ``SystemExit``; any
other error is raised as it was and left to the runtime's cleanup (CPU, no model)."""

import types

import pytest

pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.distributed.state import (  # noqa: E402
    get_parallel_mesh,
    set_parallel_mesh,
)
from primus.backends.diffusion.diffusers.trainer import DiffusersTrainer  # noqa: E402


class Stop(RuntimeError):
    exit_status = 87


def _trainer(error):
    def run(resume):
        raise error

    t = DiffusersTrainer.__new__(DiffusersTrainer)
    t.loop, t._resume = types.SimpleNamespace(run=run), True
    return t


def test_an_error_with_an_exit_status_ends_the_process_with_it(fresh_options):
    with pytest.raises(SystemExit) as excinfo:
        _trainer(Stop("loss spike persists")).train()
    assert excinfo.value.code == 87 and isinstance(excinfo.value.__cause__, Stop)


@pytest.mark.parametrize("error", [RuntimeError("boom"), ValueError("bad"), KeyboardInterrupt()])
def test_any_other_error_is_raised_as_it_was(error, fresh_options):
    trainer = _trainer(error)
    trainer.cleanup = lambda on_error=False: pytest.fail("cleanup belongs to the runtime on this path")
    with pytest.raises(type(error)):
        trainer.train()


def test_the_cleanup_runs_before_the_process_ends_with_the_status(fresh_options):
    """The runtime re-raises a ``SystemExit`` without its error cleanup, so ``train`` has to run it."""
    trainer, calls = _trainer(Stop("loss spike persists")), []
    trainer.cleanup = lambda on_error=False: calls.append(on_error)
    with pytest.raises(SystemExit) as excinfo:
        trainer.train()
    assert calls == [True] and excinfo.value.code == 87


def test_the_process_wide_mesh_does_not_outlive_the_exit(fresh_options):
    """The real cleanup: the parallel mesh the setup published is cleared on the exit-status path."""
    set_parallel_mesh(types.SimpleNamespace(name="stand-in"))
    try:
        with pytest.raises(SystemExit):
            _trainer(Stop("loss spike persists")).train()
        assert get_parallel_mesh() is None
    finally:
        set_parallel_mesh(None)


def test_a_failing_cleanup_does_not_change_the_exit_status(fresh_options):
    trainer = _trainer(Stop("loss spike persists"))

    def broken(on_error=False):
        raise OSError("group already gone")

    trainer.cleanup = broken
    with pytest.raises(SystemExit) as excinfo:
        trainer.train()
    assert excinfo.value.code == 87 and isinstance(excinfo.value.__cause__, Stop)
