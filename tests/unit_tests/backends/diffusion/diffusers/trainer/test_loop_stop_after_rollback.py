###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""A run that ends right after a rollback (a stop, or the end of the data) saves the state it ends in: the directory of
the rollback target is written again with the data position that already skips the dropped window, so a resume does
not replay the batches that caused the rollback (CPU, tiny Wan)."""

import os

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.objectives.flow_matching import (  # noqa: E402
    FlowMatchingObjective,
)
from primus.backends.diffusion.diffusers.protocols import ExtensionPoints  # noqa: E402
from primus.backends.diffusion.diffusers.trainer import (  # noqa: E402
    CallableSource,
    TrainerLoop,
)
from tests.unit_tests.backends.diffusion.diffusers.resilience.helpers import (  # noqa: E402
    build_engine,
    make_batch,
)


class SkippingSource(CallableSource):
    """A source that repositions without reading the skipped batches (the real data sources do)."""

    def skip(self, n):
        self.index += n
        return n


class RollbackThen:
    """Answers "rollback" the first time step 5 is asked, and ``then`` every time after that (the loop is at step 4
    again by then)."""

    def __init__(self, then=None):
        self.then, self.asked = then, 0

    def check(self, trainer, step, loss):
        if step != 5:
            return None
        self.asked += 1
        return "rollback" if self.asked == 1 else self.then


def _loop(out, ext, data, steps=8):
    return TrainerLoop(
        build_engine(ext),
        FlowMatchingObjective(),
        data,
        steps=steps,
        save_steps=2,
        output_dir=str(out),
        seed=7,
        extension_points=ext,
    )


def _resumed_position(out):
    """The data position a relaunch starts from."""
    data = SkippingSource(make_batch)
    loop = _loop(out, ExtensionPoints(), data)
    assert loop.resume()
    return loop.step, data.index


def test_a_stop_right_after_a_rollback_saves_the_position_past_the_dropped_window(tmp_path):
    ext = ExtensionPoints()
    ext.add_step_guard(RollbackThen("stop"))
    data = SkippingSource(make_batch)
    loop = _loop(tmp_path, ext, data)
    loop.run(resume=False)
    assert loop.stopped and loop.rollbacks == 1 and loop.step == 4
    assert data.index == 5  # the window (the batch of step 5, the spike's) was skipped
    assert (tmp_path / "step_4" / "COMPLETE").exists() and not (tmp_path / "step_4" / "COMPLETE.tmp").exists()
    # a relaunch resumes past the window; the checkpoint held index 4 before, the batch that caused the rollback
    assert _resumed_position(tmp_path) == (4, 5)


def test_the_end_of_the_data_right_after_a_rollback_saves_the_position_too(tmp_path):
    """The window reaches the end of the data: the run ends at the checkpoint step, and a resume must not train the
    batch again."""
    ext = ExtensionPoints()
    ext.add_step_guard(RollbackThen())
    data = SkippingSource(make_batch, length=5)
    loop = _loop(tmp_path, ext, data)
    loop.run(resume=False)
    assert not loop.stopped and loop.rollbacks == 1 and loop.step == 4 and data.index == 5
    assert _resumed_position(tmp_path) == (4, 5)


def test_a_finished_run_relaunched_does_not_rewrite_its_last_checkpoint(tmp_path):
    """The rewrite is only for a checkpoint that a rollback made stale: a resume from the last step saves nothing, and
    a run that ends at a step it saved (no rollback) does not save it twice."""
    loop = _loop(tmp_path, ExtensionPoints(), SkippingSource(make_batch), steps=4)
    loop.run(resume=False)
    marker = tmp_path / "step_4" / "COMPLETE"
    before = os.stat(marker).st_mtime_ns
    again = _loop(tmp_path, ExtensionPoints(), SkippingSource(make_batch), steps=4)
    again.run(resume=True)
    assert again.step == 4 and os.stat(marker).st_mtime_ns == before
