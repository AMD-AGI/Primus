###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``keep_last_n`` after a save: N directories once a synchronous save returns, N + 1 while an async one is open."""

import os

import pytest

pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.protocols import (  # noqa: E402
    BaseStepCallback,
    ExtensionPoints,
)
from primus.backends.diffusion.diffusers.resilience.retention import (  # noqa: E402
    complete_checkpoints,
)
from tests.unit_tests.backends.diffusion.diffusers.resilience.helpers import (  # noqa: E402
    build_engine,
    build_loop,
)


class _CountOnCheckpoint(BaseStepCallback):
    """Records the complete ``step_*`` directories at the moment each save returns."""

    def __init__(self, out):
        self.out, self.seen = out, []

    def on_checkpoint(self, trainer, step, path):
        self.seen.append([os.path.basename(p) for _, p in complete_checkpoints(self.out)])


def test_a_synchronous_save_leaves_exactly_keep_last_n_directories(tmp_path):
    out = str(tmp_path / "ckpt")
    ext = ExtensionPoints()
    counter = _CountOnCheckpoint(out)
    ext.step_callbacks.append(counter)
    loop = build_loop(5, out=out, save_steps=1, ext=ext, keep_last_n=2)
    loop.run(resume=False)
    assert counter.seen == [
        ["step_1"],
        ["step_1", "step_2"],
        ["step_2", "step_3"],  # step_1 is gone as soon as step_3 is saved, not at the next save
        ["step_3", "step_4"],
        ["step_4", "step_5"],
    ]
    assert [os.path.basename(p) for _, p in complete_checkpoints(out)] == ["step_4", "step_5"]


def test_an_async_save_is_pruned_before_the_next_one_starts(tmp_path):
    out = str(tmp_path / "ckpt")
    ext = ExtensionPoints()
    engine = build_engine(ext)
    engine.async_checkpoint = True
    loop = build_loop(3, out=out, save_steps=0, ext=ext, engine=engine, keep_last_n=1)
    for step in (1, 2):
        loop.step = step
        loop.save()
        loop.wait_for_saves()
    # the second save is complete and the policy has not run since: N + 1 directories
    assert [os.path.basename(p) for _, p in complete_checkpoints(out)] == ["step_1", "step_2"]
    loop.step = 3
    loop.save()  # prunes first, then writes
    loop.wait_for_saves()
    assert [os.path.basename(p) for _, p in complete_checkpoints(out)] == ["step_2", "step_3"]
