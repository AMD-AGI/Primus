###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""A rollback to a checkpoint skips the window that caused it. Repeated rollbacks to the same checkpoint must not
bring a dropped batch back: the checkpoint's data position does not include the earlier drops (CPU, tiny Wan)."""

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


class FirstSightOf:
    """A step guard that answers "rollback" the first time the last batch of a step is one of ``bad``."""

    def __init__(self, bad, read):
        self.bad, self.read, self.fired = set(bad), read, []

    def check(self, trainer, step, loss):
        index = self.read[-1]
        if index in self.bad and index not in self.fired:
            self.fired.append(index)
            return "rollback"
        return None


def _run(tmp_path, source_cls, ga, bad, steps, save_steps=10):
    """Returns the loop, the indices of the batches it trained on (in order), and the guard."""
    read, trained = [], []

    def make(i):
        read.append(i)
        return make_batch(i)

    guard = FirstSightOf(bad, read)
    ext = ExtensionPoints()
    ext.add_step_guard(guard)
    engine = build_engine(ext)
    forward_backward = engine.forward_backward_batch

    def spy(batch, *args, **kwargs):
        trained.append(
            read[-1]
        )  # a source without ``skip`` reads the skipped batches: only trained ones count
        return forward_backward(batch, *args, **kwargs)

    engine.forward_backward_batch = spy
    loop = TrainerLoop(
        engine,
        FlowMatchingObjective(),
        source_cls(make),
        steps=steps,
        grad_accum=ga,
        save_steps=save_steps,
        output_dir=str(tmp_path),
        seed=7,
        extension_points=ext,
    )
    loop.run()
    return loop, trained, guard


@pytest.mark.parametrize("ga", [1, 2])
@pytest.mark.parametrize("source_cls", [CallableSource, SkippingSource], ids=["no_skip", "skip"])
def test_a_second_rollback_to_the_same_checkpoint_does_not_retrain_the_first_bad_batch(
    tmp_path, source_cls, ga
):
    """Saved at step 10; the spike at step 13 drops steps 11-13 (the new step 11 trains the batch after them); a
    second spike at the new step 12 rolls back to step 10 again and must drop that window as well. At the head of
    this fix the second rollback skipped only two steps and trained the batch of the first spike again."""
    first, second = 13 * ga - 1, 15 * ga - 1  # the last batch read by the spiking step, in each trajectory
    loop, trained, guard = _run(tmp_path, source_cls, ga, bad=(first, second), steps=16)
    assert guard.fired == [first, second] and loop.rollbacks == 2
    assert loop.step == 16
    # every batch is trained on once, in order: a dropped window never comes back and nothing else is skipped
    assert trained == list(range(len(trained)))


@pytest.mark.parametrize("ga", [1, 2])
def test_a_rollback_to_a_later_checkpoint_does_not_count_the_drops_before_it(tmp_path, ga):
    """Saved at step 10, a spike at step 13 (dropped), saved again at step 20 (its data position already includes that
    drop), a spike at step 22: only the two steps after the second save are skipped."""
    first, second = 13 * ga - 1, 25 * ga - 1
    loop, trained, guard = _run(tmp_path, SkippingSource, ga, bad=(first, second), steps=24)
    assert guard.fired == [first, second] and loop.rollbacks == 2
    assert trained == list(range(len(trained)))


def test_each_rollback_gives_the_process_wide_generator_a_new_stream(tmp_path, monkeypatch):
    """Restoring a checkpoint also restores the process-wide generators (the ``rng`` provider holds them), so a replay
    would draw the dropout masks of the window it replaces. Each rollback reseeds them, as it reseeds the noise.
    """
    seeds = []
    real = torch.manual_seed
    monkeypatch.setattr(torch, "manual_seed", lambda n: seeds.append(int(n)) or real(n))
    first, second = 13 - 1, 15 - 1
    loop, _, guard = _run(tmp_path, CallableSource, 1, bad=(first, second), steps=16)
    assert loop.rollbacks == 2
    stream = [n for n in seeds if n >= 1_000_003]  # the engine builder's own seeds are small
    assert stream == [7 + 1_000_003 * 2, 7 + 1_000_003 * 3]
