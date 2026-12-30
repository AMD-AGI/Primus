###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The loop's gradient accumulation (``grad_accum > 1``): how many batches a step reads, the 1 / ``grad_accum`` scale
of each micro-batch, and which micro-batches run under the engine's ``no_sync`` (CPU, tiny Wan)."""

import contextlib

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.engine import objective_loss  # noqa: E402
from primus.backends.diffusion.diffusers.objectives.flow_matching import (  # noqa: E402
    FlowMatchingObjective,
)
from primus.backends.diffusion.diffusers.trainer import (  # noqa: E402
    CallableSource,
    TrainerLoop,
)
from tests.unit_tests.backends.diffusion.diffusers.resilience.helpers import (  # noqa: E402
    build_engine,
    make_batch,
)

SEED = 7


def _grads(engine):
    return {n: p.grad.detach().clone() for n, p in engine.module.named_parameters() if p.grad is not None}


def _loop(engine, steps, ga):
    source = CallableSource(make_batch)
    loop = TrainerLoop(engine, FlowMatchingObjective(), source, steps=steps, grad_accum=ga, seed=SEED)
    return loop, source


def test_a_step_reads_grad_accum_batches_and_averages_their_gradients():
    """The gradient the loop hands to the optimizer is the mean over its micro-batches: what one engine call per
    micro-batch with ``loss_scale=1/ga`` leaves, and not the sum (a loop that ignored the scale would give 3x). Both
    steps are checked: the second one reads the next ``ga`` batches (not the first ones again) and starts from zeroed
    gradients (not the first step's, which a missing zero-grad would add up).
    """
    ga = 3
    engine = build_engine()
    seen = []
    optimizer_step = engine.optimizer_step

    def spy():
        seen.append(_grads(engine))
        return optimizer_step()

    engine.optimizer_step = spy
    loop, source = _loop(engine, steps=2, ga=ga)
    loop.run(resume=False)
    assert source.index == 2 * ga and loop.step == 2 and len(seen) == 2

    # the reference: micro-batches 0..ga-1, then the optimizer step, then ga..2*ga-1, on an identical engine and the
    # loop's noise generator (which the loop does not reseed between steps)
    ref = build_engine()
    loss_fn = objective_loss(FlowMatchingObjective(), torch.Generator().manual_seed(SEED))
    expected = []
    with ref.train_mode():
        for step in range(2):
            ref.optimizer_zero_grad()
            for i in range(ga):
                ref.forward_backward_batch(make_batch(step * ga + i), loss_fn, loss_scale=1.0 / ga)
            expected.append(_grads(ref))
            ref.optimizer_step()
            ref.lr_scheduler_step()
    for step in range(2):
        assert expected[step].keys() == seen[step].keys()
        for n in expected[step]:
            torch.testing.assert_close(seen[step][n], expected[step][n], rtol=1e-4, atol=1e-7)
    # the second step's gradients are not a copy of the first step's (other batches, updated weights)
    assert any(not torch.equal(seen[0][n], seen[1][n]) for n in seen[0])


def test_only_the_last_micro_batch_of_a_step_leaves_no_sync():
    engine = build_engine()
    state = {"in_no_sync": False}
    calls = []
    forward_backward = engine.forward_backward_batch

    @contextlib.contextmanager
    def no_sync():
        state["in_no_sync"] = True
        try:
            yield
        finally:
            state["in_no_sync"] = False

    def spy(batch, *args, **kwargs):
        calls.append(state["in_no_sync"])
        return forward_backward(batch, *args, **kwargs)

    engine.no_sync, engine.forward_backward_batch = no_sync, spy
    loop, _ = _loop(engine, steps=2, ga=3)
    loop.run(resume=False)
    assert calls == [True, True, False] * 2


def test_without_accumulation_nothing_runs_under_no_sync():
    engine = build_engine()
    state = {"entered": 0}

    @contextlib.contextmanager
    def no_sync():
        state["entered"] += 1
        yield

    engine.no_sync = no_sync
    loop, _ = _loop(engine, steps=2, ga=1)
    loop.run(resume=False)
    assert state["entered"] == 0
