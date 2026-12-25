###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``skipped_steps`` means "no update applied, whatever the reason" in both loops (CPU, tiny Wan).

The sync loop used to count only a guard skip; a non-finite gradient norm was left out, while the sync-free loop counted it.
The counter is written to ``trainer_state.pt`` and restored on resume, so the two loops must write the same meaning.
Counter only: no update, LR or history value depends on it.
"""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.protocols import ExtensionPoints  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.resilience.helpers import (  # noqa: E402
    build_loop,
    make_batch,
)
from tests.unit_tests.backends.diffusion.diffusers.sync_free.test_loop_sync_free import (  # noqa: E402
    Guard,
    engine,
    loop,
    same_history,
)
from tests.unit_tests.backends.diffusion.diffusers.sync_free.test_pipeline import (  # noqa: E402
    LagEvents,
)

STEPS = 8


def _poison_at(i, bad):
    b = make_batch(i)
    if i in bad:
        b["latents"] = b["latents"] * float("nan")
    return b


@pytest.mark.parametrize("accum", [1, 2])
def test_sync_loop_counts_a_nonfinite_step_and_equals_the_sync_free_loop(accum):
    bad = (2 * accum,)  # one micro-batch of step 3 (index 2 * accum is its first micro-batch)
    ref = loop(STEPS, False, poison=bad, grad_accum=accum)
    sf = loop(STEPS, True, poison=bad, grad_accum=accum, lag=True)
    h_ref, h_sf = ref.run(resume=False), sf.run(resume=False)
    assert ref.engine.skipped_steps == 1 and ref.engine.global_step == STEPS - 1
    assert (ref.engine.skipped_steps, ref.engine.global_step) == (
        sf.engine.skipped_steps,
        sf.engine.global_step,
    )
    assert [m.get("skipped") for m in h_ref].count(1.0) == 1
    same_history(h_ref, h_sf)


def test_a_clean_sync_run_counts_nothing():
    ref = loop(STEPS, False)
    ref.run(resume=False)
    assert ref.engine.skipped_steps == 0 and ref.engine.global_step == STEPS


def test_a_guard_skip_plus_a_nonfinite_step_counts_two_in_the_sync_loop():
    ext = ExtensionPoints()
    ext.add_step_guard(
        Guard(3, "skip", needs_loss=False)
    )  # a guard skip at step 3 (host-known, before the update)
    ref = loop(STEPS, False, ext=ext, poison=(5,))  # and a non-finite gradient at step 6
    ref.run(resume=False)
    assert ref.engine.skipped_steps == 2 and ref.engine.global_step == STEPS - 2


def test_the_raise_branch_does_not_count():
    ref = loop(STEPS, False, poison=(2,), eng_kw={"skip_nonfinite_grad": False})
    with pytest.raises(FloatingPointError):
        ref.run(resume=False)
    assert ref.engine.skipped_steps == 0  # the run dies; nothing was skipped


@pytest.mark.parametrize("sync_free", [False, True])
def test_the_count_survives_save_and_resume(tmp_path, sync_free):
    def build(steps):
        ext = ExtensionPoints()
        return build_loop(
            steps,
            ext=ext,
            make=lambda i: _poison_at(i, (1,)),
            out=tmp_path,
            save_steps=3,
            engine=engine(sync_free, ext),
            sync_free=sync_free,
            lagged_event=LagEvents() if sync_free else None,
        )

    first = build(4)
    first.run(resume=False)  # step_3 (after the non-finite step 2) and the final step_4
    meta = torch.load(tmp_path / "step_3" / "trainer_state.pt", weights_only=False)
    assert meta["skipped_steps"] == 1 and meta["engine_step"] == 2
    second = build(6)
    second.run(resume=True)
    assert second.engine.skipped_steps == 1 and second.engine.global_step == 5


def test_save_then_resume_agrees_across_the_two_loops(tmp_path):
    ext = ExtensionPoints()
    first = build_loop(
        4,
        ext=ext,
        make=lambda i: _poison_at(i, (1,)),
        out=tmp_path,
        save_steps=3,
        engine=engine(False, ext),
    )
    first.run(resume=False)
    ext2 = ExtensionPoints()
    second = build_loop(
        6,
        ext=ext2,
        make=lambda i: _poison_at(i, (1,)),
        out=tmp_path,
        save_steps=3,
        engine=engine(True, ext2),
        sync_free=True,
        lagged_event=LagEvents(),
    )
    second.run(resume=True)  # sync-loop checkpoint, sync-free resume: the same meaning of the counter
    assert second.engine.skipped_steps == 1 and second.engine.global_step == 5
