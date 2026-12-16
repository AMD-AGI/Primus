###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Pipeline parallelism x context parallelism of the real tiny Nucleus-Image MoE on CPU (gloo, fp32; see ``ppcp_worker.py``): PP2 x CP2
(and PP2 x CP2 x EP2 with token-choice routing) against PP1 x CP2 on the same weights and micro-batches. The worker holds the
comparisons and the pass criteria; this file spawns it."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ppcp_worker as worker,
)


@pytest.mark.parametrize("ep", [1, 2])
def test_pp2_cp2_equals_pp1_cp2(ep, tmp_path):
    """Gradients (rel <= 1e-6), loads (bitwise), bias, loss and the global norm of every stage; the stage boundary is
    ``nucleus_cp_carry_meta``; the CP hooks sit on the blocks of a stage without block 0."""
    root = str(tmp_path)
    worker.spawn_case(f"ref_cp2_ep{ep}", root)
    worker.spawn_case(f"pp2_cp2_ep{ep}", root)
    numbers = worker.measured_of(f"pp2_cp2_ep{ep}", root)
    assert sorted(numbers) == [0, 1, 2, 3]
    assert numbers[0]["kept_blocks"] == numbers[1]["kept_blocks"] == [0, 1]
    assert (
        numbers[2]["kept_blocks"] == numbers[3]["kept_blocks"] == [2, 3]
    )  # no transformer_blocks.0 on stage 1
    assert all(n["grad_rel_max"] <= worker.RTOL_GRAD for n in numbers.values())


def test_pp2_cp2_with_one_micro_batch_equals_pp1_cp2_bitwise(tmp_path):
    """GPipe, one micro-batch: one backward and one gradient reduce on both sides, so the reduction order is equal and every
    gradient of every stage is bitwise equal to PP1 x CP2 (loads, bias and the stage layout as in the other cases).
    """
    root = str(tmp_path)
    worker.spawn_case("ref_cp2_ep2_m1", root)
    worker.spawn_case("pp2_cp2_ep2_gpipe_m1", root)
    numbers = worker.measured_of("pp2_cp2_ep2_gpipe_m1", root)
    assert sorted(numbers) == [0, 1, 2, 3]
    assert all(n["grads_bitwise"] == n["n_grads"] and n["grads_not_bitwise"] == [] for n in numbers.values())


def test_a_stage_trimmed_before_context_parallelism_is_enabled_gives_the_stage_of_the_build_hooks_order(
    tmp_path,
):
    worker.spawn_case("cp_after_trim", str(tmp_path))


@pytest.mark.parametrize("case", ["refuse_mask", "refuse_uneven_text", "refuse_crash"])
def test_what_the_cp_stage_entry_refuses_reaches_every_rank_together(case, tmp_path):
    """A text mask on one rank, a text length that does not divide by the CP degree, a check that fails with an exception that is no
    ``ValueError`` on one rank: all four ranks raise, no hang (the failing rank keeps its own exception, the others get a ``ValueError``).
    """
    worker.spawn_case(case, str(tmp_path))
