###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Nucleus-Image Ulysses context parallelism on gloo / CPU / fp32 (rungs R2-R5 and the R3 mutants): the real tiny model through the real
engine and the real token-choice callback, against one process. The worker (``nucleus_cp_worker.py``) holds the comparisons and the
pass criteria; this file spawns it."""

import os
import tempfile

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    nucleus_cp_worker as worker,
)

_HOST = [
    c for c in worker.CASES if c not in worker.GPU_CASES + worker.G2B_GPU_CASES
]  # the G1 and G2b GPU cases need GPUs (--device cuda)
_EQUIV = [c for c in _HOST if not worker.CASES[c].get("mutant")]
_MUTANTS = [c for c in _HOST if worker.CASES[c].get("mutant")]


@pytest.mark.parametrize("case", _EQUIV)
def test_nucleus_cp_equals_the_single_process_reference(case):
    """R2 (CP2), R3 (CP2 x EP2, DP2 x CP2 x EP2), R4 (the stage-boundary carry with full text, and T/cp inside a block), R5 (activation checkpointing)."""
    worker.spawn_case(case)


@pytest.mark.parametrize("case", _MUTANTS)
def test_the_r3_mutants_are_killed(case):
    with tempfile.TemporaryDirectory() as root:
        worker.spawn_case(case, root)
        world = worker.case_world(case)
        survived = [r for r in range(world) if os.path.exists(os.path.join(root, f"survived_{r}"))]
        killed = [r for r in range(world) if os.path.exists(os.path.join(root, f"killed_{r}"))]
        wrong = [r for r in range(world) if os.path.exists(os.path.join(root, f"wrongkill_{r}"))]
        # killed by the expected failure (an assertion, or the named exception), not by whatever broke it
        assert (
            len(killed) == world and not survived and not wrong
        ), f"mutant {case}: killed on {killed}, survived on {survived}, killed by something else on {wrong}"


def test_the_gpu_cases_are_declared_and_not_run_on_the_host():
    assert worker.GPU_CASES == ["g1a_dp2_cp2_ep2", "g1a_cp4_ep4", "g1_mut_divide_dp_cp", "g1b_bf16_flash"]
    assert all(worker.CASES[c]["world"] == 4 for c in worker.GPU_CASES)
    assert not set(worker.GPU_CASES) & set(_HOST)
    assert worker.main(["--device", "cpu", "--cases", "g1a_cp4_ep4"]) == 0  # SKIPped on the host, not failed
    assert worker.G2B_GPU_CASES == ["g2b_grad", "g2b_mut_usp_out_x2"]
    assert all(worker.CASES[c]["world"] == 4 for c in worker.G2B_GPU_CASES)
    assert not set(worker.G2B_GPU_CASES) & set(_HOST) and not set(worker.G2B_GPU_CASES) & set(
        worker.GPU_CASES
    )
    assert worker.main(["--device", "cpu", "--cases", "g2b"]) == 0  # the same: SKIPped on the host


def test_the_g1_profile_is_the_nucleus32_width_with_one_sample_and_token_choice_top8():
    worker.set_profile("g1")
    try:
        a = worker.ARCH
        assert (
            a["num_attention_heads"] * a["attention_head_dim"],
            a["num_experts"],
            a["moe_intermediate_dim"],
        ) == (
            2048,
            128,
            1344,
        )
        assert (a["num_layers"], worker.TOPK, worker.BATCH, worker.TEXT) == (6, 8, 1, 64)
        assert worker.TOKENS == 3 * 16 * 26 == 1248
        from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
            PrimusNucleusMoEImageTransformer,
        )

        model = PrimusNucleusMoEImageTransformer.load({"arch": dict(a), "seed": 1}, torch.float32, meta=True)
        kinds = ["moe" if hasattr(b.img_mlp, "experts") else "dense" for b in model.transformer_blocks]
        assert kinds == ["dense"] * 3 + ["moe"] * 2 + ["dense"] and model.config.joint_attention_dim == 3584
        assert worker.MOE_LAYERS == kinds.count("moe")
        for cp in (2, 4):  # local lengths: image S/cp against image + text keys
            assert worker.TOKENS % cp == 0 and worker.TEXT % cp == 0
    finally:
        worker.set_profile("cpu")
