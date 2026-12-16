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

_EQUIV = [c for c in worker.CASES if not worker.CASES[c].get("mutant")]
_MUTANTS = [c for c in worker.CASES if worker.CASES[c].get("mutant")]


@pytest.mark.parametrize("case", _EQUIV)
def test_nucleus_cp_equals_the_single_process_reference(case):
    """R2 (CP2), R3 (CP2 x EP2, DP2 x CP2 x EP2), R4 (the CP-local carry shapes), R5 (activation checkpointing)."""
    worker.spawn_case(case)


@pytest.mark.parametrize("case", _MUTANTS)
def test_the_r3_mutants_are_killed(case):
    with tempfile.TemporaryDirectory() as root:
        worker.spawn_case(case, root)
        world = worker.case_world(case)
        survived = [r for r in range(world) if os.path.exists(os.path.join(root, f"survived_{r}"))]
        killed = [r for r in range(world) if os.path.exists(os.path.join(root, f"killed_{r}"))]
        assert (
            len(killed) == world and not survived
        ), f"mutant {case}: killed on {killed}, survived on {survived}"
