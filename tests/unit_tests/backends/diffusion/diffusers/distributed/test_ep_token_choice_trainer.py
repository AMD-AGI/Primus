###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Trainer-level end-to-end CPU test of a tiny token-choice MoE model : see ``ep_token_choice_trainer_worker.py``."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ep_token_choice_trainer_worker as worker,
)


@pytest.mark.parametrize("case", ["ep1", "ep2", "ep2_nobias"])
def test_a_token_choice_model_trains_through_the_trainer(case):
    """registry -> setup -> init (backend hook, EP, AC with the saved routing, expert FSDP, FSDP2) -> 3 steps x 2 micro-batches, with the
    aux loss, the gate bias update and the load-balance metrics through the callback."""
    worker.spawn_case(case)
