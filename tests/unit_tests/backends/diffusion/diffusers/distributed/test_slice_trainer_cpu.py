###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The trainer's slice run on CPU (see ``slice_trainer_worker.py``): ``DiffusersTrainer`` with ``primus_diffusion_pp.virtual`` for rank
``k`` of a 2-stage pipeline (``world 2``) against rank ``(k, s)`` of the trainer's real pipeline (``pp 2`` x shard 2, ``world 4``) that
recorded every step: bitwise equal gradient shards, losses, token-choice statistics and parameters after the optimizer step, for tiny Wan
and the token-choice Nucleus MoE at EP 1 and 2, with and without activation checkpointing, ``reshard_after_forward`` true and false, at
every step of three-step runs (each slice step replays the real step with its number); the per-action records; a slice run longer
than its recordings; the default path without a record key."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    slice_trainer_worker as stw,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures.torch_caps import (  # noqa: E402
    requires_torch_pipelining,
)

pytestmark = requires_torch_pipelining


@pytest.mark.parametrize("case", sorted(stw.CASES))
def test_trainer_slice_replay_equals_the_real_pipeline(case, tmp_path):
    problems = stw.run_case(case, str(tmp_path))
    assert not problems, "\n".join(problems)
