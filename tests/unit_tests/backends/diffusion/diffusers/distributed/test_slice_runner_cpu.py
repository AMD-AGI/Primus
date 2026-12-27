###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The slice runner on CPU (see ``slice_worker.py``): a real PP4 x V2 gloo pipeline of the tiny models against ``SliceRunner(rank k)`` with
replayed neighbours, for every virtual rank (k in 0..3, so 0, 1 and 3 are covered), for the interleaved and the ZBV schedule: same
action order, bitwise equal parameter gradients, losses and token-choice statistics."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    slice_worker,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures.torch_caps import (  # noqa: E402
    requires_torch_pipelining,
)

pytestmark = requires_torch_pipelining


@pytest.fixture
def result_dir(tmp_path):
    return str(tmp_path)


def test_wan_pp4_v2_interleaved_slice_replay_equals_the_real_pipeline_on_every_rank(result_dir):
    slice_worker.spawn_case("wan_interleaved", result_dir)


def test_wan_pp4_v2_zbv_slice_replay_equals_the_real_pipeline_on_every_rank(result_dir):
    slice_worker.spawn_case("wan_zbv", result_dir)


def test_wan_pp4_v2_zbv_with_four_micro_batches_slice_replay_equals_the_real_pipeline(result_dir):
    slice_worker.spawn_case("wan_zbv_m4", result_dir)


def test_token_choice_nucleus_pp4_v2_interleaved_slice_replay_equals_the_real_pipeline_on_every_rank(
    result_dir,
):
    slice_worker.spawn_case("nucleus_tc_interleaved", result_dir)


def test_token_choice_nucleus_pp4_v2_zbv_slice_replay_equals_the_real_pipeline_on_every_rank(result_dir):
    slice_worker.spawn_case("nucleus_tc_zbv", result_dir)
