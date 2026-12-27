###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``neighbours: traffic`` on CPU (see ``slice_traffic_worker.py``): the slice runner with the real point-to-point traffic of the pipeline
between the two ranks of a gloo pair. A real pipeline's recorded sends and receives (dtype, shape and count per action) against the
slice's, for interleaved, ZBV and 1f1b at pp 4 and 2; the bytes the rank moves; gradients, losses and statistics bitwise equal to
``synthetic``; and a deadlock-free step of every virtual rank for p in {2, 4}, M in {8, 16, 32}, interleaved, ZBV and 1f1b against torch's
lowered action lists."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    slice_traffic_worker as stw,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures.torch_caps import (  # noqa: E402
    requires_torch_pipelining,
)


@pytest.fixture
def result_dir(tmp_path):
    return str(tmp_path)


@requires_torch_pipelining
@pytest.mark.parametrize("case", sorted(stw.CASES))
def test_traffic_neighbours_move_the_real_pipelines_messages_and_carry_no_numerics(case, result_dir):
    stw.spawn_case(case, result_dir)
