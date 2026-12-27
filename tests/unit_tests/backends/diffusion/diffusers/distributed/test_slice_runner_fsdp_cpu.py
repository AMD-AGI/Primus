###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The slice runner with FSDP2 stages on CPU (see ``slice_fsdp_worker.py``): a real pipeline of gloo ranks, every stage an FSDP2 root over
a shard group of 2, against ``SliceRunner(rank k)`` with replayed neighbours, for torch's ``1f1b`` (also against the engine's own
pipeline), interleaved and V schedules: bitwise equal gradient shards, losses, token-choice statistics and the same action list
(``UNSHARD`` / ``RESHARD`` / ``REDUCE_GRAD`` / ``WAIT_REDUCE_GRAD`` included), with ``reshard_after_forward`` true and false."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    slice_fsdp_worker,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures.torch_caps import (  # noqa: E402
    requires_torch_pipelining,
)

pytestmark = requires_torch_pipelining


@pytest.fixture
def result_dir(tmp_path):
    return str(tmp_path)


@pytest.mark.parametrize("reshard", [True, False], ids=["reshard_after_forward", "keep_gathered"])
@pytest.mark.parametrize("case", sorted(slice_fsdp_worker.CASES))
def test_fsdp2_slice_replay_equals_the_real_fsdp2_pipeline(case, reshard, result_dir):
    slice_fsdp_worker.spawn_case(case, reshard, result_dir)
