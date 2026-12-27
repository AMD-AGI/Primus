###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``optimizer.impl: local_shard`` on real FSDP2 sharded tensors (gloo, CPU, 2 spawned ranks): bitwise equal to
``torch.optim.AdamW(fused=True)`` (DTensor dispatch) and to the native ``LocalShardAdamW`` over 5 steps, with uneven and
empty shards, with and without gradient clipping."""

import socket
import tempfile
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import torch.multiprocessing as mp  # noqa: E402

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    local_adamw_worker,
)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_local_shard_equals_fused_adamw_on_sharded_tensors():
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(local_adamw_worker.run, args=(2, _free_port(), d), nprocs=2, join=True)
        for rank in (0, 1):
            checked = Path(d, f"rank{rank}.txt").read_text().split(";")
            assert "torch-fused clip=None" in checked and "torch-fused clip=local" in checked
            # the native variant runs when its package imports (it does in the CI image); say so if it was skipped
            if len(checked) == 2:
                pytest.skip("native LocalShardAdamW not importable: only the torch-fused reference ran")
