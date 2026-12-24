###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""``primus_diffusion_flux.fused_linear1`` on 2 ranks (gloo, CPU, spawned workers), under FSDP2 and under DDP: the one
``linear1`` parameter per single block shards (or replicates), trains like the unfused model and exports the stock names. See
``fused_linear1_worker.py``."""

import os
import tempfile

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

import torch.multiprocessing as mp  # noqa: E402

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    fused_linear1_worker,
)


def _rendezvous_file():
    fd, path = tempfile.mkstemp(prefix="pg_rendezvous_")
    os.close(fd)
    os.unlink(path)  # the store creates it; a stale file of an earlier run would be read as a live store
    return path


@pytest.mark.parametrize("sharding", ["zero3", "ddp"])
def test_the_one_linear1_parameter_trains_like_the_unfused_model_on_two_ranks(sharding):
    init_file = _rendezvous_file()
    try:
        with tempfile.TemporaryDirectory() as result_dir:
            mp.spawn(fused_linear1_worker.run, args=(2, init_file, result_dir, sharding), nprocs=2, join=True)
    finally:
        if os.path.exists(init_file):
            os.unlink(init_file)
