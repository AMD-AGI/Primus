###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""``primus_diffusion_flux.fused_single_mlp`` on 2-rank FSDP2 (gloo, CPU, spawned workers): the split ``proj_out_attn`` /
``proj_out_mlp`` parameters shard, train and export. See ``fused_single_mlp_worker.py``."""

import os
import tempfile

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

import torch.multiprocessing as mp  # noqa: E402

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    fused_single_mlp_worker,
)


def _rendezvous_file():
    fd, path = tempfile.mkstemp(prefix="pg_rendezvous_")
    os.close(fd)
    os.unlink(path)  # the store creates it; a stale file of an earlier run would be read as a live store
    return path


def test_the_split_proj_out_shards_trains_and_exports_on_two_fsdp2_ranks():
    init_file = _rendezvous_file()
    try:
        with tempfile.TemporaryDirectory() as result_dir:
            mp.spawn(fused_single_mlp_worker.run, args=(2, init_file, result_dir), nprocs=2, join=True)
    finally:
        if os.path.exists(init_file):
            os.unlink(init_file)
