###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``sharding: zero1_flat`` with ``all_gather_backend: rccl_sdma`` through the engine on CPU (gloo, 2 spawned processes,
tiny Flux, fake symmetric-memory pool): three training steps of the in-place path are bit-equal to three steps of the
out-of-place path (losses, gradient norms, ``param_buf``, masters), the collectives are the expected ones, and ranks that
start from different weights agree after the build. The numbers are printed by ``flat_sdma_worker.py`` (run with
``-s``)."""

import socket
import tempfile

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.multiprocessing as mp  # noqa: E402

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    flat_sdma_worker,
)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _spawn(case, world=2, arg=None):
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(flat_sdma_worker.run, args=(world, _free_port(), case, d, arg), nprocs=world, join=True)


def test_the_in_place_copy_engine_path_is_bit_equal_to_the_out_of_place_path_over_three_steps():
    _spawn("bitwise", 2)


def test_ranks_that_start_from_different_weights_get_identical_resident_weights_with_the_pool():
    _spawn("initsync", 2)
