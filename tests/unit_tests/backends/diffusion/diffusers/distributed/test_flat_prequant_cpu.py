###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The flat pre-quantized weight gather on CPU (gloo, 2 spawned processes, the fake plane ops of
``fixtures/fake_flat_planes.py``): the owner pack and the plane gathers reproduce the pack of the full weight and train
bit-equal to the bf16-gather path, the first step and the no-hook paths wait for the gathers, and the export reads the weights
from the masters. The numbers are printed by ``flat_prequant_worker.py`` (run with ``-s``)."""

import socket
import tempfile

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.multiprocessing as mp  # noqa: E402

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    flat_prequant_worker,
)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _spawn(case, world=2, arg=None):
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(flat_prequant_worker.run, args=(world, _free_port(), case, d, arg), nprocs=world, join=True)


@pytest.mark.parametrize(
    "max_runs", [None, 1]
)  # the three blocks merged into one group (the search) and one group each
def test_owner_pack_and_plane_gathers_reproduce_the_full_weight_pack_and_train_bit_equal(max_runs):
    _spawn("bitwise", 2, max_runs)


def test_the_first_step_and_the_no_hook_paths_wait_for_the_gathers():
    _spawn("waits", 2)


def test_the_export_reads_the_weights_from_the_masters():
    _spawn("export", 2)


def test_the_planes_come_from_the_symmetric_pool_and_gather_on_the_twin_group():
    _spawn("sdma", 2)


@pytest.mark.parametrize("max_runs", [None, 1])
def test_the_a6w4_owner_pack_and_plane_gathers_reproduce_the_full_weight_pack_and_train_bit_equal(max_runs):
    """The A6W4 forward (kind A6W4, format a6w4h16, four planes): bit-equal to the key-off run and to the pack of the full weight, and
    every pre-quantized weight's gradient arrives in its bucket, finite and not zero, on every step."""
    _spawn("a6w4", 2, max_runs)
