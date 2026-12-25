###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""A multi-rank run without the distributed package or the FSDP hook fails fast (gloo, CPU, spawned processes)."""

import socket

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.multiprocessing as mp  # noqa: E402

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    strict_worker,
)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _spawn(mode, world=2):
    mp.spawn(strict_worker.run, args=(world, _free_port(), mode), nprocs=world, join=True)


def test_world_2_with_the_distributed_package_unavailable_fails_in_load_all():
    _spawn("no_distributed")


def test_world_2_model_without_the_fsdp_hook_is_refused():
    _spawn("no_hook")


def test_world_2_with_fsdp_passes_the_assertion():
    _spawn("wrapped")
