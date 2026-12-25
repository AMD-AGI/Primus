###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Resume across a topology change: an FSDP2 checkpoint written by N ranks loads on M ranks (gloo, spawned)."""

import socket
import tempfile

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("peft")

import torch.multiprocessing as mp  # noqa: E402

from tests.unit_tests.backends.diffusion.diffusers.resilience import (  # noqa: E402
    topology_worker as w,
)


def _spawn(world, out, mode, steps=w.SAVE_STEPS):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(w.run, args=(world, port, out, mode, steps), nprocs=world, join=True)


@pytest.mark.parametrize("before, after", [(2, 4), (4, 2)])
def test_fsdp_checkpoint_resumes_exactly_on_another_world_size(before, after):
    with tempfile.TemporaryDirectory() as out:
        _spawn(before, out, "save")
        _spawn(after, out, "load")


def test_training_continues_after_resuming_on_more_ranks():
    with tempfile.TemporaryDirectory() as out:
        _spawn(2, out, "save")
        _spawn(4, out, "continue", steps=5)
