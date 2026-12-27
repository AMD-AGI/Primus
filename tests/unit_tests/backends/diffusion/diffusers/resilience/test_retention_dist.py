###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Retention with two ranks (FSDP2, gloo, spawned): async saves, a crash and restart, the FSDP dtype export."""

import socket
import tempfile

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("peft")

import torch.multiprocessing as mp  # noqa: E402

from primus.backends.diffusion.diffusers.resilience.restart import (  # noqa: E402
    quarantine_partial,
)
from tests.unit_tests.backends.diffusion.diffusers.resilience import (  # noqa: E402
    retention_worker as w,
)


def _spawn(out, mode, steps):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(w.run, args=(2, port, out, mode, steps), nprocs=2, join=True)


def test_two_ranks_async_saves_with_keep_last_n_do_not_hang_or_lose_the_latest():
    with tempfile.TemporaryDirectory() as out:
        _spawn(out, "retain", 5)


def test_two_ranks_crash_then_restart_keeps_the_latest_complete_and_resumes():
    with tempfile.TemporaryDirectory() as out:
        _spawn(out, "crash", 8)
        quarantine_partial(out)  # what the restart wrapper does before relaunching
        import os

        left = sorted(n for n in os.listdir(out) if n.startswith("step_"))
        assert any(n.endswith(".partial") for n in left) and any("." not in n for n in left), left
        _spawn(out, "resume", 8)


def test_fsdp_save_pretrained_casts_dtype_in_place():
    with tempfile.TemporaryDirectory() as out:
        _spawn(out, "dtype", 0)
