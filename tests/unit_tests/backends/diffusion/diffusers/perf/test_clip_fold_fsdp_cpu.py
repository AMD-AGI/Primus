###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``optimizer.impl: auto`` and the folded clip on 2-rank FSDP2 (gloo, CPU, spawned workers): see ``fold_worker.py``."""

import socket
import tempfile
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import torch.multiprocessing as mp  # noqa: E402

from tests.unit_tests.backends.diffusion.diffusers.perf import fold_worker  # noqa: E402


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_auto_and_folded_clip_on_two_fsdp2_ranks():
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(fold_worker.run_rank, args=(2, _free_port(), d), nprocs=2, join=True)
        assert [Path(d, f"rank{r}.txt").read_text() for r in (0, 1)] == ["ok", "ok"]
