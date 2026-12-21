###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Flux fused projections and Turbo ops under FSDP2 on CPU (2 gloo ranks, spawned processes; a fake Primus-Turbo).

The checkpoint of a fused model has the fused parameter layout, so a save / resume, a fused <-> unfused load and the weight
export are checked on a sharded model (``flux_fused_fsdp_worker.py``). The default precision (FP32 master weights under BF16
autocast, the operand cast of the fused forwards) is checked on a sharded model too (``flux_fused_fsdp_autocast_worker.py``)."""

import socket
import tempfile

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("diffusers")
pytest.importorskip("peft")

import torch.multiprocessing as mp  # noqa: E402

from tests.unit_tests.backends.diffusion.diffusers.models.flux import (  # noqa: E402
    flux_fused_fsdp_autocast_worker,
    flux_fused_fsdp_worker,
)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_fused_flux_checkpoint_resume_refusals_and_export_under_fsdp2():
    with tempfile.TemporaryDirectory() as root:
        mp.spawn(flux_fused_fsdp_worker.run, args=(2, _free_port(), root), nprocs=2, join=True)


def test_fp32_master_weights_under_autocast_reach_their_gradients_under_fsdp2():
    """The trainer's default precision on a sharded model: FP32 masters under BF16 autocast, the strict fake Turbo (BF16
    operands only). With FSDP2 gathering FP32 the fused forwards cast the weights at the op boundary, with ``bf16_all_gather:
    blocks`` the BF16 weights pass through; in both the ops run, every master has an FP32 gradient that matches the unfused
    model's, and the cast weights have a non-zero one (``flux_fused_fsdp_autocast_worker.py``)."""
    mp.spawn(flux_fused_fsdp_autocast_worker.run, args=(2, _free_port()), nprocs=2, join=True)
