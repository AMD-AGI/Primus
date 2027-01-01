###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""TP composition on CPU (gloo, fp32): DCP checkpoint resharding across tp sizes, export equality with the non-TP
model, HSDP x TP checks on the head-sharded Wan (see ``tp_compose_worker.py``)."""

import socket
import tempfile

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.multiprocessing as mp  # noqa: E402

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    tp_compose_worker as w,
)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _spawn(case, world, d):
    mp.spawn(w.run, args=(world, _free_port(), case, d), nprocs=world, join=True)


@pytest.mark.parametrize("load_world", [1, 4])
def test_a_tp2_dcp_checkpoint_loads_at_tp1_and_tp4_with_identical_weights_and_continues_the_same_run(
    load_world,
):
    with tempfile.TemporaryDirectory() as d:
        _spawn("ckpt_save", 2, d)
        _spawn("ckpt_load", load_world, d)


@pytest.mark.parametrize("case,world", [("export_tp2", 2), ("export_tp4", 4)])
def test_the_export_of_a_tp_model_equals_the_non_tp_export_at_init_and_after_training(case, world):
    with tempfile.TemporaryDirectory() as d:
        _spawn(case, world, d)


def test_hsdp_x_tp2_replicated_gradients_agree_before_the_sync_and_the_probes_match_the_single_process_run():
    with tempfile.TemporaryDirectory() as d:
        _spawn("hsdp_probe", 4, d)
