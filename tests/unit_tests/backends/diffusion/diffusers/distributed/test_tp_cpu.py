###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Tensor parallelism on CPU: mesh coordinates, 2- and 4-process gloo equivalence with the single-process run
(loss, gradients, weights, export), TP-peer noise and checkpoint resume (see ``tp_worker.py``)."""

import socket
import tempfile

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.multiprocessing as mp  # noqa: E402

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    tp_worker,
)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _spawn(case, world):
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(tp_worker.run, args=(world, _free_port(), case, d), nprocs=world, join=True)


def test_the_four_dimensional_mesh_puts_tp_peers_on_consecutive_ranks():
    _spawn("mesh", 4)


def test_tp2_loss_gradients_weights_and_export_equal_the_single_process_run():
    _spawn("tp2", 2)


def test_dp2_tp2_loss_gradients_weights_and_export_equal_the_single_process_run():
    _spawn("dp2_tp2", 4)


def test_hsdp2_tp2_loss_gradients_weights_and_export_equal_the_single_process_run():
    _spawn("hsdp2_tp2", 4)


def test_tp4_loss_gradients_weights_and_export_equal_the_single_process_run():
    _spawn("tp4", 4)


def test_tp2_adam_step_two_loss_and_grad_norm_equal_the_single_process_run_lr_1e5_fp32():
    _spawn("adam_fp32", 2)


def test_tp2_bf16_autocast_loss_and_grad_norm_equal_the_single_process_run_lr_1e5():
    _spawn("adam_bf16", 2)


def test_tp2_replicated_gradients_are_averaged_over_the_tp_group_and_sharded_ones_are_not():
    _spawn("tp_grad_sync", 2)


def test_grad_probe_dumps_sharded_and_replicated_gradients_input_gradients_and_group_norms():
    _spawn("grad_probe", 2)


def test_tp_replica_probe_sees_a_diverged_copy_and_the_callback_publishes_it():
    _spawn("replica", 2)


def test_qwen_image_tp2_loss_gradients_weights_and_export_equal_the_single_process_run():
    _spawn("tp2_qwen", 2)


def test_flux_tp2_loss_gradients_weights_and_export_equal_the_single_process_run():
    _spawn("tp2_flux", 2)


def test_tp_peers_draw_the_same_noise_and_data_parallel_ranks_differ():
    _spawn("noise", 4)


def test_tp_checkpoint_resumes_exactly():
    _spawn("resume", 2)


def test_tp_async_checkpoint_resumes_exactly():
    _spawn("resume_async", 2)


def test_hsdp_tp_checkpoint_resumes_exactly():
    _spawn("resume_hsdp", 4)
