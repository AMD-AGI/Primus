###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_parallel.sharding: zero1_flat`` through the engine on CPU (gloo, 2 and 4 spawned processes, tiny
Flux): fp32 masters equal a single-process AdamW on the same gradients, gradients equal the FSDP2 path within bf16
reduce-order noise, accumulation reduces once per bucket, a checkpoint resumes exactly, per-block compile has no graph
break and no recompile (every forward still reads the weights after their all-gather, every bucket is complete when it
is reduced, the masters are an AdamW step of the engine's gradients; the compiled losses equal the eager ones for the
dynamo-only backend and agree within a rounding bound for AOTAutograd), the small gradients held and copied in one batch
per bucket (``flat_small_grad_bytes``) leave the buckets, the masters and the weights bit-equal, the build makes the resident weights identical
on every rank, ``final/`` and the export wait for the last gathers. The numbers are printed by ``flat_worker.py`` (run
with ``-s``)."""

import shutil
import socket
import tempfile

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.multiprocessing as mp  # noqa: E402

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    flat_worker,
)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _spawn(case, world=2, arg=None):
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(flat_worker.run, args=(world, _free_port(), case, d, arg), nprocs=world, join=True)


@pytest.mark.parametrize("world", [2, 4])
def test_fp32_masters_equal_a_single_process_adamw_on_the_same_gradients(world):
    _spawn("masters", world)


@pytest.mark.parametrize("world", [2, 4])
def test_gradients_equal_the_zero3_path_within_bf16_reduce_order_noise(world):
    _spawn("grads", world)


def test_accumulation_reduce_scatters_once_per_bucket_and_matches_the_larger_batch():
    _spawn("accumulation", 2)


@pytest.mark.parametrize("world", [2, 4])
def test_checkpoint_round_trip_resumes_exactly_and_a_layout_mismatch_is_refused(world):
    _spawn("resume", world)


def test_every_checkpoint_writer_of_a_flat_save_passes_overwrite():
    _spawn("overwrite", 2)


def test_the_async_flat_save_stages_with_the_stager_torch_builds_for_a_save_without_a_writer():
    _spawn("stager", 2)


def test_small_gradients_copied_in_one_batch_per_bucket_leave_the_buckets_the_masters_and_the_weights_bit_equal():
    _spawn("smallgrad", 2)


def test_ranks_that_start_from_different_weights_get_identical_resident_weights_at_build():
    _spawn("initsync", 2)


def test_final_and_the_export_wait_for_the_last_gathers_and_write_the_bf16_weights():
    _spawn("export", 2)


def test_per_block_compile_under_the_hooks_has_no_graph_break_and_no_recompile_aot_eager():
    _spawn("compile", 2, "aot_eager")


def test_per_block_compile_with_the_dynamo_only_backend_is_bit_equal_to_the_uncompiled_run():
    _spawn("compile", 2, "eager")


NO_CXX = shutil.which("g++") is None and shutil.which("c++") is None


@pytest.mark.skipif(NO_CXX, reason="inductor on CPU needs a C++ compiler")
def test_per_block_compile_under_the_hooks_has_no_graph_break_and_no_recompile_inductor():
    _spawn("compile", 2, "inductor")
