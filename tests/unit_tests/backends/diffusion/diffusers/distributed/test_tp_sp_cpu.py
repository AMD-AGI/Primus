###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Opt-in sequence parallelism under TP (``parallelism.tp_sequence_parallel``) on gloo CPU, fp32, tiny Wan: the model
equals the single-process model (output, loss, every gradient), the blocks really hold ``S / tp`` tokens, the engine run
equals the same TP run without it (with activation checkpointing, over FSDP2 and a data-parallel axis, with the TP replica
check) and equals the single-process engine run. See ``tp_wan_heads_worker.py`` (model level), ``tp_sp_worker.py`` (engine
level) and ``tp_worker.py`` (the single-process equivalence). The key and every refusal
are in ``test_tp_sp_options.py``."""

import socket
import tempfile

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.multiprocessing as mp  # noqa: E402

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    tp_sp_worker,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    tp_wan_heads_worker as heads,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    tp_worker,
)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _heads(case, world, tpd):
    mp.spawn(heads.run, args=(world, _free_port(), case, tpd), nprocs=world, join=True)


def _engine(world, ac=False, tp_degree=2):
    mp.spawn(tp_sp_worker.run, args=(world, _free_port(), ac, tp_degree), nprocs=world, join=True)


def _single_process(case, world):
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(tp_worker.run, args=(world, _free_port(), case, d), nprocs=world, join=True)


# ------------------------------------------------------------------ model level (no FSDP)
@pytest.mark.parametrize("world,tpd", [(2, 2), (4, 4)])
def test_sequence_parallel_wan_equals_the_single_process_model_and_shards_the_blocks(world, tpd):
    """Output, loss and every gradient (after the replicated-gradient sync) equal the single-process model; the blocks
    hold S / tp tokens, the attention and the head S; one all-gather and one reduce-scatter per TP region."""
    _heads("equiv_sp", world, tpd)


def test_sequence_parallel_i2v_wan_equals_the_single_process_model():
    _heads("equiv_sp_i2v", 2, 2)


def test_sequence_parallel_refuses_per_token_timesteps_and_an_indivisible_token_count():
    _heads("sp_refusals", 4, 4)


# ------------------------------------------------------------------ engine level (FSDP2, AC)
def test_sequence_parallel_run_equals_the_run_without_it_tp2():
    """World 2: loss and gradient norm of three steps, step-0 gradients and the weights; the blocks hold half the tokens."""
    _engine(2)


def test_sequence_parallel_run_equals_the_run_without_it_with_activation_checkpointing():
    _engine(2, ac=True)


def test_sequence_parallel_run_equals_the_run_without_it_over_fsdp2_dp2_x_tp2_with_activation_checkpointing():
    _engine(4, ac=True)


def test_sequence_parallel_run_equals_the_run_without_it_tp4():
    _engine(4, tp_degree=4)


# ------------------------------------------------------------------ against the single-process engine run
@pytest.mark.parametrize(
    "case,world",
    [("tp2_sp", 2), ("dp2_tp2_sp", 4), ("hsdp2_tp2_sp", 4), ("tp4_sp", 4)],
    ids=["tp2", "dp2_tp2", "hsdp2_tp2", "tp4"],
)
def test_sequence_parallel_equals_the_single_process_run(case, world):
    """Loss, gradients of step 0, weights and export of ten engine steps; ``hsdp2_tp2`` is dp_replicate 2 x tp 2 (the
    TP parameters on a 3-D mesh)."""
    _single_process(case, world)
