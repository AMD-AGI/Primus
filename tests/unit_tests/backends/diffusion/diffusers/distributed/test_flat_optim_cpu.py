###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_parallel.flat_optimizer: overlap | fused`` through the engine on CPU (gloo, 2 spawned processes, tiny
Flux): every mode is bit-equal to the stock path for three steps (masters, both Adam moments, the Adam step and
``param_buf``; with the clip folded and explicit, without a clip, with a dropped step, and with the fake symmetric pool),
the work goes last bucket first with each all-gather launched before the next Adam kernel, two optimizer steps without a
forward between them agree, ``full_grads()`` of the fused mode equals the stock fp32 store, checkpoints load between the modes in every direction, and the refusals fire. ``fused`` runs
with a torch stand-in for Primus-Turbo's ``flat_adamw_``. The numbers are printed by ``flat_optim_worker.py`` (run with
``-s``)."""

import socket
import tempfile

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.multiprocessing as mp  # noqa: E402

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    flat_optim_worker,
)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _spawn(case, world=2, arg=None):
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(flat_optim_worker.run, args=(world, _free_port(), case, d, arg), nprocs=world, join=True)


def test_overlap_and_fused_are_bit_equal_to_the_stock_path_over_three_steps():
    _spawn("compare", 2)


def test_two_optimizer_steps_without_a_forward_between_them_agree_with_stock():
    _spawn("double_step", 2)


def test_full_grads_of_the_fused_arm_equal_the_stock_fp32_store():
    _spawn("full_grads", 2)


def test_a_checkpoint_of_every_mode_loads_into_every_other_mode_and_the_next_step_is_bit_equal():
    _spawn("roundtrip", 2)


def test_the_engine_refuses_the_combinations_flat_optimizer_cannot_take():
    _spawn("refusals", 2)
