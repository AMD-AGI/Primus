###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_flux.fused_linear1`` on ``sharding: zero1_flat`` through the engine on CPU (gloo, 2 and 4 spawned processes, a
tiny 256-aligned Flux with the MXFP6 recipe, ``mxfp6_prequant_gather`` (the fake plane ops) and a fake Primus-Turbo with
``linear_act_fp6`` and the ``main_grad`` ops): each single block's ``linear1`` is one pre-quantized weight with range-closed cuts, the
key on agrees with the key off within the rounding of one accumulation and every row block of every ``linear1`` gets a gradient, one
store per ``linear1`` (its whole view) is claimed and bit-equal to the copy-in path, a skipped store into it raises. The numbers are
printed by ``flat_fused_linear1_worker.py`` (run with ``-s``). The real ops run on a GPU, not here."""

import socket
import tempfile

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.multiprocessing as mp  # noqa: E402

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    flat_fused_linear1_worker,
)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _spawn(case, world=2, arg=None):
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(
            flat_fused_linear1_worker.run, args=(world, _free_port(), case, d, arg), nprocs=world, join=True
        )


@pytest.mark.parametrize("world", [2, 4])
def test_every_linear1_is_one_prequantized_weight_with_range_closed_cuts_and_no_pair_member_is_left(world):
    _spawn("pqlayout", world)


@pytest.mark.parametrize("world", [2, 4])
def test_the_key_on_agrees_with_the_key_off_and_every_row_block_of_linear1_gets_a_gradient(world):
    _spawn("pqgrads", world)


@pytest.mark.parametrize("world", [2, 4])
def test_one_store_per_linear1_is_bit_equal_to_the_copy_in_path_planes_included(world):
    _spawn("pqwgrad", world)


def test_a_skipped_store_into_linear1s_main_grad_raises_before_the_reduce_scatter():
    _spawn("pqmutation", 2)
