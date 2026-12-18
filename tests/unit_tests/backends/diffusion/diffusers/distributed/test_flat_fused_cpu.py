###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_parallel.flat_fused_wgrad`` through the engine on CPU (gloo, 2 spawned processes, a tiny 256-aligned Flux
with the MXFP6 recipe, and a fake Primus-Turbo that has the ``main_grad`` ops with Turbo's schemas): the buckets, the
reduce-scatter outputs, the masters and the weights are bit-equal with the key on and off, the backward makes one copy into the
buffer less per fused weight and no clone of it, a skipped store raises before the reduce-scatter, ``no_sync`` is refused, and
per-block compile has no graph break, the same compiled graphs and no recompile. The numbers are printed by
``fused_worker.py`` (run with ``-s``). The real ops run on a GPU , not here."""

import shutil
import socket
import tempfile

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.multiprocessing as mp  # noqa: E402

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    fused_worker,
)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _spawn(case, world=2, arg=None):
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(fused_worker.run, args=(world, _free_port(), case, d, arg), nprocs=world, join=True)


def test_the_fused_weight_gradients_leave_the_buckets_the_masters_and_the_weights_bit_equal_and_cost_no_copy():
    _spawn("grads", 2)


def test_the_fused_weights_are_never_held_for_the_batched_copy_in_and_the_buckets_stay_bit_equal():
    _spawn("grads", 2, "small")


def test_a_store_that_does_not_happen_raises_before_the_reduce_scatter_of_its_bucket():
    _spawn("mutation", 2)


def test_gradient_accumulation_is_refused_with_the_key_on():
    _spawn("accumulation", 2)


def test_per_block_compile_with_the_key_on_has_no_graph_break_and_the_same_graphs_and_gradients():
    _spawn("compile", 2, "eager")


def test_a_compile_backend_without_the_reinplace_pass_is_caught_by_the_validation():
    _spawn("aot_caught", 2, "aot_eager")


NO_CXX = shutil.which("g++") is None and shutil.which("c++") is None


@pytest.mark.skipif(NO_CXX, reason="inductor on CPU needs a C++ compiler")
def test_per_block_compile_with_the_key_on_under_inductor_has_no_graph_break_and_the_same_graphs():
    _spawn("compile", 2, "inductor")
