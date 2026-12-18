###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``torch.compile`` under tensor parallelism on gloo CPU (fp32): the compiled TP run equals the eager TP run for tiny
Wan, Qwen-Image and Flux (``aot_eager`` and ``inductor``, ``fullgraph: true``), with activation checkpointing and FSDP2
over a data-parallel axis, and compiles each block class once (see ``tp_compile_worker.py``). The refusals that stay
(TP x CP x compile, quantization, keep_ffn_up) are in ``test_tp_options.py``."""

import socket

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.multiprocessing as mp  # noqa: E402

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    tp_compile_worker as w,
)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _spawn(world, model, backend, ac=False, tp_degree=2):
    mp.spawn(w.run, args=(world, _free_port(), model, backend, ac, tp_degree), nprocs=world, join=True)


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("model", ["wan", "qwen", "flux"])
def test_compiled_tp_blocks_equal_eager_tp_blocks(model, backend):
    """tp 2, FSDP2 over the size-1 data-parallel axis: loss, gradient norm, step-0 gradients and the weights after
    three steps; one graph per block class, no graph break, no recompile."""
    _spawn(2, model, backend)


@pytest.mark.parametrize("model", ["wan", "flux"])
def test_compiled_tp_blocks_equal_eager_with_activation_checkpointing(model):
    """The compile hook looks through the checkpoint wrapper (and Flux swaps its single blocks before wrapping)."""
    _spawn(2, model, "aot_eager", ac=True)


@pytest.mark.parametrize("model", ["wan", "flux"])
def test_compiled_tp_blocks_equal_eager_with_data_parallel_fsdp2(model):
    """dp_shard 2 x tp 2: FSDP2 gathers 2-D DTensor parameters around the compiled blocks (Flux also carries the packed
    single-block partial gradient through the FSDP2 reduce-scatter)."""
    _spawn(4, model, "aot_eager", ac=True)
