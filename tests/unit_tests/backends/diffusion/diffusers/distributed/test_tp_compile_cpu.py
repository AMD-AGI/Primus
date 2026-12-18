###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``torch.compile`` under tensor parallelism on gloo CPU (fp32): the compiled TP run equals the eager TP run for tiny
Wan, Qwen-Image and Flux (``aot_eager`` and ``inductor``, ``fullgraph: true``), with activation checkpointing and FSDP2
over a data-parallel axis, and compiles each block class once (see ``tp_compile_worker.py``); one case runs the backward on
a fresh thread, as the autograd device thread does on a GPU (known torch recompile there, marked xfail). The refusals that stay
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


def _spawn(world, model, backend, ac=False, tp_degree=2, bwd_thread=False):
    mp.spawn(
        w.run, args=(world, _free_port(), model, backend, ac, tp_degree, bwd_thread), nprocs=world, join=True
    )


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("model", ["wan", "qwen", "flux"])
def test_compiled_tp_blocks_equal_eager_tp_blocks(model, backend):
    """tp 2, FSDP2 over the size-1 data-parallel axis: loss, gradient norm, step-0 gradients and the weights after
    three steps; one graph per block class, no graph break, no recompile."""
    _spawn(2, model, backend)


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("model", ["wan", "flux"])
def test_compiled_tp_blocks_equal_eager_with_activation_checkpointing(model, backend):
    """The compile hook looks through the checkpoint wrapper (and Flux swaps its single blocks before wrapping)."""
    _spawn(2, model, backend, ac=True)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "torch 2.16a: inductor leaves torch.compiler.config.compile_on_one_rank set in the calling thread's contextvars "
        "context, and a compiled block that runs a functional collective on a ProcessGroup (every DTensor TP block) "
        "guards on that override's type. The activation-checkpoint recompute runs on the autograd device thread, whose "
        "context is empty, so the guard fails there: one recompile per block class in step 1 (graphs 1 -> 2). Remove the "
        "marker when torch or the compile hook no longer recompiles."
    ),
)
def test_compiled_tp_blocks_with_ac_do_not_recompile_when_backward_runs_on_another_thread():
    """Backward (and with it the checkpoint recompute) runs on a fresh thread, as the autograd device thread does on a
    GPU: the dynamo graph count must stay one per block class. The smoke run on 2 GPUs (tiny Wan, tp 2, inductor, AC)
    went 1 -> 2 with the same guard failure."""
    _spawn(2, "wan", "inductor", ac=True, bwd_thread=True)


def test_compiled_blocks_with_ac_do_not_recompile_without_tp_when_backward_runs_on_another_thread():
    """Control of the test above: the same run at tp 1 (data parallel 2, FSDP2 collectives outside the blocks) does not
    recompile, so the recompile comes from the collective inside a TP block and not from compile x activation checkpointing.
    """
    _spawn(2, "wan", "inductor", ac=True, tp_degree=1, bwd_thread=True)


@pytest.mark.parametrize("model", ["wan", "flux"])
def test_compiled_tp_blocks_equal_eager_with_data_parallel_fsdp2(model):
    """dp_shard 2 x tp 2: FSDP2 gathers 2-D DTensor parameters around the compiled blocks (Flux also carries the packed
    single-block partial gradient through the FSDP2 reduce-scatter)."""
    _spawn(4, model, "aot_eager", ac=True)
