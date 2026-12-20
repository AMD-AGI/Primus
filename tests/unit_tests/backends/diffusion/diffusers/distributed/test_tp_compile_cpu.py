###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``torch.compile`` under tensor parallelism on gloo CPU (fp32): the compiled TP run equals the eager TP run for tiny
Wan, Qwen-Image and Flux (``aot_eager`` and ``inductor``, ``fullgraph: true``), with activation checkpointing and FSDP2
over a data-parallel axis, and compiles each block class once (see ``tp_compile_worker.py``); one case runs the backward on
a fresh thread, as the autograd device thread does on a GPU (one warm-up recompile per block class is accepted there). The refusals that stay
(TP x CP x compile, quantization, keep_ffn_up) are in ``test_tp_options.py``."""

import socket

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.multiprocessing as mp  # noqa: E402

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    tp_compile_worker as w,
)


@pytest.fixture(autouse=True)
def _isolated_inductor_cache(tmp_path, monkeypatch):
    """A spawned worker is a fresh interpreter: it inherits the environment and reads the on-disk inductor cache that the whole pytest session
    shares. In the order of a full run (``distributed/test_kept_qkv.py`` before the TP files) three Wan inductor cases of this file differ from eager in
    the post-step weights by 1.3e-6 where they pass alone, and they pass in that order with the caches off. Each test gets a cache directory
    of its own and no cache reads; ``monkeypatch`` restores the environment."""
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    monkeypatch.setenv("TORCHINDUCTOR_FORCE_DISABLE_CACHES", "1")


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


@pytest.mark.parametrize("model", ["wan", "flux"])
def test_compiled_tp_blocks_with_ac_recompile_at_most_once_when_backward_runs_on_another_thread(model):
    """Backward (and with it the checkpoint recompute) runs on a fresh thread, as the autograd device thread does on a
    GPU. torch 2.16.0a0 (ROCm): inductor leaves ``torch.compiler.config.compile_on_one_rank`` set to a bool on the calling
    thread (``_inductor/pattern_matcher.py:3199`` and ``:3246``), a compiled TP block reads it through a functional collective
    on a ProcessGroup, and dynamo guards on the type of the override; on the autograd thread the override is unset, so the
    guard fails and each block class recompiles once in step 1 (graphs 1 -> 2 for Wan, as on 2 GPUs). Accepted: at most one
    recompile per block class, in step 1, and a flat graph count from step 2 on (``tp_compile_worker.py``)."""
    _spawn(2, model, "inductor", ac=True, bwd_thread=True)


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
