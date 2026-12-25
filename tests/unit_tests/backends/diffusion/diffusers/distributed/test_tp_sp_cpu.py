###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Opt-in sequence parallelism under TP (``parallelism.tp_sequence_parallel``) on gloo CPU, fp32, tiny Wan: the model
equals the single-process model (output, loss, every gradient), the blocks really hold ``S / tp`` tokens, the engine run
equals the same TP run without it (eager, compiled, with activation checkpointing, over FSDP2 and a data-parallel axis,
with the TP replica check) and equals the single-process engine run. See ``tp_wan_heads_worker.py`` (model level),
``tp_sp_worker.py`` (engine level, compile) and ``tp_worker.py`` (the single-process equivalence). The key and every refusal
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


@pytest.fixture(autouse=True)
def _isolated_inductor_cache(tmp_path, monkeypatch):
    """A spawned worker is a fresh interpreter: it inherits the environment and reads the on-disk inductor cache that the whole pytest session
    shares. In the order of a full run (``distributed/test_kept_qkv.py`` before the TP files) three inductor cases of this file differ from eager in
    the post-step weights by 1.3e-6 where they pass alone, and they pass in that order with the caches off. Each test gets a cache directory
    of its own and no cache reads; ``monkeypatch`` restores the environment."""
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    monkeypatch.setenv("TORCHINDUCTOR_FORCE_DISABLE_CACHES", "1")


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _heads(case, world, tpd):
    mp.spawn(heads.run, args=(world, _free_port(), case, tpd), nprocs=world, join=True)


def _engine(world, backend=None, ac=False, tp_degree=2, bwd_thread=False):
    mp.spawn(
        tp_sp_worker.run,
        args=(world, _free_port(), backend, ac, tp_degree, bwd_thread),
        nprocs=world,
        join=True,
    )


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


# ------------------------------------------------------------------ engine level (FSDP2, AC, compile)
def test_sequence_parallel_run_equals_the_run_without_it_tp2():
    """World 2: loss and gradient norm of three steps, step-0 gradients and the weights; the blocks hold half the tokens."""
    _engine(2)


def test_sequence_parallel_run_equals_the_run_without_it_with_activation_checkpointing():
    _engine(2, ac=True)


def test_sequence_parallel_run_equals_the_run_without_it_over_fsdp2_dp2_x_tp2_with_activation_checkpointing():
    _engine(4, ac=True)


def test_sequence_parallel_run_equals_the_run_without_it_tp4():
    _engine(4, tp_degree=4)


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_compiled_sequence_parallel_blocks_equal_eager_one_graph_no_break_no_recompile(backend):
    _engine(2, backend=backend)


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_compiled_sequence_parallel_blocks_equal_eager_with_activation_checkpointing(backend):
    """The backward runs on the calling thread: one graph per block class, no recompile, also with inductor."""
    _engine(2, backend=backend, ac=True)


def test_compiled_sequence_parallel_blocks_with_ac_recompile_at_most_once_when_backward_runs_on_another_thread():
    """The twin of ``test_tp_compile_cpu``'s case of the same name, with sequence parallelism: inductor, activation
    checkpointing, the backward (and the checkpoint recompute) on a fresh thread, as the autograd device thread does on a GPU.
    The block class recompiles once in step 1 (graphs 1 -> 2, the accepted recompile of ``tp_compile_worker.py``) and the
    graph count is flat from step 2 on; the compiled run equals the eager one."""
    _engine(2, backend="inductor", ac=True, bwd_thread=True)


def test_compiled_sequence_parallel_blocks_equal_eager_over_fsdp2_dp2_x_tp2_with_activation_checkpointing():
    _engine(4, backend="aot_eager", ac=True)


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
