###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_parallel.sharding`` through the engine on CPU (gloo, 2 spawned processes, fp32): ddp / zero1 /
zero2 / zero3 match the single-process run, DDP accumulation reduces once per step, the zero1 checkpoint resumes
exactly; plus the loop's ``no_sync`` wiring."""

import socket
import tempfile

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.multiprocessing as mp  # noqa: E402

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ddp_worker,
)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _spawn(case, world=2):
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(ddp_worker.run, args=(world, _free_port(), case, d), nprocs=world, join=True)


def test_ddp_zero1_zero2_zero3_losses_and_weights_equal_the_single_process_run():
    _spawn("equivalence")


def test_ddp_accumulation_all_reduces_once_per_step_and_equals_the_larger_batch():
    _spawn("accumulation")


def test_zero1_checkpoint_resumes_exactly_and_refuses_an_async_save():
    _spawn("zero1_resume")


def test_ddp_with_activation_checkpointing_and_skip_last_blocks_equals_the_single_process_run():
    _spawn("ddp_ac_skip")


# ------------------------------------------------------------------ the loop's no_sync wiring (one process)
def test_the_loop_skips_the_sync_on_all_but_the_last_micro_batch():
    import contextlib

    from tests.unit_tests.backends.diffusion.diffusers.resilience.helpers import (
        build_engine,
        build_loop,
    )

    engine = build_engine()
    log = []
    real = engine.forward_backward_batch

    @contextlib.contextmanager
    def no_sync():
        log.append("enter")
        yield
        log.append("exit")

    def fwd(*a, **k):
        log.append("fb")
        return real(*a, **k)

    engine.no_sync = no_sync
    engine.forward_backward_batch = fwd
    build_loop(2, engine=engine, grad_accum=3).run(resume=False)
    one_step = ["enter", "fb", "exit", "enter", "fb", "exit", "fb"]
    assert log == one_step * 2


def test_an_engine_without_ddp_has_a_no_op_no_sync():
    from tests.unit_tests.backends.diffusion.diffusers.resilience.helpers import (
        build_engine,
    )

    engine = build_engine()
    assert not engine._is_ddp() and not engine._is_zero1()
    with engine.no_sync():
        pass
