###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The A6W4 -> FP8 forward switch with the pre-quantized FSDP2 gather (gloo, CPU, spawned ranks; Primus-Turbo's packers, gathered weight, amax helper
and gather reset faked, the schedule and the shard weights real): the gathered weight is the A6W4 one before the switch step and the FP8 one from it
on, its scale is the current global abs-max of the weight, and the masters train to the single-process reference through the flip, a resume at or
after the switch step, and a rollback below it. Run with both reshard modes and on a 2 x 2 HSDP mesh, with the K-major FP8 gather (a torch with FSDP2's
``AllGatherInput`` records and its all-gather output function: skipped on a torch without them) and the rank-major one (flat bf16 payloads, torch's own
copy-out, the weight regroups its column slabs: runs on every torch). The worker has the checks."""

import socket

import pytest

torch = pytest.importorskip("torch")

import torch.multiprocessing as mp  # noqa: E402

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    mx6_prequant_switch_worker,
)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(autouse=True)
def _extension_state():
    from torch.distributed.fsdp._fully_shard._fsdp_param import FSDPParam

    if not hasattr(FSDPParam, "_init_extensions"):
        pytest.skip(
            "this torch's FSDPParam has no extension state to rebuild (the fake gather reset needs it)"
        )


def _needs(layout):
    """The K-major gather needs the records and the output function of FSDP2 (the fake copy-out installs on it); the rank-major one needs neither."""
    if layout == "rank_major":
        return
    from primus.backends.diffusion.diffusers.distributed import (
        mx6_prequant_shard as shard_mod,
    )

    if shard_mod.AllGatherInput is None:
        pytest.skip("this torch has no FSDP2 AllGatherInput records")
    try:
        from torch.distributed.fsdp._fully_shard._fsdp_collectives import (  # noqa: F401
            _default_all_gather_output_fn,
        )
    except ImportError:
        pytest.skip("this torch has no FSDP2 all-gather output function")


LAYOUT = pytest.mark.parametrize("layout", ["k_major", "rank_major"])


def _spawn(scenario, reshard, layout, hsdp=False):
    _needs(layout)
    world = 4 if hsdp else 2
    mp.spawn(
        mx6_prequant_switch_worker.run,
        args=(world, _free_port(), reshard, hsdp, scenario, layout),
        nprocs=world,
        join=True,
    )


@LAYOUT
@pytest.mark.parametrize("hsdp", [False, True], ids=["fsdp2", "hsdp"])
@pytest.mark.parametrize("reshard", [True, False], ids=["reshard_after_forward", "no_reshard"])
def test_the_gather_flips_to_fp8_at_the_switch_step_and_trains_to_the_reference(reshard, hsdp, layout):
    """Steps 0 .. 2 gather A6W4 payloads, steps 3 .. 5 FP8 ones scaled by each step's global abs-max; the masters equal the reference that
    quantizes the forward weight the same way; K-major: every gather went through the copy-out; the FP8 weight is built once and refilled in place; an
    evaluation pass after the last optimizer step refreshes the amax; the end of the run restores the A6W4 gather.
    """
    _spawn("train", reshard, layout, hsdp)


@LAYOUT
@pytest.mark.parametrize("scenario", ["resume_at_switch", "resume_after_switch"])
@pytest.mark.parametrize("reshard", [True, False], ids=["reshard_after_forward", "no_reshard"])
def test_a_resume_at_or_after_the_switch_step_gathers_fp8_from_the_first_step(reshard, scenario, layout):
    _spawn(scenario, reshard, layout)


@LAYOUT
@pytest.mark.parametrize("reshard", [True, False], ids=["reshard_after_forward", "no_reshard"])
def test_a_rollback_below_the_switch_step_gathers_a6w4_again_and_flips_again(reshard, layout):
    _spawn("rollback", reshard, layout)


@LAYOUT
@pytest.mark.parametrize("reshard", [True, False], ids=["reshard_after_forward", "no_reshard"])
def test_a_refill_that_keeps_the_old_scale_is_caught(reshard, layout):
    """The control of the reference comparison: a gathered weight whose refill leaves ``scale_inv`` alone (FSDP2 re-uses the unsharded parameter
    from the second FP8 gather on, so its post-all-gather hook is called with ``out=``) trains to other masters, and the worker sees it.
    """
    _spawn("no_refill", reshard, layout)
