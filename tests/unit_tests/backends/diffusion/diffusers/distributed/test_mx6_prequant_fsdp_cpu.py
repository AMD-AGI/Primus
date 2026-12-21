###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""FSDP2 with pre-quantized MXFP6 weights (gloo, CPU, 2 spawned ranks; Turbo's packers faked): the unsharded parameter is the
gathered weight, the fp32 master shards train to the single-process result, and the free / re-allocation of the gathered
buffers across a reshard works (``reshard_after_forward`` true refills them for the backward). Run with each weight
packing on its own and with the weights of a unit packed together (one packer call per all-gather of the unit)."""

import socket

import pytest

torch = pytest.importorskip("torch")

import torch.multiprocessing as mp  # noqa: E402

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    mx6_prequant_worker,
)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize("grouped", [False, True], ids=["per_weight", "per_unit"])
@pytest.mark.parametrize("reshard", [True, False], ids=["reshard_after_forward", "no_reshard"])
def test_prequantized_shards_train_to_the_single_process_result(reshard, grouped):
    mp.spawn(mx6_prequant_worker.run, args=(2, _free_port(), reshard, grouped), nprocs=2, join=True)


@pytest.mark.parametrize("a6w4", ["k_major", "rank_major"])
@pytest.mark.parametrize("reshard", [True, False], ids=["reshard_after_forward", "no_reshard"])
def test_a6w4_prequantized_shards_train_to_the_single_process_result(reshard, a6w4):
    """The A6W4 gather: four payloads, the dgrad slabs gathered K-major by FSDP2's ``AllGatherInput(dim=1)`` copy-out or
    rank-major and regrouped by the weight (a torch without the records). The fake weight checks the dgrad planes against its
    forward planes at every use."""
    from primus.backends.diffusion.diffusers.distributed import (
        mx6_prequant_shard as shard_mod,
    )

    if a6w4 == "k_major" and shard_mod.AllGatherInput is None:
        pytest.skip("this torch has no FSDP2 AllGatherInput records")
    mp.spawn(mx6_prequant_worker.run, args=(2, _free_port(), reshard, False, a6w4), nprocs=2, join=True)


@pytest.mark.parametrize("hsdp", [False, True], ids=["fsdp2", "hsdp"])
@pytest.mark.parametrize("reshard", [True, False], ids=["reshard_after_forward", "no_reshard"])
def test_a6w4_one_pass_copy_out_trains_to_the_single_process_result(reshard, hsdp):
    """The A6W4 gather with uint8 payloads and the one-pass copy-out installed on the real FSDP2 param groups (Turbo's install helper faked,
    its function writing torch's bytes and counting its calls): the masters equal the single-process reference, the function ran on every
    gather of the A6W4 groups and fell back on none. HSDP: 2 replicas x 2 shards, the shard group is the mesh's last dimension.
    """
    from primus.backends.diffusion.diffusers.distributed import (
        mx6_prequant_shard as shard_mod,
    )

    try:
        from torch.distributed.fsdp._fully_shard._fsdp_collectives import (  # noqa: F401
            _default_all_gather_output_fn,
        )
    except ImportError:
        pytest.skip("this torch has no FSDP2 all-gather output function")
    if shard_mod.AllGatherInput is None:
        pytest.skip("this torch has no FSDP2 AllGatherInput records")
    world = 4 if hsdp else 2
    mp.spawn(
        mx6_prequant_worker.run,
        args=(world, _free_port(), reshard, False, "k_major", True, hsdp),
        nprocs=world,
        join=True,
    )
