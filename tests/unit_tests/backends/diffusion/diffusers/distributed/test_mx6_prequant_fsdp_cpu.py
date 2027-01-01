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
