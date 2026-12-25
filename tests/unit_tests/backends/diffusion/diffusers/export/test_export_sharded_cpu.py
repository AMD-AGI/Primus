###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Weight export under FSDP2 / HSDP on CPU (gloo, spawned processes)."""

import socket
import tempfile

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("peft")

import torch.multiprocessing as mp  # noqa: E402

from tests.unit_tests.backends.diffusion.diffusers.export import (  # noqa: E402
    export_worker,
)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _spawn(world, dims_kw, variant):
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(
            export_worker.run,
            args=(world, _free_port(), dims_kw, "cpu", variant, d),
            nprocs=world,
            join=True,
        )


@pytest.mark.parametrize(
    "world,dims_kw,variant",
    [
        (2, {}, "plain"),
        (4, {"dp_replicate": 2}, "plain"),
        (2, {}, "ac"),
        (2, {}, "lora"),
        (2, {}, "lora_ac"),
        (2, {}, "dpo"),
        (2, {}, "fused"),
        (2, {"cp": 2}, "plain"),
        (4, {"cp": 2}, "plain"),
    ],
    ids=[
        "fsdp2",
        "hsdp2x2",
        "fsdp2_activation_checkpointing",
        "fsdp2_lora",
        "fsdp2_lora_ac",
        "fsdp2_dpo_lora_off_reference",
        "fsdp2_fused_qkv",
        "cp2",
        "fsdp2_cp2",
    ],
)
def test_sharded_export_gathers_per_tensor_and_loads_in_stock(world, dims_kw, variant):
    _spawn(world, dims_kw, variant)
