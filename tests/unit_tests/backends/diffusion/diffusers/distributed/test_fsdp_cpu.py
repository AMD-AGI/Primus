###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""FSDP2 and HSDP through the engine on CPU (gloo, spawned processes): weights equal the single-process run."""

import socket
import tempfile

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("peft")

import torch.multiprocessing as mp  # noqa: E402

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    dist_worker,
)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _spawn(world, dims_kw, steps=3, activation_checkpointing=False, variant="plain", model="wan"):
    for attempt in (1, 2, 3):  # _free_port() can be taken before rank 0 listens: retry on a new port
        with tempfile.TemporaryDirectory() as d:
            port = _free_port()
            args = (world, dims_kw, port, steps, activation_checkpointing, d, "cpu", 2, variant, model)
            try:
                mp.spawn(dist_worker.run, args=args, nprocs=world, join=True)
                return
            except mp.ProcessRaisedException as exc:
                if attempt == 3 or "EADDRINUSE" not in str(exc):
                    raise


@pytest.mark.parametrize(
    "world,dims_kw",
    [
        (2, {}),  # FSDP2, shard 2
        (4, {"dp_replicate": 2}),  # HSDP: replicate 2 x shard 2
    ],
    ids=["fsdp2", "hsdp2x2"],
)
def test_sharded_training_matches_single_process(world, dims_kw):
    _spawn(world, dims_kw)


def test_activation_checkpointing_does_not_change_the_result():
    _spawn(2, {}, activation_checkpointing=True)


def test_lora_under_fsdp_trains_only_the_adapter_and_exports_it():
    _spawn(2, {}, steps=2, variant="lora")


@pytest.mark.parametrize("world,dims_kw", [(2, {}), (4, {"dp_replicate": 2})], ids=["fsdp2", "hsdp2x2"])
def test_sharded_checkpoint_restores_weights_and_per_rank_provider_state(world, dims_kw):
    _spawn(world, dims_kw, variant="resume")


# The real Qwen-Image class (cp not offered, last block's text stream grad-free) under FSDP2 / AC / LoRA+FSDP.
def test_qwen_image_sharded_training_matches_single_process():
    _spawn(2, {}, model="qwen")


def test_qwen_image_activation_checkpointing_does_not_change_the_result():
    _spawn(2, {}, activation_checkpointing=True, model="qwen")


def test_qwen_image_lora_under_fsdp_trains_only_the_adapter_and_exports_it():
    _spawn(2, {}, steps=2, variant="lora", model="qwen")


def test_qwen_image_sharded_checkpoint_restores_weights_and_provider_state():
    _spawn(2, {}, variant="resume", model="qwen")


# Flux: the real PrimusFluxTransformer (unfused linears) under FSDP2 and LoRA + FSDP2.
def test_flux_lora_under_fsdp_trains_only_the_adapter_and_exports_it():
    _spawn(2, {}, steps=2, variant="lora", model="flux")
