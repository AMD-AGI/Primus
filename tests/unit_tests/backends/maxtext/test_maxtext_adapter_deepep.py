###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MaxText adapter environment for Primus-Turbo DeepEP: torchrun GPU binding and synchronous XLA collectives
(no JAX import; run on the torch CI image)."""

import os

from primus.backends.maxtext import maxtext_adapter

TORCHRUN_ENV = {
    "TORCHELASTIC_RUN_ID": "none",
    "LOCAL_RANK": "3",
    "RANK": "3",
    "WORLD_SIZE": "8",
    "MASTER_ADDR": "10.0.0.1",
    "MASTER_PORT": "1234",
}


# variables the adapter writes: registered with monkeypatch so every test restores them
WRITTEN = (
    "HIP_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
    "NNODES",
    "NODE_RANK",
    "JAX_COORDINATOR_IP",
    "JAX_COORDINATOR_PORT",
    "XLA_FLAGS",
)


def _set(monkeypatch, env, unset=()):
    for k in WRITTEN + tuple(unset):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)


def test_bind_one_gpu_per_process_under_torchrun(monkeypatch):
    _set(
        monkeypatch,
        {**TORCHRUN_ENV, "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7"},
        unset=["HIP_VISIBLE_DEVICES"],
    )
    maxtext_adapter._bind_one_gpu_per_process()
    assert os.environ["HIP_VISIBLE_DEVICES"] == "3"
    assert "CUDA_VISIBLE_DEVICES" not in os.environ
    assert (os.environ["NNODES"], os.environ["NODE_RANK"]) == ("8", "3")
    assert (os.environ["JAX_COORDINATOR_IP"], os.environ["JAX_COORDINATOR_PORT"]) == ("10.0.0.1", "1235")


def test_bind_picks_from_the_visible_device_list(monkeypatch):
    _set(monkeypatch, {**TORCHRUN_ENV, "HIP_VISIBLE_DEVICES": "4,5,6,7"}, unset=["CUDA_VISIBLE_DEVICES"])
    monkeypatch.setenv("LOCAL_RANK", "1")
    maxtext_adapter._bind_one_gpu_per_process()
    assert os.environ["HIP_VISIBLE_DEVICES"] == "5"


def test_bind_is_a_noop_without_torchrun(monkeypatch):
    _set(
        monkeypatch,
        {"HIP_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7", "NNODES": "1"},
        unset=["TORCHELASTIC_RUN_ID", "LOCAL_RANK"],
    )
    maxtext_adapter._bind_one_gpu_per_process()
    assert os.environ["HIP_VISIBLE_DEVICES"] == "0,1,2,3,4,5,6,7"
    assert os.environ["NNODES"] == "1"


def test_deepep_appends_sync_collectives_last(monkeypatch):
    _set(monkeypatch, {"XLA_FLAGS": "--xla_gpu_disable_async_collectives=ALLREDUCE --foo=1"})
    maxtext_adapter._disable_async_collectives_for_deepep()
    flags = os.environ["XLA_FLAGS"].split()
    assert flags[:2] == ["--xla_gpu_disable_async_collectives=ALLREDUCE", "--foo=1"]
    assert flags[-1].startswith("--xla_gpu_disable_async_collectives=ALLREDUCE,ALLGATHER,REDUCESCATTER")
