###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The device of a run follows the process group that already exists: ``gloo`` is the CPU, also with GPUs visible (a CPU-intended
multi-process run on a GPU node), ``nccl`` is the GPU; with no group a visible GPU is used. CPU only: the visible GPUs are faked
through ``torch.cuda.is_available``."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
import torch.distributed as dist  # noqa: E402

from primus.backends.diffusion.diffusers.distributed import fsdp  # noqa: E402
from primus.backends.diffusion.diffusers.trainer import (  # noqa: E402
    trainer as trainer_module,
)

select = trainer_module.DiffusersTrainer._select_device_type


@pytest.fixture
def gpus_visible(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)


@pytest.fixture
def gloo_world_of_one(tmp_path):
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'rendezvous'}", rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


class _Units(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList(torch.nn.Linear(2, 2) for _ in range(2))

    def fsdp_wrap_units(self):
        return list(self.blocks)


@pytest.fixture
def shard_meshes(monkeypatch):
    """The ``mesh`` argument of every ``fully_shard`` call of ``apply_fsdp`` (a recording stand-in)."""
    import torch.distributed.fsdp as tfsdp

    meshes = []
    monkeypatch.setattr(tfsdp, "fully_shard", lambda module, mesh=None, **kw: meshes.append(mesh) or module)
    return meshes


def test_no_group_uses_a_visible_gpu(gpus_visible):
    assert not dist.is_initialized()
    assert select() == "cuda"


def test_no_group_and_no_gpu_is_the_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert select() == "cpu"


def test_a_gloo_group_is_the_cpu_with_gpus_visible_and_says_so_once(
    gpus_visible, gloo_world_of_one, monkeypatch
):
    lines = []
    monkeypatch.setattr(trainer_module, "log_rank_0", lines.append)
    assert select() == "cpu"
    assert len(lines) == 1 and "gloo" in lines[0] and "2 visible GPU" in lines[0]


def test_a_gloo_group_without_gpus_is_the_cpu_and_silent(gloo_world_of_one, monkeypatch):
    lines = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(trainer_module, "log_rank_0", lines.append)
    assert select() == "cpu" and not lines


def test_an_nccl_group_is_the_gpu(gpus_visible, monkeypatch):
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_backend", lambda *a, **k: "nccl")
    assert select() == "cuda"


def test_a_one_rank_gloo_group_shards_onto_a_cpu_mesh(gpus_visible, gloo_world_of_one, shard_meshes):
    """A one-rank ``ParallelMesh`` has no mesh, and FSDP2's default mesh is the accelerator's: the CPU run names its own."""
    fsdp.apply_fsdp(_Units(), SimpleNamespace(fsdp_mesh=None, dims=SimpleNamespace(cp=1), dp_size=1))
    assert len(shard_meshes) == 3  # two units and the root
    assert all(m.device_type == "cpu" and m.size() == 1 for m in shard_meshes)


def test_without_a_group_fsdp2_keeps_its_default_mesh(shard_meshes):
    fsdp.apply_fsdp(_Units(), SimpleNamespace(fsdp_mesh=None, dims=SimpleNamespace(cp=1), dp_size=1))
    assert shard_meshes == [None, None, None]
