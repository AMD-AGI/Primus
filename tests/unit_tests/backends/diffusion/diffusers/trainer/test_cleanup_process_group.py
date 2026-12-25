###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``DiffusersTrainer.cleanup`` destroys the process group only when ``_build_parallel_mesh`` created it, on the
normal and on the error path, and never raises. CPU only: a real one-rank gloo group stands in for the launched
world, and the device mesh is a stand-in because it needs the full world."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
import torch.distributed as dist  # noqa: E402

from primus.backends.diffusion.diffusers.attention import (  # noqa: E402  (declares its options at import)
    turbo,
)
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    mesh as mesh_module,
)
from primus.backends.diffusion.diffusers.trainer import (  # noqa: E402
    trainer as trainer_module,
)

Trainer = trainer_module.DiffusersTrainer


@pytest.fixture
def rig(tmp_path, monkeypatch):
    """A trainer of a two-rank run on the CPU. ``init_process_group`` makes a real one-rank gloo group, and a
    leftover group is destroyed at the end so a failing test does not leak it into the next one."""
    real_init = dist.init_process_group
    calls = []

    def init(backend, **kw):
        calls.append(backend)
        real_init(backend, init_method=f"file://{tmp_path / 'rendezvous'}", rank=0, world_size=1)

    monkeypatch.setattr(dist, "init_process_group", init)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(mesh_module, "build_mesh", lambda dims, device_type: SimpleNamespace(mesh=None))
    trainer = Trainer.__new__(Trainer)  # skip the Primus runtime constructor
    trainer.backend_args = SimpleNamespace(sections={})
    trainer.module_world_size = 2
    trainer.calls = calls
    trainer.real_init = real_init
    try:
        yield trainer
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("on_error", [False, True])
def test_a_group_the_trainer_created_is_destroyed(rig, on_error):
    assert not dist.is_initialized()
    rig._build_parallel_mesh()
    assert rig.calls == ["gloo"] and dist.is_initialized()
    rig.cleanup(on_error=on_error)
    assert not dist.is_initialized()


def test_cleanup_twice_destroys_once(rig, monkeypatch):
    rig._build_parallel_mesh()
    destroyed = []
    real_destroy = dist.destroy_process_group
    monkeypatch.setattr(dist, "destroy_process_group", lambda *a: destroyed.append(1) or real_destroy(*a))
    rig.cleanup()
    rig.cleanup(on_error=True)  # the runtime calls cleanup again when the end path itself failed
    assert destroyed == [1]


def test_a_group_that_already_existed_is_left_alone(rig, tmp_path):
    launcher_group = f"file://{tmp_path / 'other'}"
    rig.real_init("gloo", init_method=launcher_group, rank=0, world_size=1)  # as the launcher does
    rig._build_parallel_mesh()
    assert rig.calls == []  # the trainer did not make it
    rig.cleanup()
    assert dist.is_initialized()


def test_a_one_rank_run_makes_no_group_and_destroys_none(rig):
    rig.module_world_size = 1
    rig._build_parallel_mesh()
    assert rig.calls == [] and not dist.is_initialized()
    rig.cleanup()


def test_cleanup_forgets_the_attention_backend_the_build_hook_recorded(rig, clean_options, monkeypatch):
    """A second trainer in the process asks ``installed_backend()`` at setup, before its own build hook has run: it must
    get what its options select (here ``sdpa``), not the answer of the first trainer's hook (``fp8``)."""
    monkeypatch.setattr(turbo, "_installed", "fp8")  # what the first trainer's hook recorded
    clean_options.load({"primus_diffusion_attention": {"backend": "sdpa"}})  # the second trainer's options
    assert turbo.installed_backend() == "fp8"  # stale
    rig.cleanup()
    assert turbo.installed_backend() == "sdpa"
    rig.cleanup(on_error=True)  # a second call changes nothing and does not raise
    assert turbo.installed_backend() == "sdpa"


def test_a_failing_destroy_does_not_mask_the_run(rig, monkeypatch):
    rig._build_parallel_mesh()
    lines = []
    monkeypatch.setattr(trainer_module, "log_rank_0", lines.append)

    def broken(*a):
        raise RuntimeError("the group is already gone")

    real_destroy = dist.destroy_process_group
    monkeypatch.setattr(dist, "destroy_process_group", broken)
    rig.cleanup(on_error=True)  # no exception
    assert len(lines) == 1 and "distributed cleanup failed" in lines[0]
    monkeypatch.setattr(dist, "destroy_process_group", real_destroy)
