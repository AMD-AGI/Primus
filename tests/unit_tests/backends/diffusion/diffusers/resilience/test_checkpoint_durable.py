###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The files next to the DCP shards (``trainer_state.pt``, ``providers_dp*.pt``, ``COMPLETE``) and the consolidated
``zero1_state.pt`` are flushed to disk, and ``COMPLETE`` goes last: after a node crash a directory that carries the
marker must not hold a truncated file (CPU, tiny Wan)."""

import os
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.distributed.ddp import apply_ddp  # noqa: E402
from primus.backends.diffusion.diffusers.distributed.mesh import (  # noqa: E402
    ParallelDims,
)
from primus.backends.diffusion.diffusers.engine import (  # noqa: E402
    DiffusersEngine,
    EngineConfig,
)
from primus.backends.diffusion.diffusers.protocols import ExtensionPoints  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)
from tests.unit_tests.backends.diffusion.diffusers.resilience.helpers import (  # noqa: E402
    build_engine,
    params,
)


@pytest.fixture
def events(monkeypatch):
    """``("fsync", name)`` for every ``os.fsync`` (the name is what the descriptor points at) and ``("replace", name)``
    for every ``os.replace``, in call order."""
    log = []
    real_fsync, real_replace = os.fsync, os.replace

    def fsync(fd):
        log.append(("fsync", os.path.basename(os.readlink(f"/proc/self/fd/{fd}"))))
        return real_fsync(fd)

    def replace(src, dst, *a, **k):
        log.append(("replace", os.path.basename(str(dst))))
        return real_replace(src, dst, *a, **k)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(os, "replace", replace)
    return log


def _save(tmp_path, with_provider_file, eng=None):
    eng = eng or build_engine()
    if with_provider_file:  # one data-parallel rank of a mesh writes its provider state
        mesh = SimpleNamespace(rank=0, dims=ParallelDims(1, 1, 1), dp_rank=0, pp_rank=0, dp_size=1)
        eng._pmesh = lambda: mesh
    path = tmp_path / "step_1"
    eng.save_checkpoint(
        str(path), global_step=1, extra_state={"providers": {"data": {"index": 1}}}, async_save=False
    )
    assert (path / "COMPLETE").exists()
    return path


def test_trainer_state_is_flushed_before_the_marker(tmp_path, events):
    path = _save(tmp_path, with_provider_file=False)
    marker = events.index(("replace", "COMPLETE"))
    assert ("fsync", "trainer_state.pt") in events[:marker]
    assert ("fsync", "COMPLETE.tmp") in events[:marker]  # the marker's content is on disk before it is named
    assert ("fsync", path.name) in events[marker:]  # and its directory entry after


def test_the_directory_is_flushed_before_the_marker_and_after_the_files(tmp_path, events):
    """The entries of the files the ranks wrote reach the disk before the marker is created: flushing the files
    alone is not enough, and the flush after the marker only covers the marker's own entry."""
    path = _save(tmp_path, with_provider_file=True)
    marker = events.index(("replace", "COMPLETE"))
    before = events[:marker]
    assert ("fsync", path.name) in before
    directory = before.index(("fsync", path.name))
    assert directory > before.index(("fsync", "providers_dp0.pt"))
    assert directory > before.index(("fsync", "trainer_state.pt"))
    assert directory < before.index(("fsync", "COMPLETE.tmp"))


def test_the_rank_that_writes_a_provider_file_flushes_it_before_the_marker(tmp_path, events):
    """One rank of a mesh (this process) stands in for the writer; the other ranks run the same code with their own
    ``providers_dp<k>.pt``."""
    _save(tmp_path, with_provider_file=True)
    marker = events.index(("replace", "COMPLETE"))
    assert ("fsync", "providers_dp0.pt") in events[:marker]
    assert events.index(("fsync", "providers_dp0.pt")) < events.index(("fsync", "trainer_state.pt"))


def test_the_checkpoint_still_resumes(tmp_path):
    """The flushes change no content: another engine loads the directory and takes the saved weights, the step and
    the provider state."""
    saved = build_engine(seed=0)
    path = _save(tmp_path, with_provider_file=True, eng=saved)
    assert sorted(f for f in os.listdir(path) if f.endswith(".pt")) == [
        "providers_dp0.pt",
        "trainer_state.pt",
    ]
    assert not (path / "COMPLETE.tmp").exists()
    fresh = build_engine(seed=1)
    fresh._pmesh = saved._pmesh
    assert any(not torch.equal(a, b) for a, b in zip(params(saved).values(), params(fresh).values()))
    meta = fresh.load_checkpoint(str(path))
    assert meta["global_step"] == 1
    assert meta["extra"]["providers"]["data"]["index"] == 1
    assert all(torch.equal(a, b) for a, b in zip(params(saved).values(), params(fresh).values()))


@pytest.fixture
def one_rank_group(tmp_path):
    """A one-process gloo group: ``sharding: zero1`` saves through ``ZeroRedundancyOptimizer`` and rank 0."""
    dist = torch.distributed
    if not dist.is_available():
        pytest.skip("torch.distributed is not available")
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    options.reset_for_tests()
    options.load({"primus_diffusion_parallel": {"sharding": "zero1"}})
    try:
        yield dist.group.WORLD
    finally:
        options.reset_for_tests()
        dist.destroy_process_group()


def _zero1_engine(group, seed):
    mesh = SimpleNamespace(
        rank=0,
        dims=ParallelDims(1, 1, 1),
        dp_rank=0,
        pp_rank=0,
        dp_size=1,
        dp_group=group,
        dp_replicate_group=None,
    )
    net = apply_ddp(tm.tiny_wan(seed), mesh)
    eng = DiffusersEngine(net, EngineConfig(lr=3e-3), extension_points=ExtensionPoints())
    eng._pmesh = lambda: mesh
    eng.initialize()
    assert eng._is_zero1()
    return eng


def _step_once(eng):
    """One optimizer step on a constant gradient, so the saved Adam state is not empty."""
    for p in eng.module.parameters():
        p.grad = torch.full_like(p, 0.01)
    eng.optimizer.step()


def test_zero1_payload_is_flushed_before_it_is_named_and_before_the_marker(tmp_path, events, one_rank_group):
    """``sharding: zero1`` saves model and optimizer state in one file that rank 0 writes with ``torch.save``: the
    DCP writers are not involved, so nothing else syncs it."""
    eng = _zero1_engine(one_rank_group, seed=0)
    _step_once(eng)
    path = _save(tmp_path, with_provider_file=False, eng=eng)
    payload = DiffusersEngine.ZERO1_FILE
    assert (path / payload).exists() and not (path / (payload + ".tmp")).exists()
    named = events.index(("replace", payload))
    assert ("fsync", payload + ".tmp") in events[
        :named
    ]  # the bytes are on disk before the name points at them
    assert named < events.index(("replace", "COMPLETE"))


def test_the_zero1_checkpoint_still_resumes(tmp_path, one_rank_group):
    saved = _zero1_engine(one_rank_group, seed=0)
    _step_once(saved)
    path = _save(tmp_path, with_provider_file=False, eng=saved)
    fresh = _zero1_engine(one_rank_group, seed=1)
    assert any(not torch.equal(a, b) for a, b in zip(params(saved).values(), params(fresh).values()))
    fresh.load_checkpoint(str(path))
    assert all(torch.equal(a, b) for a, b in zip(params(saved).values(), params(fresh).values()))
    fresh.optimizer.consolidate_state_dict(to=0)
    assert fresh.optimizer.state_dict()["state"]  # the Adam state came back too
