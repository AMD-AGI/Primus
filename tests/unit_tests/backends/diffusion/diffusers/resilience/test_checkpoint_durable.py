###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The files next to the DCP shards (``trainer_state.pt``, ``providers_dp*.pt``, ``COMPLETE``) are flushed to disk, and
``COMPLETE`` goes last: after a node crash a directory that carries the marker must not hold a truncated file (CPU,
tiny Wan)."""

import os
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.distributed.mesh import (  # noqa: E402
    ParallelDims,
)
from tests.unit_tests.backends.diffusion.diffusers.resilience.helpers import (  # noqa: E402
    build_engine,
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


def _save(tmp_path, with_provider_file):
    eng = build_engine()
    if with_provider_file:  # one data-parallel rank of a mesh writes its provider state
        mesh = SimpleNamespace(rank=0, dims=ParallelDims(1, 1, 1), dp_rank=0, dp_size=1)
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


def test_every_rank_flushes_its_provider_file_before_the_marker(tmp_path, events):
    _save(tmp_path, with_provider_file=True)
    marker = events.index(("replace", "COMPLETE"))
    assert ("fsync", "providers_dp0.pt") in events[:marker]
    assert events.index(("fsync", "providers_dp0.pt")) < events.index(("fsync", "trainer_state.pt"))


def test_the_checkpoint_still_resumes(tmp_path):
    path = _save(tmp_path, with_provider_file=True)
    assert sorted(f for f in os.listdir(path) if f.endswith(".pt")) == [
        "providers_dp0.pt",
        "trainer_state.pt",
    ]
    assert not (path / "COMPLETE.tmp").exists()
