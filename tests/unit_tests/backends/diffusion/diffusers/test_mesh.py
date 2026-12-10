###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``build_mesh`` checks the process group before it takes the single-rank shortcut (CPU only)."""

import pytest

from primus.backends.diffusion.diffusers.distributed.mesh import (
    ParallelDims,
    build_mesh,
)


def _fake_group(monkeypatch, world_size):
    dist = pytest.importorskip("torch.distributed")
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda *a, **k: world_size)
    monkeypatch.setattr(dist, "get_rank", lambda *a, **k: 0)


def test_default_dims_under_several_ranks_is_an_error_not_a_silent_no_mesh(monkeypatch):
    _fake_group(monkeypatch, 8)
    with pytest.raises(ValueError, match="mesh needs 1 ranks, the process group has 8"):
        build_mesh(ParallelDims())


def test_single_rank_group_builds_no_mesh(monkeypatch):
    _fake_group(monkeypatch, 1)
    assert build_mesh(ParallelDims()).mesh is None


def test_single_rank_without_a_process_group_builds_no_mesh():
    pytest.importorskip("torch")
    assert build_mesh(ParallelDims()).mesh is None
