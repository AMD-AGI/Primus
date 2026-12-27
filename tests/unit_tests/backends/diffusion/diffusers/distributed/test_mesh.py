###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The parallel layout: shapes, rank arithmetic and error messages (no process group needed)."""

import itertools

import pytest

from primus.backends.diffusion.diffusers.distributed.mesh import (
    ParallelDims,
    build_mesh,
    resolve_dims,
)

COMBOS = [(1, 8, 1), (2, 4, 1), (1, 4, 2), (2, 2, 2), (4, 2, 1), (1, 1, 8), (2, 1, 4), (8, 1, 1)]


@pytest.mark.parametrize("rep,shard,cp", COMBOS)
def test_resolve_infers_the_shard_dimension(rep, shard, cp):
    dims = resolve_dims(8, dp_replicate=rep, cp=cp)
    assert (dims.dp_replicate, dims.dp_shard, dims.cp) == (rep, shard, cp)
    assert dims.world_size == 8 and dims.dp_size == rep * shard


@pytest.mark.parametrize("rep,shard,cp", COMBOS)
def test_coordinates_cover_the_world_once_and_keep_cp_consecutive(rep, shard, cp):
    dims = ParallelDims(rep, shard, cp)
    seen = {dims.coords(r) for r in range(dims.world_size)}
    assert seen == set(itertools.product(range(rep), range(shard), range(cp)))
    for r in range(dims.world_size):
        assert dims.coords(r)[2] == r % cp  # CP ranks are consecutive
        assert dims.dp_rank(r) == r // cp
    # ranks of one CP group read the same sample stream, other groups differ
    assert len({dims.dp_rank(r) for r in range(dims.world_size)}) == dims.dp_size


def test_the_replicate_dimension_is_kept_with_cp():
    """HSDP + CP keeps dp_replicate as its own dimension (the native mesh dropped it)."""
    dims = resolve_dims(8, dp_replicate=2, cp=2)
    assert dims.dp_replicate == 2 and dims.dp_shard == 2 and dims.dp_size == 4


@pytest.mark.parametrize(
    "kwargs,match",
    [
        (dict(world_size=8, cp=3), "not divisible"),
        (dict(world_size=8, dp_replicate=3), "not divisible"),
        (dict(world_size=8, dp_replicate=2, cp=2, dp_shard=3), "does not match"),
        (dict(world_size=8, cp=0), ">= 1"),
    ],
)
def test_bad_layouts_fail_with_a_clear_message(kwargs, match):
    with pytest.raises(ValueError, match=match):
        resolve_dims(**kwargs)


def test_rank_out_of_range():
    with pytest.raises(ValueError, match="outside"):
        ParallelDims(1, 2, 2).coords(4)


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
