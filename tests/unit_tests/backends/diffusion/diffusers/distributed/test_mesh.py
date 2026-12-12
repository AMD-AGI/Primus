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
    assert seen == set(itertools.product(range(rep), range(shard), range(cp), range(1)))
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


# ---- rank membership of the axes, on a fake process group (one process, no communication) ----


@pytest.fixture
def fake_world():
    """``init(rank, world)`` starts a fake process group for one rank; torn down after the test."""
    dist = pytest.importorskip("torch.distributed")
    fake_pg = pytest.importorskip("torch.testing._internal.distributed.fake_pg")

    def init(rank, world):
        if dist.is_initialized():
            dist.destroy_process_group()
        dist.init_process_group(backend="fake", rank=rank, world_size=world, store=fake_pg.FakeStore())

    yield init
    if dist.is_initialized():
        dist.destroy_process_group()


def _expected_groups(rep, shard, ring, uly, rank):
    """Ranks of each group containing ``rank``, from ``rank = ((rep * shard + s) * ring + r) * uly + u``."""
    u = rank % uly
    r = rank // uly % ring
    base_cp = rank - r * uly - u  # first rank of this (replicate, shard) cell
    cp = list(range(base_cp, base_cp + ring * uly))
    first = rank // (shard * ring * uly) * shard * ring * uly  # first rank of this replicate
    dp_shard_cp = list(range(first, first + shard * ring * uly))
    return {
        "ulysses": list(range(rank - u, rank - u + uly)),
        "ring": [base_cp + rr * uly + u for rr in range(ring)],
        "cp": cp,
        "dp_shard_cp": dp_shard_cp,
    }


# (dp_replicate, dp_shard, ring, ulysses): Ulysses only, ring only, both, and data parallelism outside each
LAYOUTS = [(1, 2, 1, 2), (1, 2, 2, 1), (1, 1, 2, 2), (1, 2, 2, 2), (2, 1, 2, 2), (2, 2, 2, 1)]


@pytest.mark.parametrize("rep,shard,ring,uly", LAYOUTS)
def test_ring_ulysses_cp_and_dp_shard_cp_groups_have_the_documented_ranks(fake_world, rep, shard, ring, uly):
    """``ulysses`` is the innermost axis (consecutive ranks), ``ring`` strides over it, ``cp`` is ring x ulysses of one
    (replicate, shard) cell and ``dp_shard_cp`` spans the shard axis too; the replicate axis stays outside all of them.
    """
    import torch.distributed as dist

    world = rep * shard * ring * uly
    dims = ParallelDims(rep, shard, ring * uly, cp_ring=ring)
    for rank in range(world):
        fake_world(rank, world)
        pm = build_mesh(dims, "cpu")
        want = _expected_groups(rep, shard, ring, uly, rank)
        for name, ranks in want.items():
            assert dist.get_process_group_ranks(pm.mesh[name].get_group()) == ranks, (rank, name)
        if dims.cp > 1:
            assert dist.get_process_group_ranks(pm.cp_group) == want["cp"]
        assert dist.get_process_group_ranks(pm.dp_group) == [
            r for r in range(world) if r % dims.cp == rank % dims.cp
        ]


# ---------------------------------------------------------------- tensor parallelism (tp innermost)
def test_tp_is_the_innermost_dimension_and_peers_share_a_sample_stream():
    """Golden layout for (replicate, shard, cp, tp) = (2, 1, 2, 2): rank = ((rep*1 + shard)*2 + cp)*2 + tp."""
    dims = ParallelDims(2, 1, 2, tp=2)
    assert dims.world_size == 8 and dims.dp_size == 2
    assert [dims.coords(r) for r in range(8)] == [
        (0, 0, 0, 0),
        (0, 0, 0, 1),
        (0, 0, 1, 0),
        (0, 0, 1, 1),
        (1, 0, 0, 0),
        (1, 0, 0, 1),
        (1, 0, 1, 0),
        (1, 0, 1, 1),
    ]
    assert [dims.dp_rank(r) for r in range(8)] == [
        0,
        0,
        0,
        0,
        1,
        1,
        1,
        1,
    ]  # CP and TP peers read the same sample


@pytest.mark.parametrize(
    "rep,shard,cp,tp", [(1, 4, 1, 2), (2, 2, 1, 2), (1, 2, 2, 2), (1, 1, 1, 8), (2, 1, 2, 2)]
)
def test_tp_coordinates_cover_the_world_once(rep, shard, cp, tp):
    dims = resolve_dims(rep * shard * cp * tp, dp_replicate=rep, cp=cp, tp=tp)
    assert (dims.dp_shard, dims.tp) == (shard, tp)
    seen = {dims.coords(r) for r in range(dims.world_size)}
    assert seen == set(itertools.product(range(rep), range(shard), range(cp), range(tp)))
    for r in range(dims.world_size):
        assert dims.coords(r)[3] == r % tp  # a TP group is consecutive ranks
    assert len({dims.dp_rank(r) for r in range(dims.world_size)}) == dims.dp_size


def test_tp_infers_the_shard_dimension_and_checks_the_world():
    assert resolve_dims(8, tp=2).dp_shard == 4
    with pytest.raises(ValueError, match="not divisible"):
        resolve_dims(8, tp=3)
    with pytest.raises(ValueError, match="does not match"):
        resolve_dims(8, dp_replicate=2, cp=2, dp_shard=3, tp=2)
    with pytest.raises(ValueError, match=">= 1"):
        resolve_dims(8, tp=0)


# ---------------------------------------------------------------- pipeline parallelism (pp outermost)
def test_pp_is_the_outermost_dimension_and_peers_on_other_stages_share_a_sample_stream():
    """Golden layout for (pp, replicate, shard, cp, tp) = (2, 1, 2, 1, 2): rank = (pp_rank*2 + shard)*2 + tp."""
    dims = ParallelDims(1, 2, 1, tp=2, pp=2)
    assert dims.world_size == 8 and dims.stage_size == 4 and dims.dp_size == 2
    assert [dims.pp_rank(r) for r in range(8)] == [0, 0, 0, 0, 1, 1, 1, 1]
    assert [dims.coords(r) for r in range(8)] == [
        (0, s, 0, t) for _ in range(2) for s in range(2) for t in range(2)
    ]
    assert [dims.dp_rank(r) for r in range(8)] == [0, 0, 1, 1, 0, 0, 1, 1]
    # one rank per (cp, tp) group is the provider source on stage 0, the loss holder on the last stage
    assert [r for r in range(8) if dims.is_mp_src(r)] == [0, 2]
    assert [r for r in range(8) if dims.is_loss_holder(r)] == [4, 6]


def test_without_pp_the_source_and_the_loss_holder_are_the_same_ranks():
    dims = ParallelDims(1, 2, 2, tp=2)
    assert (
        [r for r in range(8) if dims.is_mp_src(r)]
        == [r for r in range(8) if dims.is_loss_holder(r)]
        == [0, 4]
    )
    assert all(dims.pp_rank(r) == 0 for r in range(8))


@pytest.mark.parametrize(
    "rep,shard,cp,tp,pp", [(1, 2, 1, 1, 2), (1, 2, 1, 2, 2), (2, 1, 2, 1, 2), (1, 1, 1, 2, 4)]
)
def test_pp_coordinates_cover_the_world_once(rep, shard, cp, tp, pp):
    dims = resolve_dims(rep * shard * cp * tp * pp, dp_replicate=rep, cp=cp, tp=tp, pp=pp)
    assert (dims.dp_shard, dims.pp) == (shard, pp)
    seen = {(dims.pp_rank(r),) + dims.coords(r) for r in range(dims.world_size)}
    assert seen == set(itertools.product(range(pp), range(rep), range(shard), range(cp), range(tp)))


def test_pp_infers_the_shard_dimension_and_checks_the_world():
    assert resolve_dims(8, pp=2).dp_shard == 4
    assert resolve_dims(8, tp=2, pp=2).dp_shard == 2
    with pytest.raises(ValueError, match="not divisible"):
        resolve_dims(8, pp=3)
    with pytest.raises(ValueError, match="does not match"):
        resolve_dims(8, dp_shard=3, pp=2)
    with pytest.raises(ValueError, match=">= 1"):
        resolve_dims(8, pp=0)


@pytest.mark.parametrize(
    "rep,shard,ring,uly,tp,pp", [(1, 2, 1, 1, 1, 2), (1, 1, 1, 2, 2, 2), (2, 1, 2, 1, 1, 2)]
)
def test_the_pp_group_strides_over_one_stage_and_the_other_axes_stay_within_it(
    fake_world, rep, shard, ring, uly, tp, pp
):
    import torch.distributed as dist

    stage = rep * shard * ring * uly * tp
    world = pp * stage
    dims = ParallelDims(rep, shard, ring * uly, cp_ring=ring, tp=tp, pp=pp)
    for rank in range(world):
        fake_world(rank, world)
        pm = build_mesh(dims, "cpu")
        assert pm.mesh.mesh_dim_names[0] == "pp" and pm.mesh.mesh_dim_names[-1] == "tp"
        assert dist.get_process_group_ranks(pm.pp_group) == [rank % stage + s * stage for s in range(pp)]
        # every other group stays inside the rank's own stage
        stage_ranks = range(rank // stage * stage, rank // stage * stage + stage)
        assert set(dist.get_process_group_ranks(pm.mesh["tp"].get_group())) <= set(stage_ranks)
        assert set(dist.get_process_group_ranks(pm.dp_group)) <= set(stage_ranks)
        assert pm.is_first_stage == (rank < stage) and pm.is_last_stage == (rank >= world - stage)


def test_pp_one_builds_the_same_mesh_as_before_without_a_pp_axis(fake_world):
    fake_world(0, 4)
    pm = build_mesh(ParallelDims(1, 2, 1, tp=2), "cpu")
    assert pm.mesh.mesh_dim_names == ("dp_replicate", "dp_shard", "ring", "ulysses", "tp")
    assert pm.pp_group is None and pm.pp_mesh is None


# ---------------------------------------------------------------- expert mesh: per (pp_rank, tp_rank) coordinate
# (world, pp, tp, replicate, shard, cp, ep). The ranks of one stage and TP coordinate are the fold; the expert mesh
# ``(ep_shard, ep)`` is carved from it, ``ep`` inner.
EP_LAYOUTS = [
    (4, 2, 1, 1, 2, 1, 2),  # pp2 ep2
    (4, 1, 2, 1, 2, 1, 2),  # tp2 ep2
    (4, 1, 1, 2, 2, 1, 4),  # HSDP fold (the validator refuses it; the mesh is still right)
    (8, 2, 1, 1, 4, 1, 2),  # pp2 ep2, ep_shard 2
    (8, 2, 1, 1, 4, 1, 4),  # pp2 ep4
    (8, 4, 1, 1, 2, 1, 2),  # pp4 ep2
    (8, 1, 2, 1, 4, 1, 2),  # tp2 ep2
    (8, 1, 2, 1, 4, 1, 4),  # tp2 ep4
    (8, 2, 2, 1, 2, 1, 2),  # pp2 tp2 ep2
    (8, 1, 1, 1, 4, 2, 4),  # cp2 ep4 (fold = dp x cp)
    (8, 1, 1, 1, 8, 1, 4),  # ep4
    (8, 1, 1, 1, 8, 1, 8),  # ep8
    (16, 2, 2, 1, 2, 2, 2),  # pp2 tp2 cp2 ep2
]


def _expected_expert_groups(world, pp, tp, rep, shard, cp, ep, rank):
    """From the layout formula ``rank = p * stage + f * tp + t`` with fold index ``f``: EP group = ``ep`` consecutive
    fold indices, ``ep_shard`` group = stride ``ep``, both at the rank's own ``(p, t)``."""
    stage = world // pp
    fold = rep * shard * cp
    p, rem = divmod(rank, stage)
    f, t = divmod(rem, tp)
    at = lambda idx: p * stage + idx * tp + t  # noqa: E731
    first = f // ep * ep
    return (
        [at(first + e) for e in range(ep)],
        [at(f % ep + j * ep) for j in range(fold // ep)],
        f % ep,
        [at(i) for i in range(fold)],
    )


@pytest.mark.parametrize("fallback", [False, True], ids=["unflatten", "public_api"])
@pytest.mark.parametrize("world,pp,tp,rep,shard,cp,ep", EP_LAYOUTS)
def test_expert_mesh_groups_for_every_rank(
    fake_world, monkeypatch, fallback, world, pp, tp, rep, shard, cp, ep
):
    """Every rank is in its own EP and ``ep_shard`` groups; both stay inside one stage and one TP coordinate and
    partition it; the local EP rank is the fold index mod ``ep``; ``data_cp_group`` is the fold group."""
    import torch.distributed as dist
    from torch.distributed.device_mesh import DeviceMesh

    if fallback:  # the public-API construction a reviewer may prefer: same groups
        monkeypatch.delattr(DeviceMesh, "_unflatten")
    dims = ParallelDims(rep, shard, cp, cp_ring=1, tp=tp, pp=pp, ep=ep)
    assert dims.world_size == world
    stage = world // pp
    seen_ep, seen_shard = {}, {}
    for rank in range(world):
        fake_world(rank, world)
        pm = build_mesh(dims, "cpu")
        want_ep, want_shard, want_ep_rank, want_fold = _expected_expert_groups(
            world, pp, tp, rep, shard, cp, ep, rank
        )
        ep_ranks = dist.get_process_group_ranks(pm.ep_group)
        shard_ranks = dist.get_process_group_ranks(pm.ep_shard_mesh.get_group())
        assert ep_ranks == want_ep and shard_ranks == want_shard, rank
        assert rank in ep_ranks and rank in shard_ranks
        assert pm.ep_mesh["ep"].get_local_rank() == want_ep_rank
        assert pm.ep_mesh["ep_shard"].get_local_rank() == want_shard.index(rank)
        assert dist.get_process_group_ranks(pm.data_cp_group) == want_fold
        for r in ep_ranks + shard_ranks:  # one stage, one TP coordinate
            assert r // stage == rank // stage and (r % stage) % tp == (rank % stage) % tp
        # the expert mesh is the whole fold, ``ep_shard`` outer
        assert sorted(pm.ep_mesh.mesh.flatten().tolist()) == want_fold
        seen_ep.setdefault(tuple(ep_ranks), set()).add(rank)
        seen_shard.setdefault(tuple(shard_ranks), set()).add(rank)
    # the groups partition the world: every group is made of exactly the ranks that reported it
    for groups in (seen_ep, seen_shard):
        assert all(set(g) == members for g, members in groups.items())
        assert sorted(r for g in groups for r in g) == list(range(world))


FROZEN_PRE_FIX = {  # world 8, pp = tp = 1: (ep) -> (EP groups, ep_shard groups) of the mesh before this fix
    2: ([(0, 1), (2, 3), (4, 5), (6, 7)], [(0, 2, 4, 6), (1, 3, 5, 7)]),
    4: ([(0, 1, 2, 3), (4, 5, 6, 7)], [(0, 4), (1, 5), (2, 6), (3, 7)]),
    8: ([(0, 1, 2, 3, 4, 5, 6, 7)], [(0,), (1,), (2,), (3,), (4,), (5,), (6,), (7,)]),
}


@pytest.mark.parametrize("ep", [2, 4, 8])
def test_the_expert_groups_at_pp1_tp1_equal_the_pre_fix_layout(fake_world, ep):
    import torch.distributed as dist

    dims = ParallelDims(1, 8, 1, ep=ep)
    eps, shards = set(), set()
    for rank in range(8):
        fake_world(rank, 8)
        pm = build_mesh(dims, "cpu")
        eps.add(tuple(dist.get_process_group_ranks(pm.ep_group)))
        shards.add(tuple(dist.get_process_group_ranks(pm.ep_shard_mesh.get_group())))
        assert dist.get_process_group_ranks(pm.data_cp_group) == list(range(8))  # the whole world, as before
    assert (sorted(eps), sorted(shards)) == (sorted(FROZEN_PRE_FIX[ep][0]), sorted(FROZEN_PRE_FIX[ep][1]))


def test_fsdp2_accepts_a_shard0_expert_dtensor_on_the_new_ep_slice(fake_world):
    """``fully_shard`` over ``ep_shard`` of a ``Shard(0)`` DTensor on ``ep`` gives a 2-D parameter mesh over the fold."""
    import torch
    from torch import nn
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import DTensor, Shard

    dims = ParallelDims(1, 4, 1, pp=2, ep=2)
    for rank in range(8):
        fake_world(rank, 8)
        pm = build_mesh(dims, "cpu")
        experts, h, i = 8, 4, 6
        module = nn.Module()
        param = DTensor.from_local(
            torch.zeros(experts // 2, h, i),
            pm.ep_mesh["ep"],
            [Shard(0)],
            run_check=False,
            shape=torch.Size((experts, h, i)),
            stride=torch.empty((experts, h, i), device="meta").stride(),
        )
        module.register_parameter("w", nn.Parameter(param))
        fully_shard(module, mesh=pm.ep_shard_mesh, shard_placement_fn=lambda p: Shard(1))
        assert sorted(module.w.device_mesh.mesh.flatten().tolist()) == sorted(
            pm.ep_mesh.mesh.flatten().tolist()
        )
        assert rank in module.w.device_mesh.mesh.flatten().tolist()


@pytest.mark.parametrize(
    "dims", [ParallelDims(1, 8, 1), ParallelDims(1, 4, 2, cp_ring=2), ParallelDims(2, 4, 1)]
)
def test_no_fold_group_without_ep_pp_or_tp(fake_world, dims, monkeypatch):
    """At pp = tp = 1 and no EP the fold is the world: ``dp_cp`` is not flattened (no extra group), ``data_cp_group`` is WORLD."""
    import torch.distributed as dist
    from torch.distributed.device_mesh import DeviceMesh

    flattened = []
    original = DeviceMesh._flatten
    monkeypatch.setattr(
        DeviceMesh,
        "_flatten",
        lambda self, name=None, *a, **k: (flattened.append(name), original(self, name, *a, **k))[1],
    )
    fake_world(0, 8)
    pm = build_mesh(dims, "cpu")
    assert "dp_cp" not in flattened and sorted(flattened) == ["cp", "dp", "dp_shard_cp"]
    assert pm.dp_cp_mesh is None and pm.ep_mesh is None and pm.data_cp_group is dist.group.WORLD


def test_the_fold_group_is_built_with_pp_tp_or_ep_and_kept_on_the_mesh(fake_world):
    import torch.distributed as dist

    for dims, want in [
        (ParallelDims(1, 4, 1, pp=2), [0, 1, 2, 3]),
        (ParallelDims(1, 4, 1, tp=2), [0, 2, 4, 6]),
        (ParallelDims(1, 8, 1, ep=2), list(range(8))),
    ]:
        fake_world(0, 8)
        pm = build_mesh(dims, "cpu")
        assert pm.dp_cp_mesh is not None
        assert dist.get_process_group_ranks(pm.data_cp_group) == want
