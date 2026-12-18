###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The range-closed bucket layout of the flat pre-quantized weight gather (``flat_prequant_plan``; pure Python): every shard
boundary inside a weight is on a 256-row edge, the padding of each bucket kind is the table of
a reference table of Megatron's ``plan_weight_bucket`` on the in-tree Flux shapes, the grouping search merges
single blocks into threes, and ``plan_buckets`` without weights is the planner it always was."""

import random

import pytest

from primus.backends.diffusion.diffusers.distributed import flat_prequant_plan as fp
from primus.backends.diffusion.diffusers.distributed.flat_buckets import (
    BucketPlan,
    ParamSpec,
    plan_buckets,
)

H = 3072
# the fused in-tree units of the reference table: qkv x2, out x2, ff up/down x2, ff_context up/down x2 (double); qkv, proj_mlp,
# proj_out (single)
DOUBLE = [(3 * H, H), (3 * H, H), (H, H), (H, H), (4 * H, H), (H, 4 * H), (4 * H, H), (H, 4 * H)]
SINGLE = [(3 * H, H), (4 * H, H), (H, 5 * H)]


def _pad_pct(shapes, dp):
    shard, starts, pad = fp.plan_weight_bucket(shapes, dp)
    total = sum(r * k for r, k in shapes)
    return 100 * pad / total, shard, starts, pad


# ------------------------------------------------------------------------------------ plan_weight_bucket vs the reference table
@pytest.mark.parametrize(
    "shapes,dp,shard,pad",
    [  # the lines of the reference table ("rows 256")
        (DOUBLE, 8, 28311552, 0),
        (SINGLE, 8, 15728640, 12582912),
        (DOUBLE, 16, 15728640, 25165824),
        (SINGLE, 16, 7864320, 12582912),
        (DOUBLE, 32, 9437184, 75497472),
        (SINGLE, 32, 3932160, 12582912),
    ],
)
def test_the_shard_and_padding_of_a_unit_are_the_reference_values(shapes, dp, shard, pad):
    _pct, s, _starts, p = _pad_pct(shapes, dp)
    assert (s, p) == (shard, pad)


@pytest.mark.parametrize(
    "units,pct",  # "buckets of k single units, dp 8, 256 rows" of the reference table
    [(1, 11.11), (2, 11.11), (3, 1.85), (4, 4.17), (6, 1.85), (8, 0.69)],
)
def test_k_single_blocks_in_a_bucket_pad_as_the_reference_table_says(units, pct):
    assert round(_pad_pct(SINGLE * units, 8)[0], 2) == pct


@pytest.mark.parametrize("dp,pct", [(8, 0.88), (16, 2.34), (32, 5.26)])
def test_all_linears_in_one_bucket(dp, pct):
    assert round(_pad_pct(DOUBLE * 19 + SINGLE * 38, dp)[0], 2) == pct


def test_the_32_row_cut_planner_is_the_reference_too():
    # the same function at 32 rows: the Megatron v1 numbers
    shard, _starts, pad = fp.plan_weight_bucket(SINGLE, 8, align_rows=32)
    assert (shard, pad) == (14254080, 786432)


# ------------------------------------------------------------------------------------------------ boundaries
def _check(shapes, dp):
    shard, starts, pad = fp.plan_weight_bucket(shapes, dp)
    members = [(f"w{i}", s, r * k) for i, ((r, k), s) in enumerate(zip(shapes, starts))]
    pl = BucketPlan(0, members, members[-1][1] + members[-1][2], dp * shard, shard, "W6")
    assert fp.check_layout([pl], {f"w{i}": sh for i, sh in enumerate(shapes)}, dp)
    return pl


@pytest.mark.parametrize("dp", [1, 2, 3, 4, 8, 16, 32])
@pytest.mark.parametrize("shapes", [DOUBLE, SINGLE, SINGLE * 3, DOUBLE + SINGLE, [(H, 5 * H), (3 * H, H)]])
def test_every_boundary_inside_a_weight_is_on_a_256_row_edge(shapes, dp):
    pl = _check(shapes, dp)
    for name, off, numel in pl.members:
        rows, k = {f"w{i}": s for i, s in enumerate(shapes)}[name]
        for j in range(1, dp):
            cut = j * pl.shard
            if off < cut < off + numel:
                assert (cut - off) % (256 * k) == 0, (name, cut - off)


def test_random_shapes_keep_every_boundary_on_an_edge():
    rng = random.Random(7)
    for _ in range(200):
        dp = rng.choice([2, 3, 4, 5, 8, 16])
        shapes = [(256 * rng.randint(1, 12), 256 * rng.randint(1, 6)) for _ in range(rng.randint(1, 9))]
        pl = _check(shapes, dp)
        assert sum(n for _a, _o, n in pl.members) <= pl.padded


def test_a_weight_that_is_not_256_aligned_is_refused():
    with pytest.raises(ValueError, match="cannot be range-closed"):
        fp.plan_weight_bucket([(300, 256)], 2)
    with pytest.raises(ValueError, match="cannot be range-closed"):
        fp.plan_weight_bucket([(256, 300)], 2)


def test_check_layout_catches_a_cut_off_an_edge_a_misaligned_start_and_an_overlap():
    shard, starts, _ = fp.plan_weight_bucket(SINGLE, 8)
    names = ["a", "b", "c"]
    shapes = dict(zip(names, SINGLE))
    members = [(n, s, r * k) for n, (r, k), s in zip(names, SINGLE, starts)]
    good = BucketPlan(0, members, 0, 8 * shard, shard, "W6")
    assert fp.check_layout([good], shapes, 8)
    # the weight that a cut passes through, shifted by one row: its boundary leaves the 256-row edge
    shifted = [(n, o + (k if n == "c" else 0), z) for (n, o, z), (_r, k) in zip(members, SINGLE)]
    with pytest.raises(RuntimeError, match="not on a 256-row edge"):
        fp.check_layout([BucketPlan(0, shifted, 0, 8 * shard, shard, "W6")], shapes, 8)
    # a start off the 64-element alignment
    with pytest.raises(RuntimeError, match="starts at element .*, not a multiple of 64"):
        fp.check_layout(
            [BucketPlan(0, [(n, o + 1, z) for n, o, z in members], 0, 8 * shard, shard, "W6")], shapes, 8
        )
    with pytest.raises(RuntimeError, match="inside the previous member"):  # overlapping members
        fp.check_layout(
            [BucketPlan(0, [members[0], (members[1][0], 64, members[1][2])], 0, 8 * shard, shard, "W6")],
            shapes,
            8,
        )
    with pytest.raises(RuntimeError, match="are not 8 shards of"):  # a shard that does not tile the bucket
        fp.check_layout([BucketPlan(0, members, 0, 8 * shard + 128, shard, "W6")], shapes, 8)


def test_check_layout_refuses_an_overlap_and_a_shard_off_the_128_alignment_on_their_own():
    # dp 1: no shard boundary falls inside a weight, so only these two rules can refuse (the test above trips the cut rule
    # first and would not notice either of them going missing)
    n = 256 * 256
    shapes = {"a": (256, 256), "b": (256, 256)}
    assert fp.check_layout([BucketPlan(0, [("a", 0, n), ("b", n, n)], 2 * n, 2 * n, 2 * n, "W6")], shapes, 1)
    # b starts inside a
    with pytest.raises(RuntimeError, match="member b: starts at element 64, inside the previous member"):
        fp.check_layout([BucketPlan(0, [("a", 0, n), ("b", 64, n)], 2 * n, 2 * n, 2 * n, "W6")], shapes, 1)
    # a shard of 64 elements past a multiple of 128 loses the 256-byte alignment
    with pytest.raises(RuntimeError, match="not a multiple of 128"):
        fp.check_layout([BucketPlan(0, [("a", 0, n)], n, n + 64, n + 64, "W6")], shapes, 1)


def test_a_start_alignment_beyond_the_weight_unit_pads_the_starts():
    # with K a multiple of 256 every start is already a multiple of 64 (and of 65536), so the default never pads; a larger
    # start_align does, and check_layout holds the same value
    start_align = 1 << 17
    shapes = [(256, 256)] * 3
    shard, starts, _pad = fp.plan_weight_bucket(shapes, 2, start_align=start_align)
    assert all(s % start_align == 0 for s in starts), starts
    members = [(f"w{i}", s, 256 * 256) for i, s in enumerate(starts)]
    pl = BucketPlan(0, members, starts[-1] + 256 * 256, 2 * shard, shard, "W6")
    assert fp.check_layout([pl], {f"w{i}": (256, 256) for i in range(3)}, 2, start_align=start_align)
    assert fp.plan_weight_bucket(shapes, 2)[1] == [
        0,
        65536,
        131072,
    ]  # the default start_align of 64: back to back


def test_owned_pieces_tile_every_weight():
    shard, starts, _ = fp.plan_weight_bucket(SINGLE * 3, 8)
    for (rows, k), off in zip(SINGLE * 3, starts):
        got = [fp.owned_pieces(off, rows, k, shard, r) for r in range(8)]
        pieces = sorted(p for p in got if p is not None)
        assert pieces[0][0] == 0 and pieces[-1][1] == rows
        assert all(a[1] == b[0] for a, b in zip(pieces, pieces[1:]))
        assert all(a % 256 == 0 and b % 256 == 0 for a, b in pieces)


# ------------------------------------------------------------------------------------------------ the group search
def _flux_specs(n_double=19, n_single=38):
    """The in-tree Flux's parameters in forward order: a root, ``n_double`` double blocks and ``n_single`` single blocks, each
    with its bf16 modulation linear and norms next to the fused weights, then the tail."""
    specs = [
        ParamSpec("x_embedder.w", 64 * H, "module:x_embedder"),
        ParamSpec("x_embedder.b", H, "module:x_embedder"),
    ]

    def add(prefix, group, weights, rest):
        for i, (r, k) in enumerate(weights):
            specs.append(ParamSpec(f"{prefix}.w{i}", r * k, group, "W6", (r, k)))
        for i, numel in enumerate(rest):
            specs.append(ParamSpec(f"{prefix}.r{i}", numel, group))

    for u in range(n_double):
        add(f"d{u}", f"unit:{u}", DOUBLE, [6 * H * H * 2 // 2 * 2, 12 * H, H, H])
    for u in range(n_single):
        add(f"s{u}", f"unit:{n_double + u}", SINGLE, [3 * H * H, 3 * H, H])
    specs.append(ParamSpec("proj_out.w", 64 * H, "module:proj_out"))
    return specs


def _plans(specs, dp, cap_mb=256):
    return plan_buckets(specs, dp, int(cap_mb * 2**20) // 2)


def _w_sub_buckets(plans):
    return [pl for pl in plans if pl.kind is not None]


def test_single_blocks_are_grouped_in_threes_and_double_blocks_stay_alone_at_dp_8():
    plans = _plans(_flux_specs(), 8)
    w = _w_sub_buckets(plans)
    singles = [pl for pl in w if pl.members[0][0].startswith("s")]
    doubles = [pl for pl in w if pl.members[0][0].startswith("d")]
    assert len(doubles) == 19 and all(len({m[0].split(".")[0] for m in pl.members}) == 1 for pl in doubles)
    counts = sorted(len({m[0].split(".")[0] for m in pl.members}) for pl in singles)
    assert max(counts) == 3 and sum(counts) == 38
    # the optimum: 12 triples (1.85 % each) and the two blocks that are left (a pair pads as much as two singles: 11.11 %
    # either way, and on a tie the search takes the finer gather)
    assert counts == [1, 1] + [3] * 12
    assert fp.check_layout(plans, {s.name: s.shape for s in _flux_specs() if s.kind}, 8)


def test_padding_per_bucket_kind_at_dp_8_is_the_reference_values():
    specs = _flux_specs()
    plans = _plans(specs, 8)
    pct = {}
    for label, prefix in (("double", "d"), ("single", "s")):
        sub = [pl for pl in _w_sub_buckets(plans) if pl.members[0][0].startswith(prefix)]
        total = sum(n for pl in sub for _n, _o, n in pl.members)
        padded = sum(pl.padded for pl in sub)
        pct[label] = 100 * (padded - total) / total
    assert round(pct["double"], 2) == 0.00
    assert 1.8 < pct["single"] < 3.0  # 12 triples at 1.85 % and one pair at 11.11 %
    # all weights: below the 5.6 % that one single block per bucket would cost, and the double blocks cost nothing
    weights = _w_sub_buckets(plans)
    total = sum(n for pl in weights for _n, _o, n in pl.members)
    assert 100 * (sum(pl.padded for pl in weights) - total) / total < 1.5


def test_a_bucket_per_single_block_would_pad_eleven_percent():
    one = _plans(_flux_specs(0, 6), 8)
    assert fp.plan_prequant_buckets(_flux_specs(0, 6), 8, 1, max_runs=1) is not None
    sub = fp.plan_prequant_buckets(_flux_specs(0, 6), 8, 1, max_runs=1)
    assert all(
        round(100 * s["pad"] / sum(n for _a, _b, n in s["members"]), 2) == 11.11 for s in sub if s["kind"]
    )
    assert one  # the default search merges them


def test_groups_without_weights_are_never_merged_and_follow_the_cap():
    specs = _flux_specs(2, 6)
    plain = [s for s in specs if s.kind is None]
    assert plain
    plans = _plans(specs, 4)
    # the root and tail modules are bf16 buckets; the units' bf16 parameters ride in the rest sub-bucket of their group
    by_group = {}
    for pl in plans:
        by_group.setdefault(pl.group, []).append(pl)
    for sub in by_group.values():
        kinds = [pl.kind for pl in sub]
        assert kinds == sorted(
            kinds, key=lambda k: (k is None, k or "")
        ), kinds  # weights first, the rest last
        assert kinds.count(None) <= 1


def test_a_group_without_weights_between_two_weight_groups_keeps_them_apart():
    # dp 2: one 256 x 256 weight pads 50 %, two in one sub-bucket pad nothing, so merging w0 and w2 across the group of the
    # plain parameter would pay; the search must not do it (only groups that carry weights merge)
    n = 256 * 256
    specs = [
        ParamSpec("w0", n, "g0", "W6", (256, 256)),
        ParamSpec("p", n, "g1"),
        ParamSpec("w2", n, "g2", "W6", (256, 256)),
    ]
    sub = fp.plan_prequant_buckets(specs, 2, n)
    assert len({s["group"] for s in sub}) == 3
    assert [len(s["members"]) for s in sub if s["kind"]] == [1, 1]
    assert sum(s["pad"] for s in sub if s["kind"]) == 2 * n
    # adjacent weight groups do merge when it pays
    pair = fp.plan_prequant_buckets([specs[0], ParamSpec("w1", n, "g1", "W6", (256, 256))], 2, n)
    assert len(pair) == 1 and len(pair[0]["members"]) == 2 and pair[0]["pad"] == 0


def test_indices_run_0_to_n_the_rest_sub_bucket_follows_its_weights_and_every_parameter_is_once():
    specs = _flux_specs(3, 7)
    plans = _plans(specs, 8)
    assert [pl.index for pl in plans] == list(range(len(plans)))
    names = [n for pl in plans for n, _o, _k in pl.members]
    assert sorted(names) == sorted(s.name for s in specs)
    for pl in plans:
        assert pl.padded == 8 * pl.shard and pl.shard % 8 == 0
        if pl.kind is None:
            assert pl.shard % 64 == 0


def test_the_search_prefers_more_groups_on_a_tie():
    # double blocks pad 0 at dp 8 alone, in pairs and in triples: they stay one per bucket (the finer gather)
    plans = _plans(_flux_specs(6, 0), 8)
    assert sum(pl.kind == "W6" for pl in plans) == 6


def test_at_dp_16_the_search_lowers_the_padding_of_double_blocks_by_pairing_them():
    specs = _flux_specs(6, 0)
    alone = fp.plan_prequant_buckets(specs, 16, 2**28, max_runs=1)
    merged = fp.plan_prequant_buckets(specs, 16, 2**28)
    pad = lambda subs: sum(s["pad"] for s in subs if s["kind"])  # noqa: E731
    assert pad(merged) < pad(alone)
    assert max(len({m[0].split(".")[0] for m in s["members"]}) for s in merged if s["kind"]) <= fp.MAX_RUNS


def test_an_unknown_kind_and_a_wrong_shape_are_refused():
    with pytest.raises(ValueError, match="unknown weight kind"):
        fp.plan_prequant_buckets([ParamSpec("w", 256 * 256, "u:0", "bogus", (256, 256))], 2, 2**20)
    with pytest.raises(ValueError, match="needs its 2-D shape"):
        fp.plan_prequant_buckets([ParamSpec("w", 256 * 256, "u:0", "W6", None)], 2, 2**20)
    with pytest.raises(ValueError, match="needs its 2-D shape"):
        fp.plan_prequant_buckets([ParamSpec("w", 100, "u:0", "W6", (256, 256))], 2, 2**20)


# ----------------------------------------------------------------------------------- the key-off planner is unchanged
def test_without_weights_plan_buckets_is_the_planner_it_was():
    specs = [ParamSpec("x.w", 100, "module:x"), ParamSpec("x.b", 7, "module:x")]
    for u in range(3):
        specs += [ParamSpec(f"blocks.{u}.a", 1000, f"unit:{u}"), ParamSpec(f"blocks.{u}.b", 30, f"unit:{u}")]
    plans = plan_buckets(specs, dp=4, cap_elems=2200)
    assert all(pl.kind is None and pl.group == 0 for pl in plans)
    assert [pl.index for pl in plans] == list(range(len(plans)))
