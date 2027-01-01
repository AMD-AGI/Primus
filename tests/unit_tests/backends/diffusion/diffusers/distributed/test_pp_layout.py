###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``resolve_layout``: the stage layout of pipeline parallelism (default rule, first / last stage blocks, explicit
split, cost balance), its refusals, the cost model and the setup report. Single process, no process group."""

import itertools
import math
import random

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.distributed.pp import (  # noqa: E402
    PpConfig,
    split_blocks,
    trim_to_stage,
    validate_pp,
)
from primus.backends.diffusion.diffusers.distributed.pp_layout import (  # noqa: E402
    PpCosts,
    PpStats,
    collect_stats,
    layout_report,
    resolve_layout,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)


def cfg(**kw):
    return PpConfig(**kw)


def sizes(layout):
    return [len(s) for s in layout]


def _old_split_blocks(n, pp):
    """The rule the code had before ``resolve_layout`` (copied as the oracle of the default path)."""
    base, rem = divmod(n, pp)
    out = [base] * pp
    for stage in list(range(1, pp - 1)) + [0, pp - 1]:
        if rem == 0:
            break
        out[stage] += 1
        rem -= 1
    return out


# ---------------------------------------------------------------- the default rule is unchanged


def test_the_default_layout_is_the_old_rule_for_every_size():
    for pp in range(1, 17):
        for n in range(pp, 70):
            layout = resolve_layout(n, pp)
            assert sizes(layout) == _old_split_blocks(n, pp), (n, pp)
            assert list(itertools.chain(*layout)) == list(range(n))
            assert resolve_layout(n, pp, cfg()) == layout  # an all-default PpConfig is the same
            assert resolve_layout(n, pp, cfg(balance="even")) == layout
            assert split_blocks(n, pp) == layout


def test_an_explicit_split_is_what_it_says_and_split_blocks_keeps_its_errors():
    assert sizes(resolve_layout(10, 2, cfg(split=(3, 7)))) == [3, 7]
    assert sizes(split_blocks(10, 2, [3, 7])) == [3, 7]
    with pytest.raises(ValueError, match="summing to the block count"):
        split_blocks(10, 2, [3, 6])
    with pytest.raises(ValueError, match="pp_size"):
        split_blocks(10, 3, [5, 5])
    with pytest.raises(ValueError, match="fewer than pp_size"):
        split_blocks(3, 4)


# ---------------------------------------------------------------- first / last stage blocks


@pytest.mark.parametrize(
    "n,pp,first,last,expect",
    [
        (40, 4, 5, 5, [5, 15, 15, 5]),
        (30, 4, 4, None, [4, 9, 9, 8]),  # the remainder goes to the free middle stages first
        (10, 3, None, 2, [4, 4, 2]),
        (11, 3, None, 2, [4, 5, 2]),  # the remainder goes to the free middle stage
        (11, 2, None, 2, [9, 2]),
        (8, 2, 3, 5, [3, 5]),
        (8, 2, 3, None, [3, 5]),
        (8, 2, None, 3, [5, 3]),
        (7, 3, 2, 2, [2, 3, 2]),
        (160, 16, 8, 8, [8] + [11] * 4 + [10] * 10 + [8]),  # 144 blocks over 14 middle stages
    ],
)
def test_first_and_last_stage_blocks_are_fixed_and_the_rest_is_even(n, pp, first, last, expect):
    layout = resolve_layout(n, pp, cfg(first_stage_blocks=first, last_stage_blocks=last))
    assert sizes(layout) == expect
    assert list(itertools.chain(*layout)) == list(range(n))


# ---------------------------------------------------------------- refusals (one pair each: accept / refuse)


def test_virtual_stages_other_than_one_or_two_is_not_supported_yet():
    assert sizes(resolve_layout(8, 2, cfg(virtual_stages=1))) == [4, 4]
    assert sizes(resolve_layout(8, 4, cfg(virtual_stages=2))) == [
        2,
        2,
        2,
        2,
    ]  # the layout of the 2 x 2 stages
    with pytest.raises(ValueError, match="not supported yet"):
        resolve_layout(8, 2, cfg(virtual_stages=3))
    with pytest.raises(ValueError, match="virtual_stages must be"):
        resolve_layout(8, 2, cfg(virtual_stages=0))
    with pytest.raises(ValueError, match="virtual_stages must be"):
        resolve_layout(8, 2, cfg(virtual_stages=True))


@pytest.mark.parametrize(
    "n,pp,kw,match",
    [
        (8, 3, dict(split=(2, 3, 3), first_stage_blocks=2), "both set"),
        (8, 3, dict(split=(2, 3, 3), last_stage_blocks=2), "both set"),
        (8, 3, dict(split=(2, 3, 3), prologue_cost=1.0), "explicit split"),
        (8, 3, dict(split=(2, 3, 3), epilogue_cost=1.0), "explicit split"),
        (8, 3, dict(split=(2, 3, 3), balance="cost"), "split and .*balance both set"),
        (8, 3, dict(split=(2, 3, 2)), "summing to the block count"),  # sum mismatch
        (8, 3, dict(split=(4, 4)), "pp_size"),  # wrong length
        (8, 3, dict(split=(0, 4, 4)), "counts >= 1"),  # a zero-block stage
        (8, 3, dict(first_stage_blocks=0), "must be >= 1"),
        (8, 3, dict(last_stage_blocks=-1), "must be >= 1"),
        (8, 3, dict(first_stage_blocks=2.5), "must be an integer"),
        (8, 3, dict(first_stage_blocks=True), "must be an integer"),
        (8, 3, dict(first_stage_blocks=4, last_stage_blocks=4), "other stage"),  # nothing left for stage 1
        (8, 3, dict(first_stage_blocks=7), "other stage"),
        (8, 2, dict(first_stage_blocks=3, last_stage_blocks=3), "no other stage"),  # sum mismatch at pp=2
        (8, 4, dict(first_stage_blocks=6), "every stage needs at least one block"),
        (3, 4, dict(), "fewer than pp_size"),
        (8, 3, dict(prologue_cost=1.0), "balance: cost"),  # balance: even has no use for the costs
        (8, 3, dict(epilogue_cost=1.0), "balance: cost"),
        (8, 3, dict(balance="memory"), "balance must be one of"),
        (8, 3, dict(balance="cost", prologue_cost=-1.0), "must be 'auto' or a number"),
        (8, 3, dict(balance="cost", epilogue_cost=float("nan")), "must be 'auto' or a number"),
        (8, 3, dict(balance="cost"), "needs the per-block costs"),
        (8, 1, dict(first_stage_blocks=2), "pp_size > 1"),
    ],
)
def test_impossible_layouts_are_refused_with_a_readable_message(n, pp, kw, match):
    with pytest.raises(ValueError, match=match):
        resolve_layout(n, pp, cfg(**kw))


def test_the_accepted_neighbours_of_the_refusals():
    assert sizes(resolve_layout(8, 3, cfg(first_stage_blocks=3, last_stage_blocks=4))) == [3, 1, 4]
    assert sizes(resolve_layout(8, 2, cfg(first_stage_blocks=3, last_stage_blocks=5))) == [3, 5]
    assert sizes(resolve_layout(8, 3, cfg(split=(2, 3, 3)))) == [2, 3, 3]
    assert sizes(resolve_layout(8, 3, cfg(balance="cost", prologue_cost=1.0), PpCosts((1.0,) * 8))) == [
        2,
        3,
        3,
    ]
    assert resolve_layout(8, 1, cfg()) == [list(range(8))]


def test_bad_costs_are_refused():
    cfg_cost = cfg(balance="cost")
    with pytest.raises(ValueError, match="8 blocks"):
        resolve_layout(8, 2, cfg_cost, PpCosts((1.0,) * 7))
    with pytest.raises(ValueError, match="finite"):
        resolve_layout(8, 2, cfg_cost, PpCosts((1.0,) * 7 + (float("nan"),)))
    with pytest.raises(ValueError, match="finite"):
        resolve_layout(8, 2, cfg_cost, PpCosts((1.0,) * 7 + (-1.0,)))


# ---------------------------------------------------------------- balance: cost


def _bottleneck(layout, costs, pro, epi):
    per = [sum(costs[i] for i in ids) for ids in layout]
    per[0] += pro
    per[-1] += epi
    return max(per)


def _brute(costs, pp, pro, epi, first=None, last=None):
    n, best = len(costs), math.inf
    for cuts in itertools.combinations(range(1, n), pp - 1):
        bounds = (0,) + cuts + (n,)
        ss = [b - a for a, b in zip(bounds, bounds[1:])]
        if (first is not None and ss[0] != first) or (last is not None and ss[-1] != last):
            continue
        layout = [list(range(a, b)) for a, b in zip(bounds, bounds[1:])]
        best = min(best, _bottleneck(layout, costs, pro, epi))
    return best


def test_cost_balance_is_optimal_against_brute_force_on_random_hand_sized_cases():
    rng = random.Random(0)
    for _ in range(150):
        pp = rng.randint(2, 5)
        n = rng.randint(pp, 11)
        costs = [rng.choice([0.0, 0.5, 1.0, 2.0, 3.5, 7.0]) for _ in range(n)]
        pro, epi = rng.choice([0.0, 0.5, 2.0, 6.0]), rng.choice([0.0, 1.0, 4.0])
        c = PpCosts(tuple(costs), pro, epi)
        layout = resolve_layout(n, pp, cfg(balance="cost"), c)
        assert list(itertools.chain(*layout)) == list(range(n)) and all(layout)
        assert _bottleneck(layout, costs, pro, epi) == pytest.approx(_brute(costs, pp, pro, epi)), (
            costs,
            pp,
            pro,
            epi,
            layout,
        )


def test_cost_balance_with_fixed_ends_is_optimal_over_the_free_stages():
    rng = random.Random(1)
    for _ in range(120):
        pp = rng.randint(3, 5)
        n = rng.randint(pp + 2, 12)
        costs = [rng.choice([0.5, 1.0, 2.0, 3.0]) for _ in range(n)]
        pro, epi = rng.choice([0.0, 1.0, 3.0]), rng.choice([0.0, 2.0])
        first = rng.choice([None, rng.randint(1, 2)])
        last = rng.choice([None, rng.randint(1, 2)])
        if n - (first or 0) - (last or 0) < pp - (first is not None) - (last is not None):
            continue
        layout = resolve_layout(
            n,
            pp,
            cfg(balance="cost", first_stage_blocks=first, last_stage_blocks=last),
            PpCosts(tuple(costs), pro, epi),
        )
        assert (first is None or len(layout[0]) == first) and (last is None or len(layout[-1]) == last)
        # the fixed stages are not optimised; the free ones carry what is left as evenly as the costs allow
        free_best = _brute_free(costs, pp, pro, epi, first, last)
        got = _bottleneck_free(layout, costs, pro, epi, first, last)
        assert got == pytest.approx(free_best), (costs, pp, first, last, layout)


def _free_cost(layout, costs, pro, epi, first, last):
    per = [sum(costs[i] for i in ids) for ids in layout]
    per[0] += pro
    per[-1] += epi
    lo = 0 if first is None else 1
    hi = len(per) if last is None else len(per) - 1
    return per[lo:hi]


def _bottleneck_free(layout, costs, pro, epi, first, last):
    return max(_free_cost(layout, costs, pro, epi, first, last))


def _brute_free(costs, pp, pro, epi, first, last):
    n, best = len(costs), math.inf
    for cuts in itertools.combinations(range(1, n), pp - 1):
        bounds = (0,) + cuts + (n,)
        ss = [b - a for a, b in zip(bounds, bounds[1:])]
        if (first is not None and ss[0] != first) or (last is not None and ss[-1] != last):
            continue
        layout = [list(range(a, b)) for a, b in zip(bounds, bounds[1:])]
        best = min(best, _bottleneck_free(layout, costs, pro, epi, first, last))
    return best


def test_cost_balance_hand_cases():
    # Flux-like: 4 expensive blocks then 8 cheap ones: parameters would split 6/6, FLOPs split 4/8
    flux = PpCosts((2.0,) * 4 + (1.0,) * 8)
    assert resolve_layout(12, 2, cfg(balance="cost"), flux) == [list(range(4)), list(range(4, 12))]
    # a heavy prologue moves a block off stage 0: [3, 5] and [2, 6] both peak at 6 (loads 6/5 and 5/6); the
    # even rule gives the odd block to stage 0 before the last stage
    assert sizes(resolve_layout(8, 2, cfg(balance="cost"), PpCosts((1.0,) * 8, prologue=3.0))) == [3, 5]
    assert sizes(resolve_layout(8, 2, cfg(balance="cost"), PpCosts((1.0,) * 8, prologue=5.0))) == [2, 6]
    # the config weight is in block-equivalents of the mean block, and overrides the model's own prologue cost
    assert sizes(
        resolve_layout(8, 2, cfg(balance="cost", prologue_cost=5.0), PpCosts((1.0,) * 8, prologue=0.0))
    ) == [
        2,
        6,
    ]
    assert sizes(
        resolve_layout(8, 2, cfg(balance="cost", prologue_cost=0.0), PpCosts((1.0,) * 8, prologue=9.0))
    ) == [
        4,
        4,
    ]
    # equal costs, no extras: [3, 2, 2], [2, 3, 2] and [1, 3, 3] all peak at 3; the most even loads win, and the
    # remainder goes by the even rule (the middle stage), so the ends stay the lighter ones
    assert sizes(resolve_layout(7, 3, cfg(balance="cost"), PpCosts((1.0,) * 7))) == [2, 3, 2]
    # all zero costs fall back to one unit per block
    assert sum(sizes(resolve_layout(6, 3, cfg(balance="cost"), PpCosts((0.0,) * 6)))) == 6
    # a MoE-like mix: a heavy block every 4th, the cost list is injected as is
    moe = PpCosts(tuple(3.0 if i % 4 == 3 else 1.0 for i in range(16)))
    layout = resolve_layout(16, 4, cfg(balance="cost"), moe)
    assert _bottleneck(layout, moe.blocks, 0, 0) == pytest.approx(_brute(moe.blocks, 4, 0, 0))


def test_split_with_any_balance_is_refused_and_split_alone_is_accepted():
    costs = PpCosts((1.0,) * 8)
    assert sizes(resolve_layout(8, 2, cfg(split=(1, 7)), costs)) == [1, 7]
    with pytest.raises(ValueError, match="split and .*balance both set"):
        resolve_layout(8, 2, cfg(balance="cost", split=(1, 7)), costs)


TIE_CASES = [
    # (n, pp, first, last, expected): the ends stay lighter and the middle stages take the remainder, as `even`
    (40, 4, 8, None, [8, 11, 11, 10]),  # the review's case: was 8/10/11/11 (the last stage the heaviest)
    (41, 5, 8, None, [8, 9, 8, 8, 8]),  # was 8/6/9/9/9: all the slack on stage 1
    (41, 4, None, None, [10, 11, 10, 10]),  # equal to `even`; was 8/11/11/11
    (40, 4, None, 8, [10, 11, 11, 8]),
    (7, 3, None, None, [2, 3, 2]),
    (8, 3, None, None, [3, 3, 2]),
    (9, 2, None, None, [5, 4]),
]


@pytest.mark.parametrize("n,pp,first,last,expect", TIE_CASES)
def test_cost_balance_with_equal_costs_is_the_even_rule_and_keeps_the_ends_light(n, pp, first, last, expect):
    base = dict(first_stage_blocks=first, last_stage_blocks=last)
    cost = resolve_layout(n, pp, cfg(balance="cost", **base), PpCosts((1.0,) * n))
    even = resolve_layout(n, pp, cfg(**base))
    assert sizes(cost) == expect
    assert cost == even


def test_cost_balance_equals_the_even_rule_for_every_size_with_equal_costs():
    for pp in range(2, 9):
        for n in range(pp, 50):
            costs = PpCosts((1.0,) * n)
            assert resolve_layout(n, pp, cfg(balance="cost"), costs) == resolve_layout(n, pp), (n, pp)
            for first in (1, 3):
                if n - first >= pp - 1:
                    got = resolve_layout(n, pp, cfg(balance="cost", first_stage_blocks=first), costs)
                    assert got == resolve_layout(n, pp, cfg(first_stage_blocks=first)), (n, pp, first)


# ---------------------------------------------------------------- the model's costs and the report


def _tiny(layers=8):
    torch.manual_seed(0)
    return tm.TinyWan(**dict(tm.WAN_CONFIG, num_layers=layers))


def test_collect_stats_counts_blocks_prologue_epilogue_and_works_on_the_meta_device():
    model = _tiny()
    stats = collect_stats(model, model.pp_plan(), list(model.blocks))
    assert len(stats.costs.blocks) == 8 and len(set(stats.costs.blocks)) == 1  # homogeneous blocks
    assert stats.costs.prologue > 0 and stats.costs.epilogue > 0
    assert sum(stats.block_params) + stats.prologue_params + stats.epilogue_params == sum(
        p.numel() for p in model.parameters()
    )
    with torch.device("meta"):
        meta = tm.TinyWan(**dict(tm.WAN_CONFIG, num_layers=8))
    assert collect_stats(meta, meta.pp_plan(), list(meta.blocks)) == stats


def test_a_model_hook_overrides_the_costs():
    model = _tiny(layers=4)
    model.pp_block_costs = lambda: PpCosts((1.0, 1.0, 1.0, 5.0), 0.0, 0.0)
    stats = collect_stats(model, model.pp_plan(), list(model.blocks))
    assert stats.costs.blocks == (1.0, 1.0, 1.0, 5.0)
    model.pp_block_costs = lambda: PpCosts((1.0,), 0.0, 0.0)
    with pytest.raises(ValueError, match="4 blocks"):
        collect_stats(model, model.pp_plan(), list(model.blocks))
    model.pp_block_costs = lambda: [1.0] * 4
    with pytest.raises(ValueError, match="PpCosts"):
        collect_stats(model, model.pp_plan(), list(model.blocks))


def test_trim_to_stage_uses_the_cost_balance_and_reports_the_layout():
    c = cfg(balance="cost", first_stage_blocks=2, last_stage_blocks=2)
    seen = []
    for k in range(3):
        m = _tiny()
        trim_to_stage(m, k, 3, cfg=c, shard=2)
        seen.append(sizes(m.pp_layout))
        assert m.pp_layout == [[0, 1], [2, 3, 4, 5], [6, 7]]
        report = m.pp_layout_report
    assert seen[0] == [2, 4, 2]
    assert report[0].startswith("pipeline layout: 3 stages, 8 blocks, rule first/last + balance:cost")
    assert [line.split(":")[0].strip() for line in report[1:]] == ["stage 0", "stage 1", "stage 2"]
    assert "blocks 2-5 (4)" in report[2] and "FLOP share" in report[2] and "GB" in report[2]
    shares = [float(line.split("FLOP share ")[1].split("%")[0]) for line in report[1:]]
    assert sum(shares) == pytest.approx(100.0, abs=0.3)


def test_a_two_list_plan_is_laid_out_over_the_concatenation_with_fixed_ends_and_with_cost_balance():
    """Layouts count blocks over the lists of ``PpPlan.blocks`` in execution order (joint, then solo); each list keeps its
    stage's share under the original index within that list."""
    from tests.unit_tests.backends.diffusion.diffusers.distributed.test_pp_unit import (
        _TwoLists,
    )

    fixed = cfg(first_stage_blocks=1, last_stage_blocks=1)
    kept = []
    for k in range(3):
        m = _TwoLists()  # 2 joint + 3 solo blocks
        trim_to_stage(m, k, 3, cfg=fixed)
        assert m.pp_layout == [[0], [1, 2, 3], [4]]
        kept.append((list(m.joint), list(m.solo)))
    assert kept == [(["0"], []), (["1"], ["0", "1"]), ([], ["2"])]
    for k in range(
        2
    ):  # the cost balance sees the five blocks as one list: the heavy last block gets a stage alone
        m = _TwoLists()
        m.pp_block_costs = lambda: PpCosts((1.0, 1.0, 1.0, 1.0, 4.0), 0.0, 0.0)
        trim_to_stage(m, k, 2, cfg=cfg(balance="cost"))
        assert m.pp_layout == [[0, 1, 2, 3], [4]]


def test_the_default_path_trims_exactly_as_before():
    for pp in (2, 3, 4):
        for k in range(pp):
            a, b = _tiny(), _tiny()
            trim_to_stage(a, k, pp)
            trim_to_stage(b, k, pp, cfg=cfg())
            assert a.pp_layout == b.pp_layout == resolve_layout(8, pp)
            assert list(a.state_dict()) == list(b.state_dict())


def test_layout_report_lines():
    stats = PpStats(PpCosts((1.0, 1.0, 1.0, 1.0), prologue=2.0, epilogue=0.0), (10,) * 4, 5, 3)
    lines = layout_report([[0, 1], [2, 3]], stats, cfg(balance="cost"), shard=8, schedule="1f1b")
    assert "rule balance:cost" in lines[0] and "shard 8" in lines[0]
    assert "FLOP share 66.7%" in lines[1] and "FLOP share 33.3%" in lines[2]
    assert "<=2" in lines[1] and "<=1" in lines[2]
    assert "M" in layout_report([[0, 1], [2, 3]], stats, schedule="gpipe")[1]


@pytest.mark.parametrize("schedule", ["zbv", "dualpipev"])
def test_layout_report_does_not_print_the_1f1b_bound_for_the_v_schedules(schedule):
    stats = PpStats(PpCosts((1.0, 1.0, 1.0, 1.0), prologue=2.0, epilogue=0.0), (10,) * 4, 5, 3)
    lines = layout_report([[0, 1], [2, 3]], stats, shard=8, schedule=schedule)
    assert "micro-batches in flight n/a" in lines[1] and "micro-batches in flight n/a" in lines[2]
    assert "<=" not in lines[1] + lines[2]
    assert (
        "micro-batches in flight <=2" in layout_report([[0, 1], [2, 3]], stats, shard=8, schedule="1f1b")[1]
    )


def _with_experts(model, rows=4, dim=64):
    """Give every block a 3-D parameter on a module the FLOP counter does not count (an expert weight run by bmm)."""
    for blk in model.blocks:
        blk.experts = torch.nn.Module()
        blk.experts.weight = torch.nn.Parameter(torch.zeros(rows, dim, dim))
    return model


def test_cost_balance_is_refused_when_expert_weights_hide_the_flops():
    c = cfg(balance="cost", first_stage_blocks=2, last_stage_blocks=2)
    model = _with_experts(_tiny())
    stats = collect_stats(model, model.pp_plan(), list(model.blocks))
    assert all(b > 0 for b in stats.blind_params) and not stats.model_costs
    with pytest.raises(ValueError, match="pp_block_costs"):
        trim_to_stage(model, 1, 3, cfg=c)
    # the same model is fine with balance: even, a split, or its own costs
    trim_to_stage(_with_experts(_tiny()), 1, 3, cfg=cfg(first_stage_blocks=2, last_stage_blocks=2))
    trim_to_stage(_with_experts(_tiny()), 1, 3, cfg=cfg(split=(2, 4, 2)))
    own = _with_experts(_tiny())
    own.pp_block_costs = lambda: PpCosts((1.0,) * 8, 0.0, 0.0)
    trim_to_stage(own, 1, 3, cfg=c)
    assert own.pp_layout == [[0, 1], [2, 3, 4, 5], [6, 7]]


def test_a_dense_model_passes_the_cost_guard():
    model = _tiny()
    stats = collect_stats(model, model.pp_plan(), list(model.blocks))
    # Wan's 3-D scale_shift_table counts as uncounted, but it is a sliver of the block
    assert all(b / p < 0.05 for b, p in zip(stats.blind_params, stats.block_params))
    trim_to_stage(model, 0, 3, cfg=cfg(balance="cost", first_stage_blocks=2, last_stage_blocks=2))


def test_the_cost_guard_threshold():
    from primus.backends.diffusion.diffusers.distributed.pp_layout import (
        check_costs_visible,
    )

    costs = PpCosts((1.0, 1.0))
    check_costs_visible(
        PpStats(costs, (100, 100), blind_params=(5, 0))
    )  # exactly at the threshold is still small
    with pytest.raises(ValueError, match="block 1"):
        check_costs_visible(PpStats(costs, (100, 100), blind_params=(0, 6)))
    check_costs_visible(PpStats(costs, (100, 100), blind_params=(90, 90), model_costs=True))


def test_the_memory_column_follows_reshard_after_forward_and_the_expert_shard():
    stats = PpStats(
        PpCosts((1.0,) * 4), (1_000_000_000,) * 4, 0, 0, blind_params=(0, 0, 500_000_000, 500_000_000)
    )
    layout = [[0, 1], [2, 3]]

    def gb(line):
        return float(line.split("projected memory ")[1].split(" GB")[0])

    gathered = layout_report(layout, stats, shard=8, reshard_after_forward=False)
    resharded = layout_report(layout, stats, shard=8, reshard_after_forward=True)
    assert "unsharded gathered" in gathered[0] and "reshard_after_forward: true" in resharded[0]
    assert gb(gathered[1]) == pytest.approx((16 * 2e9 / 8 + 6 * 2e9) / 1e9, abs=0.05)  # dense stage
    assert gb(resharded[1]) == pytest.approx(16 * 2e9 / 8 / 1e9, abs=0.05)
    # stage 1: 1e9 dense / 8 and 1e9 expert parameters / 2 (the expert shard, not dp_shard)
    ep = layout_report(layout, stats, shard=8, reshard_after_forward=True, expert_shard=2)
    assert gb(ep[2]) == pytest.approx(16 * (1e9 / 8 + 1e9 / 2) / 1e9, abs=0.05)
    assert gb(layout_report(layout, stats, shard=8, reshard_after_forward=True)[2]) == pytest.approx(
        16 * 2e9 / 8 / 1e9, abs=0.05
    )


def test_trim_to_stage_reports_the_resolved_reshard_setting():
    m = _tiny()
    trim_to_stage(m, 0, 2, cfg=cfg(), shard=2, reshard_after_forward=True)
    assert "reshard_after_forward: true" in m.pp_layout_report[0]
    m = _tiny()
    trim_to_stage(m, 0, 2, cfg=cfg(), shard=2)
    assert "unsharded gathered" in m.pp_layout_report[0]


# ---------------------------------------------------------------- the keys: parsing and refusals at setup


def _validate(pp=2, **kw):
    base = dict(
        sharding="zero3", cp=1, tp=1, lora=False, quantized=False, grad_accum=4, objective="flow_matching"
    )
    base.update(kw)
    return validate_pp(pp, **base)


def _load(**sections):
    from primus.backends.diffusion.diffusers import options

    options.load(sections)


def test_the_keys_parse_and_default_to_the_old_behaviour(fresh_options):
    _load(primus_diffusion_pp={"schedule": "1f1b"})
    c = PpConfig.from_options()
    assert (c.virtual_stages, c.first_stage_blocks, c.last_stage_blocks, c.balance) == (1, None, None, "even")
    assert c.prologue_cost is None and c.epilogue_cost is None
    _load(
        primus_diffusion_pp={
            "first_stage_blocks": 2,
            "last_stage_blocks": "3",
            "balance": "Cost",
            "prologue_cost": "auto",
            "epilogue_cost": 0.5,
            "virtual_stages": 1,
        }
    )
    c = PpConfig.from_options()
    assert (c.first_stage_blocks, c.last_stage_blocks, c.balance) == (2, 3, "cost")
    assert (c.prologue_cost, c.epilogue_cost) == (None, 0.5)
    _validate()  # all accepted at setup


@pytest.mark.parametrize(
    "section,match",
    [
        ({"virtual_stages": 3}, "not supported yet"),
        ({"balance": "memory"}, "balance must be one of"),
        ({"first_stage_blocks": 0}, "first_stage_blocks must be >= 1"),
        ({"prologue_cost": -1}, "prologue_cost must be"),
        ({"epilogue_cost": "heavy"}, "epilogue_cost must be a number"),
        ({"first_stage_blocks": "x"}, "must be an integer"),
    ],
)
def test_bad_values_are_refused_at_setup(fresh_options, section, match):
    _load(primus_diffusion_pp=section)
    with pytest.raises(ValueError, match=match):
        _validate()


@pytest.mark.parametrize(
    "section,match",
    [
        ({"split": [2, 2], "first_stage_blocks": 1}, "split and .*first_stage_blocks"),
        ({"split": [2, 2], "last_stage_blocks": 1}, "split and .*first_stage_blocks"),
        ({"split": [2, 2], "balance": "cost"}, "split and .*balance both set"),
        ({"split": [2, 2], "balance": "even"}, "split and .*balance both set"),  # any explicit balance
        ({"split": [2, 2], "prologue_cost": 1.0}, "explicit split"),
        ({"split": [2, 2], "epilogue_cost": 2}, "explicit split"),
        ({"prologue_cost": 1.0}, "balance: cost"),
        ({"balance": "even", "epilogue_cost": 2}, "balance: cost"),
    ],
)
def test_config_only_layout_conflicts_fail_at_setup(fresh_options, section, match):
    _load(primus_diffusion_pp=section)
    with pytest.raises(ValueError, match=match):
        _validate()


@pytest.mark.parametrize(
    "section",
    [
        {"split": [2, 2]},
        {"split": [2, 2], "schedule": "gpipe"},
        {"first_stage_blocks": 1, "last_stage_blocks": 1, "balance": "cost", "prologue_cost": 1.0},
        {"balance": "cost", "epilogue_cost": "auto"},
        {"balance": "even", "first_stage_blocks": 2},
    ],
)
def test_the_accepted_neighbours_of_the_setup_conflicts(fresh_options, section):
    _load(primus_diffusion_pp=section)
    _validate()


def test_the_new_keys_need_pp_size_above_one(fresh_options):
    """The layout keys and ``split`` are refused without pipeline parallelism; ``schedule`` and ``stage_metadata`` are not."""
    _load(primus_diffusion_pp={"balance": "even"})
    with pytest.raises(ValueError, match="pp_size > 1"):
        _validate(pp=1)
    _load(primus_diffusion_pp={"split": [2, 2]})
    with pytest.raises(ValueError, match="split.*pp_size > 1"):
        _validate(pp=1)
    _validate(pp=2)
    _load(primus_diffusion_pp={"schedule": "1f1b", "stage_metadata": "dynamic"})
    _validate(pp=1)  # these two keys set alone keep being ignored without pp


def test_the_lighter_ends_example_config_gives_8_12_12_8_over_the_40_blocks_of_wan_14b():
    import pathlib

    import yaml

    root = pathlib.Path(__file__).resolve()
    while not (root / "examples" / "diffusion").is_dir():
        root = root.parent
    path = root / "examples/diffusion/configs/MI355X/pp/wan2.1_t2v_14b_diffusers-pp4_dp2_m8-lightends.yaml"
    section = yaml.safe_load(path.read_text())["modules"]["pre_trainer"]["overrides"]["primus_diffusion_pp"]
    assert "balance" not in section  # both ends fixed and homogeneous blocks: there is nothing to balance
    assert sizes(resolve_layout(40, 4, cfg(**{k: section[k] for k in section if k != "schedule"}))) == [
        8,
        12,
        12,
        8,
    ]
    assert sizes(
        resolve_layout(
            40, 4, cfg(first_stage_blocks=8, last_stage_blocks=8, balance="cost"), PpCosts((1.0,) * 40)
        )
    ) == [8, 12, 12, 8]
