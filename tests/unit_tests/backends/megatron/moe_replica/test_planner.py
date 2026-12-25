###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""CPU tests of the replica planners and the logical -> physical remap."""

import json
from pathlib import Path

import pytest
import torch

from primus.backends.megatron.core.transformer.moe.replica import (
    PlanInputs,
    PlanPolicy,
    alloc_fractions,
    check_policy,
    make_plan,
    needs_nodes,
    owner_alloc,
    physical_counts,
    plan_moonep,
    prepare,
    remap_topk,
    replica_costs,
    resplit_alloc,
    resplit_if_balanced,
    slot_lookup,
)
from primus.backends.megatron.core.transformer.moe.replica.planner import _alloc_tensor


def zipf_topk(R, S, K, E, alpha, seed):
    g = torch.Generator().manual_seed(seed)
    p = torch.arange(1, E + 1, dtype=torch.float64).pow(-alpha)
    p = p[torch.randperm(E, generator=g)]
    logp = torch.log(p / p.sum()).float()
    out = []
    for _ in range(R):
        u = torch.rand(S, E, generator=g).clamp_(1e-20, 1 - 1e-7)
        out.append(torch.topk(logp + -torch.log(-torch.log(u)), K, dim=-1).indices)
    return torch.stack(out)  # [R, S, K]


def counts_of(topk, E):
    return torch.stack([torch.bincount(t.reshape(-1), minlength=E) for t in topk])


CASES = [(8, 512, 8, 64, a) for a in (0.0, 0.6, 1.2)] + [(4, 256, 2, 8, 0.9), (8, 1024, 8, 256, 0.9)]


def check_alloc(alloc, counts):
    assert torch.equal(alloc.sum(dim=1), counts.sum(dim=0)), "per-expert rows not conserved"
    assert bool((alloc >= 0).all())


@pytest.mark.parametrize("R,S,K,E,alpha", CASES)
def test_moonep_exact(R, S, K, E, alpha):
    topk = zipf_topk(R, S, K, E, alpha, seed=1)
    counts = counts_of(topk, E)
    plan = make_plan("moonep", counts, num_slots=E // R)
    check_alloc(plan.alloc, counts)
    assert bool((plan.rank_loads() == S * K).all()), "moonep must give every rank exactly S*K rows"
    assert int((plan.slot_expert >= 0).sum(dim=1).max()) <= E // R


# plan_moonep before its fill loop moved into _moonep_alloc (copied, _argmax / _argmin inlined): the plans must stay
# bit-identical
def _reference_plan_moonep(counts, cap=None):
    R, E = counts.shape
    L = E // R
    cnt = counts.sum(dim=0).tolist()
    total = sum(cnt)
    if cap is None:
        if total % R:
            raise ValueError("moonep needs the same number of routed rows on every rank")
        cap = total // R
    balance = [sum(cnt[h * L : (h + 1) * L]) - cap for h in range(R)]
    quota = [[0] * R for _ in range(R)]
    while True:
        h = max(range(R), key=balance.__getitem__)
        u = min(range(R), key=balance.__getitem__)
        if balance[h] <= 0:
            break
        move = -balance[u]
        quota[h][u] = move
        balance[h] -= move
        balance[u] = 0
    own = list(cnt)
    moves = {}
    for h in range(R):
        remaining = cnt[h * L : (h + 1) * L]
        q = list(quota[h])
        while True:
            d = max(range(R), key=q.__getitem__)
            if q[d] <= 0:
                break
            le = max(range(L), key=remaining.__getitem__)
            take = min(remaining[le], q[d])
            e = h * L + le
            moves[(e, d)] = moves.get((e, d), 0) + take
            own[e] -= take
            remaining[le] -= take
            q[d] -= take
    return _alloc_tensor(own, R, moves)


@pytest.mark.parametrize("R,S,K,E,alpha", CASES + [(16, 4096, 8, 256, 0.9), (16, 2048, 8, 128, 1.2)])
@pytest.mark.parametrize("seed", [1, 2])
def test_moonep_matches_the_planner_before_the_split(R, S, K, E, alpha, seed):
    counts = counts_of(zipf_topk(R, S, K, E, alpha, seed=seed), E)
    want = _reference_plan_moonep(counts)
    assert torch.equal(plan_moonep(counts), want)
    assert torch.equal(make_plan("moonep", counts, num_slots=E // R).alloc, want)
    # an explicit cap above the mean: some ranks stay below it
    cap = S * K + S
    assert torch.equal(plan_moonep(counts, cap), _reference_plan_moonep(counts, cap))


def test_moonep_rejects_uneven_rows():
    counts = torch.ones(4, 8, dtype=torch.int64)
    counts[0, 0] += 1
    with pytest.raises(ValueError, match="same number of routed rows on every rank"):
        plan_moonep(counts)


def test_moonep_rejects_cap_below_mean():
    counts = torch.full((2, 4), 5, dtype=torch.int64)
    with pytest.raises(ValueError, match="cap 5 on 2 ranks is below the 40 routed rows"):
        plan_moonep(counts, cap=5)


@pytest.mark.parametrize("R,S,K,E,alpha", CASES)
@pytest.mark.parametrize("slots,min_rows,block", [(2, 1, 1), (4, 64, 1), (4, 1, 32)])
def test_ultraep_budget(R, S, K, E, alpha, slots, min_rows, block):
    topk = zipf_topk(R, S, K, E, alpha, seed=2)
    counts = counts_of(topk, E)
    plan = make_plan("ultraep", counts, num_slots=slots, min_rows=min_rows, block=block)
    check_alloc(plan.alloc, counts)
    base = owner_alloc(counts.sum(dim=0), R).sum(dim=0)
    assert int(plan.rank_loads().max()) <= int(base.max())
    L = E // R
    for d in range(R):
        for c in range(slots):
            e = int(plan.slot_expert[d, c])
            if e >= 0:
                assert e // L != d
                assert int(plan.alloc[e, d]) >= max(1, min_rows)
        remote = [e for e in range(E) if plan.alloc[e, d] > 0 and e // L != d]
        assert sorted(remote) == sorted(int(x) for x in plan.slot_expert[d] if x >= 0)


def test_ultraep_balances_a_hot_rank():
    R, L = 4, 4
    counts = torch.zeros(R, R * L, dtype=torch.int64)
    counts[:, 0] = 300  # expert 0 on rank 0 is hot
    counts[:, 1:] = 20
    plan = make_plan("ultraep", counts, num_slots=2)
    assert int(plan.rank_loads().max()) < int(owner_alloc(counts.sum(0), R).sum(0).max())
    assert plan.num_replicas() >= 1


@pytest.mark.parametrize("seed", [9, 14])
@pytest.mark.parametrize("alpha", [0.6, 0.9, 1.2])
def test_ultraep_near_balance_with_min_rows(alpha, seed):
    # a remainder below min_rows must not make a tau infeasible (the binary search assumes monotone feasibility)
    R, S, K, E = 8, 8192, 8, 256
    counts = counts_of(zipf_topk(R, S, K, E, alpha, seed=seed), E)
    plan = make_plan("ultraep", counts, num_slots=4, min_rows=1024)
    check_alloc(plan.alloc, counts)
    assert int(plan.rank_loads().max()) <= 1.02 * S * K


def test_ultraep_min_gain_skips_small_imbalance():
    R, S, K, E = 8, 8192, 8, 256
    mild = counts_of(zipf_topk(R, S, K, E, 0.3, seed=10), E)
    hot = counts_of(zipf_topk(R, S, K, E, 0.9, seed=10), E)
    assert make_plan("ultraep", mild, num_slots=4, min_rows=1024).num_replicas() > 0
    skip = make_plan("ultraep", mild, num_slots=4, min_rows=1024, min_gain=0.2)
    assert skip.num_replicas() == 0
    assert torch.equal(skip.alloc, owner_alloc(mild.sum(dim=0), R))
    assert make_plan("ultraep", hot, num_slots=4, min_rows=1024, min_gain=0.2).num_replicas() > 0


def test_ultraep_replica_cost():
    R, S, K, E = 8, 8192, 8, 256
    hot = counts_of(zipf_topk(R, S, K, E, 0.9, seed=10), E)
    plans = [make_plan("ultraep", hot, num_slots=4, min_rows=1024, replica_cost=c) for c in (0, 2000, 10**9)]
    for p in plans:
        check_alloc(p.alloc, hot)
    n = [p.num_replicas() for p in plans]
    assert n[0] > 0 and n[1] <= n[0] and n[2] == 0
    # the busiest rank counting the cost of the replicas it hosts never ends above the plan without replicas
    raw = int(owner_alloc(hot.sum(dim=0), R).sum(dim=0).max())
    p = plans[1]
    assert int((p.rank_loads() + 2000 * (p.slot_expert >= 0).sum(dim=1)).max()) <= raw


def test_deterministic():
    topk = zipf_topk(8, 512, 8, 64, 0.9, seed=3)
    counts = counts_of(topk, 64)
    for planner in ("moonep", "ultraep"):
        a = make_plan(planner, counts, num_slots=8)
        b = make_plan(planner, counts.clone(), num_slots=8)
        assert torch.equal(a.alloc, b.alloc) and torch.equal(a.slot_expert, b.slot_expert)


@pytest.mark.parametrize("planner", ["moonep", "ultraep"])
def test_fixed_reuses_slots(planner):
    R, S, K, E = 8, 512, 8, 64
    first = counts_of(zipf_topk(R, S, K, E, 0.9, seed=4), E)
    plan = make_plan(planner, first, num_slots=E // R)
    later = counts_of(zipf_topk(R, S, K, E, 0.9, seed=5), E)
    again = make_plan("fixed", later, num_slots=E // R, slot_expert=plan.slot_expert)
    check_alloc(again.alloc, later)
    assert torch.equal(again.slot_expert, plan.slot_expert)
    L = E // R
    for e in range(E):
        for d in range(R):
            if again.alloc[e, d] > 0 and e // L != d:
                assert e in [int(x) for x in plan.slot_expert[d]]


@pytest.mark.parametrize("planner", ["moonep", "ultraep"])
def test_resplit_keeps_slots_and_shares(planner):
    R, S, K, E = 8, 512, 8, 64
    L = E // R
    first = counts_of(zipf_topk(R, S, K, E, 0.9, seed=4), E)
    plan = make_plan(planner, first, num_slots=E // R)
    cum = alloc_fractions(plan.alloc, L)
    assert torch.equal(resplit_alloc(cum, first.sum(dim=0)), plan.alloc)
    later = counts_of(zipf_topk(R, S, K, E, 0.9, seed=5), E)
    alloc = resplit_alloc(cum, later.sum(dim=0))
    check_alloc(alloc, later)
    held = (plan.alloc > 0) | (torch.arange(E).unsqueeze(1) // L == torch.arange(R))
    assert bool(((alloc > 0) <= held).all()), "rows sent to a rank that holds no copy of the expert"


@pytest.mark.parametrize("planner", ["moonep", "ultraep"])
def test_resplit_if_balanced_keeps_or_replans(planner):
    R, S, K, E = 8, 512, 8, 64
    first = counts_of(zipf_topk(R, S, K, E, 0.9, seed=4), E)
    plan = make_plan(planner, first, num_slots=E // R)
    later = counts_of(zipf_topk(R, S, K, E, 0.9, seed=5), E)
    fixed = make_plan("fixed", later, num_slots=E // R, slot_expert=plan.slot_expert)
    loads = fixed.rank_loads().to(torch.float64)
    imbalance = (loads.max() / loads.mean()).item()
    kept = resplit_if_balanced(later, plan.slot_expert, E // R, 1, imbalance + 1e-9)
    assert kept is not None
    assert torch.equal(kept.alloc, fixed.alloc) and torch.equal(kept.slot_expert, plan.slot_expert)
    assert resplit_if_balanced(later, plan.slot_expert, E // R, 1, imbalance - 1e-6) is None


@pytest.mark.parametrize("planner,slots", [("moonep", 8), ("ultraep", 4)])
def test_remap_matches_alloc(planner, slots):
    R, S, K, E = 8, 512, 8, 64
    L = E // R
    topk = zipf_topk(R, S, K, E, 1.2, seed=6)
    counts = counts_of(topk, E)
    plan = make_plan(planner, counts, num_slots=slots)
    lut = slot_lookup(plan)
    total = torch.zeros(R, L + slots, dtype=torch.int64)
    for r in range(R):
        phys = remap_topk(topk[r], counts, r, plan, lut, check=True)
        assert phys.shape == topk[r].shape
        assert int(phys.max()) < R * (L + slots)
        total += physical_counts(phys, R, L, slots)
    for e in range(E):
        for d in range(R):
            if e // L == d:
                got = int(total[d, e % L])
            elif plan.alloc[e, d] > 0:
                got = int(total[d, L + int(lut[d, e])])
            else:
                continue
            assert got == int(plan.alloc[e, d]), (e, d)
    assert bool((total.sum(dim=1) == plan.rank_loads()).all())


def test_remap_identity_without_replicas():
    R, S, K, E = 4, 128, 2, 16
    L, B = E // R, 2
    topk = zipf_topk(R, S, K, E, 0.0, seed=7)
    counts = counts_of(topk, E)
    plan = make_plan("fixed", counts, num_slots=B, slot_expert=torch.full((R, B), -1, dtype=torch.int64))
    for r in range(R):
        phys = remap_topk(topk[r], counts, r, plan)
        assert torch.equal(phys, (topk[r] // L) * (L + B) + topk[r] % L)


# The ultraep planner before the node-aware costs, copied unchanged: with one cost for every rank the plans must stay
# bit-identical to it.
def _reference_shed(cnt, group, R, tau, slots, new_replicas, min_rows, block, replica_cost=0):
    E = len(cnt)
    L = E // R
    own = list(cnt)
    moves = {}
    load = list(group)
    slots = [list(s) for s in slots]
    hosted = [set(e for e in s if e >= 0) for s in slots]
    free = [s.count(-1) for s in slots]
    over = sorted((r for r in range(R) if load[r] > tau), key=lambda r: (-(load[r] - tau), r))
    for r in over:
        exc = load[r] - tau
        experts = sorted(range(r * L, (r + 1) * L), key=lambda e: (-own[e], e))
        for e in experts:
            while exc > 0 and own[e] > 0:
                t, best = -1, None
                for c in range(R):
                    if c == r or not (e in hosted[c] or (new_replicas and free[c] > 0)):
                        continue
                    if load[c] + (0 if e in hosted[c] else replica_cost) < tau:
                        if best is None or load[c] < best:
                            t, best = c, load[c]
                if t < 0:
                    break
                opens = e not in hosted[t]
                need = max(1, min_rows) if opens else 1
                room = tau - load[t] - (replica_cost if opens else 0)
                delta = min(exc, room, own[e])
                if delta < need:
                    delta = min(need, room, own[e])
                if block > 1 and delta < own[e]:
                    delta -= delta % block
                if delta < need:
                    break
                if opens:
                    slots[t][slots[t].index(-1)] = e
                    hosted[t].add(e)
                    free[t] -= 1
                    load[t] += replica_cost
                own[e] -= delta
                moves[(e, t)] = moves.get((e, t), 0) + delta
                load[r] -= delta
                load[t] += delta
                exc -= delta
            if exc <= 0:
                break
        if exc > 0:
            return None
    return own, moves, slots


def _reference_smallest_tau(expert_count, R, slots, new_replicas, min_rows, block, replica_cost=0):
    cnt = expert_count.tolist()
    L = len(cnt) // R
    group = [sum(cnt[h * L : (h + 1) * L]) for h in range(R)]
    table = slots.tolist()
    hi = max(group)
    lo = -(-sum(cnt) // R)
    best = _reference_shed(cnt, group, R, hi, table, new_replicas, min_rows, block, replica_cost)
    while lo < hi:
        mid = (lo + hi) // 2
        res = _reference_shed(cnt, group, R, mid, table, new_replicas, min_rows, block, replica_cost)
        if res is None:
            lo = mid + 1
        else:
            best, hi = res, mid
    own, moves, table = best
    return _alloc_tensor(own, R, moves), torch.tensor(table, dtype=torch.int64).view(slots.shape)


def _reference_plan_ultraep(counts, num_slots, min_rows=1, block=1, min_gain=0.0, replica_cost=0):
    R, E = counts.shape
    expert_count = counts.sum(dim=0).to(torch.int64)
    empty = torch.full((R, num_slots), -1, dtype=torch.int64)
    alloc, slots = _reference_smallest_tau(expert_count, R, empty, True, min_rows, block, replica_cost)
    if min_gain > 0 or replica_cost > 0:
        L = E // R
        raw = int(expert_count.view(R, L).sum(dim=1).max())
        cost = alloc.sum(dim=0) + replica_cost * (slots >= 0).sum(dim=1)
        if raw - int(cost.max()) < max(min_gain * int(expert_count.sum()) / R, 1e-9):
            return owner_alloc(expert_count, R), empty
    return alloc, slots


def two_nodes(R):
    return [r * 2 // R for r in range(R)]


def cross_node(plan, rank_node):
    L = plan.num_local_experts
    return sum(
        1
        for d, row in enumerate(plan.slot_expert.tolist())
        for e in row
        if e >= 0 and rank_node[e // L] != rank_node[d]
    )


@pytest.mark.parametrize("R,S,K,E,alpha", CASES + [(16, 4096, 8, 256, 0.9)])
@pytest.mark.parametrize(
    "slots,min_rows,block,min_gain,cost",
    [
        (4, 1, 1, 0.0, 0),
        (4, 64, 1, 0.1, 0),
        (2, 1, 32, 0.0, 0),
        (4, 64, 1, 0.0, 300),
        (4, 1024, 1, 0.1, 2000),
    ],
)
def test_ultraep_one_cost_matches_the_node_unaware_planner(
    R, S, K, E, alpha, slots, min_rows, block, min_gain, cost
):
    counts = counts_of(zipf_topk(R, S, K, E, alpha, seed=11), E)
    want_alloc, want_slots = _reference_plan_ultraep(counts, slots, min_rows, block, min_gain, cost)
    kwargs = dict(num_slots=slots, min_rows=min_rows, block=block, min_gain=min_gain, replica_cost=cost)
    nodes = two_nodes(R)
    # one cost for every pair of ranks, with or without the nodes: no matrix, or a matrix of that one cost
    for extra in (
        {},
        {"inputs": prepare(PlanPolicy("ultraep", replica_cost=cost, cross_node_cost=cost), nodes)},
        {"inputs": PlanInputs(cost=replica_costs(R, cost, cost, nodes))},
        {"inputs": PlanInputs(cost=[[cost] * R for _ in range(R)])},
    ):
        plan = make_plan("ultraep", counts, **kwargs, **extra)
        assert torch.equal(plan.alloc, want_alloc) and torch.equal(plan.slot_expert, want_slots), extra


@pytest.mark.parametrize("cost", [0, 300])
@pytest.mark.parametrize("hot", [[(0, 300)], [(0, 300), (9, 300)], [(0, 900), (1, 200), (13, 500)]])
def test_ultraep_one_cost_matches_the_node_unaware_planner_on_ties(hot, cost):
    # equal loads everywhere but on the hot experts: every choice of a receiver is a tie, broken to the lower rank
    R, L = 4, 4
    counts = torch.full((R, R * L), 20, dtype=torch.int64)
    for e, rows in hot:
        counts[:, e] = rows
    want_alloc, want_slots = _reference_plan_ultraep(counts, 2, 1, 1, 0.0, cost)
    for extra in ({}, {"inputs": PlanInputs(cost=[[cost] * R for _ in range(R)])}):
        plan = make_plan("ultraep", counts, num_slots=2, replica_cost=cost, **extra)
        assert torch.equal(plan.alloc, want_alloc) and torch.equal(plan.slot_expert, want_slots), extra


@pytest.mark.parametrize("R,S,K,E,alpha", CASES)
def test_fixed_matches_the_node_unaware_planner(R, S, K, E, alpha):
    first = counts_of(zipf_topk(R, S, K, E, alpha, seed=12), E)
    later = counts_of(zipf_topk(R, S, K, E, alpha, seed=13), E)
    table = make_plan("ultraep", first, num_slots=4).slot_expert
    want, _ = _reference_smallest_tau(later.sum(dim=0), R, table, False, 1, 1)
    assert torch.equal(make_plan("fixed", later, num_slots=4, slot_expert=table).alloc, want)


@pytest.mark.parametrize("seed", [20, 21, 22])
@pytest.mark.parametrize("R,E,alpha", [(8, 64, 1.2), (16, 256, 0.9), (16, 256, 1.2)])
def test_ultraep_node_scope_never_crosses(R, E, alpha, seed):
    S, K = 4096, 8
    counts = counts_of(zipf_topk(R, S, K, E, alpha, seed=seed), E)
    nodes = two_nodes(R)
    anywhere = make_plan("ultraep", counts, num_slots=4, min_rows=64)
    inside = make_plan(
        "ultraep",
        counts,
        num_slots=4,
        min_rows=64,
        inputs=prepare(PlanPolicy("ultraep", scope="node"), nodes),
    )
    check_alloc(inside.alloc, counts)
    assert inside.num_replicas() > 0 and cross_node(inside, nodes) == 0
    L = E // R
    for e, d in (inside.alloc > 0).nonzero().tolist():
        assert nodes[e // L] == nodes[d], (e, d)
    # one global cap: no better than placing anywhere, no worse than no replicas
    raw = int(owner_alloc(counts.sum(dim=0), R).sum(dim=0).max())
    assert int(anywhere.rank_loads().max()) <= int(inside.rank_loads().max()) <= raw


def test_ultraep_node_scope_cannot_fix_an_imbalance_between_nodes():
    R, L = 8, 4
    counts = torch.full((R, R * L), 10, dtype=torch.int64)
    counts[:, : 4 * L] = 40  # every expert of node 0 is hot, evenly
    nodes = two_nodes(R)
    inside = make_plan(
        "ultraep", counts, num_slots=2, inputs=prepare(PlanPolicy("ultraep", scope="node"), nodes)
    )
    assert inside.num_replicas() == 0
    anywhere = make_plan("ultraep", counts, num_slots=2)
    assert cross_node(anywhere, nodes) == anywhere.num_replicas() > 0


def assert_inside_nodes(alloc, rank_node):
    L = alloc.shape[0] // len(rank_node)
    for e, d in (alloc > 0).nonzero().tolist():
        assert rank_node[e // L] == rank_node[d], (e, d)


def node_scope(planner, rank_node):
    return prepare(PlanPolicy(planner, scope="node"), rank_node)


@pytest.mark.parametrize("seed", [30, 31])
@pytest.mark.parametrize(
    "R,E,alpha,num_nodes", [(8, 64, 1.2, 2), (8, 64, 0.6, 4), (16, 256, 0.9, 2), (16, 256, 1.2, 4)]
)
def test_moonep_node_scope(R, E, alpha, num_nodes, seed):
    L, G = E // R, R // num_nodes
    counts = counts_of(zipf_topk(R, 2048, 8, E, alpha, seed=seed), E)
    nodes = [r // G for r in range(R)]
    plan = make_plan("moonep", counts, num_slots=L, inputs=node_scope("moonep", nodes))
    check_alloc(plan.alloc, counts)
    assert_inside_nodes(plan.alloc, nodes)
    assert cross_node(plan, nodes) == 0
    assert int((plan.slot_expert >= 0).sum(dim=1).max()) <= L
    # one cap for every node: the busiest node's mean load, rounded up
    width = G * L
    node_rows = [int(counts[:, n * width : (n + 1) * width].sum()) for n in range(num_nodes)]
    cap = max(-(-rows // G) for rows in node_rows)
    raw = owner_alloc(counts.sum(dim=0), R).sum(dim=0).view(num_nodes, G)
    loads = plan.rank_loads().view(num_nodes, G)
    assert int(loads.max()) <= cap
    for n in range(num_nodes):
        block = plan.alloc[n * width : (n + 1) * width, n * G : (n + 1) * G]
        if int(raw[n].max()) <= cap:
            # no rank of the node above the cap: nothing moves there
            assert torch.equal(
                block, owner_alloc(counts.sum(dim=0), R)[n * width : (n + 1) * width, n * G : (n + 1) * G]
            )
        else:
            assert int(loads[n].max()) == cap
        # each node is MoonEP's fill of its G ranks with the common cap
        alone = torch.zeros(G, width, dtype=torch.int64)
        alone[0] = counts[:, n * width : (n + 1) * width].sum(dim=0)
        assert torch.equal(block, plan_moonep(alone, cap))


def test_moonep_node_scope_by_hand():
    # 2 nodes of 2 ranks, 2 experts per rank; rows per expert over the sources: [5, 3, 1, 1 | 1, 1, 4, 2]
    counts = torch.tensor(
        [
            [3, 1, 0, 1, 0, 0, 2, 0],
            [2, 2, 1, 0, 0, 0, 0, 1],
            [0, 0, 0, 0, 1, 0, 1, 1],
            [0, 0, 0, 0, 0, 1, 1, 0],
        ]
    )
    # rank loads [8, 2 | 2, 6], node rows 10 and 8: common cap max(ceil(10 / 2), ceil(8 / 2)) = 5
    # node 0: rank 0 is 3 above the cap, rank 1 3 below: 3 rows of expert 0 (rank 0's largest) go to rank 1
    # node 1: rank 3 is 1 above, rank 2 3 below; rank 2 is filled at once from rank 3, so 3 rows of expert 6 go
    # there and leave rank 3 at 3 (a node cap of 4 would move 2 rows instead)
    want = torch.tensor(
        [
            [2, 3, 0, 0],
            [3, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 1, 0],
            [0, 0, 3, 1],
            [0, 0, 0, 2],
        ]
    )
    assert torch.equal(plan_moonep(counts, node_ranks=2), want)
    plan = make_plan("moonep", counts, num_slots=2, inputs=node_scope("moonep", [0, 0, 1, 1]))
    assert torch.equal(plan.alloc, want)
    assert plan.rank_loads().tolist() == [5, 5, 5, 3]
    assert plan.slot_expert.tolist() == [[-1, -1], [0, -1], [6, -1], [-1, -1]]


def test_moonep_node_scope_with_a_cap_that_does_not_divide():
    # 2 nodes of 2 ranks, 2 experts per rank: node 0 has 7 rows (all on rank 0), node 1 has 4; cap = ceil(7 / 2) = 4
    counts = torch.zeros(4, 8, dtype=torch.int64)
    counts[0] = torch.tensor([7, 0, 0, 0, 1, 1, 1, 1])
    plan = make_plan("moonep", counts, num_slots=2, inputs=node_scope("moonep", [0, 0, 1, 1]))
    check_alloc(plan.alloc, counts)
    assert plan.rank_loads().tolist() == [3, 4, 2, 2]
    assert plan.slot_expert.tolist() == [[-1, -1], [0, -1], [-1, -1], [-1, -1]]
    # the ep path still needs the rows to divide evenly
    with pytest.raises(ValueError, match="same number of routed rows on every rank"):
        make_plan("moonep", counts, num_slots=2)


def test_moonep_node_scope_leaves_a_node_below_the_cap_alone():
    # node 0: 20 rows, all on rank 0 (cap 10); node 1: rank 2 has 9 rows and rank 3 one, 1.8 times their mean of 5
    # but below the common cap, so node 1 builds no replica
    counts = torch.zeros(4, 8, dtype=torch.int64)
    counts[0] = torch.tensor([10, 10, 0, 0, 5, 4, 0, 1])
    plan = make_plan("moonep", counts, num_slots=2, inputs=node_scope("moonep", [0, 0, 1, 1]))
    assert plan.rank_loads().tolist() == [10, 10, 9, 1]
    assert plan.slot_expert.tolist() == [[-1, -1], [0, -1], [-1, -1], [-1, -1]]
    assert torch.equal(plan.alloc[4:], owner_alloc(counts.sum(dim=0), 4)[4:])


@pytest.mark.parametrize("R,S,K,E,alpha", CASES)
def test_moonep_node_scope_inside_one_node_is_the_ep_plan(R, S, K, E, alpha):
    counts = counts_of(zipf_topk(R, S, K, E, alpha, seed=3), E)
    want = make_plan("moonep", counts, num_slots=E // R)
    inputs = node_scope("moonep", [5] * R)
    assert inputs == PlanInputs()
    plan = make_plan("moonep", counts, num_slots=E // R, inputs=inputs)
    assert torch.equal(plan.alloc, want.alloc) and torch.equal(plan.slot_expert, want.slot_expert)
    # one node of all R ranks through the node path: the same cap, the same fill
    assert torch.equal(plan_moonep(counts, node_ranks=R), want.alloc)


@pytest.mark.parametrize("planner,slots", [("moonep", 8), ("ultraep", 4)])
def test_node_scope_holds_for_later_microbatches(planner, slots):
    # per_step re-splits later micro-batches in the first plan's shares, per_microbatch with replan_above re-splits
    # among the existing slots (fixed): neither may route a row out of its owner's node
    R, S, K, E = 8, 2048, 8, 64
    nodes = two_nodes(R)
    first = counts_of(zipf_topk(R, S, K, E, 1.2, seed=40), E)
    plan = make_plan(planner, first, num_slots=slots, min_rows=64, inputs=node_scope(planner, nodes))
    assert plan.num_replicas() > 0 and cross_node(plan, nodes) == 0
    cum = alloc_fractions(plan.alloc, E // R)
    for seed in (41, 42, 43):
        later = counts_of(zipf_topk(R, S, K, E, 1.0, seed=seed), E)
        resplit = resplit_alloc(cum, later.sum(dim=0))
        check_alloc(resplit, later)
        assert_inside_nodes(resplit, nodes)
        fixed = make_plan("fixed", later, num_slots=slots, slot_expert=plan.slot_expert)
        check_alloc(fixed.alloc, later)
        assert_inside_nodes(fixed.alloc, nodes)
        kept = resplit_if_balanced(later, plan.slot_expert, slots, 1, float(R))
        assert kept is not None and torch.equal(kept.alloc, fixed.alloc)


@pytest.mark.parametrize("planner", ["moonep", "ultraep"])
def test_replan_threshold_with_node_scope_is_against_the_busiest_node(planner):
    # 2 nodes of 2 ranks, 2 experts per rank, no replicas: node 0's ranks are hot
    nodes = [0, 0, 1, 1]
    table = torch.full((4, 1), -1, dtype=torch.int64)
    even = torch.zeros(4, 8, dtype=torch.int64)
    even[0] = torch.tensor(
        [20, 20, 20, 20, 5, 5, 5, 5]
    )  # loads 40, 40, 10, 10: 1.6 times the mean, 1.0 the node's
    skewed = torch.zeros(4, 8, dtype=torch.int64)
    skewed[0] = torch.tensor([30, 30, 10, 10, 5, 5, 5, 5])  # loads 60, 20, 10, 10: 2.4 and 1.5
    inside = node_scope(planner, nodes)
    assert inside.node_ranks == 2
    for counts, threshold, keep_ep, keep_node in ((even, 1.2, False, True), (skewed, 1.2, False, False)):
        for inputs, keep in ((None, keep_ep), (PlanInputs(), keep_ep), (inside, keep_node)):
            kept = resplit_if_balanced(counts, table, 1, 1, threshold, inputs=inputs)
            assert (kept is not None) == keep, (counts[0].tolist(), inputs)
    assert resplit_if_balanced(skewed, table, 1, 1, 1.5, inputs=inside) is not None
    assert resplit_if_balanced(skewed, table, 1, 1, 1.5) is None
    # a cross-node cost without a node scope keeps the global mean
    costly = prepare(PlanPolicy("ultraep", cross_node_cost=4096), nodes)
    assert costly.node_ranks == 0 and resplit_if_balanced(even, table, 1, 1, 1.2, inputs=costly) is None


CROSS_NODE_COSTS = (0, 500, 1000, 2000, 4000, 8000, 16000, 10**9)


def cross_node_by_cost(R, E, alpha, local_cost, seed):
    counts = counts_of(zipf_topk(R, 4096, 8, E, alpha, seed=seed), E)
    nodes = two_nodes(R)
    crossing = []
    for cross_cost in CROSS_NODE_COSTS:
        plan = make_plan(
            "ultraep",
            counts,
            num_slots=4,
            min_rows=64,
            replica_cost=local_cost,
            inputs=prepare(
                PlanPolicy("ultraep", replica_cost=local_cost, cross_node_cost=max(cross_cost, local_cost)),
                nodes,
            ),
        )
        check_alloc(plan.alloc, counts)
        crossing.append(cross_node(plan, nodes))
    return crossing


# The quota search is greedy: on one count matrix a higher cross-node cost can lead to another load cap and a few
# more cross-node replicas than the next lower cost; summed over many count matrices the count falls with the cost.
@pytest.mark.parametrize("R,E,alpha,local_cost", [(16, 256, 0.9, 0), (8, 64, 1.2, 300)])
def test_ultraep_cross_node_cost_lowers_cross_node_replicas_over_many_counts(R, E, alpha, local_cost):
    totals = [
        sum(c) for c in zip(*(cross_node_by_cost(R, E, alpha, local_cost, seed) for seed in range(40, 52)))
    ]
    assert totals[0] > 0 and totals[-1] == 0
    assert all(a > b for a, b in zip(totals, totals[1:])), totals


@pytest.mark.parametrize("alpha", [0.3, 0.9])
@pytest.mark.parametrize("min_gain", [0.0, 0.1, 0.2])
@pytest.mark.parametrize("cross_cost", [0, 1000, 3000, 6000])
def test_ultraep_min_gain_counts_each_replica_at_its_own_cost(alpha, min_gain, cross_cost):
    R, S, K, E = 8, 8192, 8, 256
    L = E // R
    hot = counts_of(zipf_topk(R, S, K, E, alpha, seed=10), E)
    nodes = two_nodes(R)
    p = make_plan(
        "ultraep",
        hot,
        num_slots=4,
        min_rows=1024,
        min_gain=min_gain,
        replica_cost=100,
        inputs=prepare(PlanPolicy("ultraep", replica_cost=100, cross_node_cost=cross_cost), nodes),
    )
    check_alloc(p.alloc, hot)
    raw = int(owner_alloc(hot.sum(dim=0), R).sum(dim=0).max())
    if p.num_replicas() == 0:
        assert torch.equal(p.alloc, owner_alloc(hot.sum(dim=0), R))
        return
    own_cost = [
        sum(100 if nodes[e // L] == nodes[d] else cross_cost for e in row if e >= 0)
        for d, row in enumerate(p.slot_expert.tolist())
    ]
    busiest = max(int(load) + c for load, c in zip(p.rank_loads(), own_cost))
    assert raw - busiest >= max(min_gain * S * K, 1e-9)


def test_ultraep_min_gain_counts_a_cross_node_replica_at_the_cross_node_cost():
    # rank 0 sheds min_rows = 400 rows of expert 0 to rank 2 on the other node (load plus cost 300, tied with rank 3
    # and below rank 1's 400): loads 400, 400, 500, 100. Counting rank 2's replica at 200 rows, the busiest rank
    # drops from 800 to 700, which clears 0.2 but not 0.3 times the mean load of 350
    counts = torch.zeros(4, 4, dtype=torch.int64)
    counts[0] = torch.tensor([800, 400, 100, 100])
    kwargs = dict(num_slots=1, min_rows=400)
    cross_200 = prepare(PlanPolicy("ultraep", cross_node_cost=200), [0, 0, 1, 1])
    plan = make_plan("ultraep", counts, min_gain=0.2, inputs=cross_200, **kwargs)
    assert plan.slot_expert.view(-1).tolist() == [-1, -1, 0, -1] and plan.rank_loads().tolist() == [
        400,
        400,
        500,
        100,
    ]
    assert make_plan("ultraep", counts, min_gain=0.3, inputs=cross_200, **kwargs).num_replicas() == 0
    # a cross-node cost of 0 is the one cost 0: no matrix
    assert replica_costs(4, 0, 0, [0, 0, 1, 1]) is None
    assert make_plan("ultraep", counts, min_gain=0.3, **kwargs).num_replicas() == 1


def test_ultraep_min_gain_counts_a_replica_at_the_replica_cost():
    # the case above with one cost of 200 for every replica: rank 0 sheds 400 rows of expert 0 to rank 2 (load plus
    # cost 300, tied with rank 3), whose busiest load counted with the cost is 700, a gain of 100 over 800
    counts = torch.zeros(4, 4, dtype=torch.int64)
    counts[0] = torch.tensor([800, 400, 100, 100])
    for min_gain, replicas in ((0.2, 1), (0.3, 0)):
        plan = make_plan("ultraep", counts, num_slots=1, min_rows=400, min_gain=min_gain, replica_cost=200)
        assert plan.num_replicas() == replicas
        want_alloc, want_slots = _reference_plan_ultraep(
            counts, 1, min_rows=400, min_gain=min_gain, replica_cost=200
        )
        assert torch.equal(plan.alloc, want_alloc) and torch.equal(plan.slot_expert, want_slots)


def test_replica_costs():
    # one cost for every replica: no matrix, the planner charges replica_cost
    assert replica_costs(2, 5) is None and replica_costs(2, 5, 5) is None
    assert replica_costs(3, 5, None, [0, 0, 1]) is None and replica_costs(3, 5, 5, [0, 0, 1]) is None
    assert replica_costs(3, 5, 9, [0, 0, 1]) == [[5, 5, 9], [5, 5, 9], [9, 9, 5]]
    assert replica_costs(3, 5, 9, [0, 0, 1], scope="node") == [[5, 5, None], [5, 5, None], [None, None, 5]]
    assert replica_costs(3, 5, None, [0, 0, 1], scope="node") == [[5, 5, None], [5, 5, None], [None, None, 5]]
    with pytest.raises(ValueError, match="needs the node of every rank"):
        replica_costs(2, 5, scope="node")
    with pytest.raises(ValueError, match="needs the node of every rank"):
        replica_costs(2, 5, 9)
    with pytest.raises(ValueError, match="3 entries for 2 ranks"):
        replica_costs(2, 5, 9, rank_node=[0, 0, 1])
    with pytest.raises(ValueError, match="3 rows for 2 ranks"):
        make_plan(
            "ultraep",
            torch.ones(2, 4, dtype=torch.int64),
            num_slots=1,
            inputs=PlanInputs(cost=replica_costs(3, 5, 9, [0, 0, 1])),
        )


@pytest.mark.parametrize(
    "policy,nodes",
    [
        (PlanPolicy("ultraep"), False),
        (PlanPolicy("ultraep", replica_cost=64, cross_node_cost=64), False),
        (PlanPolicy("ultraep", cross_node_cost=0), False),
        (PlanPolicy("moonep", cross_node_cost=0), False),
        (PlanPolicy("ultraep", scope="node"), True),
        (PlanPolicy("ultraep", cross_node_cost=4096), True),
        (PlanPolicy("ultraep", replica_cost=64, cross_node_cost=None, scope="node"), True),
        (PlanPolicy("moonep", scope="node"), True),
        (PlanPolicy("moonep", replica_cost=64, cross_node_cost=64, scope="node"), True),
    ],
)
def test_needs_nodes_and_prepare(policy, nodes):
    assert needs_nodes(policy) == nodes
    check_policy(policy)
    if not nodes:
        # no node information, no cost matrix: the node-unaware plans
        assert prepare(policy) == PlanInputs() == prepare(policy, [0, 0, 1, 1])
        return
    with pytest.raises(ValueError, match="needs the node of every rank"):
        prepare(policy)
    got = prepare(policy, [0, 0, 1, 1])
    if policy.planner == "ultraep":
        want = replica_costs(4, policy.replica_cost, policy.cross_node_cost, [0, 0, 1, 1], policy.scope)
        assert want is not None
        assert got.cost == want
    else:
        assert got.cost is None  # moonep has no cost model
    # the node blocks for a node scope over several nodes; none inside one node, where node is ep
    assert got.node_ranks == (2 if policy.scope == "node" else 0)
    assert prepare(policy, [0, 0, 0, 0]).node_ranks == 0
    assert prepare(policy, [0] * 2 + [1] * 2 + [2] * 2).node_ranks == (2 if policy.scope == "node" else 0)


@pytest.mark.parametrize("rank_node", [[0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1, 0, 0], [0, 0, 1, 1, 1, 1]])
def test_a_node_scope_needs_whole_nodes_of_consecutive_ranks(rank_node):
    for planner in ("ultraep", "moonep"):
        with pytest.raises(ValueError, match="same number of consecutive EP ranks"):
            prepare(PlanPolicy(planner, scope="node"), rank_node)


@pytest.mark.parametrize(
    "policy,match",
    [
        (PlanPolicy("ultraep", scope="rack"), "moe_replica_scope must be ep or node"),
        (PlanPolicy("moonep", cross_node_cost=100), "moonep places replicas without costs"),
        (PlanPolicy("moonep", scope="node", cross_node_cost=100), "moonep places replicas without costs"),
        (PlanPolicy("moonep", replica_cost=5, cross_node_cost=0), "moonep places replicas without costs"),
    ],
)
def test_check_policy_rejects(policy, match):
    with pytest.raises(ValueError, match=match):
        check_policy(policy)
    with pytest.raises(ValueError, match=match):
        prepare(policy, [0, 0, 1, 1])


# Allocations of MoonEP's torch planning reference (MoonshotAI/MoonEP d86fda40, tests/planning_reference.py, MIT
# License) on the counts of CASES with seed 8, stored with the counts; the fixture names the call that produced them.
MOONEP_REFERENCE = json.loads(
    (Path(__file__).parent.parent / "fixtures" / "moonep_planning_reference.json").read_text()
)


@pytest.mark.parametrize(
    "case", MOONEP_REFERENCE["cases"], ids=lambda c: f"R{c['R']}-E{c['E']}-alpha{c['alpha']}"
)
def test_moonep_matches_reference(case):
    R, E = case["R"], case["E"]
    counts = torch.tensor(case["counts"], dtype=torch.int64)
    want = torch.zeros(E, R, dtype=torch.int64)
    want[torch.arange(E), torch.arange(E) // (E // R)] = counts.sum(dim=0)
    for e, d, rows in case["moves"]:
        want[e, d] += rows
        want[e, e // (E // R)] -= rows
    assert bool((counts.sum(dim=1) == case["S"] * case["K"]).all())
    assert torch.equal(plan_moonep(counts), want)
