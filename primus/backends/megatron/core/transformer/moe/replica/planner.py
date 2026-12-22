###############################################################################
# Some parts of this code are adapted from Moonshot AI's MoonEP project
# (https://github.com/MoonshotAI/MoonEP, commit d86fda40): plan_moonep and _moonep_alloc
# follow the allocation of launch_planning_torch_reference in tests/planning_reference.py.
# Copyright (c) 2026 Moonshot AI. Licensed under the MIT License.
#
# Modification Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# See LICENSE for license information.
###############################################################################

"""Placement planners for dynamic redundant experts.

A plan says, for every routed expert ``e`` and every EP rank ``d``, how many of ``e``'s routed rows rank ``d``
computes (``alloc[e, d]``). Expert ``e`` is owned by rank ``e // L`` (``L`` local experts per rank); a positive
``alloc[e, d]`` with ``d`` not the owner is a replica, held in one of rank ``d``'s ``B`` slots (``slot_expert``).
Every rank computes the same plan from the same all-gathered counts, so no plan is ever communicated.

Planners
--------
``moonep``  every rank computes exactly ``cap`` rows (MoonEP: fill each receiver from one home group, then split
            the largest remaining experts). Needs ``B >= L``. With ``scope="node"`` each node is filled on its own,
            every rank computing at most the busiest node's mean load.
``ultraep`` quota placement (UltraEP): the smallest per-rank load ``tau`` for which overloaded ranks can shed rows to
            ranks below ``tau`` within the slot budget, a replica getting at least ``min_rows`` rows. With
            ``replica_cost`` every new replica also counts that many rows on its rank (MegaFlux's
            ``max(load_r + lambda * n_r)``: the weight push and the gradient reduce in units of expert rows).
            Given the node of every rank, a replica outside its owner's node costs ``cross_node_cost`` instead,
            and ``scope="node"`` keeps every replica inside its owner's node.
``fixed``   re-split rows among the replicas of an existing slot table (no new replica, no weight push).

Everything that depends on the replica scope and the node costs is decided here: ``PlanPolicy`` holds them,
``needs_nodes`` says whether planning needs the node of every rank, ``check_policy`` rejects the combinations a
planner does not take, and ``prepare`` turns the policy and the nodes into the static inputs every plan of an EP group
takes (``PlanInputs``), once.

``alloc_fractions`` / ``resplit_alloc`` keep a plan's per-expert shares and apply them to new counts on the device,
so later micro-batches of a step reuse the step's slots without a host round trip.

All loops break ties toward the lower index, so plans are deterministic. The planners run on the host for every
micro-batch, so they work on Python ints (a per-element torch access costs microseconds) and return tensors.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch


@dataclass
class ReplicaPlan:
    """``alloc[e, d]``: rows of expert ``e`` computed on rank ``d``; ``slot_expert[d, c]``: expert in slot ``c`` of
    rank ``d`` (-1 if empty)."""

    alloc: torch.Tensor
    slot_expert: torch.Tensor

    @property
    def num_ranks(self) -> int:
        return self.slot_expert.shape[0]

    @property
    def num_slots(self) -> int:
        return self.slot_expert.shape[1]

    @property
    def num_local_experts(self) -> int:
        return self.alloc.shape[0] // self.num_ranks

    def rank_loads(self) -> torch.Tensor:
        return self.alloc.sum(dim=0)

    def num_replicas(self) -> int:
        return int((self.slot_expert >= 0).sum())


def owner_alloc(expert_count: torch.Tensor, num_ranks: int) -> torch.Tensor:
    """The no-replica allocation: every expert on its owner."""
    E = expert_count.numel()
    L = E // num_ranks
    alloc = torch.zeros(E, num_ranks, dtype=torch.int64)
    alloc[torch.arange(E), torch.arange(E) // L] = expert_count.to(torch.int64)
    return alloc


def _alloc_tensor(own: List[int], R: int, moves: Dict[Tuple[int, int], int]) -> torch.Tensor:
    """Dense ``[E, R]`` allocation from the rows left on each owner and the moved ``(expert, rank) -> rows``."""
    alloc = owner_alloc(torch.tensor(own, dtype=torch.int64), R)
    if moves:
        idx = torch.tensor(list(moves.keys()), dtype=torch.int64)
        alloc[idx[:, 0], idx[:, 1]] = torch.tensor(list(moves.values()), dtype=torch.int64)
    return alloc


def slots_from_alloc(alloc: torch.Tensor, num_slots: int) -> torch.Tensor:
    """Slot table of an allocation: rank ``d``'s replicas in increasing expert order."""
    E, R = alloc.shape
    L = E // R
    rows = alloc.tolist()
    table = []
    for d in range(R):
        remote = [e for e in range(E) if rows[e][d] > 0 and e // L != d]
        if len(remote) > num_slots:
            raise ValueError(f"rank {d} needs {len(remote)} replica slots, only {num_slots} available")
        table.append(remote + [-1] * (num_slots - len(remote)))
    return torch.tensor(table, dtype=torch.int64).view(R, num_slots)


def _argmax(v: List[int]) -> int:
    return max(range(len(v)), key=v.__getitem__)


def _argmin(v: List[int]) -> int:
    return min(range(len(v)), key=v.__getitem__)


def plan_moonep(counts: torch.Tensor, cap: Optional[int] = None, node_ranks: int = 0) -> torch.Tensor:
    """MoonEP's allocation. ``counts``: ``[R, E]`` rows per source rank and expert; ``cap``: rows each rank computes
    (default: total / R, which must divide evenly). With ``node_ranks`` G, every node of G consecutive ranks is filled
    on its own, so no replica leaves its owner's node, with one cap for all nodes (default: the busiest node's mean
    load, rounded up): a rank computes at most ``cap`` rows, and a node whose ranks are all below it moves nothing.

    Adapted from MoonEP's ``launch_planning_torch_reference`` (see the file header): rewritten on Python ints for the
    host planner, returning only the ``[E, R]`` allocation, with the default cap and the per-node fill added. Without
    ``node_ranks`` and ``cap``, the result equals MoonEP's allocation element for element when MoonEP's
    ``NvS_capacity`` is the mean load per rank (``S * K``, as in ``test_moonep_matches_reference``).
    """
    R, E = counts.shape
    cnt = counts.sum(dim=0).tolist()
    if node_ranks:
        G, width = node_ranks, node_ranks * (E // R)
        nodes = [cnt[n * width : (n + 1) * width] for n in range(R // G)]
        if cap is None:
            cap = max(-(-sum(rows) // G) for rows in nodes)
        own: List[int] = []
        moves: Dict[Tuple[int, int], int] = {}
        for n, rows in enumerate(nodes):
            node_own, node_moves = _moonep_alloc(rows, G, cap)
            own += node_own
            moves.update({(n * width + e, n * G + d): m for (e, d), m in node_moves.items()})
        return _alloc_tensor(own, R, moves)
    total = sum(cnt)
    if cap is None:
        if total % R:
            raise ValueError("moonep needs the same number of routed rows on every rank")
        cap = total // R
    own, moves = _moonep_alloc(cnt, R, cap)
    return _alloc_tensor(own, R, moves)


def _moonep_alloc(cnt: List[int], G: int, cap: int) -> Tuple[List[int], Dict[Tuple[int, int], int]]:
    """MoonEP's fill of ``G`` ranks with ``cap`` rows each (``cap * G`` at least the rows of ``cnt``): ``cnt`` holds
    the rows of each of their ``G * L`` experts, rank ``h`` owning ``[h * L, (h + 1) * L)``. Returns the rows left on
    each owner and the moved ``(expert, rank) -> rows``."""
    L = len(cnt) // G
    if cap * G < sum(cnt):
        raise ValueError(f"moonep: cap {cap} on {G} ranks is below the {sum(cnt)} routed rows")
    balance = [sum(cnt[h * L : (h + 1) * L]) - cap for h in range(G)]
    # each receiver is filled at once from the most overloaded home group (which may overshoot and receive later),
    # so a receiver's remote experts all come from one group and fit in L slots
    quota = [[0] * G for _ in range(G)]
    while True:
        h, u = _argmax(balance), _argmin(balance)
        if balance[h] <= 0:
            break
        move = -balance[u]
        quota[h][u] = move
        balance[h] -= move
        balance[u] = 0
    own = list(cnt)
    moves: Dict[Tuple[int, int], int] = {}
    for h in range(G):
        remaining = cnt[h * L : (h + 1) * L]
        q = list(quota[h])
        while True:
            d = _argmax(q)
            if q[d] <= 0:
                break
            le = _argmax(remaining)
            take = min(remaining[le], q[d])
            e = h * L + le
            moves[(e, d)] = moves.get((e, d), 0) + take
            own[e] -= take
            remaining[le] -= take
            q[d] -= take
    return own, moves


def replica_costs(
    R: int,
    replica_cost: int = 0,
    cross_node_cost: Optional[int] = None,
    rank_node: Optional[List[int]] = None,
    scope: str = "ep",
) -> Optional[List[List[Optional[int]]]]:
    """``cost[r][c]``: rows a new replica of one of rank ``r``'s experts adds to rank ``c``'s load: ``replica_cost``
    inside ``r``'s node, ``cross_node_cost`` (default ``replica_cost``) on another node, None where ``scope`` "node"
    forbids it. ``rank_node``: node of every rank. None when every new replica costs ``replica_cost``. ``scope`` is
    not checked here: ``prepare`` has passed the policy through ``check_policy``."""
    cross = replica_cost if cross_node_cost is None else cross_node_cost
    if scope == "ep" and cross == replica_cost:
        return None
    if rank_node is None:
        raise ValueError("a node scope or a separate cross-node cost needs the node of every rank")
    if len(rank_node) != R:
        raise ValueError(f"rank_node has {len(rank_node)} entries for {R} ranks")
    if scope == "node":
        cross = None
    return [[replica_cost if rank_node[r] == rank_node[c] else cross for c in range(R)] for r in range(R)]


@dataclass(frozen=True)
class PlanPolicy:
    """Where a planner may place replicas and what they cost: ``moe_replica_planner``, ``moe_replica_scope``
    (``ep`` or ``node``), ``moe_replica_cost`` and ``moe_replica_cross_node_cost`` (None: ``replica_cost``).
    """

    planner: str
    scope: str = "ep"
    replica_cost: int = 0
    cross_node_cost: Optional[int] = None


# the arguments for which planning looks at the nodes (needs_nodes), for messages
NODE_ARGUMENTS = "moe_replica_scope node or a moe_replica_cross_node_cost other than moe_replica_cost"


def needs_nodes(policy: PlanPolicy) -> bool:
    """Whether plans depend on the node of every rank (and the EP group must then be whole nodes)."""
    return policy.scope == "node" or policy.cross_node_cost not in (None, policy.replica_cost)


def check_policy(policy: PlanPolicy) -> None:
    """Reject a scope or a combination the planner does not take."""
    if policy.scope not in ("ep", "node"):
        raise ValueError(f"moe_replica_scope must be ep or node, got {policy.scope!r}.")
    if policy.planner == "moonep" and policy.cross_node_cost not in (None, policy.replica_cost):
        raise ValueError(
            "moe_replica_planner moonep places replicas without costs: it needs moe_replica_cross_node_cost unset "
            "or equal to moe_replica_cost."
        )


def _node_ranks(rank_node: List[int]) -> int:
    """Ranks per node of EP ranks that are whole nodes of consecutive ranks; 0 for one node."""
    R = len(rank_node)
    G = rank_node.count(rank_node[0])
    if G == R:
        return 0
    blocks = [rank_node[i : i + G] for i in range(0, R, G)]
    if R % G or any(len(set(b)) != 1 for b in blocks) or len({b[0] for b in blocks}) != len(blocks):
        raise ValueError(
            f"moe_replica_scope node needs every node to hold the same number of consecutive EP ranks, got the "
            f"nodes {rank_node}"
        )
    return G


@dataclass
class PlanInputs:
    """What every plan of one EP group takes besides the counts, from ``prepare`` (the nodes do not change)."""

    # ultraep: rows a new replica of rank r's expert adds to rank c (replica_costs); None: replica_cost everywhere
    cost: Optional[List[List[Optional[int]]]] = None
    # scope node over several nodes: the ranks per node (nodes are blocks of consecutive ranks), which moonep plans
    # one by one; 0 otherwise
    node_ranks: int = 0


def prepare(policy: PlanPolicy, rank_node: Optional[List[int]] = None) -> PlanInputs:
    """The static plan inputs of ``policy``; ``rank_node``: node of every rank, needed when ``needs_nodes``."""
    check_policy(policy)
    if not needs_nodes(policy):
        return PlanInputs()
    if rank_node is None:
        raise ValueError(f"{NODE_ARGUMENTS} needs the node of every rank")
    cost = None
    if policy.planner == "ultraep":
        cost = replica_costs(
            len(rank_node), policy.replica_cost, policy.cross_node_cost, rank_node, policy.scope
        )
    return PlanInputs(cost=cost, node_ranks=_node_ranks(rank_node) if policy.scope == "node" else 0)


def _shed(cnt, group, R, tau, slots, new_replicas, min_rows, block, replica_cost=0, cost=None):
    """Try to bring every rank to at most ``tau`` rows. ``cnt``: rows per expert; ``group``: rows per owner rank;
    ``slots``: ``R`` lists of ``B`` already hosted replicas (-1 empty); with ``new_replicas`` a rank ``c`` may also
    open a free slot for a new expert of rank ``r``, which adds ``cost[r][c]`` to its load (``replica_costs``; None:
    not allowed), ``replica_cost`` without ``cost``. Rows go to the rank with the smallest ``load + cost[r][c]``.
    Returns ``(own, moves, slots)`` or ``None`` if some rank stays above ``tau``."""
    E = len(cnt)
    L = E // R
    own = list(cnt)
    moves: Dict[Tuple[int, int], int] = {}
    load = list(group)
    slots = [list(s) for s in slots]
    hosted = [set(e for e in s if e >= 0) for s in slots]
    free = [s.count(-1) for s in slots]
    over = sorted((r for r in range(R) if load[r] > tau), key=lambda r: (-(load[r] - tau), r))
    uniform = [replica_cost] * R
    for r in over:
        exc = load[r] - tau
        cost_r = uniform if cost is None else cost[r]
        experts = sorted(range(r * L, (r + 1) * L), key=lambda e: (-own[e], e))
        for e in experts:
            while exc > 0 and own[e] > 0:
                t, best = -1, None
                for c in range(R):
                    if c == r or cost_r[c] is None or not (e in hosted[c] or (new_replicas and free[c] > 0)):
                        continue
                    if load[c] + (0 if e in hosted[c] else cost_r[c]) < tau:
                        # with one cost for all ranks this is the least loaded rank, ties to the lower index
                        if best is None or load[c] + cost_r[c] < best:
                            t, best = c, load[c] + cost_r[c]
                if t < 0:
                    break
                opens = e not in hosted[t]
                need = max(1, min_rows) if opens else 1
                room = tau - load[t] - (cost_r[t] if opens else 0)
                delta = min(exc, room, own[e])
                if delta < need:
                    # shed past the excess rather than leave a remainder below min_rows (which would make the
                    # feasibility of tau non-monotone and break the binary search)
                    delta = min(need, room, own[e])
                if block > 1 and delta < own[e]:
                    delta -= delta % block
                if delta < need:
                    break
                if opens:
                    slots[t][slots[t].index(-1)] = e
                    hosted[t].add(e)
                    free[t] -= 1
                    load[t] += cost_r[t]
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


def _smallest_tau(
    expert_count: torch.Tensor,
    R: int,
    slots: torch.Tensor,
    new_replicas: bool,
    min_rows: int,
    block: int,
    replica_cost: int = 0,
    cost: Optional[List[List[Optional[int]]]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    cnt = expert_count.tolist()
    L = len(cnt) // R
    group = [sum(cnt[h * L : (h + 1) * L]) for h in range(R)]
    table = slots.tolist()
    hi = max(group)
    lo = -(-sum(cnt) // R)
    best = _shed(cnt, group, R, hi, table, new_replicas, min_rows, block, replica_cost, cost)
    while lo < hi:
        mid = (lo + hi) // 2
        res = _shed(cnt, group, R, mid, table, new_replicas, min_rows, block, replica_cost, cost)
        if res is None:
            lo = mid + 1
        else:
            best, hi = res, mid
    own, moves, table = best
    return _alloc_tensor(own, R, moves), torch.tensor(table, dtype=torch.int64).view(slots.shape)


def plan_ultraep(
    counts: torch.Tensor,
    num_slots: int,
    min_rows: int = 1,
    block: int = 1,
    min_gain: float = 0.0,
    replica_cost: int = 0,
    cost: Optional[List[List[Optional[int]]]] = None,
) -> ReplicaPlan:
    """UltraEP-style quota plan with ``num_slots`` replica slots per rank; a new replica of rank ``r``'s expert costs
    rank ``c`` ``cost[r][c]`` rows (``replica_costs``, built once per EP group; None: ``replica_cost`` everywhere).
    With ``min_gain`` no replica is built unless the plan lowers the busiest rank (counting each replica it hosts at
    its cost) by at least ``min_gain`` times the mean load."""
    R, E = counts.shape
    if cost is not None and len(cost) != R:
        raise ValueError(f"the replica cost matrix has {len(cost)} rows for {R} ranks")
    expert_count = counts.sum(dim=0).to(torch.int64)
    empty = torch.full((R, num_slots), -1, dtype=torch.int64)
    alloc, slots = _smallest_tau(expert_count, R, empty, True, min_rows, block, replica_cost, cost)
    costly = replica_cost > 0 if cost is None else max(c for row in cost for c in row if c is not None) > 0
    if min_gain > 0 or costly:
        L = E // R
        raw = int(expert_count.view(R, L).sum(dim=1).max())
        loads = alloc.sum(dim=0).tolist()
        busiest = max(
            loads[d] + sum(replica_cost if cost is None else cost[e // L][d] for e in row if e >= 0)
            for d, row in enumerate(slots.tolist())
        )
        if raw - busiest < max(min_gain * int(expert_count.sum()) / R, 1e-9):
            return ReplicaPlan(alloc=owner_alloc(expert_count, R), slot_expert=empty)
    return ReplicaPlan(alloc=alloc, slot_expert=slots)


def plan_fixed(counts: torch.Tensor, slot_expert: torch.Tensor, block: int = 1) -> ReplicaPlan:
    """Re-split rows among the replicas already in ``slot_expert``; no new replica."""
    R, E = counts.shape
    expert_count = counts.sum(dim=0).to(torch.int64)
    alloc, _ = _smallest_tau(expert_count, R, slot_expert, False, 1, block)
    return ReplicaPlan(alloc=alloc, slot_expert=slot_expert.clone())


def make_plan(
    planner: str,
    counts: torch.Tensor,
    num_slots: int,
    min_rows: int = 1,
    block: int = 1,
    slot_expert: Optional[torch.Tensor] = None,
    min_gain: float = 0.0,
    replica_cost: int = 0,
    inputs: Optional[PlanInputs] = None,
) -> ReplicaPlan:
    """``planner`` in ``moonep`` / ``ultraep`` / ``fixed`` (``fixed`` needs ``slot_expert``; ``min_gain`` and the
    costs are ultraep's); ``inputs``: ``prepare``'s for the EP group (None: no node information)."""
    inputs = inputs if inputs is not None else PlanInputs()
    if planner == "moonep":
        alloc = plan_moonep(counts, node_ranks=inputs.node_ranks)
        return ReplicaPlan(alloc=alloc, slot_expert=slots_from_alloc(alloc, num_slots))
    if planner == "ultraep":
        return plan_ultraep(
            counts,
            num_slots,
            min_rows=min_rows,
            block=block,
            min_gain=min_gain,
            replica_cost=replica_cost,
            cost=inputs.cost,
        )
    if planner == "fixed":
        if slot_expert is None:
            raise ValueError("planner 'fixed' needs slot_expert")
        return plan_fixed(counts, slot_expert, block=block)
    raise ValueError(f"unknown planner {planner!r}")


def resplit_if_balanced(
    counts: torch.Tensor,
    slot_expert: torch.Tensor,
    num_slots: int,
    block: int,
    replan_above: float,
    inputs: Optional[PlanInputs] = None,
) -> Optional[ReplicaPlan]:
    """The ``fixed`` re-split of ``counts`` among the replicas of ``slot_expert`` if it leaves the busiest rank at
    most ``replan_above`` times the mean load, else None (plan anew). With a node scope over several nodes
    (``inputs.node_ranks``) the mean is the busiest node's: replicas inside nodes cannot bring a rank below it, so the
    global mean would make every micro-batch plan anew."""
    kept = make_plan("fixed", counts, num_slots, block=block, slot_expert=slot_expert)
    loads = kept.rank_loads().to(torch.float64)
    G = inputs.node_ranks if inputs is not None else 0
    mean = loads.view(-1, G).mean(dim=1).max() if G else loads.mean()
    return kept if loads.max().item() <= replan_above * mean.item() else None


def alloc_fractions(alloc: torch.Tensor, num_local: int) -> torch.Tensor:
    """``[E, R]`` inclusive cumulative share of every expert's rows per destination rank (owner only for an expert
    without rows)."""
    E, R = alloc.shape
    a = alloc.to(torch.float64)
    cnt = a.sum(dim=1, keepdim=True)
    owner = torch.zeros_like(a)
    owner[torch.arange(E), torch.arange(E) // num_local] = 1.0
    frac = torch.where(cnt > 0, a / cnt.clamp(min=1), owner)
    cum = frac.cumsum(dim=1)
    cum[:, -1] = 1.0
    return cum


def resplit_alloc(cum_frac: torch.Tensor, expert_count: torch.Tensor) -> torch.Tensor:
    """``[E, R]`` rows per destination: ``expert_count`` split in the shares ``cum_frac`` (exact integer sums, only
    destinations with a positive share get rows)."""
    # the epsilon keeps the first plan's own counts exact under float64 rounding of a / cnt
    bounds = torch.floor(cum_frac * expert_count.to(torch.float64).unsqueeze(1) + 1e-6).to(torch.int64)
    bounds[:, -1] = expert_count
    return torch.diff(bounds, dim=1, prepend=torch.zeros_like(bounds[:, :1]))
