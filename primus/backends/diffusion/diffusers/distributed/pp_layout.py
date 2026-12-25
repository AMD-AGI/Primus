###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Which blocks go to which pipeline stage: ``resolve_layout`` (a pure function), the cost model that feeds it and the
setup report.

The rules (``primus_diffusion_pp``, see ``pp.py::PpConfig`` and the pipeline-parallel guide), in precedence order:

1. ``split``: explicit blocks per stage. Wins; combined with ``first_stage_blocks`` / ``last_stage_blocks``, ``balance:
   cost`` (or any explicit ``balance``) or ``prologue_cost`` / ``epilogue_cost`` it is refused.
2. ``first_stage_blocks`` / ``last_stage_blocks``: fix stage 0 and / or the last stage (Megatron's
   ``decoder_first_pipeline_num_layers`` / ``decoder_last_pipeline_num_layers``); the remaining blocks are spread over the
   other stages by ``balance``.
3. ``balance``: ``even`` (default: as even as possible, the remainder on the middle stages first, then stage 0, then the
   last; the rule the code always had) or ``cost`` (contiguous partition that minimises the heaviest stage, with the
   cost of every block and of the prologue / epilogue from ``collect_stats``; among the partitions with that heaviest
   stage the loads are made as even as possible, and a remaining tie goes by the ``even`` rule: with equal block costs
   ``cost`` is ``even``, and the first and last stage stay the lighter ones).

Costs are forward FLOPs from the module shapes (``metrics/flops.layer_flops``, every linear / conv layer applied to one
position), so they need no data and no materialised weights (a model on the ``meta`` device works). They are a *relative*
measure: a model whose blocks differ by more than their linear layers (attention over a long sequence, two block kinds
with different token counts) provides ``model.pp_block_costs() -> PpCosts`` (no arguments) and the model's numbers are
used instead.

Mixture-of-experts blocks: expert weights are 3-D parameters run by bmm / grouped_mm, which the default count does not
see (a token runs through its top-k experts only, so FLOPs follow the active experts, while memory follows the total
experts divided by the expert-parallel size). ``balance: cost`` is therefore refused for a block whose parameters sit
mostly in such tensors (``check_costs_visible``) unless the model injects its per-block costs through
``pp_block_costs``; ``resolve_layout`` itself only sees the cost list and is indifferent to where it comes from.
Not done yet: a ``balance: memory`` objective for MoE models, and the expert-parallel size in the report's memory column
(``layout_report`` takes it as ``expert_shard``, but the pipeline hook does not know it yet).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

SECTION = "primus_diffusion_pp"
BALANCE = ("even", "cost")
VIRTUAL_STAGES = (
    1,
    2,
)  #: the accepted ``virtual_stages``: 1 = one stage per rank, 2 = interleaved 1F1B with two
_INF = float("inf")

#: bytes per parameter of the sharded training state (fp32 master + fp32 grad + AdamW m, v)
STATE_BYTES = 16
#: bytes per parameter a stage holds unsharded under the default ``reshard_after_forward: false`` (bf16 gathered
#: parameters + the fp32 gradients that stay unsharded until the end-of-step reduce; see ``pp.py``)
GATHERED_BYTES = 6


@dataclass(frozen=True)
class PpCosts:
    """Relative cost of the parts of a model (forward FLOPs, any consistent unit)."""

    blocks: Tuple[float, ...]
    prologue: float = 0.0
    epilogue: float = 0.0
    #: optional, per block: bytes one token moves through the expert-parallel all-to-alls in a forward (dispatch + combine);
    #: shown in the setup report, not used by the partition
    a2a_bytes: Tuple[float, ...] = ()


@dataclass(frozen=True)
class PpStats:
    """What the setup report needs: the costs and the parameter counts of each part."""

    costs: PpCosts
    block_params: Tuple[int, ...]
    prologue_params: int = 0
    epilogue_params: int = 0
    #: per block, the parameters in tensors of 3 or more dimensions that sit directly on a module the FLOP counter does
    #: not count (expert weights run by bmm / grouped_mm); the default costs do not see their FLOPs
    blind_params: Tuple[int, ...] = ()
    #: the costs came from the model's ``pp_block_costs``
    model_costs: bool = False


# --------------------------------------------------------------------------------------------- the resolver


def _check_int(name: str, value: Any, low: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{SECTION}.{name} must be an integer >= {low}, got {value!r}")
    if value < low:
        raise ValueError(f"{SECTION}.{name} must be >= {low}, got {value}")
    return value


def _check_cost(name: str, value: Any) -> Optional[float]:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(
            f"{SECTION}.{name} must be 'auto' or a number >= 0 (block-equivalents), got {value!r}"
        )
    return float(value)


def _even_sizes(remaining: int, free: Sequence[int], n_stages: int) -> dict:
    """``remaining`` blocks as evenly as possible over the ``free`` stages: the remainder goes to the free middle
    stages first (stage 0 also carries the embedders, the last stage the output projection), then to stage 0, then the
    last."""
    base, rem = divmod(remaining, len(free))
    sizes = {i: base for i in free}
    order = [i for i in free if 0 < i < n_stages - 1] + [i for i in (0, n_stages - 1) if i in sizes]
    for i in dict.fromkeys(order):
        if rem == 0:
            break
        sizes[i] += 1
        rem -= 1
    return sizes


#: weight step of the tie-break below; far under any load difference between two different partitions
_TIE_EPS = 1e-8


def _partition_cost(
    costs: Sequence[float], lo: int, hi: int, ranks: Sequence[int], ef: float, el: float
) -> List[int]:
    """Sizes of ``len(ranks)`` contiguous stages over blocks ``lo..hi`` that minimise the heaviest stage; the first of
    them also carries ``ef`` and the last ``el``.

    Among the partitions with that heaviest stage, the one with the most even loads (least sum of squares) wins, and a
    remaining tie goes by the ``even`` rule: ``ranks[j]`` orders the stages by how readily they take a block (a lower
    rank takes it first: the middle stages from the front, then stage 0, then the last stage), which a weight
    ``1 + eps * rank`` on the squared load expresses. With equal block costs and no extras this is the ``even``
    layout."""
    k = len(ranks)
    if k == 1:
        return [hi - lo]
    P = [0.0]
    for c in costs:
        P.append(P[-1] + c)

    def load(j: int, a: int, b: int) -> float:
        return P[b] - P[a] + (ef if j == 0 else 0.0) + (el if j == k - 1 else 0.0)

    # mm[j][i]: least heaviest stage when blocks i..hi go to the stages j..k-1 (each at least one block)
    mm = [[_INF] * (hi + 1) for _ in range(k + 1)]
    for i in range(lo, hi):
        mm[k - 1][i] = load(k - 1, i, hi)
    for j in range(k - 2, -1, -1):
        for i in range(lo, hi - (k - j) + 1):
            best = _INF
            for m in range(i + 1, hi - (k - 1 - j) + 1):
                v = max(load(j, i, m), mm[j + 1][m])
                if v < best:
                    best = v
            mm[j][i] = best
    best = mm[0][lo]
    bound = best + 1e-9 * max(1.0, abs(best))
    scale = best if best > 0 else 1.0
    # sq[j][i]: least weighted sum of squared loads (in units of the best heaviest stage) under that bound
    sq = [[_INF] * (hi + 1) for _ in range(k + 1)]
    pick = [[-1] * (hi + 1) for _ in range(k + 1)]
    weight = [1.0 + _TIE_EPS * r for r in ranks]
    for i in range(lo, hi):
        v = load(k - 1, i, hi)
        if v <= bound:
            sq[k - 1][i] = weight[k - 1] * (v / scale) ** 2
    for j in range(k - 2, -1, -1):
        for i in range(lo, hi - (k - j) + 1):
            best_j, arg = _INF, -1
            for m in range(i + 1, hi - (k - 1 - j) + 1):
                v = load(j, i, m)
                if v > bound:
                    break  # loads only grow with m
                rest = sq[j + 1][m]
                if rest == _INF:
                    continue
                total = weight[j] * (v / scale) ** 2 + rest
                if total < best_j:
                    best_j, arg = total, m
            sq[j][i], pick[j][i] = best_j, arg
    sizes, cur = [], lo
    for j in range(k - 1):
        nxt = pick[j][cur]
        sizes.append(nxt - cur)
        cur = nxt
    sizes.append(hi - cur)
    return sizes


def check_layout_keys(cfg: Any, explicit_balance: bool = False) -> None:
    """The refusals that need only the configuration, not the block count: bad values and conflicting keys. Raises
    ``ValueError``. ``explicit_balance``: ``balance`` was written in the YAML (a default ``even`` cannot be told from
    one, so the caller says); with a ``split`` any explicit ``balance`` is refused."""
    get = lambda name, default=None: getattr(cfg, name, default)  # noqa: E731
    split, first, last = get("split"), get("first_stage_blocks"), get("last_stage_blocks")
    balance = get("balance", "even")
    prologue, epilogue = _check_cost("prologue_cost", get("prologue_cost")), _check_cost(
        "epilogue_cost", get("epilogue_cost")
    )
    vstages = get("virtual_stages", 1)
    if _check_int("virtual_stages", 1 if vstages is None else vstages) not in VIRTUAL_STAGES:
        raise ValueError(
            f"{SECTION}.virtual_stages: {vstages} is not supported yet: {VIRTUAL_STAGES[0]} (one stage per rank) and "
            f"{VIRTUAL_STAGES[1]} (two stages per rank: interleaved 1F1B, zero-bubble V, DualPipeV) are accepted"
        )
    if balance not in BALANCE:
        raise ValueError(f"{SECTION}.balance must be one of {BALANCE}, got {balance!r}")
    if first is not None:
        _check_int("first_stage_blocks", first)
    if last is not None:
        _check_int("last_stage_blocks", last)
    if split is not None:
        if first is not None or last is not None:
            raise ValueError(
                f"{SECTION}.split and {SECTION}.first_stage_blocks / last_stage_blocks both set: split already "
                "gives every stage's block count; set one of them"
            )
        if balance != "even" or explicit_balance:
            raise ValueError(
                f"{SECTION}.split and {SECTION}.balance both set: split already gives every stage's block count, "
                "balance only spreads the blocks that no key fixed; set one of them"
            )
        if prologue is not None or epilogue is not None:
            raise ValueError(
                f"{SECTION}.prologue_cost / epilogue_cost only weigh the balance of the remaining stages: "
                "they have no effect with an explicit split"
            )
    elif balance == "even" and (prologue is not None or epilogue is not None):
        raise ValueError(
            f"{SECTION}.prologue_cost / epilogue_cost weigh the cost balance: set {SECTION}.balance: cost "
            "(they have no effect with balance: even)"
        )


def resolve_layout(
    n_blocks: int, n_stages: int, cfg: Any = None, costs: Optional[PpCosts] = None
) -> List[List[int]]:
    """Contiguous block indices of each stage (a list of ``n_stages`` lists covering ``0..n_blocks-1`` in order).

    ``cfg`` is anything with the attributes of ``pp.PpConfig`` (missing ones count as unset): ``split``,
    ``first_stage_blocks``, ``last_stage_blocks``, ``balance``, ``prologue_cost``, ``epilogue_cost``,
    ``virtual_stages``. ``costs`` is needed for ``balance: cost``. No argument gives the default rule. Pure: no model,
    no process group, no torch.
    """
    get = lambda name, default=None: getattr(cfg, name, default)  # noqa: E731
    split, first, last = get("split"), get("first_stage_blocks"), get("last_stage_blocks")
    balance = get("balance", "even")
    prologue, epilogue = get("prologue_cost"), get("epilogue_cost")
    check_layout_keys(cfg)
    prologue, epilogue = _check_cost("prologue_cost", prologue), _check_cost("epilogue_cost", epilogue)
    if n_stages < 1:
        raise ValueError(f"the number of stages must be >= 1, got {n_stages}")
    if n_blocks < n_stages:
        raise ValueError(
            f"the model has {n_blocks} blocks, fewer than pp_size {n_stages}: every stage needs a block"
        )
    if split is not None:
        if len(split) != n_stages or sum(split) != n_blocks or any(s < 1 for s in split):
            raise ValueError(
                f"{SECTION}.split {list(split)} must give pp_size ({n_stages}) counts >= 1 summing to the block "
                f"count ({n_blocks})"
            )
        sizes = list(split)
    else:
        if n_stages == 1:
            if first is not None or last is not None:
                raise ValueError(
                    f"{SECTION}.first_stage_blocks / last_stage_blocks need pipeline parallelism (pp_size > 1)"
                )
            return [list(range(n_blocks))]
        fixed = {}
        if first is not None:
            fixed[0] = first
        if last is not None:
            fixed[n_stages - 1] = last
        free = [i for i in range(n_stages) if i not in fixed]
        remaining = n_blocks - sum(fixed.values())
        if not free:
            if remaining != 0:
                raise ValueError(
                    f"{SECTION}.first_stage_blocks ({first}) + last_stage_blocks ({last}) = {first + last}, but "
                    f"pp_size {n_stages} has no other stage and the model has {n_blocks} blocks"
                )
            sizes_free = {}
        elif remaining < len(free):
            raise ValueError(
                f"{SECTION}.first_stage_blocks / last_stage_blocks ({fixed}) leave {remaining} blocks for the "
                f"{len(free)} other stage(s) of {n_blocks} blocks: every stage needs at least one block"
            )
        elif balance == "even":
            sizes_free = _even_sizes(remaining, free, n_stages)
        else:
            if costs is None:
                raise ValueError(f"{SECTION}.balance: cost needs the per-block costs, but none were given")
            block_costs = [float(c) for c in costs.blocks]
            if len(block_costs) != n_blocks:
                raise ValueError(
                    f"the block costs have {len(block_costs)} entries for a model with {n_blocks} blocks"
                )
            if any(not math.isfinite(c) or c < 0 for c in block_costs):
                raise ValueError(f"the block costs must be finite and >= 0, got {block_costs}")
            mean = sum(block_costs) / n_blocks
            unit = mean if mean > 0 else 1.0
            pro = costs.prologue if prologue is None else prologue * unit
            epi = costs.epilogue if epilogue is None else epilogue * unit
            lo = fixed.get(0, 0)
            hi = n_blocks - fixed.get(n_stages - 1, 0)
            ranks = [i if 0 < i < n_stages - 1 else n_stages - 1 + (i > 0) for i in free]
            part = _partition_cost(
                block_costs,
                lo,
                hi,
                ranks,
                float(pro) if 0 in free else 0.0,
                float(epi) if (n_stages - 1) in free else 0.0,
            )
            sizes_free = dict(zip(free, part))
        sizes = [fixed.get(i, sizes_free.get(i)) for i in range(n_stages)]
    out, start = [], 0
    for size in sizes:
        out.append(list(range(start, start + size)))
        start += size
    return out


def layout_rule(cfg: Any) -> str:
    """The rule ``resolve_layout`` applied, for the setup report."""
    if getattr(cfg, "split", None) is not None:
        return "split"
    ends = (
        getattr(cfg, "first_stage_blocks", None) is not None
        or getattr(cfg, "last_stage_blocks", None) is not None
    )
    balance = getattr(cfg, "balance", "even")
    return f"first/last + balance:{balance}" if ends else f"balance:{balance}"


# --------------------------------------------------------------------------------------------- cost model


def _part_stats(model: Any, name: str) -> Tuple[float, int]:
    """``(forward FLOPs per position, parameters)`` of the named submodule or parameter."""
    import torch

    from primus.backends.diffusion.diffusers.metrics.flops import layer_flops

    part = getattr(model, name)
    if isinstance(part, torch.nn.Parameter):
        return 0.0, part.numel()
    return float(sum(layer_flops(m, 1) for m in part.modules())), sum(p.numel() for p in part.parameters())


def collect_stats(model: Any, plan: Any, blocks: Sequence[Any]) -> PpStats:
    """Costs and parameter counts of the flat block list ``blocks`` (the concatenation of the plan's lists, in
    execution order) and of the plan's prologue / epilogue. The model's own ``pp_block_costs()`` (a bound method, no
    arguments) wins for the costs when it exists and returns a ``PpCosts``; otherwise each part costs the forward FLOPs of its linear and conv
    layers at one position (parameter-proportional; attention matmuls are not counted). Works on a ``meta`` model.
    """
    block_flops, block_params, blind = [], [], []
    for block in blocks:
        block_flops.append(float(sum(_layer(m) for m in block.modules())))
        block_params.append(sum(p.numel() for p in block.parameters()))
        blind.append(
            sum(
                p.numel()
                for m in block.modules()
                if _layer(m) == 0
                for p in m.parameters(recurse=False)
                if p.ndim >= 3
            )
        )
    pro = [_part_stats(model, n) for n in plan.prologue]
    epi = [_part_stats(model, n) for n in plan.epilogue]
    costs = PpCosts(tuple(block_flops), sum(f for f, _ in pro), sum(f for f, _ in epi))
    if (
        sum(block_flops) == 0
    ):  # no linear or conv layer to count: parameter counts are the next best relative measure
        costs = PpCosts(
            tuple(float(p) for p in block_params),
            float(sum(p for _, p in pro)),
            float(sum(p for _, p in epi)),
        )
    model_costs = False
    hook = getattr(model, "pp_block_costs", None)
    if callable(hook):
        given = hook()
        if given is not None:
            if not isinstance(given, PpCosts):
                raise ValueError(f"pp_block_costs() must return a PpCosts, got {type(given).__name__}")
            if len(given.blocks) != len(blocks):
                raise ValueError(
                    f"pp_block_costs() returned {len(given.blocks)} block costs for {len(blocks)} blocks"
                )
            if given.a2a_bytes and len(given.a2a_bytes) != len(blocks):
                raise ValueError(
                    f"pp_block_costs() returned {len(given.a2a_bytes)} all-to-all sizes for {len(blocks)} blocks"
                )
            costs, model_costs = given, True
    return PpStats(
        costs, tuple(block_params), sum(p for _, p in pro), sum(p for _, p in epi), tuple(blind), model_costs
    )


#: the share of a block's parameters that may sit outside the counted layers before ``balance: cost`` is refused
BLIND_SHARE = 0.05


def check_costs_visible(stats: PpStats) -> None:
    """Refuse ``balance: cost`` when the default cost count cannot see a block's FLOPs: more than ``BLIND_SHARE`` of its
    parameters are 3-D (or higher) tensors on modules that are neither ``nn.Linear`` nor convolutions, i.e. expert
    weights run by bmm / grouped_mm, which count as zero FLOPs (a mixture-of-experts block would look cheaper than a dense
    one). Passes when the model supplies its costs (``pp_block_costs``)."""
    if stats.model_costs:
        return
    for i, (blind, total) in enumerate(zip(stats.blind_params, stats.block_params)):
        if total and blind / total > BLIND_SHARE:
            raise ValueError(
                f"{SECTION}.balance: cost counts the FLOPs of linear and convolution layers only, but block {i} has "
                f"{blind} of its {total} parameters ({100.0 * blind / total:.0f}%) in 3-D tensors (expert weights run "
                "by bmm / grouped_mm) whose FLOPs it cannot see: the costs would be wrong. The model must provide "
                "pp_block_costs(); or set the block counts with split / first_stage_blocks / last_stage_blocks"
            )


def _layer(module: Any) -> int:
    from primus.backends.diffusion.diffusers.metrics.flops import layer_flops

    return layer_flops(module, 1)


# --------------------------------------------------------------------------------------------- the report


def _ranges(ids: Sequence[int]) -> str:
    return f"{ids[0]}-{ids[-1]}" if len(ids) > 1 else str(ids[0])


def layout_report(
    layout: Sequence[Sequence[int]],
    stats: PpStats,
    cfg: Any = None,
    shard: int = 1,
    schedule: str = "1f1b",
    reshard_after_forward: bool = False,
    expert_shard: Optional[int] = None,
) -> List[str]:
    """Lines for the setup log: per stage the block range, parameters, share of the FLOPs and the projected memory.

    Memory (arithmetic, not measured): the sharded training state ``16 B x parameters / shard`` (the parameters in
    3-D expert tensors, ``stats.blind_params``, are divided by ``expert_shard`` instead, default ``shard``), plus, when
    ``reshard_after_forward`` is false (the pipeline perf-policy default), what a stage holds unsharded (``6 B x
    parameters``: bf16 gathered parameters and fp32 gradients that wait for the last micro-batch); with
    ``reshard_after_forward: true`` that term is left out (one unit is gathered at a time). Activations of the
    micro-batches in flight come on top (1F1B: at most ``pp - stage``, GPipe: all micro-batches, the V schedules ``zbv`` and
    ``dualpipev``: ``n/a``, not computed) and depend on the latent shape, so they are listed as a count.
    """
    n = len(layout)
    costs = stats.costs
    eshard = max(1, shard if expert_shard is None else expert_shard)
    blind_all = stats.blind_params or (0,) * len(stats.block_params)
    block_cost = [sum(costs.blocks[i] for i in ids) for ids in layout]
    block_params = [sum(stats.block_params[i] for i in ids) for ids in layout]
    blind = [sum(blind_all[i] for i in ids) for ids in layout]
    cost = list(block_cost)
    params = list(block_params)
    cost[0] += costs.prologue
    cost[-1] += costs.epilogue
    params[0] += stats.prologue_params
    params[-1] += stats.epilogue_params
    total = sum(cost) or 1.0
    held = (
        "sharded state only, reshard_after_forward: true"
        if reshard_after_forward
        else "sharded state + unsharded gathered/gradient copies"
    )
    lines = [
        f"pipeline layout: {n} stages, {sum(len(i) for i in layout)} blocks, rule {layout_rule(cfg)}, "
        f"schedule {schedule}, shard {shard}; FLOP share = forward linear FLOPs (prologue on stage 0, epilogue on the "
        f"last), memory = {held}, activations not included"
    ]
    for k, ids in enumerate(layout):
        dense = params[k] - blind[k]
        state = STATE_BYTES * (dense / max(1, shard) + blind[k] / eshard)
        mem = (state + (0 if reshard_after_forward else GATHERED_BYTES * params[k])) / 1e9
        # 1F1B: at most ``n - k``; GPipe: all micro-batches; the V schedules hold another number per stage, which is not computed here
        inflight = "M" if schedule == "gpipe" else "n/a" if schedule in ("zbv", "dualpipev") else f"<={n - k}"
        a2a = ""
        if costs.a2a_bytes:
            a2a = f", all-to-all {sum(costs.a2a_bytes[i] for i in ids) / 1e3:.1f} kB/token"
        lines.append(
            f"  stage {k}: blocks {_ranges(ids)} ({len(ids)}), params {params[k] / 1e9:.3f}B, "
            f"FLOP share {100.0 * cost[k] / total:.1f}%, projected memory {mem:.1f} GB, "
            f"micro-batches in flight {inflight}{a2a}"
        )
    return lines
