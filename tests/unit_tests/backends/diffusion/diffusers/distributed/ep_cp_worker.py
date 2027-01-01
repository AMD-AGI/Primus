###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""EP folded over data-parallel x context-parallel ranks, token-choice routing, on gloo / CPU / fp32 (the unit tests) or nccl / RCCL /
fp32 (``--device cuda``, see ``main``).

Net: ``Linear -> L x (x + Attn(x); x + TokenChoiceMoE(x)) -> Linear`` with a per-token MSE loss, ``world = dp x cp`` ranks
(``rank = dp_rank * cp + cp_rank``). Every sample is a full sequence of ``TOK`` tokens; under CP a rank holds its contiguous shard of
``TOK / cp`` tokens and its loss is ``sum(shard token losses) / TOK`` so the sum over the CP ranks of a sample is the sample's loss.
The toy attention is a real CP consumer: queries are local, keys / values are all-gathered over the CP group (autograd: the backward
sums the gradient over the group and keeps the local slice); skipping the gather changes the loss (mutant ``no_attn_gather``).

The reference (``_reference``) is one process on the unsharded weights with full sequences, the naive per-token MoE of
``ep_token_choice_worker`` and the aux loss added explicitly. The EP run is compared at every step on the loss, the aux values, the gate
bias; at step 0 on every gradient; at the end on every weight. Gradient sync is either written out by hand (``manual``: dense gradients
summed over the world and divided by ``dp``; expert gradients summed over the ``ep_shard`` group and divided by ``dp``) or done by the real
``apply_expert_fsdp`` + ``fully_shard`` path (``fsdp``). The mesh itself (EP, ``ep_shard`` and CP group membership) is checked against the
rank-layout table of ``distributed/mesh.py``.
"""

import argparse
import math
import os
import sys
import tempfile
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from primus.backends.diffusion.diffusers.distributed import ep_token_choice as tc
from tests.unit_tests.backends.diffusion.diffusers.distributed import (
    ep_token_choice_worker as tcw,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed.ep_token_choice_worker import (
    INTER,
    LAYERS,
    LR,
    RTOL,
    E,
    H,
    _close,
    _full,
    _local,
    _naive_moe,
)

TOK = 24  # tokens of a full sample (divisible by cp 1, 2, 4)

CASES = {
    # world 4
    "dp2_cp2_ep4": dict(world=4, cp=2, ep=4),
    "dp1_cp4_ep4": dict(world=4, cp=4, ep=4),
    "dp2_cp2_ep2_unfolded": dict(world=4, cp=2, ep=2),  # ep = cp: the EP group is exactly a CP group
    "dp1_cp4_ep2": dict(world=4, cp=4, ep=2),  # ep < cp
    "dp2_cp2_ep4_aux_bias": dict(
        world=4, cp=2, ep=4, aux=0.3, bias=0.05, M=2, steps=3, shared=True, norm=True
    ),
    "dp1_cp4_ep4_aux_bias": dict(world=4, cp=4, ep=4, aux=0.3, bias=0.05, M=2, steps=3),
    "dp2_cp2_ep4_fsdp": dict(
        world=4, cp=2, ep=4, fsdp=True, aux=0.2, M=2, shared=True
    ),  # ep_shard size 1, divide factor 2
    "dp1_cp4_ep4_fsdp": dict(world=4, cp=4, ep=4, fsdp=True),  # ep_shard size 1, divide factor 1
    "dp1_cp4_ep2_fsdp": dict(
        world=4, cp=4, ep=2, fsdp=True, aux=0.2
    ),  # ep_shard size 2, divide factor 1 (sum mode forced)
    "dp2_cp2_ep2_fsdp": dict(world=4, cp=2, ep=2, fsdp=True),
    # world 8
    "dp2_cp4_ep4": dict(world=8, cp=4, ep=4),
    "dp2_cp4_ep8": dict(world=8, cp=4, ep=8, aux=0.2, bias=0.05, steps=2),
    "dp2_cp4_ep8_fsdp": dict(world=8, cp=4, ep=8, fsdp=True, sigmoid=True, norm=True),
    "dp2_cp4_ep2_fsdp": dict(world=8, cp=4, ep=2, fsdp=True),
    # mutants: each must make the run fail
    # GPU smoke (world 8, dp 2 x cp 4) with activation checkpointing around the MoE blocks
    "dp2_cp4_ep8_aux_bias_ac": dict(
        world=8, cp=4, ep=8, aux=0.2, bias=0.05, M=2, steps=3, shared=True, ac=True
    ),
    "dp2_cp4_ep4_fsdp_aux_ac": dict(world=8, cp=4, ep=4, fsdp=True, aux=0.2, M=2, ac=True),
    "mut_no_attn_gather": dict(world=4, cp=2, ep=4, mutant="no_attn_gather"),
    "mut_expert_no_ep_shard_reduce": dict(world=4, cp=2, ep=2, mutant="no_ep_shard_reduce"),
    "mut_expert_reduce_dp_only": dict(world=4, cp=4, ep=2, mutant="reduce_same_cp_only"),
    "mut_expert_divide_world": dict(world=4, cp=2, ep=4, mutant="divide_world"),
    "mut_expert_divide_ep_shard": dict(world=4, cp=4, ep=2, mutant="divide_ep_shard"),
    "mut_dense_reduce_dp_only": dict(world=4, cp=2, ep=4, mutant="dense_same_cp_only"),
    "mut_aux_cp_local_stats": dict(world=4, cp=4, ep=4, aux=0.3, mutant="aux_local"),
    "mut_bias_dp_group_only": dict(world=4, cp=2, ep=4, bias=0.05, steps=3, M=2, mutant="bias_dp_only"),
    "mut_fsdp_expert_factor_world": dict(world=4, cp=2, ep=4, fsdp=True, mutant="fsdp_factor_world"),
    "mut_fsdp_expert_factor_ep_shard": dict(world=4, cp=4, ep=2, fsdp=True, mutant="fsdp_factor_ep_shard"),
    "mut_fsdp_sum_mode_on_size1_group": dict(world=4, cp=2, ep=4, fsdp=True, mutant="fsdp_sum_size1"),
    # activation checkpointing (the recompute re-issues the CP aux all-reduces and the EP all-to-alls) and two more CP mutants
    "dp2_cp2_ep4_aux_bias_ac": dict(
        world=4, cp=2, ep=4, aux=0.3, bias=0.05, M=2, steps=3, shared=True, ac=True
    ),
    "dp1_cp4_ep4_aux_ac": dict(world=4, cp=4, ep=4, aux=0.3, ac=True),
    "mut_sum_over_group_backward_sums": dict(world=4, cp=4, ep=4, aux=0.3, mutant="sum_backward"),
    "mut_aux_tokens_not_times_cp": dict(world=4, cp=4, ep=4, aux=0.3, mutant="aux_no_cp_tokens"),
    "mut_ac_recompute_routes_again": dict(
        world=4, cp=2, ep=4, aux=0.3, bias=0.05, steps=2, ac=True, mutant="ac_no_replay"
    ),
}
_DEFAULT = dict(
    topk=2,
    sigmoid=False,
    norm=False,
    shared=False,
    aux=0.0,
    bias=0.0,
    M=1,
    steps=1,
    fsdp=False,
    mutant=None,
    ac=False,
)


def case_world(case):
    return CASES[case]["world"]


def _spec(case):
    spec = {**_DEFAULT, **CASES[case]}
    spec["dp"] = spec["world"] // spec["cp"]
    return spec


# ------------------------------------------------------------------------------------------------ model and reference


class _Gather(torch.autograd.Function):
    """All-gather along dim 0 (rank order); the backward sums the gradient over the group and keeps the local slice."""

    @staticmethod
    def forward(ctx, x, group):
        ctx.group, ctx.rank, ctx.n = group, dist.get_rank(group), dist.get_world_size(group)
        parts = [torch.empty_like(x) for _ in range(ctx.n)]
        dist.all_gather(parts, x.contiguous(), group=group)
        return torch.cat(parts, dim=0)

    @staticmethod
    def backward(ctx, grad):
        grad = grad.contiguous().clone()
        dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=ctx.group)
        return grad.chunk(ctx.n, dim=0)[ctx.rank], None


class Attn(nn.Module):
    """Single-head non-causal attention over the whole sample: the CP group is needed to see the keys / values of the other shards."""

    def __init__(self):
        super().__init__()
        # no key bias: softmax is invariant to it, its gradient is a pure rounding residue (~1e-11) that no tolerance can compare
        self.q, self.v, self.o = (nn.Linear(H, H) for _ in range(3))
        self.k = nn.Linear(H, H, bias=False)
        self.cp_group = None

    def forward(self, x):
        q, k, v = self.q(x), self.k(x), self.v(x)
        if self.cp_group is not None:
            k, v = _Gather.apply(k, self.cp_group), _Gather.apply(v, self.cp_group)
        scores = (q @ k.T / math.sqrt(H)).softmax(-1)
        return self.o(scores @ v)


class Net(nn.Module):
    def __init__(self, spec, seed):
        super().__init__()
        torch.manual_seed(seed)
        cfg = tc.TokenChoiceConfig(
            E,
            spec["topk"],
            "sigmoid" if spec["sigmoid"] else "softmax",
            spec["norm"],
            1.0,
            spec["aux"],
            spec["bias"],
        )
        self.inp = nn.Linear(H, H)
        self.attn = nn.ModuleList(Attn() for _ in range(LAYERS))
        self.layers = nn.ModuleList(
            tc.TokenChoiceMoE(
                H,
                INTER,
                cfg,
                shared_expert=(
                    nn.Sequential(nn.Linear(H, H), nn.SiLU(), nn.Linear(H, H)) if spec["shared"] else None
                ),
            )
            for _ in range(LAYERS)
        )
        self.out = nn.Linear(H, H)
        self.ac = (
            False  #: checkpoint every MoE block (set for the EP run only, the reference does not checkpoint)
        )
        with torch.no_grad():
            for moe in self.layers:
                moe.gate.weight.normal_(0, 0.5)
                moe.experts.gate_up_proj.normal_(0, 0.3)
                moe.experts.down_proj.normal_(0, 0.3)
        self.to(tcw._DEVICE)  # the values above are drawn on the host: the same on every device

    def forward(self, x):
        h = self.inp(x)
        for attn, moe in zip(self.attn, self.layers):
            h = h + attn(h)
            y = tc.routed_checkpoint(lambda t, moe=moe: moe(t)[0], h) if self.ac else moe(h)[0]
            h = h + y
        return self.out(h)


def _batch(d, m, step):
    g = torch.Generator().manual_seed(1000 + 97 * d + 13 * m + 7919 * step)
    return torch.randn(TOK, H, generator=g).to(tcw._DEVICE), torch.randn(TOK, H, generator=g).to(tcw._DEVICE)


def _reference(spec):
    """The whole run in one process (full sequences, naive routing)."""
    dp, M = spec["dp"], spec["M"]
    net = Net(spec, seed=0)
    biases = [m.gate.e_score_correction_bias.clone() for m in net.layers]
    rec = dict(loss=[], aux=[], bias=[], grad0=None)
    for step in range(spec["steps"]):
        for p in net.parameters():
            p.grad = None
        step_loss, step_aux = 0.0, [[None] * M for _ in range(dp)]
        loads = [torch.zeros(E, device=tcw._DEVICE) for _ in range(LAYERS)]
        for d in range(dp):
            for m in range(M):
                x, target = _batch(d, m, step)
                h = net.inp(x)
                auxes = []
                for attn, moe, bias in zip(net.attn, net.layers, biases):
                    h = h + attn(h)
                    y, aux, idx = _naive_moe(moe, h, bias)
                    h = h + y
                    auxes.append(aux)
                    loads[len(auxes) - 1] += torch.bincount(idx.flatten(), minlength=E).float()
                main = F.mse_loss(net.out(h), target)
                total = main
                for a in auxes:
                    if a is not None:
                        total = total + spec["aux"] * a
                (total / (M * dp)).backward()
                step_loss += float(main.detach()) / (M * dp)
                step_aux[d][m] = [float(a.detach()) if a is not None else None for a in auxes]
        rec["loss"].append(step_loss)
        rec["aux"].append(step_aux)
        if step == 0:
            rec["grad0"] = {n: p.grad.clone() for n, p in net.named_parameters()}
        with torch.no_grad():
            for p in net.parameters():
                p.add_(p.grad, alpha=-LR)
        if spec["bias"] > 0:
            for i in range(LAYERS):
                biases[i] = biases[i] + spec["bias"] * torch.sign(loads[i].mean() - loads[i])
        rec["bias"].append([b.clone() for b in biases])
    rec["final"] = {n: p.detach().clone() for n, p in net.named_parameters()}
    return rec


# ------------------------------------------------------------------------------------------------ the EP run


def _mesh(world, cp, ep):
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        build_mesh,
        resolve_dims,
    )

    return build_mesh(resolve_dims(world, cp=cp, ep=ep), tcw._DEVICE)


def _check_layout(pm, rank, world, cp, ep):
    """The rank-layout table of ``distributed/mesh.py``."""
    dims = pm.dims
    assert (dims.dp_size, dims.cp, dims.ep) == (world // cp, cp, ep)
    assert pm.dp_rank == rank // cp and dims.coords(rank)[2] == rank % cp
    base = rank // ep * ep
    assert dist.get_process_group_ranks(pm.ep_group) == list(range(base, base + ep)), "EP group"
    assert pm.ep_mesh["ep"].get_local_rank() == rank % ep
    n_shard = world // ep
    assert dist.get_process_group_ranks(pm.ep_shard_mesh.get_group()) == [
        rank % ep + i * ep for i in range(n_shard)
    ], "ep_shard group"
    cb = rank // cp * cp
    assert dist.get_process_group_ranks(pm.cp_group) == list(range(cb, cb + cp)), "CP group"


def _group_of(ranks_by_member, rank):
    """Collectively create one group per rank list; return the one containing ``rank``."""
    mine = None
    for ranks in ranks_by_member:
        g = dist.new_group(ranks)
        if rank in ranks:
            mine = g
    return mine


def _train(net, spec, pm, rank, rec, groups):
    cp, dp, M, world = pm.dims.cp, pm.dims.dp_size, spec["M"], pm.dims.world_size
    ep, mutant = pm.dims.ep, spec["mutant"]
    d, c = rank // cp, rank % cp
    shard = TOK // cp
    ep_rank = rank % ep
    ep_shard = world // ep
    for step in range(spec["steps"]):
        for p in net.parameters():
            p.grad = None
        tc.set_aux_loss_scale(1.0 / M)
        main_sum, aux_vals = 0.0, []
        for m in range(M):
            x, target = _batch(d, m, step)
            sl = slice(c * shard, (c + 1) * shard)
            out = net(x[sl])
            main = F.mse_loss(out, target[sl], reduction="sum") / (
                TOK * H
            )  # this shard's share of the sample loss
            (main / M).backward()
            main_sum += float(main.detach()) / M
            aux_vals.append(
                [float(g.last_aux_loss) if g.last_aux_loss is not None else None for g in gates(net)]
            )
        if not spec["fsdp"]:
            divisor = {"divide_world": world, "divide_ep_shard": ep_shard}.get(mutant, dp)
            for name, p in net.named_parameters():
                if p.grad is None:
                    raise AssertionError(f"{name} has no gradient")
                if "experts." in name:
                    if mutant != "no_ep_shard_reduce" and ep_shard > 1:
                        group = (
                            groups["expert_dp_only"]
                            if mutant == "reduce_same_cp_only"
                            else groups["ep_shard"]
                        )
                        dist.all_reduce(_local(p.grad), op=dist.ReduceOp.SUM, group=group)
                    _local(p.grad).div_(divisor)
                else:
                    group = groups["same_cp"] if mutant == "dense_same_cp_only" else dist.group.WORLD
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, group=group)
                    p.grad.div_(dp)
        loss = torch.tensor(main_sum / dp, device=tcw._DEVICE)
        dist.all_reduce(loss)
        _close(loss, torch.tensor(rec["loss"][step]), f"step {step} loss")
        for m in range(M):
            for i, v in enumerate(aux_vals[m]):
                want = rec["aux"][step][d][m][i]
                if (v is None) != (want is None) or (
                    v is not None and abs(v - want) > RTOL * max(abs(want), 1e-12)
                ):
                    raise AssertionError(f"step {step} micro {m} layer {i}: aux loss {v} != {want}")
        if step == 0:
            for name, p in net.named_parameters():
                ref, got = rec["grad0"][name], _full(p.grad)
                if "experts." in name and not spec["fsdp"]:
                    n = ref.shape[0] // ep
                    ref, got = ref[ep_rank * n : (ep_rank + 1) * n], _local(p.grad)
                _close(got, ref, f"step 0 gradient {name}")
        with torch.no_grad():
            for p in net.parameters():
                p.add_(p.grad, alpha=-LR)
        if spec["bias"] > 0:  # the trainer hook, with the group it uses (dp x cp)
            group = groups["dp_only"] if mutant == "bias_dp_only" else pm.data_cp_group
            for g in gates(net):
                g.update_bias(group)
            for i, g in enumerate(gates(net)):
                _close(g.e_score_correction_bias, rec["bias"][step][i], f"step {step} layer {i} gate bias")


def gates(net):
    return [moe.gate for moe in net.layers]


def _apply_mutant_globals(spec):
    mutant = spec["mutant"]
    if mutant == "aux_local":
        orig = tc.apply_token_choice_ep

        def no_cp(model, ep_mesh, cp_group=None):
            return orig(model, ep_mesh, None)

        tc.apply_token_choice_ep = no_cp
    elif mutant == "sum_backward":

        def forward(ctx, x, group):
            ctx.group = group
            out = x.clone()
            dist.all_reduce(out, op=dist.ReduceOp.SUM, group=group)
            return out

        def backward(ctx, grad):
            grad = grad.clone()
            dist.all_reduce(
                grad, op=dist.ReduceOp.SUM, group=ctx.group
            )  # wrong: counts each shard's gradient cp times
            return grad, None

        tc._SumOverGroup.forward = staticmethod(forward)
        tc._SumOverGroup.backward = staticmethod(backward)
    elif mutant == "aux_no_cp_tokens":

        def aux_loss(self, scores, load):
            n_tokens = max(scores.shape[0], 1)  # wrong: the local shard's token count, not T * cp
            load = load.float()
            score_sum = scores.float().sum(dim=0)
            if self.cp_group is not None and dist.is_initialized():
                load = load.clone()
                dist.all_reduce(load, op=dist.ReduceOp.SUM, group=self.cp_group)
                score_sum = tc._SumOverGroup.apply(score_sum, self.cp_group)
            f = load * self.cfg.num_experts / (self.cfg.top_k * n_tokens)
            return (f * (score_sum / n_tokens)).sum()

        tc.TokenChoiceGate.aux_loss = aux_loss
    elif mutant == "ac_no_replay":
        import torch.utils.checkpoint as _ckpt

        # a checkpoint without the saved routing: the recompute routes again, and a bias change between the forward and the backward
        # (the update of an earlier micro-batch of the step is not applied before the step ends, so emulate a non-deterministic
        # recompute by perturbing the scores) changes the per-expert counts
        def plain(fn, *a, **k):
            def run(*aa, **kk):
                out = fn(*aa, **kk)
                if tc.in_backward():
                    out = out * 1.0
                return out

            return _ckpt.checkpoint(run, *a, use_reentrant=False, **k)

        tc.routed_checkpoint = plain
        orig_topk = torch.topk

        def flaky_topk(x, k, *a, **kw):
            if tc.in_backward():
                x = x.flip(-1)  # the recompute disagrees with the forward
            return orig_topk(x, k, *a, **kw)

        torch.topk = flaky_topk


def run(rank, world, init_file, case, result_dir, device="cpu"):
    tcw.set_device(device)
    tcw.init_process_group(rank, world, device, init_file)
    if CASES[case].get("mutant"):
        try:
            _case(rank, world, case)
        except Exception as exc:  # noqa: BLE001
            print(
                f"[mutant {CASES[case]['mutant']}] rank {rank} killed by {type(exc).__name__}: {str(exc)[:200]}",
                flush=True,
            )
            open(os.path.join(result_dir, f"killed_{rank}"), "w").close()
            os._exit(0)
        open(os.path.join(result_dir, f"survived_{rank}"), "w").close()
        os._exit(0)
    try:
        _case(rank, world, case)
    finally:
        dist.destroy_process_group()


def _case(rank, world, case):
    from primus.backends.diffusion.diffusers import components, options
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh

    components.load_all()
    spec = _spec(case)
    cp, ep, dp = spec["cp"], spec["ep"], spec["dp"]
    options.load(
        {
            "primus_diffusion_parallel": {"sharding": "zero3"},
            "primus_diffusion_moe": {"router": "token_choice", "expert_backend": "loop"},
        }
    )
    _apply_mutant_globals(spec)
    rec = _reference(spec)
    pm = _mesh(world, cp, ep)
    set_parallel_mesh(pm)
    _check_layout(pm, rank, world, cp, ep)
    groups = {
        "ep_shard": pm.ep_shard_mesh.get_group(),
        "same_cp": _group_of([[r for r in range(world) if r % cp == c] for c in range(cp)], rank),
        "dp_only": _group_of([[d * cp + c for d in range(dp)] for c in range(cp)], rank),
    }
    # "CP not folded": the expert reduce spans only the ranks of the ep_shard group that share the cp coordinate (the data-parallel
    # ranks of a layout without the context-parallel fold), not the other sequence shards
    groups["expert_dp_only"] = _group_of(
        [
            [r for r in range(world) if r % ep == e and r % cp == c]
            for e in range(ep)
            for c in range(cp)
            if any(r % ep == e and r % cp == c for r in range(world))
        ],
        rank,
    )
    net = Net(spec, 0)
    tc.apply_token_choice_ep(net, pm.ep_mesh, pm.cp_group)
    net.ac = spec["ac"]
    for attn in net.attn:
        attn.cp_group = None if spec["mutant"] == "no_attn_gather" else pm.cp_group
    if spec["fsdp"]:
        _wrap_fsdp(net, pm, spec)
    net.train()
    _train(net, spec, pm, rank, rec, groups)
    for n, p in net.named_parameters():
        _close(_full(p), rec["final"][n], f"final weight {n}")


def _wrap_fsdp(net, pm, spec):
    """What the trainer does: expert units over ``ep_shard`` (``apply_expert_fsdp``), the rest over ``dp_shard x cp`` with the divide
    factor ``dp`` (``fsdp.py``, ``cp > 1``); on gloo the root unit needs the forced sum mode (no PREMUL_SUM).
    """
    from torch.distributed.fsdp import FSDPModule, fully_shard

    from primus.backends.diffusion.diffusers.distributed.ep import apply_expert_fsdp

    mutant = spec["mutant"]
    apply_expert_fsdp(net, pm)
    fully_shard(net, mesh=pm.fsdp_mesh)
    for module in net.modules():
        if not isinstance(module, FSDPModule):
            continue
        if isinstance(module, tc.TokenChoiceExperts):
            if mutant == "fsdp_factor_world":
                module.set_gradient_divide_factor(float(pm.dims.world_size))
            elif mutant == "fsdp_factor_ep_shard":
                module.set_gradient_divide_factor(float(pm.ep_shard_mesh.size()))
            elif mutant == "fsdp_sum_size1" and pm.ep_shard_mesh.size() == 1:
                module.set_force_sum_reduction_for_comms(True)  # the double divide of a size-1 group
            continue
        module.set_gradient_divide_factor(float(pm.dims.dp_size))
        module.set_force_sum_reduction_for_comms(True)


# ------------------------------------------------------------------------------------------------ spawn


def _rendezvous_file():
    """A fresh, empty file for ``init_method="file://..."``. The ranks meet through it, so no TCP port is chosen in
    advance: a port taken with bind(0) and closed again can be claimed by a test running in parallel before rank 0
    binds it."""
    fd, path = tempfile.mkstemp(prefix="pg_rendezvous_")
    os.close(fd)
    return path


def spawn_case(case, root=None, timeout_s=400, device="cpu"):
    import torch.multiprocessing as mp

    if root is None:
        with tempfile.TemporaryDirectory() as d:
            return spawn_case(case, d, timeout_s, device)
    ctx = mp.spawn(
        run,
        args=(case_world(case), _rendezvous_file(), case, root, device),
        nprocs=case_world(case),
        join=False,
    )
    deadline = time.monotonic() + timeout_s
    try:
        while not ctx.join(timeout=2.0):
            if time.monotonic() > deadline:
                raise TimeoutError(f"EP x CP case {case!r} did not finish in {timeout_s} s (deadlock?)")
    finally:
        for proc in ctx.processes:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=10)


# ------------------------------------------------------------------------------------------------ the GPU launcher

GPU_CASES = [
    c for c, v in CASES.items() if not v.get("mutant")
]  #: mutants are proven on gloo (a killed rank would leave NCCL peers hanging)


def main(argv=None):
    """``python -m tests.unit_tests.backends.diffusion.diffusers.distributed.ep_cp_worker --device cuda [--cases gpu|a,b]``: the EP x CP
    equivalence cases (including the activation-checkpoint ones) on nccl / RCCL, fp32 without TF32, against the same unsharded reference and
    tolerance as gloo. Cases that need more GPUs than visible are SKIPped. Exit 0 when every selected case passed. The device is a worker
    argument, not an environment switch.
    """
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument(
        "--cases", default="gpu", help="gpu (every non-mutant case, default) or a comma list of case names"
    )
    ap.add_argument("--timeout-s", type=int, default=600, help="per case")
    args = ap.parse_args(argv)
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    names = GPU_CASES if args.cases == "gpu" else args.cases.split(",")
    failed = []
    for case in names:
        world = case_world(case)
        if device == "cuda" and torch.cuda.device_count() < world:
            print(f"SKIP {case}: needs {world} GPUs, {torch.cuda.device_count()} visible", flush=True)
            continue
        t0 = time.monotonic()
        try:
            spawn_case(case, None, args.timeout_s, device)
            print(f"PASS {case} ({device}, {world} procs, {time.monotonic() - t0:.0f} s)", flush=True)
        except BaseException as exc:  # noqa: BLE001 - one failing case must not hide the others
            failed.append(case)
            print(f"FAIL {case} ({device}): {type(exc).__name__}: {exc}", flush=True)
    print(f"EP_CP_RESULT device={device} failed={failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
