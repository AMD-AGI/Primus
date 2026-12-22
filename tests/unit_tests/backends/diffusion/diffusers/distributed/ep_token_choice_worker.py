###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Token-choice EP (``ep_token_choice.py``) on gloo / CPU / fp32 (the unit tests) or nccl / RCCL / fp32 (``--device cuda``, see ``main``)
against an independent single-process reference.

Net: ``Linear -> L x (x + TokenChoiceMoE(x)) -> Linear`` with a per-token MSE loss. The reference (``_reference``) never uses the module's
dispatch: a naive router and a per-(token, slot) python loop over the unsharded weights, with the auxiliary loss added to the loss
explicitly (not injected) and the bias update written out. For every data-parallel rank ``d`` it feeds the same micro-batches (distinct per
``d``, ``m``, step) and accumulates ``loss / (M * dp)``; the EP run has each rank process its own samples, sums the replicated gradients over
the group / ``dp`` (what FSDP2 does) and divides the expert gradients by ``dp`` (``apply_expert_fsdp``'s divide factor), or, in the ``fsdp``
cases, runs the real ``apply_expert_fsdp`` + ``fully_shard`` path. Compared at every step: the loss, the aux-loss values, the routing
(through the bias, which moves it), the gate bias; at step 0 every gradient; at the end every weight.
"""

import argparse
import json
import os
import sys
import tempfile
import time
from collections import Counter

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from primus.backends.diffusion.diffusers.distributed import ep_token_choice as tc

H, INTER, E, TOK, LAYERS = 16, 12, 8, 24, 2
LR = 0.05
RTOL = 1e-5
_DEVICE = (
    "cpu"  #: the run device of this process: set by ``run`` (a worker argument, never an environment switch)
)


def set_device(device):
    global _DEVICE
    _DEVICE = device


CASES = {
    "ep2": dict(world=2, ep=2),
    "ep4": dict(world=4, ep=4),
    "ep2_shared_norm": dict(world=2, ep=2, shared=True, norm=True),
    "ep4_sigmoid": dict(world=4, ep=4, score="sigmoid", norm=True),
    "ep2_aux": dict(world=2, ep=2, aux=0.3, M=2),
    "ep4_aux_shared": dict(world=4, ep=4, aux=0.3, M=2, shared=True),
    "ep2_bias": dict(world=2, ep=2, bias=0.05, M=2, steps=4),
    "ep4_bias_aux": dict(world=4, ep=4, bias=0.05, aux=0.1, M=2, steps=4, norm=True),
    "ep4_all_one": dict(
        world=4, ep=4, force=(0, 1), bias=0.01, steps=2
    ),  # every token to experts 0 and 1: ranks 1-3 get nothing
    "ep2_zero_experts": dict(world=2, ep=2, force=(6, 7), bias=0.01, steps=2),  # experts 0..5 get nothing
    "ep4_top1_uneven": dict(world=4, ep=4, topk=1),
    "ep2_grouped": dict(world=2, ep=2, backend="grouped_mm"),
    "ep4_grouped_aux_shared": dict(world=4, ep=4, backend="grouped_mm", aux=0.3, M=2, shared=True),
    "ep4_grouped_all_one": dict(world=4, ep=4, backend="grouped_mm", force=(0, 1), bias=0.01, steps=2),
    "ep2_fsdp_shard2": dict(world=4, ep=2, fsdp=True, aux=0.2, M=2, shared=True, norm=True),
    "ep2_ckpt_resume": dict(world=2, ep=2, bias=0.05, aux=0.1, M=2, steps=4, resume=2),
    # world 8 (GPU smoke; also run on gloo): one local expert per rank at ep 8, and the expert FSDP shard over 2
    "ep8": dict(world=8, ep=8, M=2),
    "ep8_aux_bias_shared": dict(world=8, ep=8, aux=0.2, bias=0.05, M=2, steps=3, shared=True, norm=True),
    "ep4_fsdp_shard2_w8": dict(world=8, ep=4, fsdp=True, aux=0.2, bias=0.05, M=2, steps=3),
    # collective and host-sync counts of one forward + backward of a micro-batch, per MoE layer (``_counts``); ac = routed_checkpoint
    "count_ep2": dict(world=2, ep=2, count=True),
    "count_ep2_ac": dict(world=2, ep=2, count=True, ac=True),
    "count_ep4": dict(world=4, ep=4, count=True),
    "count_ep4_ac": dict(world=4, ep=4, count=True, ac=True),
    "count_ep8": dict(world=8, ep=8, count=True),
    "count_ep8_ac": dict(world=8, ep=8, count=True, ac=True),
    # mutants: each must make the run fail
    "mut_swapped_splits_fwd": dict(world=2, ep=2, mutant="swap_fwd"),
    "mut_swapped_splits_bwd": dict(world=2, ep=2, mutant="swap_bwd"),
    "mut_counts_not_exchanged": dict(world=2, ep=2, mutant="no_counts"),
    "mut_bias_before_step": dict(world=2, ep=2, bias=0.05, M=2, steps=3, mutant="bias_early"),
    "mut_aux_not_scaled": dict(world=2, ep=2, aux=0.3, M=2, mutant="aux_unscaled"),
}
_DEFAULT = dict(
    topk=2,
    score="softmax",
    norm=False,
    shared=False,
    aux=0.0,
    bias=0.0,
    M=1,
    steps=1,
    force=None,
    route_scale=1.0,
    backend="loop",
    ac=False,
    count=False,
)


def case_world(case):
    return CASES[case]["world"] if case in CASES else RESHARD[case]["world"]


def _spec(case):
    return {**_DEFAULT, **CASES[case]}


# ------------------------------------------------------------------------------------------------ model and reference


def fake_turbo_grouped_gemm():
    """Stand-in for ``tc.turbo_grouped_gemm`` on CPU: the documented contract of Turbo ``grouped_gemm(a, b [G, K, N], group_lens, group_offs)``,
    slicing by ``group_offs`` only (so wrong offsets give wrong rows) and checking the arguments Turbo requires.
    """

    def run(a, b, group_lens, group_offs):
        assert group_lens.dtype == torch.int64 and group_offs.dtype == torch.int64
        assert group_offs.numel() == group_lens.numel() + 1 and b.shape[0] == group_lens.numel()
        assert int(group_offs[0]) == 0 and int(group_offs[-1]) == a.shape[0] == int(group_lens.sum())
        assert bool((group_offs[1:] - group_offs[:-1] == group_lens).all())
        offs = group_offs.tolist()
        outs = [a[offs[g] : offs[g + 1]] @ b[g] for g in range(b.shape[0])]
        return torch.cat(outs, dim=0)

    return run


class Net(nn.Module):
    def __init__(self, spec, seed):
        super().__init__()
        torch.manual_seed(seed)
        cfg = tc.TokenChoiceConfig(
            E,
            spec["topk"],
            spec["score"],
            spec["norm"],
            spec["route_scale"],
            spec["aux"],
            spec["bias"],
        )
        self.inp = nn.Linear(H, H)
        self.layers = nn.ModuleList(
            tc.TokenChoiceMoE(
                H,
                INTER,
                cfg,
                shared_expert=(
                    nn.Sequential(nn.Linear(H, H), nn.SiLU(), nn.Linear(H, H)) if spec["shared"] else None
                ),
                backend=spec["backend"],
            )
            for _ in range(LAYERS)
        )
        self.out = nn.Linear(H, H)
        self.ac = False  #: checkpoint every MoE block with the saved routing (set for the EP run only)
        with torch.no_grad():
            for moe in self.layers:  # larger than the default init so routing and experts matter
                moe.gate.weight.normal_(0, 0.5)
                moe.experts.gate_up_proj.normal_(0, 0.3)
                moe.experts.down_proj.normal_(0, 0.3)
                if spec["force"]:  # a selection bias that sends every token to these experts
                    for rank, e in enumerate(spec["force"]):
                        moe.gate.e_score_correction_bias[e] = 100.0 - rank
        self.to(_DEVICE)  # the values above are drawn on the host: the same on every device

    def forward(self, x):
        h = self.inp(x)
        for moe in self.layers:
            y = tc.routed_checkpoint(lambda t, moe=moe: moe(t)[0], h) if self.ac else moe(h)[0]
            h = h + y
        return self.out(h)


def _batch(d, m, step):
    g = torch.Generator().manual_seed(1000 + 97 * d + 13 * m + 7919 * step)
    return torch.randn(TOK, H, generator=g).to(_DEVICE), torch.randn(TOK, H, generator=g).to(_DEVICE)


def _naive_moe(moe, x, bias):
    """Per-token reference of ``TokenChoiceMoE``: returns (y, aux, indices)."""
    cfg = moe.cfg
    w_gate = moe.gate.weight
    logits = x.float() @ w_gate.float().T
    scores = logits.softmax(-1) if cfg.score_func == "softmax" else torch.sigmoid(logits)
    sel = scores.detach() + (bias if cfg.bias_update_factor > 0 else 0.0)
    idx = sel.topk(cfg.top_k, dim=-1).indices
    w = scores.gather(1, idx)
    if cfg.norm_topk_prob and cfg.top_k > 1:
        w = w / (w.sum(-1, keepdim=True) + 1e-20)
    w = w * cfg.route_scale
    y = torch.zeros_like(x)
    up, down = moe.experts.gate_up_proj, moe.experts.down_proj
    for t in range(x.shape[0]):
        for j in range(cfg.top_k):
            e = int(idx[t, j])
            gate, upv = (x[t] @ up[e]).chunk(2, -1)
            y[t] = y[t] + w[t, j] * ((F.silu(gate) * upv) @ down[e])
    aux = None
    if cfg.aux_loss_coeff > 0:
        load = torch.bincount(idx.flatten(), minlength=E).float()
        f = load * E / (cfg.top_k * x.shape[0])
        aux = (f * scores.mean(0)).sum()
    if moe.shared_expert is not None:
        y = y + moe.shared_expert(x)
    return y, aux, idx


def _naive_forward(net, x, biases):
    h = net.inp(x)
    auxes, loads = [], []
    for moe, bias in zip(net.layers, biases):
        y, aux, idx = _naive_moe(moe, h, bias)
        h = h + y
        auxes.append(aux)
        loads.append(torch.bincount(idx.flatten(), minlength=E))
    return net.out(h), auxes, loads


def _reference(spec, dp):
    """The whole run in one process with the naive routing; returns the records the EP run is compared with."""
    net = Net(spec, seed=0)
    biases = [m.gate.e_score_correction_bias.clone() for m in net.layers]
    rec = dict(loss=[], aux=[], bias=[], grad0=None)
    for step in range(spec["steps"]):
        for p in net.parameters():
            p.grad = None
        step_loss, step_aux = 0.0, [[None] * spec["M"] for _ in range(dp)]
        loads = [torch.zeros(E, device=_DEVICE) for _ in range(LAYERS)]
        for d in range(dp):
            for m in range(spec["M"]):
                x, target = _batch(d, m, step)
                out, auxes, ld = _naive_forward(net, x, biases)
                main = F.mse_loss(out, target)
                total = main
                for a in auxes:
                    if a is not None:
                        total = total + spec["aux"] * a
                (total / (spec["M"] * dp)).backward()
                step_loss += float(main.detach()) / (spec["M"] * dp)
                step_aux[d][m] = [float(a.detach()) if a is not None else None for a in auxes]
                for i, v in enumerate(ld):
                    loads[i] += v.float()
        rec["loss"].append(step_loss)
        rec["aux"].append(step_aux)
        if step == 0:
            rec["grad0"] = {n: p.grad.clone() for n, p in net.named_parameters()}
        with torch.no_grad():
            for p in net.parameters():
                p.add_(p.grad, alpha=-LR)
        if spec["bias"] > 0:  # after the step: bias += f * sign(mean(load) - load)
            for i in range(LAYERS):
                biases[i] = biases[i] + spec["bias"] * torch.sign(loads[i].mean() - loads[i])
        rec["bias"].append([b.clone() for b in biases])
    rec["final"] = {n: p.detach().clone() for n, p in net.named_parameters()}
    return rec


# ------------------------------------------------------------------------------------------------ the EP run


def _close(a, b, what):
    a, b = a.detach().float(), b.detach().float().to(a.device)
    scale = max(float(b.abs().max()), 1e-12)
    if not torch.allclose(a, b, rtol=RTOL, atol=1e-6 * scale):
        raise AssertionError(f"{what}: max abs diff {float((a - b).abs().max()):.3e} (scale {scale:.3e})")


def _full(t):
    return t.full_tensor() if hasattr(t, "full_tensor") else t


def _local(t):
    return t.to_local() if hasattr(t, "to_local") else t


def _apply_mutant(name):
    if name == "swap_fwd":
        orig = tc.exchange_counts

        def swapped(counts, group, ep):
            send, recv, matrix, lens = orig(counts, group, ep)
            return recv, send, matrix, lens

        tc.exchange_counts = swapped
    elif name == "swap_bwd":

        def backward(ctx, grad):
            grad = grad.contiguous()
            out = torch.empty(
                (sum(ctx.out_splits),) + tuple(grad.shape[1:]), dtype=grad.dtype, device=grad.device
            )
            dist.all_to_all_single(
                out, grad, output_split_sizes=ctx.out_splits, input_split_sizes=ctx.in_splits, group=ctx.group
            )
            return out, None, None, None

        tc._SplitAllToAll.backward = staticmethod(backward)
    elif name == "no_counts":

        def no_exchange(counts, group, ep):
            local = counts.numel() // ep
            send = counts.view(ep, local).sum(1).tolist()
            matrix = [counts.view(ep, local)[0].tolist() for _ in range(ep)]  # "the peers send what I send"
            return send, send, matrix, counts.view(ep, local)[0]

        tc.exchange_counts = no_exchange


def _mesh(world, ep):
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        build_mesh,
        resolve_dims,
    )

    return build_mesh(resolve_dims(world, ep=ep), _DEVICE)


def _train(net, spec, pm, rank, world, steps, first_step, rec, check, fsdp, group, early_bias=False):
    dp = world
    for step in range(first_step, first_step + steps):
        for p in net.parameters():
            p.grad = None
        tc.set_aux_loss_scale(1.0 / spec["M"] if spec["mutant"] != "aux_unscaled" else 1.0)
        main_sum, aux_vals = 0.0, []
        for m in range(spec["M"]):
            x, target = _batch(rank, m, step)
            out = net(x)
            main = F.mse_loss(out, target)
            (main / spec["M"]).backward()
            main_sum += float(main.detach()) / spec["M"]
            aux_vals.append(
                [
                    float(moe.gate.last_aux_loss) if moe.gate.last_aux_loss is not None else None
                    for moe in net.layers
                ]
            )
            if early_bias:  # mutant: the bias moves inside the step, before the next micro-batch's routing
                for moe in net.layers:
                    moe.gate.update_bias(group)
        if (
            not fsdp
        ):  # what FSDP2 does: mean of the replicated gradients, expert gradients / dp (divide factor)
            for name, p in net.named_parameters():
                if p.grad is None:
                    raise AssertionError(
                        f"{name} has no gradient (an empty expert must still get a zero one)"
                    )
                if "experts." in name:
                    _local(p.grad).div_(dp)
                else:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, group=group)
                    p.grad.div_(dp)
        loss = torch.tensor(main_sum / dp, device=_DEVICE)
        dist.all_reduce(loss, group=group)
        if check:
            _close(loss, torch.tensor(rec["loss"][step]), f"step {step} loss")
            for m in range(spec["M"]):
                for i, v in enumerate(aux_vals[m]):
                    want = rec["aux"][step][rank][m][i]
                    if (v is None) != (want is None) or (
                        v is not None and abs(v - want) > RTOL * max(abs(want), 1e-12)
                    ):
                        raise AssertionError(f"step {step} micro {m} layer {i}: aux loss {v} != {want}")
        if step == 0 and check:
            for name, p in net.named_parameters():
                ref = rec["grad0"][name]
                got = _full(p.grad)
                if "experts." in name and not fsdp:
                    n = ref.shape[0] // pm.ep_group_size
                    lo = pm.ep_rank * n
                    ref, got = ref[lo : lo + n], _local(p.grad)
                _close(got, ref, f"step 0 gradient {name}")
        with torch.no_grad():
            for p in net.parameters():
                p.add_(p.grad, alpha=-LR)
        if spec["bias"] > 0 and not early_bias:  # the trainer hook: after the optimizer step
            for moe in net.layers:
                moe.gate.update_bias(group)
        if check and spec["bias"] > 0:
            for i, moe in enumerate(net.layers):
                _close(
                    moe.gate.e_score_correction_bias, rec["bias"][step][i], f"step {step} layer {i} gate bias"
                )


class _PM:
    ep_group_size = 1
    ep_rank = 0


def run(rank, world, init_file, case, result_dir, device="cpu"):
    set_device(device)
    if CASES.get(case, {}).get("backend") == "grouped_mm":
        if device != "cpu":
            raise RuntimeError(
                "the grouped_mm cases use the CPU stand-in of Turbo; the real op is checked by the grouped_mm script"
            )
        tc.turbo_grouped_gemm = fake_turbo_grouped_gemm  # the spawned process has no Turbo
    init_process_group(rank, world, device, init_file)
    if CASES.get(case, {}).get("mutant"):
        # a mutant must be caught: an exception (a check, or a collective that no longer matches) is the pass; reaching the end is not
        try:
            _case(rank, world, case, result_dir)
        except Exception as exc:  # noqa: BLE001
            print(
                f"[mutant {CASES[case]['mutant']}] rank {rank} killed by {type(exc).__name__}: {str(exc)[:200]}",
                flush=True,
            )
            open(os.path.join(result_dir, f"killed_{rank}"), "w").close()
            os._exit(0)  # peers may still sit in a collective of the broken run
        open(os.path.join(result_dir, f"survived_{rank}"), "w").close()
        os._exit(0)
    try:
        (_reshard_case if case in RESHARD else _case)(rank, world, case, result_dir)
    finally:
        dist.destroy_process_group()


def init_process_group(rank, world, device, init_file):
    """gloo on the host, nccl (RCCL on ROCm) with one device per rank on ``cuda`` (fp32 without TF32, so a GPU run is held to the same
    tolerance as the gloo run)."""
    if device == "cuda":
        torch.cuda.set_device(rank)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        dist.init_process_group(
            "nccl",
            rank=rank,
            world_size=world,
            device_id=torch.device("cuda", rank),
            init_method=f"file://{init_file}",
        )
    else:
        dist.init_process_group("gloo", rank=rank, world_size=world, init_method=f"file://{init_file}")


def _case(rank, world, case, result_dir):
    from primus.backends.diffusion.diffusers import components, options
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh

    components.load_all()
    spec = {**_spec(case), "mutant": CASES[case].get("mutant")}
    ep = CASES[case]["ep"]
    options.load(
        {
            "primus_diffusion_parallel": {"sharding": "zero3"},
            "primus_diffusion_moe": {"router": "token_choice", "expert_backend": "loop"},
        }
    )
    if spec["mutant"]:
        _apply_mutant(spec["mutant"])
    if spec["count"]:
        return _counts(rank, world, case, spec, ep, result_dir)
    rec = _reference(spec, world)
    pm = _mesh(world, ep)
    set_parallel_mesh(pm)
    info = _PM()
    info.ep_group_size, info.ep_rank = ep, pm.ep_mesh["ep"].get_local_rank()
    fsdp = bool(spec.get("fsdp"))
    group = dist.group.WORLD

    def build(seed):
        net = Net(spec, seed)
        tc.apply_token_choice_ep(net, pm.ep_mesh)
        if fsdp:
            from torch.distributed.fsdp import fully_shard

            from primus.backends.diffusion.diffusers.distributed.ep import (
                apply_expert_fsdp,
            )

            apply_expert_fsdp(net, pm)
            fully_shard(net, mesh=pm.fsdp_mesh)
        net.train()
        return net

    net = build(0)
    net.ac = spec["ac"]
    resume = spec.get("resume")
    early = spec["mutant"] == "bias_early"
    if resume:
        _train(net, spec, info, rank, world, resume, 0, rec, True, fsdp, group)
        _checkpoint_roundtrip(net, build, spec, result_dir, rank, world, ep, info, rec, fsdp, group, resume)
        return
    _train(net, spec, info, rank, world, spec["steps"], 0, rec, True, fsdp, group, early_bias=early)
    for n, p in net.named_parameters():
        _close(_full(p), rec["final"][n], f"final weight {n}")


def _checkpoint_roundtrip(net, build, spec, result_dir, rank, world, ep, info, rec, fsdp, group, resume):
    """Save after ``resume`` steps through DCP (as the engine does), load into a fresh differently initialised EP net, finish the run."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import (
        get_model_state_dict,
        set_model_state_dict,
    )

    state = get_model_state_dict(net)
    keys = [k for k in state if k.endswith("e_score_correction_bias")]
    if len(keys) != LAYERS:
        raise AssertionError(f"the gate bias is not in the checkpointed state: {sorted(state)[:6]}")
    path = os.path.join(result_dir, "ckpt")
    dcp.save(state, checkpoint_id=path)
    dist.barrier()
    net2 = build(5)  # different weights, zero bias
    for moe in net2.layers:
        assert float(moe.gate.e_score_correction_bias.abs().sum()) == 0.0
    state2 = get_model_state_dict(net2)
    dcp.load(state2, checkpoint_id=path)
    set_model_state_dict(net2, state2)
    for i, moe in enumerate(net2.layers):
        _close(moe.gate.e_score_correction_bias, rec["bias"][resume - 1][i], f"loaded layer {i} bias")
    _train(net2, spec, info, rank, world, spec["steps"] - resume, resume, rec, True, fsdp, group)
    for n, p in net2.named_parameters():
        _close(_full(p), rec["final"][n], f"resumed final weight {n}")


def _all_threads_census():
    """``SyncCensus`` counts only the thread that entered it (the loop's data-prefetch thread has its own, allowed, syncs). The backward of
    a CUDA tensor runs on the autograd engine's device thread, where the recompute of an activation-checkpointed MoE block makes its
    ``tolist``: this subclass counts every thread (a backward on another thread would otherwise not be counted).
    """
    import threading

    from primus.backends.diffusion.diffusers.sync_free.census import SyncCensus

    class AllThreadsCensus(SyncCensus):
        def _count(self, *args, **kwargs):
            entered, self._thread = self._thread, threading.get_ident()
            try:
                super()._count(*args, **kwargs)
            finally:
                self._thread = entered

        def _showwarning(self, *args, **kwargs):
            entered, self._thread = self._thread, threading.get_ident()
            try:
                super()._showwarning(*args, **kwargs)
            finally:
                self._thread = entered

    return AllThreadsCensus


def _counts(rank, world, case, spec, ep, result_dir):
    """Collectives and host syncs of ONE micro-batch (forward, then backward) of the EP net, per MoE layer, with or without the routed
    activation checkpoint (``spec["ac"]``: the backward then also re-runs the forward of every MoE block). ``torch.distributed``'s
    ``all_to_all_single`` / ``all_reduce`` / ``all_gather`` / ``reduce_scatter_tensor`` are wrapped; host syncs are counted by the repo's
    ``SyncCensus`` (``tolist`` / ``item`` / ``cpu`` ... plus, on a GPU, PyTorch's own sync-debug warnings, counted not raised). A warm-up
    micro-batch runs first (lazy init); the counted one is the second. Writes ``counts_<case>_rank<r>.json`` to ``result_dir``.
    """
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh

    pm = _mesh(world, ep)
    set_parallel_mesh(pm)
    net = Net(spec, 0)
    tc.apply_token_choice_ep(net, pm.ep_mesh)
    net.ac = spec["ac"]
    net.train()
    calls = Counter()
    phase = ["fwd"]
    names = (
        "all_to_all_single",
        "all_reduce",
        "all_gather",
        "all_gather_into_tensor",
        "reduce_scatter_tensor",
        "broadcast",
    )
    originals = {n: getattr(dist, n) for n in names}

    def wrap(n):
        def counted(*a, **k):
            calls[(phase[0], n)] += 1
            return originals[n](*a, **k)

        return counted

    for n in names:
        setattr(dist, n, wrap(n))
    try:
        x, target = _batch(rank, 0, 0)
        out = net(x)
        F.mse_loss(out, target).backward()  # warm-up
        for p in net.parameters():
            p.grad = None
        calls.clear()
        # on a GPU the debug mode reports in-op syncs; on the host every tensor read counts (the call sites are the same)
        census = _all_threads_census()(
            mode="warn" if _DEVICE == "cuda" else "count", count_cpu=_DEVICE == "cpu"
        )
        host = {}
        with census:
            phase[0] = "fwd"
            out = net(x)
            host["fwd"] = dict(census.violations)
            loss = F.mse_loss(out, target)
            phase[0] = "bwd"
            loss.backward()
            host["total"] = dict(census.violations)
        if _DEVICE == "cuda":
            torch.cuda.synchronize()
    finally:
        for n in names:
            setattr(dist, n, originals[n])
    host["bwd"] = {
        k: v - host["fwd"].get(k, 0) for k, v in host["total"].items() if v - host["fwd"].get(k, 0)
    }
    record = dict(
        case=case,
        device=_DEVICE,
        world=world,
        ep=ep,
        ac=spec["ac"],
        layers=LAYERS,
        collectives_per_phase={f"{ph}.{n}": c for (ph, n), c in sorted(calls.items())},
        host_reads_per_phase=host,
    )
    with open(os.path.join(result_dir, f"counts_{case}_rank{rank}.json"), "w") as f:
        json.dump(record, f, indent=1, sort_keys=True)
    if rank == 0:
        print("COUNTS " + json.dumps(record, sort_keys=True), flush=True)


def per_layer(record):
    """``{phase: {name: count per MoE layer}}`` of a ``_counts`` record (every count must be a whole multiple of the layers)."""
    out = {}
    for key, c in record["collectives_per_phase"].items():
        ph, n = key.split(".", 1)
        assert c % record["layers"] == 0, (key, c)
        out.setdefault(ph, {})[n] = c // record["layers"]
    for ph in ("fwd", "bwd"):
        for n, c in record["host_reads_per_phase"][ph].items():
            assert c % record["layers"] == 0, (ph, n, c)
            out.setdefault(ph, {})["host:" + n] = c // record["layers"]
    return out


#: the expected collectives and ``tolist`` reads per MoE layer and micro-batch (token choice, no CP, no aux / bias): the forward has the
#: count all-to-all and the two dispatch all-to-alls and ONE ``tolist``; the backward the two dispatch all-to-alls; with the routed
#: checkpoint the backward also re-runs that whole forward (3 + 1 ``tolist``)
EXPECTED_PER_LAYER = {
    False: {"fwd": {"all_to_all_single": 3, "host:tolist": 1}, "bwd": {"all_to_all_single": 2}},
    True: {
        "fwd": {"all_to_all_single": 3, "host:tolist": 1},
        "bwd": {"all_to_all_single": 5, "host:tolist": 1},
    },
}


def check_counts(record):
    got = per_layer(record)
    want = EXPECTED_PER_LAYER[record["ac"]]
    for ph in ("fwd", "bwd"):
        subset = {
            k: v
            for k, v in got.get(ph, {}).items()
            if k in ("all_to_all_single", "host:tolist") or k.startswith("all_")
        }
        for k in set(subset) | set(want[ph]):
            if k.startswith("host:") and k != "host:tolist":
                continue  # other host reads (the CUDA sync-debug warnings, ``bincount`` ...) are recorded, not asserted
            if subset.get(k, 0) != want[ph].get(k, 0):
                raise AssertionError(
                    f"{record['case']}: {ph} {k} per layer is {subset.get(k, 0)}, expected {want[ph].get(k, 0)} ({got})"
                )


def _opt_step(net, opt, group, dp, batch):
    """One Adam step of the toy (what ``_train`` does by hand, with an optimizer): the dense gradients are averaged over the group, the
    expert gradients divided by ``dp`` (EP group = the whole group here, no expert shard)."""
    x, target = batch
    opt.zero_grad(set_to_none=True)
    tc.set_aux_loss_scale(1.0)
    F.mse_loss(net(x), target).backward()
    for name, p in net.named_parameters():
        if "experts." in name:
            _local(p.grad).div_(dp)
        else:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, group=group)
            p.grad.div_(dp)
    opt.step()


def _full_state(net, opt):
    """Weights, gate bias buffers and Adam state by name, as full host tensors (DTensors gathered)."""
    out = {("param", n): _full(p).detach().cpu().clone() for n, p in net.named_parameters()}
    out.update({("buffer", n): _full(b).detach().cpu().clone() for n, b in net.named_buffers()})
    for n, p in net.named_parameters():
        for k, v in opt.state.get(p, {}).items():
            if torch.is_tensor(v):
                out[("opt:" + k, n)] = _full(v).detach().cpu().clone()
    return out


RESHARD = {
    "ckpt_tc_a": dict(
        world=4, ep=4, role="save"
    ),  # EP4: train 2 steps (bias moves), save, then take the uninterrupted step 3
    "ckpt_tc_b": dict(world=2, ep=2, role="load"),  # EP2: resume from it (other expert placement, other dp)
}
RESUME_TC = ["ckpt_tc_a", "ckpt_tc_b"]  #: run in this order in ONE directory


def reshard_world(case):
    return RESHARD[case]["world"]


def _reshard_case(rank, world, case, result_dir):
    """Token-choice checkpoint resharded EP4 -> EP2 through DCP (what the engine's checkpoint does with the model + optimizer state):
    the loaded weights, the gate bias buffers and Adam's ``exp_avg`` / ``exp_avg_sq`` / ``step`` equal the saved ones exactly, and one more step
    on a batch that is the same on every rank equals the uninterrupted EP4 step (the data-parallel mean is then the gradient of that one
    sample whatever the dp size: equal up to the reduction order)."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

    from primus.backends.diffusion.diffusers import components, options
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh

    components.load_all()
    options.load(
        {
            "primus_diffusion_parallel": {"sharding": "zero3"},
            "primus_diffusion_moe": {"router": "token_choice", "expert_backend": "loop"},
        }
    )
    info = RESHARD[case]
    spec = {**_DEFAULT, "mutant": None, "aux": 0.1, "bias": 0.05}
    pm = _mesh(world, info["ep"])
    set_parallel_mesh(pm)
    net = Net(
        spec, 0 if info["role"] == "save" else 5
    )  # the loader starts from other weights and a zero bias
    tc.apply_token_choice_ep(net, pm.ep_mesh)
    net.train()
    opt = torch.optim.Adam(net.parameters(), lr=0.01, foreach=False)
    group = dist.group.WORLD
    uniform = _batch(0, 0, 99)  # the same on every rank
    path = os.path.join(result_dir, "ckpt_tc")
    if info["role"] == "save":
        for step in range(2):
            _opt_step(net, opt, group, world, _batch(rank, 0, step))
            for moe in net.layers:
                moe.gate.update_bias(group)
        if not any(float(m.gate.e_score_correction_bias.abs().sum()) > 0 for m in net.layers):
            raise AssertionError("the bias never moved: the case would not test the bias resume")
        model_sd, opt_sd = get_state_dict(net, opt)
        dcp.save({"model": model_sd, "optim": opt_sd}, checkpoint_id=path)
        dist.barrier()
        saved = _full_state(net, opt)
        _opt_step(net, opt, group, world, uniform)  # the uninterrupted next step
        after = _full_state(net, opt)
        if rank == 0:
            torch.save(dict(saved=saved, after=after), os.path.join(result_dir, "tc_state.pt"))
        dist.barrier()
        return
    for m in net.layers:
        assert float(m.gate.e_score_correction_bias.abs().sum()) == 0.0
    model_sd, opt_sd = get_state_dict(net, opt)
    state = {"model": model_sd, "optim": opt_sd}
    dcp.load(state, checkpoint_id=path)
    set_state_dict(net, opt, model_state_dict=state["model"], optim_state_dict=state["optim"])
    ref = torch.load(os.path.join(result_dir, "tc_state.pt"), map_location="cpu")
    got = _full_state(net, opt)
    assert set(got) == set(ref["saved"]), set(got) ^ set(ref["saved"])
    assert any(
        k[0] == "buffer" and bool(v.abs().sum() > 0) for k, v in got.items()
    ), "no non-zero bias was loaded"
    assert any(k[0] == "opt:exp_avg" and "experts" in k[1] for k in got), "no expert Adam state was loaded"
    for k, v in got.items():
        assert torch.equal(v, ref["saved"][k]), ("resumed", k)
    _opt_step(net, opt, group, world, uniform)
    after = _full_state(net, opt)
    for k, v in after.items():
        w = ref["after"][k]
        if k[0] == "opt:step":
            assert torch.equal(v, w), ("step counter", k)
        else:
            _close(v, w, f"one step after the resume {k}")


# ------------------------------------------------------------------------------------------------ spawn


def _rendezvous_file():
    """A fresh, empty file for ``init_method="file://..."``. The ranks meet through it, so no TCP port is chosen in
    advance: a port taken with bind(0) and closed again can be claimed by a test running in parallel before rank 0
    binds it."""
    fd, path = tempfile.mkstemp(prefix="pg_rendezvous_")
    os.close(fd)
    return path


def spawn_case(case, root=None, timeout_s=300, device="cpu"):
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
                raise TimeoutError(f"token-choice case {case!r} did not finish in {timeout_s} s (deadlock?)")
    finally:
        for proc in ctx.processes:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=10)


# ------------------------------------------------------------------------------------------------ the GPU launcher

#: ``--cases gpu`` (default): the fp32 equivalence cases on RCCL (every non-mutant, non-grouped_mm, non-count case; mutants are proven on
#: gloo and a killed rank would leave its peers in an NCCL collective until the watchdog), then the collective / sync counts
GPU_EQUIV = [
    c
    for c, v in CASES.items()
    if not v.get("mutant") and v.get("backend") != "grouped_mm" and not v.get("count")
]
GPU_COUNTS = [c for c, v in CASES.items() if v.get("count")]


def main(argv=None):
    """``python -m tests.unit_tests.backends.diffusion.diffusers.distributed.ep_token_choice_worker --device cuda [--cases gpu|equiv|counts|resume|all|a,b] [--out DIR]``

    Runs the cases on ``--device`` (``cuda`` = nccl / RCCL, one GPU per rank, fp32 without TF32; the same ``RTOL`` as gloo). ``equiv``: the
    equivalence cases; ``counts``: the per-layer collective / host-sync counts, with and without activation checkpointing (asserted against
    ``EXPECTED_PER_LAYER``, written to ``--out`` as ``counts_<case>_rank<r>.json`` and ``COUNTS_SUMMARY.json``); ``resume``: the token-choice
    checkpoint resharded EP4 -> EP2 (``ckpt_tc_a`` then ``ckpt_tc_b``, one shared directory); ``gpu`` = equiv + counts + resume. Cases that need
    more GPUs than visible are SKIPped. Exit 0 when every selected case passed. The device is a worker argument, not an environment switch.
    """
    ap = argparse.ArgumentParser(
        description=main.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--cases", default="gpu")
    ap.add_argument("--timeout-s", type=int, default=600, help="per case")
    ap.add_argument("--out", default=None, help="directory kept after the run (default: a temporary one)")
    args = ap.parse_args(argv)
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    groups = {
        "equiv": GPU_EQUIV,
        "counts": GPU_COUNTS,
        "resume": RESUME_TC,
        "gpu": GPU_EQUIV + GPU_COUNTS + RESUME_TC,
        "all": list(CASES) + RESUME_TC,
    }
    names = groups.get(args.cases) or args.cases.split(",")
    if args.out:
        os.makedirs(args.out, exist_ok=True)
    failed, summary = [], {}
    with tempfile.TemporaryDirectory() as tmp:
        root = args.out or tmp
        for case in names:
            world = case_world(case)
            if device == "cuda" and torch.cuda.device_count() < world:
                print(f"SKIP {case}: needs {world} GPUs, {torch.cuda.device_count()} visible", flush=True)
                continue
            t0 = time.monotonic()
            try:
                spawn_case(case, root, args.timeout_s, device)
                if CASES.get(case, {}).get("count"):
                    with open(os.path.join(root, f"counts_{case}_rank0.json")) as f:
                        record = json.load(f)
                    check_counts(record)
                    summary[case] = per_layer(record)
                print(f"PASS {case} ({device}, {world} procs, {time.monotonic() - t0:.0f} s)", flush=True)
            except BaseException as exc:  # noqa: BLE001 - one failing case must not hide the others
                failed.append(case)
                print(f"FAIL {case} ({device}): {type(exc).__name__}: {exc}", flush=True)
        if summary and args.out:
            with open(os.path.join(root, "COUNTS_SUMMARY.json"), "w") as f:
                json.dump(summary, f, indent=1, sort_keys=True)
    print(f"TC_RESULT device={device} failed={failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
