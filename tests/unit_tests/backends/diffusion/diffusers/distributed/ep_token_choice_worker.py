###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Token-choice EP (``ep_token_choice.py``) on gloo / CPU / fp32 against an independent single-process reference.

Net: ``Linear -> L x (x + TokenChoiceMoE(x)) -> Linear`` with a per-token MSE loss. The reference (``_reference``) never uses the module's
dispatch: a naive router and a per-(token, slot) python loop over the unsharded weights, with the auxiliary loss added to the loss
explicitly (not injected) and the bias update written out. For every data-parallel rank ``d`` it feeds the same micro-batches (distinct per
``d``, ``m``, step) and accumulates ``loss / (M * dp)``; the EP run has each rank process its own samples, sums the replicated gradients over
the group / ``dp`` (what FSDP2 does) and divides the expert gradients by ``dp`` (``apply_expert_fsdp``'s divide factor), or, in the ``fsdp``
cases, runs the real ``apply_expert_fsdp`` + ``fully_shard`` path. Compared at every step: the loss, the aux-loss values, the routing
(through the bias, which moves it), the gate bias; at step 0 every gradient; at the end every weight.
"""

import os
import socket
import tempfile
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from primus.backends.diffusion.diffusers.distributed import ep_token_choice as tc

H, INTER, E, TOK, LAYERS = 16, 12, 8, 24, 2
LR = 0.05
RTOL = 1e-5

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
)


def case_world(case):
    return CASES[case]["world"]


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
        with torch.no_grad():
            for moe in self.layers:  # larger than the default init so routing and experts matter
                moe.gate.weight.normal_(0, 0.5)
                moe.experts.gate_up_proj.normal_(0, 0.3)
                moe.experts.down_proj.normal_(0, 0.3)
                if spec["force"]:  # a selection bias that sends every token to these experts
                    for rank, e in enumerate(spec["force"]):
                        moe.gate.e_score_correction_bias[e] = 100.0 - rank

    def forward(self, x):
        h = self.inp(x)
        for moe in self.layers:
            y, _ = moe(h)
            h = h + y
        return self.out(h)


def _batch(d, m, step):
    g = torch.Generator().manual_seed(1000 + 97 * d + 13 * m + 7919 * step)
    return torch.randn(TOK, H, generator=g), torch.randn(TOK, H, generator=g)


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
        load = torch.zeros(E)
        for e in idx.flatten().tolist():
            load[e] += 1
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
        loads = [torch.zeros(E) for _ in range(LAYERS)]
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
    a, b = a.detach().float(), b.detach().float()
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
            out = torch.empty((sum(ctx.out_splits),) + tuple(grad.shape[1:]), dtype=grad.dtype)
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

    return build_mesh(resolve_dims(world, ep=ep), "cpu")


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
        loss = torch.tensor(main_sum / dp)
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


def run(rank, world, port, case, result_dir):
    if CASES[case].get("backend") == "grouped_mm":
        tc.turbo_grouped_gemm = fake_turbo_grouped_gemm  # the spawned process has no Turbo
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    if CASES[case].get("mutant"):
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
        _case(rank, world, case, result_dir)
    finally:
        dist.destroy_process_group()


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


# ------------------------------------------------------------------------------------------------ spawn


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def spawn_case(case, root=None, timeout_s=300):
    import torch.multiprocessing as mp

    if root is None:
        with tempfile.TemporaryDirectory() as d:
            return spawn_case(case, d, timeout_s)
    ctx = mp.spawn(
        run, args=(case_world(case), _free_port(), case, root), nprocs=case_world(case), join=False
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
