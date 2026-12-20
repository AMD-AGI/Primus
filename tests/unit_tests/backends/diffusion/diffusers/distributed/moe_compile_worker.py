###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of ``test_moe_compile_cpu.py``: per-block ``torch.compile`` of the tiny Nucleus (MoE blocks) without pipeline parallelism, on gloo
CPU, fp32: token-choice and expert-choice routing at ``ep_size`` 1 and 2, ``aot_eager`` and ``inductor``, compiled against the eager run.

Each case runs the same seeded model, data and noise twice in the same processes: the eager run (no compile), then the compiled run (the
compile hook of order 500 through ``DiffusersEngine.initialize``; ``fullgraph`` left at its default, which a model whose MoE layers run
eagerly turns into ``false``). Both run ``STEPS`` AdamW steps with the clip active, ``M`` micro-batches per step, new latents (so a new
routing draw) at every micro-batch and, in the ``mask`` cases, a different text mask at every micro-batch. The comparison is **not** bitwise
(the AOT joint graph orders gradient sums differently from eager autograd, and inductor fuses): within ``RTOL`` of the tensor's scale for the
loss and the clip norm of every step and every gradient of step 0; the token-choice expert loads are
equal and the aux values and the selection bias within ``RTOL``; the parameters after the last step within ``PARAM_RTOL`` (the
AdamW update amplifies a gradient difference of ~1e-7 where the gradient is near zero).

The graph rules, in the compiled run (dynamo's own counters, no environment variable). The MoE layers run eagerly (``hook.run_eagerly``) and
the block is compiled in two parts around the layer: the tiny model has one dense block (one graph) and MoE blocks sharing one code object
(two graphs: before and after the layer), 3 graphs after the first step; the count is flat over the next steps whatever the routing does
(the hard gate: with ``fullgraph: false`` a recompile past the cache limit would fall back to eager silently), the only graph-break reason
is the disabled MoE layer, counted once, and the layer really ran eagerly: its forward was entered ``M x (MoE blocks)`` times per step
(``entries`` below, a counter wrapped around the class forward before the hook disables it). ``bwd_thread`` runs every backward (and, with
activation checkpointing, the recompute) on a fresh thread, as the autograd device thread does on a GPU.
"""

import contextlib
import json
import os
import sys
import tempfile
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.distributed import ep_worker as ew
from tests.unit_tests.backends.diffusion.diffusers.distributed import (
    pp_compile_worker as pcw,
)

STEPS = 3
LR = 1e-3
SEED = 7
RTOL = 1e-5  #: the loss, the clip norm, every gradient of step 0, the token-choice aux values and bias
#: the parameters after the last step: AdamW turns a gradient difference of ~1e-7 in an entry whose gradient is near zero into an update
#: difference of up to ``lr`` (the update is ``m / (sqrt(v) + eps)``), so the band is that of the update, not of the gradient
PARAM_RTOL = 1e-4
CLIP = 0.05
TOP_K, AUX, BIAS = 2, 0.5, 0.02
SPAWN_TIMEOUT_S = 1800
MOE_BLOCKS = ew.LAYERS - 1  #: block 0 is dense
GRAPHS = 3  #: the dense block (1) and the MoE blocks (2: before and after the layer)

CASES = {
    # token choice: the dispatch reads the expert token counts on the host
    "tc_ep1_aot": dict(world=1, ep=1, router="token_choice", backend="aot_eager"),
    "tc_ep1_inductor": dict(world=1, ep=1, router="token_choice", backend="inductor"),
    "tc_ep2_aot": dict(world=2, ep=2, router="token_choice", backend="aot_eager"),
    "tc_ep2_inductor": dict(world=2, ep=2, router="token_choice", backend="inductor"),
    # a text mask that differs at every micro-batch (its values; the shape and the presence are fixed)
    "tc_ep1_mask_aot": dict(world=1, ep=1, router="token_choice", backend="aot_eager", mask=True),
    "tc_ep2_mask_inductor": dict(world=2, ep=2, router="token_choice", backend="inductor", mask=True),
    # expert choice: its host read (the per-expert split of the loop experts) is the same one; an inductor build of the whole block at
    # ep_size 1 crashes in the generated code (unbacked symbols), the layer runs eagerly there too
    "ec_ep1_aot": dict(world=1, ep=1, router="expert_choice", backend="aot_eager"),
    "ec_ep1_inductor": dict(world=1, ep=1, router="expert_choice", backend="inductor"),
    "ec_ep2_aot": dict(world=2, ep=2, router="expert_choice", backend="aot_eager"),
    "ec_ep2_inductor": dict(world=2, ep=2, router="expert_choice", backend="inductor"),
    # activation checkpointing with every backward and recompute on a fresh thread: no recompile
    "tc_ep1_ac_thread_aot": dict(
        world=1, ep=1, router="token_choice", backend="aot_eager", ac=True, bwd_thread=True
    ),
    "tc_ep2_ac_thread_aot": dict(
        world=2, ep=2, router="token_choice", backend="aot_eager", ac=True, bwd_thread=True
    ),
}


# ------------------------------------------------------------------------------------------------ harness


def run(rank, world, port, case, result_dir):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        from primus.backends.diffusion.diffusers import components
        from primus.backends.diffusion.diffusers.distributed.state import (
            set_parallel_mesh,
        )

        components.load_all()
        try:
            _case(rank, world, CASES[case], case, result_dir)
        except BaseException:
            import traceback

            print(
                f"[moe_compile_worker] rank {rank} case {case!r} failed:\n{traceback.format_exc()}",
                file=sys.stderr,
                flush=True,
            )
            os._exit(1)
        finally:
            set_parallel_mesh(None)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _sections(spec, compiled):
    tc = spec["router"] == "token_choice"
    sections = {
        "primus_diffusion_parallel": {
            "sharding": "zero3",
            **({"activation_checkpointing": True} if spec.get("ac") else {}),
        },
        "primus_diffusion_attention": {"backend": "sdpa"},
        "primus_diffusion_moe": {
            "router": spec["router"],
            **(
                {
                    "router_dtype": "float32",
                    "top_k": TOP_K,
                    "aux_loss_coeff": AUX,
                    "bias_update_factor": BIAS,
                    "metrics": "brief",
                }
                if tc
                else {}
            ),
        },
    }
    if (
        compiled
    ):  # fullgraph is left unset: the default (true) is what a MoE model with eager layers turns into false
        sections["primus_diffusion_compile"] = {"enable": True, "backend": spec["backend"]}
    return sections


def _batch(spec, index):
    """The micro-batch of ``index``: new latents (a new routing draw) every time; with ``mask`` a text mask whose values differ every time."""
    batch = ew._batch(index)
    if spec.get("mask"):
        g = torch.Generator().manual_seed(5000 + index)
        mask = torch.rand(1, 6, generator=g) > 0.4
        mask[:, 0] = True
        batch["conditioning"]["encoder_hidden_states_mask"] = mask
    return batch


class _Entries:
    """Counts the entries into the MoE layers' class forward (wrapped before the compile hook, which disables the wrapper): a layer that
    runs eagerly is entered at every call, one that a compiled graph swallowed would not be."""

    def __init__(self):
        from diffusers.models.transformers.transformer_nucleusmoe_image import (
            NucleusMoELayer,
        )

        from primus.backends.diffusion.diffusers.models.nucleus_image.token_choice import (
            NucleusTokenChoiceMoE,
        )

        self.n, self._saved = 0, []
        for cls in (NucleusMoELayer, NucleusTokenChoiceMoE):
            real = cls.forward
            self._saved.append((cls, real))

            def counted(layer, *args, _real=real, **kwargs):
                self.n += 1
                return _real(layer, *args, **kwargs)

            cls.forward = counted

    def close(self):
        for cls, real in self._saved:
            cls.forward = real


def _arm(spec, pm, compiled):
    """One run on this rank: ``STEPS`` AdamW steps. Returns the record."""
    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig
    from primus.backends.diffusion.diffusers.perf import policy

    pcw._fresh_dynamo()
    set_parallel_mesh(pm)
    options.load(_sections(spec, compiled))
    tc = spec["router"] == "token_choice"
    if pm is not None:  # the policy pins under EP, resolved as the trainer does
        policy.apply(
            policy.resolve(
                policy.Facts(fsdp=True, ep=spec["ep"], has_wrap_units=True, moe_router=True, token_choice=tc),
                {},
            )
        )
    entries = _Entries()
    try:
        eng = DiffusersEngine(
            ew._module(), EngineConfig(lr=LR, max_grad_norm=CLIP, device="cpu", optimizer_impl="torch")
        )
        eng.initialize()
        if compiled:
            units = pcw._compiled_units(eng)
            assert units and all(
                getattr(u, "_compiled_call_impl", None) is not None for u in units
            ), "the compile hook did not run"
        else:
            assert not options.flag("primus_diffusion_compile.enable", False)
        return _train(eng, spec, pm, tc, compiled, entries)
    finally:
        entries.close()


def _train(eng, spec, pm, tc, compiled, entries):
    from primus.backends.diffusion.diffusers.distributed.ep_token_choice import (
        TokenChoiceCallback,
    )
    from primus.backends.diffusion.diffusers.engine.engine import objective_loss
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )

    M = 2
    dp, dp_rank = (pm.dp_size, pm.dp_rank) if pm is not None else (1, 0)
    gates = {
        ew._name(n): m.gate
        for n, m in eng.module.named_modules()
        if hasattr(m, "gate") and hasattr(m.gate, "cfg")
    }
    cb = TokenChoiceCallback()
    trainer = SimpleNamespace(engine=eng, grad_accum=M, sync_free=False)
    if tc:
        cb.on_train_begin(trainer)
    obj = FlowMatchingObjective()
    gen = torch.Generator().manual_seed(SEED + dp_rank)
    rec = dict(loss=[], norm=[], grads0=None, loads=[], bias=[], aux=[], graphs=[], entries=[], breaks=[])
    bwd = pcw.backward_on_a_worker_thread() if spec.get("bwd_thread") else contextlib.nullcontext()
    with bwd:
        for step in range(STEPS):
            if tc:
                cb.on_step_begin(trainer, step)
            eng.optimizer_zero_grad()
            before = entries.n
            total = 0.0
            for j in range(M):
                ctx = eng.no_sync() if (pm is not None and j < M - 1) else contextlib.nullcontext()
                with ctx:
                    out = eng.forward_backward_batch(
                        _batch(spec, ew._index(step, j, dp_rank, M, dp)),
                        objective_loss(obj, gen),
                        loss_scale=1.0 / M,
                    )
                total += out["loss"] / M
            rec["entries"].append(entries.n - before)
            if step == 0:
                rec["grads0"] = {
                    ew._name(n): ew._full(p.grad)
                    for n, p in eng.module.named_parameters()
                    if p.grad is not None
                }
            if tc:
                rec["aux"].append(
                    {
                        n: (
                            None if g._aux_sum is None else g._aux_sum.detach().clone(),
                            None if g.last_aux_loss is None else g.last_aux_loss.detach().clone(),
                        )
                        for n, g in gates.items()
                    }
                )
            rec["norm"].append(eng.optimizer_step())
            eng.lr_scheduler_step()
            if tc:
                cb.on_optimizer_step(trainer, step + 1)
                cb.on_step_end(trainer, step + 1, {})
                rec["loads"].append({n: cb.last_loads[i].clone() for i, n in enumerate(gates)})
                rec["bias"].append({n: g.e_score_correction_bias.detach().clone() for n, g in gates.items()})
            rec["loss"].append(total)
            if compiled:
                state = pcw._graph_state()
                rec["graphs"].append(state[0])
                rec["breaks"].append(dict(state[1]))
    rec["params"] = {ew._name(n): ew._full(p) for n, p in eng.module.named_parameters()}
    return rec


# ------------------------------------------------------------------------------------------------ the comparison


def _rel(a, b):
    """Largest absolute difference over the largest absolute value of ``b`` (the tensor's scale)."""
    a, b = a.double(), b.double()
    return float((a - b).abs().max()) / max(float(b.abs().max()), 1e-30) if a.numel() else 0.0


def _compare(eager, comp, tc):
    found, stats = [], {}
    for step in range(STEPS):
        for key in ("loss", "norm"):
            rel = _rel(torch.tensor(float(comp[key][step])), torch.tensor(float(eager[key][step])))
            stats[f"{key}{step}_rel"] = rel
            if rel > RTOL:
                found.append((key, step, rel))
    worst, nonzero = 0.0, 0
    assert set(comp["grads0"]) == set(eager["grads0"]), set(comp["grads0"]) ^ set(eager["grads0"])
    for n, g in comp["grads0"].items():
        rel = _rel(g, eager["grads0"][n])
        worst = max(worst, rel)
        nonzero += float(eager["grads0"][n].abs().max()) > 0
        if rel > RTOL:
            found.append(("grad", n, rel))
    stats["grad_rel_max"] = worst
    if nonzero < len(eager["grads0"]) / 2:
        found.append(("vacuous", "gradients", nonzero))
    pworst = max(_rel(comp["params"][n], eager["params"][n]) for n in eager["params"])
    stats["param_rel_max"] = pworst
    if pworst > PARAM_RTOL:
        found.append(("params", "after the last step", pworst))
    if tc:
        for step in range(STEPS):
            for n, load in eager["loads"][step].items():
                if not torch.equal(comp["loads"][step][n], load):
                    found.append(("loads", (step, n), 0.0))
            for n, bias in eager["bias"][step].items():
                rel = _rel(comp["bias"][step][n], bias)
                if rel > RTOL:
                    found.append(("bias", (step, n), rel))
            for n, (s_e, l_e) in eager["aux"][step].items():
                s_c, l_c = comp["aux"][step][n]
                if (s_e is None) != (s_c is None) or (l_e is None) != (l_c is None):
                    found.append(("aux", (step, n), float("inf")))
                    continue
                for x, y in ((s_c, s_e), (l_c, l_e)):
                    if x is not None and _rel(x, y) > RTOL:
                        found.append(("aux", (step, n), _rel(x, y)))
        # the routing really changed: the expert loads of the three steps are not all the same (a compiled graph that froze the
        # token counts of its first call would not follow, and a test of equal routing would pass vacuously)
        loads = [
            torch.cat([v.flatten().double() for _, v in sorted(eager["loads"][s].items())])
            for s in range(STEPS)
        ]
        stats["routing_changes"] = any(not torch.equal(loads[0], loads[s]) for s in range(1, STEPS))
        if not stats["routing_changes"]:
            found.append(("vacuous", "the routing did not change between steps", 0.0))
    return found, stats


def _graph_findings(spec, comp):
    """The graph rules of the compiled run (the module docstring)."""
    found = []
    want = GRAPHS  # dense block 1 + MoE block 2 (before and after the layer)
    if comp["graphs"] != [want] * STEPS:
        found.append(("graphs", f"after each step {comp['graphs']}, expected {[want] * STEPS}", 0.0))
    breaks = comp["breaks"][-1]
    reasons = list(breaks)
    if len(reasons) != 1 or "torch.compiler.disable" not in reasons[0] or breaks[reasons[0]] != 1:
        found.append(("breaks", f"the disabled MoE layer alone, once: {breaks}", 0.0))
    if any(b != comp["breaks"][0] for b in comp["breaks"]):
        found.append(("breaks", "a graph break appeared after the first step", 0.0))
    # the layer is entered at every micro-batch (M = 2); the activation-checkpoint recompute enters it again
    per_step = 2 * MOE_BLOCKS * (2 if spec.get("ac") else 1)
    if comp["entries"] != [per_step] * STEPS:
        found.append(("eager_layer", f"forward entries per step {comp['entries']}, expected {per_step}", 0.0))
    return found


def _case(rank, world, spec, case, result_dir):
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh

    pm = ew._mesh_for(world, spec["ep"]) if world > 1 else None
    tc = spec["router"] == "token_choice"
    eager = _arm(spec, pm, compiled=False)
    comp = _arm(spec, pm, compiled=True)
    found, stats = _compare(eager, comp, tc)
    found += _graph_findings(spec, comp)
    set_parallel_mesh(None)
    out = [None] * world
    dist.all_gather_object(out, [[list(map(str, f)) for f in found], stats, comp["graphs"], comp["entries"]])
    if rank == 0:
        allfound = [f for o in out for f in o[0]]
        record = dict(
            case=case,
            found=allfound,
            stats=out[0][1],
            graphs=out[0][2],
            entries=out[0][3],
            graph_breaks=[list(b) for b in comp["breaks"][-1:]],
        )
        with open(os.path.join(result_dir, "result.json"), "w") as f:
            json.dump(record, f, default=str)
        print("MOE_COMPILE_RESULT " + json.dumps(record, default=str), flush=True)
    assert not found, (case, "compiled run differs from the eager run", found[:6])


# ------------------------------------------------------------------------------------------------ driver


def spawn_case(case, timeout_s=SPAWN_TIMEOUT_S):
    """Run one case on its ranks with a deadline; the rank-0 record."""
    import torch.multiprocessing as mp

    with tempfile.TemporaryDirectory() as root:
        world = CASES[case]["world"]
        ctx = mp.spawn(run, args=(world, ew._free_port(), case, root), nprocs=world, join=False)
        deadline = time.monotonic() + timeout_s
        try:
            while not ctx.join(timeout=2.0):
                if time.monotonic() > deadline:
                    raise TimeoutError(f"case {case!r} did not finish in {timeout_s} s (deadlock?)")
        finally:
            for proc in ctx.processes:
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=10)
        path = os.path.join(root, "result.json")
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
    return None


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=sorted(CASES))
    spawn_case(ap.parse_args().case)
