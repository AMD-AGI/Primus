###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Tensor-parallel diagnostic (cuda / RCCL, or ``--device cpu`` gloo for a dry run of this script). It is also the worker of
``test_tp_gpu.py``, which launches it for every case of the TP support matrix.

    torchrun --nproc_per_node N tp_gpu_diag.py --dtype fp32|bf16 [--model wan|flux|qwen] [--cases A,B] [--device cuda|cpu] [--out DIR]

On a tiny model (Wan: 4 blocks, 256-wide; Flux and Qwen-Image: 4 heads, so tp 4 divides) it compares, for every case, the
1-process-per-rank reference (no mesh, no FSDP, eager) with the sharded engine on the same samples:

* ``tp2`` / ``tp4``: tp 2 / 4, the rest of the world is ``dp_shard``;
* ``hsdp2_tp2``: dp_replicate 2 x dp_shard 1 x tp 2 (4 ranks);
* ``tp2_compile``: tp 2 with ``primus_diffusion_compile`` (Inductor, ``fullgraph``) against the eager reference;
* ``tp2_sp``: tp 2 with the opt-in sequence parallelism (Wan only; the blocks must hold ``S / tp`` tokens);
* ``tp2_nosync``: the same as ``tp2`` with the engine's TP-replica gradient sync switched off (this script patches
  ``DiffusersEngine.sync_tp_replicated_grads`` to a no-op, there is no option for it): a perturbation control, Wan only;
* ``ctrl_hsdp``: no TP, dp_replicate 2 x dp_shard 1, one sample per rank (reference: the mean gradient of both samples);
* ``ctrl_shard2``: no TP, dp_shard 2, the same.

It prints, per case: the step-1 gradient norm of the engine vs the reference, the worst per-parameter relative gradient
error at step 1 (TP-sharded gradients gathered with ``full_tensor()``; the gradients that are partial sums over ``tp`` are
summed over the TP group first, as the engine's sync does), the losses and gradient norms of steps 1-4, and the largest
TP-replica difference after every step. A "tiny" parameter, one whose reference gradient norm is below 1e-3 x the median
per-parameter norm (fp32 and bf16) or whose name is in ``LISTED_TINY`` with a measured reason, is judged by its absolute error
against the whole model's gradient norm instead of its relative error; the ``TINY`` lines list them.

A case fails (``failures`` of its ``DIAG`` line, exit status 1) when:

* the loss or the gradient norm of any of the 4 steps differs from the reference by more than ``tol`` (fp32 1e-3, bf16 3e-2);
* a parameter that must get a gradient has none, on the reference or on the sharded engine (every parameter except the
  model's ``grad_free_prefixes``), or a gradient name appears on one side only, or a gradient is not finite;
* a gradient value differs from the reference by more than ``tol`` (the same bound as the loss and the gradient norm: fp32 1e-3,
  bf16 3e-2), in relative error for every parameter but a tiny one, in absolute error over the whole-model gradient norm for a
  tiny one;
* the TP replicas differ after any step (the ``_nosync`` control reports its drift instead);
* the compile case builds no compiled block, breaks a graph or recompiles after step 1; the sequence-parallel case leaves a
  block with its full token count.

``--out`` also writes ``diag_<dtype>.json`` (rank 0).
"""

import argparse
import json
import math
import os
import statistics

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.distributed.dist_worker import (
    _loss,
    _sample,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm

CFG = dict(tm.WAN_CONFIG, num_attention_heads=4, attention_head_dim=64, ffn_dim=1024, num_layers=4)
HEADS = 4  # the tiny Flux and Qwen-Image: 4 heads, so tp 4 divides
STEPS = 4
TOKENS = 8  # patched frames x height x width of the tiny Wan sample ([4, 2, 4, 4] latents, patch (1, 2, 2))
#: compiled block classes per model: one block class in Wan and Qwen-Image, double and single blocks in Flux
BLOCK_CLASSES = {"wan": 1, "qwen": 1, "flux": 2}
COMPILE = {"enable": True, "backend": "inductor", "fullgraph": True}
#: Parameters judged on absolute error whatever their measured gradient norm, per ``(model, dtype)``: ``(name suffix, reason)``.
#: Only a measured reason belongs here. Wan's ``to_k`` biases: the softmax is shift-invariant in the keys, but ``norm_k`` (an
#: RMSNorm over all heads) sits between the bias and the logits, so their gradient is small, not zero, and a near-cancelling sum.
#: On CPU (gloo, tiny Wan) it is far above the 1e-3 x median line and fp32 reproduces it to rounding, so fp32 keeps the relative
#: check; in bf16 the rounding of that sum is a large part of the value, so bf16 judges them on absolute error against the whole
#: model's gradient norm.
LISTED_TINY = {
    ("wan", "bf16"): (
        (".attn1.to_k.bias", "small non-zero gradient behind norm_k: bf16 rounding of a near-cancelling sum"),
        (".attn2.to_k.bias", "small non-zero gradient behind norm_k: bf16 rounding of a near-cancelling sum"),
    ),
}
#: a parameter whose reference gradient norm is below this fraction of the median per-parameter norm is judged the same way
TINY_VS_MEDIAN = 1e-3
#: ``name -> (dims_kw, tp, case options)``; the options: ``compile`` (the compile hook's keys), ``sp`` (sequence parallelism)
CASES = {
    "tp2": dict(dims_kw={}, tp=2),
    "tp4": dict(dims_kw={}, tp=4),
    "hsdp2_tp2": dict(dims_kw={"dp_replicate": 2}, tp=2),
    "tp2_compile": dict(dims_kw={}, tp=2, compile=COMPILE),
    "tp2_sp": dict(dims_kw={"tp_sequence_parallel": True}, tp=2, sp=True),
    "tp2_nosync": dict(dims_kw={}, tp=2),
    "ctrl_hsdp": dict(dims_kw={"dp_replicate": 2}, tp=1),
    "ctrl_shard2": dict(dims_kw={}, tp=1),
}


def _module(model):
    if model == "qwen":
        return tm.TinyQwenImage(**dict(tm.QWEN_CONFIG, num_attention_heads=HEADS))
    if model == "flux":
        from primus.backends.diffusion.diffusers.models.flux.model import (
            PrimusFluxTransformer,
        )

        return PrimusFluxTransformer(
            **dict(tm.FLUX_CONFIG, num_attention_heads=HEADS, num_layers=2, num_single_layers=2)
        )
    return tm.TinyWan(**CFG)


def _engine(pmesh, dtype, device, model="wan", compile_cfg=None):
    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig

    sections = {
        "primus_diffusion_parallel": {"sharding": "zero3"},
        "primus_diffusion_attention": {"backend": "sdpa"},
    }
    if compile_cfg is not None:
        sections["primus_diffusion_compile"] = dict(compile_cfg)
    options.load(sections)
    set_parallel_mesh(pmesh)
    torch.manual_seed(0)
    module = _module(model)
    cfg = EngineConfig(
        lr=1e-5,
        weight_decay=0.01,
        max_grad_norm=1.0,
        device=device,
        autocast_dtype=torch.bfloat16 if dtype == "bf16" else None,
    )
    e = DiffusersEngine(module, cfg)
    e.initialize()
    return e


def _tiny_reason(name, ref_norm, median, model, dtype):
    """Why a parameter's gradient is judged by its absolute error against the whole model's gradient norm instead of by its
    relative error (a relative error of rounding noise measures nothing), or ``None``: a reference norm below ``TINY_VS_MEDIAN`` x
    the median per-parameter norm (fp32 and bf16 alike), or a name in ``LISTED_TINY`` for this model and dtype.
    """
    for suffix, reason in LISTED_TINY.get((model, dtype), ()):
        if name.endswith(suffix):
            return reason
    if ref_norm < TINY_VS_MEDIAN * median:
        return f"reference norm below {TINY_VS_MEDIAN:g} x the median per-parameter norm"
    return None


def _full(t):
    return (t.full_tensor() if hasattr(t, "full_tensor") else t).detach().float().clone()


def _name(n):
    return n.replace("_checkpoint_wrapped_module.", "")


def _run(engine, samples, record_grads, model):
    """STEPS steps; ``samples(step)`` is the list of samples this engine accumulates (the reference sees every
    data-parallel rank's sample and averages, the sharded engine one). Returns losses, norms, step-1 gradients.
    """
    losses, norms, grads = [], [], None
    for s in range(STEPS):
        engine.optimizer_zero_grad()
        batch = samples(s)
        mean = 0.0
        for b in batch:
            out = engine.forward_backward_batch(b, _loss, loss_scale=1.0 / len(batch))
            mean += out["loss"] / len(batch)
        if s == 0 and record_grads:
            grads = {
                _name(n): _full(p.grad) for n, p in engine.module.named_parameters() if p.grad is not None
            }
        norms.append(float(engine.optimizer_step()))
        losses.append(mean)
    return losses, norms, grads


def _arm(name, rank, world, dtype, device, spec, model):
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine

    if name.endswith("_nosync"):
        orig = DiffusersEngine.sync_tp_replicated_grads
        DiffusersEngine.sync_tp_replicated_grads = lambda self: 0
        try:
            return _arm_run(name, rank, world, dtype, device, spec, model)
        finally:
            DiffusersEngine.sync_tp_replicated_grads = orig
    return _arm_run(name, rank, world, dtype, device, spec, model)


def _grad_free(engine):
    """The module-name prefixes whose gradient the model drops by design (Qwen-Image's last text stream)."""
    return tuple(getattr(engine._base_model(), "grad_free_prefixes", lambda: ())())


def _arm_run(name, rank, world, dtype, device, spec, model):
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        ParallelDims,
        ParallelMesh,
        build_mesh,
        resolve_dims,
    )
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.distributed.tp import (
        _tp_partial_names,
        tp_replica_max_diff,
    )

    tp = spec["tp"]
    compile_cfg = spec.get("compile")
    pm = build_mesh(resolve_dims(world, tp=tp, **spec["dims_kw"]), device)
    dp = pm.dp_size
    dev = f"cuda:{torch.cuda.current_device()}" if device == "cuda" else "cpu"
    sample = lambda i: _sample(i, device=dev, model=model)  # noqa: E731
    # the reference has no device mesh, so no hook wraps; the engine still wants a layout when it runs on several ranks
    ref = _engine(ParallelMesh(ParallelDims(), None), dtype, dev, model)
    free = _grad_free(ref)
    expected = sorted(
        _name(n)
        for n, p in ref.module.named_parameters()
        if p.requires_grad and not _name(n).startswith(free)
    )
    rl, rn, rg = _run(ref, lambda s: [sample(s * dp + d) for d in range(dp)], True, model)
    del ref
    counters = None
    if compile_cfg is not None:
        from torch._dynamo.utils import counters

        torch._dynamo.reset()
        counters.clear()
    eng = _engine(pm, dtype, dev, model, compile_cfg)
    failures = []
    shapes = []
    units = [getattr(b, "_checkpoint_wrapped_module", b) for b in eng._base_model().fsdp_wrap_units()]
    if compile_cfg is not None:  # the compile hook replaced each block's call with the compiled one
        if not all(getattr(u, "_compiled_call_impl", None) is not None for u in units):
            failures.append("compile: a block was not compiled")
    elif spec.get("sp"):  # a Python hook inside a compiled block would only be a side effect of tracing
        for unit in units:
            unit.register_forward_pre_hook(lambda m, a: shapes.append(tuple(a[0].shape)))
    partial = _tp_partial_names(eng.module) if tp > 1 else set()
    if spec.get("sp") and not partial:
        failures.append(
            "sequence parallel: the plan marked no partial-gradient parameter (the option is off?)"
        )
    losses, norms, grads, rep, graphs = [], [], None, [], []
    # replica diff after each step: step by step so it can be read between steps
    for s in range(STEPS):
        eng.optimizer_zero_grad()
        out = eng.forward_backward_batch(sample(s * dp + pm.dp_rank), _loss)
        if s == 0:
            grads = {}
            for n, p in eng.module.named_parameters():
                if p.grad is None:
                    continue
                g = _full(p.grad)
                if (
                    _name(n) in partial
                ):  # a partial sum over the TP group before the sync: the peers' sum is the gradient
                    dist.all_reduce(g, group=pm.tp_group)
                grads[_name(n)] = g
        norms.append(float(eng.optimizer_step()))
        losses.append(out["loss"])
        rep.append(tp_replica_max_diff(eng.module, pm.tp_group) if tp > 1 else None)
        if counters is not None:
            graphs.append(counters["stats"]["unique_graphs"])
    # gradient arrival, by name and by value (collectives above are done on every rank; the comparison is local)
    no_grad_tp = [n for n in expected if n not in grads]
    no_grad_ref = [n for n in expected if n not in rg]
    if no_grad_tp:
        failures.append(
            f"no gradient on the sharded engine for {len(no_grad_tp)} parameters, e.g. {no_grad_tp[:3]}"
        )
    if no_grad_ref:
        failures.append(
            f"no gradient on the reference for {len(no_grad_ref)} parameters, e.g. {no_grad_ref[:3]}"
        )
    # a gradient on one side only is allowed for the model's own grad-free parameters, and only if it is all zero
    stray = [
        n
        for n in set(grads) ^ set(rg)
        if n not in expected and float((grads[n] if n in grads else rg[n]).abs().max()) != 0.0
    ]
    if stray:
        failures.append(f"gradient on one side only: {sorted(stray)[:3]}")
    nonfinite = [n for n, g in grads.items() if not bool(torch.isfinite(g).all())]
    if nonfinite:
        failures.append(f"non-finite gradient: {nonfinite[:3]}")
    tol = 1e-3 if dtype == "fp32" else 3e-2
    ref_norm = {n: float(v.norm()) for n, v in rg.items()}
    total = math.sqrt(sum(x * x for x in ref_norm.values()))  # the whole model's gradient norm
    median = statistics.median(ref_norm.values())
    errs, tiny = [], []
    for n in rg:
        if n not in grads:
            continue
        d = float((grads[n] - rg[n]).norm())
        why = _tiny_reason(n, ref_norm[n], median, model, dtype)
        if why:  # judged by its absolute error against the whole model's gradient norm
            tiny.append((d / total, n, ref_norm[n], why))
        else:
            errs.append((d / ref_norm[n], n, float(grads[n].norm()), ref_norm[n]))
    errs.sort(reverse=True)
    tiny.sort(reverse=True)
    if errs and errs[0][0] > tol:
        failures.append(f"gradient value of {errs[0][1]}: relative error {errs[0][0]:.3g} > {tol:g}")
    if tiny and tiny[0][0] > tol:
        failures.append(
            f"gradient value of {tiny[0][1]}: absolute error / whole-model gradient norm {tiny[0][0]:.3g} > {tol:g}"
        )
    rel = lambda a, b: abs(a - b) / abs(b)  # noqa: E731
    for what, a, b in (("loss", losses, rl), ("gradient norm", norms, rn)):
        worst = max(rel(x, y) for x, y in zip(a, b))
        if worst > tol:
            failures.append(f"{what} over steps 1-{STEPS}: worst relative difference {worst:.3g} > {tol:g}")
    if not name.endswith("_nosync") and not all(
        r in (None, 0.0) for r in rep
    ):  # the unsynced case reports its drift
        failures.append(f"TP replicas differ: {rep}")
    if counters is not None:
        classes = BLOCK_CLASSES[model]
        if counters["graph_break"]:
            failures.append(f"compile: graph breaks {dict(counters['graph_break'])}")
        if graphs[0] < classes or graphs != [graphs[0]] * len(graphs):
            failures.append(
                f"compile: graphs per step {graphs}, want at least {classes} after step 1 and no recompile"
            )
    if spec.get("sp"):
        want = (1, TOKENS // tp, CFG["num_attention_heads"] * CFG["attention_head_dim"])
        if not shapes or set(shapes) != {want}:
            failures.append(f"sequence parallel: block input shapes {sorted(set(shapes))}, want {want}")
    set_parallel_mesh(None)
    return dict(
        case=name,
        model=model,
        ok=not failures,
        failures=failures,
        tol=tol,
        grad_norm_total=total,
        grad_norm_median=median,
        ref_loss=rl,
        loss=losses,
        ref_gn=rn,
        gn=norms,
        gn1_ratio=norms[0] / rn[0],
        replica=rep,
        n_expected=len(expected),
        n_grads_ref=len(rg),
        n_grads_tp=len(grads),
        n_compared=len(errs) + len(tiny),
        n_partial=len(partial),
        graphs=graphs,
        worst=errs[:10],
        tiny=[[n, r, e, why] for e, n, r, why in tiny],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", choices=["fp32", "bf16"], required=True)
    ap.add_argument("--model", choices=["wan", "flux", "qwen"], default="wan")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--cases", default=None, help=f"comma list of {sorted(CASES)}; default: the Wan controls, else tp2"
    )
    a = ap.parse_args()
    cases = a.cases or ("tp2,tp2_nosync,ctrl_hsdp,ctrl_shard2" if a.model == "wan" else "tp2")
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if a.device == "cuda":
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    dist.init_process_group("nccl" if a.device == "cuda" else "gloo")
    from primus.backends.diffusion.diffusers import components

    components.load_all()
    results = []
    for name in cases.split(","):
        r = _arm(name, rank, world, a.dtype, a.device, CASES[name], a.model)
        results.append(r)
        if rank == 0:
            print(
                f"DIAG {a.dtype} cuda_launch_blocking={os.environ.get('CUDA_LAUNCH_BLOCKING', '0')} "
                f"torch={torch.__version__} " + json.dumps(r),
                flush=True,
            )
            print(
                f"TINY {r['case']} {a.model} {a.dtype}: {len(r['tiny'])} of {r['n_compared']} parameters judged on absolute "
                f"error against the whole-model gradient norm {r['grad_norm_total']:.4g} (median per-parameter norm "
                f"{r['grad_norm_median']:.4g}), bound {r['tol']:g}",
                flush=True,
            )
            for n, ref_n, e, why in r["tiny"]:
                print(
                    f"TINY   {n}  reference norm {ref_n:.3g}  absolute error / whole {e:.3g}  ({why})",
                    flush=True,
                )
    if rank == 0 and a.out:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, f"diag_{a.dtype}.json"), "w") as f:
            json.dump(results, f, indent=1)
    dist.barrier()
    dist.destroy_process_group()
    bad = [r["case"] for r in results if not r["ok"]]
    if rank == 0:
        print("DIAG_RESULT", "PASS" if not bad else f"FAIL {bad}", flush=True)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
