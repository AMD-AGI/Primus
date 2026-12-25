###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Tensor-parallel diagnostic on 2 ranks (cuda / RCCL, or ``--device cpu`` gloo for a dry run of this script).

    torchrun --nproc_per_node 2 tp_gpu_diag.py --dtype fp32|bf16 [--device cuda|cpu] [--out DIR]

On a small Wan (4 blocks, 256-wide) it compares, for every case, the 1-process-per-rank reference (no mesh, no FSDP) with
the sharded engine on the same samples:

* ``tp2``: tp 2, dp_shard 1;
* ``tp2_nosync``: the same with the engine's TP-replica gradient sync switched off (this
  script patches ``DiffusersEngine.sync_tp_replicated_grads`` to a no-op, there is no option for it);
* ``ctrl_hsdp``: no TP, dp_replicate 2 x dp_shard 1, one sample per rank (reference: the mean gradient of both samples);
* ``ctrl_shard2``: no TP, dp_shard 2, the same.

It prints, per case: the step-1 gradient norm of the engine vs the reference, the worst per-parameter relative gradient
error at step 1 (TP-sharded gradients gathered with ``full_tensor()``; parameters whose reference gradient norm is below
1e-3 of the largest are skipped: ``to_k.bias`` gradients are ~0 by softmax shift invariance), the losses and gradient
norms of steps 1-4, and the largest TP-replica difference after every step. Exit status 1 when a case is outside the
tolerance (fp32 1e-3, bf16 3e-2). ``--out`` also writes ``diag_<dtype>.json`` (rank 0).
"""

import argparse
import json
import os

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.distributed.dist_worker import (
    _loss,
    _sample,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm

CFG = dict(tm.WAN_CONFIG, num_attention_heads=4, attention_head_dim=64, ffn_dim=1024, num_layers=4)
STEPS = 4


def _engine(pmesh, dtype, device):
    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig

    options.load(
        {
            "primus_diffusion_parallel": {"sharding": "zero3"},
            "primus_diffusion_attention": {"backend": "sdpa"},
        }
    )
    set_parallel_mesh(pmesh)
    torch.manual_seed(0)
    module = tm.TinyWan(**CFG)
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


def _full(t):
    return (t.full_tensor() if hasattr(t, "full_tensor") else t).detach().float().clone()


def _name(n):
    return n.replace("_checkpoint_wrapped_module.", "")


def _run(engine, samples, record_grads):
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


def _arm(name, rank, world, dtype, device, dims_kw, tp):
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine

    if name.endswith("_nosync"):
        orig = DiffusersEngine.sync_tp_replicated_grads
        DiffusersEngine.sync_tp_replicated_grads = lambda self: 0
        try:
            return _arm_run(name, rank, world, dtype, device, dims_kw, tp)
        finally:
            DiffusersEngine.sync_tp_replicated_grads = orig
    return _arm_run(name, rank, world, dtype, device, dims_kw, tp)


def _arm_run(name, rank, world, dtype, device, dims_kw, tp):
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        build_mesh,
        resolve_dims,
    )
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.distributed.tp import tp_replica_max_diff

    pm = build_mesh(resolve_dims(world, tp=tp, **dims_kw), device)
    dp = pm.dp_size
    dev = f"cuda:{torch.cuda.current_device()}" if device == "cuda" else "cpu"
    ref = _engine(None, dtype, dev)
    rl, rn, rg = _run(ref, lambda s: [_sample(s * dp + d, device=dev) for d in range(dp)], True)
    del ref
    eng = _engine(pm, dtype, dev)
    losses, norms, grads, rep = [], [], None, []
    # replica diff after each step: step by step so it can be read between steps
    for s in range(STEPS):
        eng.optimizer_zero_grad()
        out = eng.forward_backward_batch(_sample(s * dp + pm.dp_rank, device=dev), _loss)
        if s == 0:
            grads = {_name(n): _full(p.grad) for n, p in eng.module.named_parameters() if p.grad is not None}
        norms.append(float(eng.optimizer_step()))
        losses.append(out["loss"])
        rep.append(tp_replica_max_diff(eng.module, pm.tp_group) if tp > 1 else None)
    # worst per-parameter gradient error (collectives above are done on every rank; the comparison is local)
    top = max(float(v.norm()) for v in rg.values())
    errs = sorted(
        (float((grads[n] - rg[n]).norm() / rg[n].norm()), n, float(grads[n].norm()), float(rg[n].norm()))
        for n in rg
        if n in grads and float(rg[n].norm()) > 1e-3 * top
    )[::-1]
    set_parallel_mesh(None)
    tol = 1e-3 if dtype == "fp32" else 3e-2
    rel = lambda a, b: abs(a - b) / abs(b)  # noqa: E731
    ok = (
        rel(norms[0], rn[0]) <= tol
        and all(rel(a, b) <= tol for a, b in zip(norms, rn))
        and all(rel(a, b) <= tol for a, b in zip(losses, rl))
        and (not errs or errs[0][0] <= 10 * tol)
        and (
            all(r in (None, 0.0) for r in rep) or name.endswith("_nosync")
        )  # the unsynced case reports its drift
    )
    return dict(
        case=name,
        ok=ok,
        tol=tol,
        ref_loss=rl,
        loss=losses,
        ref_gn=rn,
        gn=norms,
        gn1_ratio=norms[0] / rn[0],
        replica=rep,
        worst=errs[:5],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", choices=["fp32", "bf16"], required=True)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--out", default=None)
    ap.add_argument("--cases", default="tp2,tp2_nosync,ctrl_hsdp,ctrl_shard2")
    a = ap.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if a.device == "cuda":
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    dist.init_process_group("nccl" if a.device == "cuda" else "gloo")
    from primus.backends.diffusion.diffusers import components

    components.load_all()
    cases = {
        "tp2": dict(dims_kw={}, tp=2),
        "tp2_nosync": dict(dims_kw={}, tp=2),
        "ctrl_hsdp": dict(dims_kw={"dp_replicate": 2}, tp=1),
        "ctrl_shard2": dict(dims_kw={}, tp=1),
    }
    results = []
    for name in a.cases.split(","):
        r = _arm(name, rank, world, a.dtype, a.device, cases[name]["dims_kw"], cases[name]["tp"])
        results.append(r)
        if rank == 0:
            print(
                f"DIAG {a.dtype} cuda_launch_blocking={os.environ.get('CUDA_LAUNCH_BLOCKING', '0')} "
                f"torch={torch.__version__} " + json.dumps(r),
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
