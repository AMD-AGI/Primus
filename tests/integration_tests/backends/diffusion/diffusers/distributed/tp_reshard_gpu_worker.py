###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Cross-degree checkpoint resharding of the TP engine: save at one tp degree, load at another through DCP (the worker of
``test_tp_gpu.py``; ``--device cpu`` runs it on gloo as a dry run).

    torchrun --nproc_per_node 2 tp_reshard_gpu_worker.py save --dir D [--device cuda|cpu]     # tp 2 = world size
    torchrun --nproc_per_node 1 tp_reshard_gpu_worker.py load --dir D [--device cuda|cpu]     # tp 1 (or 4 on 4 ranks)

The tp degree is the world size. ``save`` trains the tiny Wan of ``tp_gpu_diag.py`` for 3 fp32 steps, writes a DCP checkpoint
and, from rank 0, the full logical weights, the full logical Adam state (``exp_avg``, ``exp_avg_sq``, ``step`` of every
parameter, gathered with ``full_tensor()``) and the losses of the next two steps to ``D/ref.pt``. ``load`` builds a fresh engine
at the other degree, shifts every weight (so the load has to restore it), loads the checkpoint and requires:

* every logical weight and every logical Adam state tensor is BITWISE equal to the saved one (the Megatron
  ``dist_checkpointing`` pattern: a reshard moves bytes, it does not compute);
* the saved Adam state is not empty (so the check cannot pass on two zero states);
* the next two steps reproduce the saved run's losses within 1e-3 (fp32; the Adam moments were resharded as well).
"""

import argparse
import os

import torch
import torch.distributed as dist

from tests.integration_tests.backends.diffusion.diffusers.distributed.tp_gpu_diag import (
    _engine,
    _full,
    _name,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed.dist_worker import (
    _loss,
    _sample,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed.tp_compose_worker import (
    _opt_state,
)

LOSS_TOL = 1e-3


def _cpu(tree):
    return {
        n: {k: v.cpu() for k, v in s.items()} if isinstance(s, dict) else s.cpu() for n, s in tree.items()
    }


def _params(engine):
    return {_name(n): _full(p).cpu() for n, p in engine.module.named_parameters()}


def _train(engine, pm, first, last, dev):
    losses = []
    for step in range(first, last):
        engine.optimizer_zero_grad()
        out = engine.forward_backward_batch(_sample(step * pm.dp_size + pm.dp_rank, device=dev), _loss)
        engine.optimizer_step()
        engine.lr_scheduler_step()
        losses.append(out["loss"])
    return losses


def _save(engine, pm, path, dev):
    _train(engine, pm, 0, 3, dev)
    engine.save_checkpoint(os.path.join(path, "ckpt"), global_step=3)
    engine.wait_for_checkpoint()
    params = _params(engine)
    opt = _cpu(_opt_state(engine))  # the Adam state at the checkpoint, before the two further steps change it
    losses = _train(engine, pm, 3, 5, dev)
    if dist.get_rank() == 0:
        torch.save({"params": params, "opt": opt, "losses": losses}, os.path.join(path, "ref.pt"))


def _load(engine, pm, path, dev):
    from torch.distributed.tensor import DTensor

    ref = torch.load(os.path.join(path, "ref.pt"), weights_only=False)
    tp_sharded = [
        n
        for n, p in engine.module.named_parameters()
        if isinstance(p, DTensor) and "tp" in (p.device_mesh.mesh_dim_names or ())
    ]
    assert (len(tp_sharded) > 0) == (pm.dims.tp > 1), (pm.dims.tp, tp_sharded[:3])
    with torch.no_grad():  # a different starting point: the load must restore every weight
        for p in engine.module.parameters():
            (p.to_local() if hasattr(p, "to_local") else p).add_(1.0)
    meta = engine.load_checkpoint(os.path.join(path, "ckpt"))
    assert meta["global_step"] == 3, meta
    got = _params(engine)
    assert set(got) == set(ref["params"]), set(got) ^ set(ref["params"])
    bad = [n for n in got if not torch.equal(got[n], ref["params"][n])]
    assert not bad, f"weights not bitwise equal after the reshard to tp {pm.dims.tp}: {bad[:3]}"
    opt = _cpu(_opt_state(engine))  # the Adam state itself, not only its effect on the next steps
    assert set(opt) == set(ref["opt"]), set(opt) ^ set(ref["opt"])
    assert any(
        float(s["exp_avg"].abs().max()) > 0.0 for s in ref["opt"].values() if "exp_avg" in s
    ), "the saved Adam state is empty"
    assert {k for s in ref["opt"].values() for k in s} == {
        "exp_avg",
        "exp_avg_sq",
        "step",
    }, "unexpected Adam state keys"
    bad = [
        (n, k)
        for n, s in ref["opt"].items()
        for k in set(s) | set(opt[n])
        if k not in s or k not in opt[n] or not torch.equal(opt[n][k], s[k])
    ]
    assert not bad, f"Adam state not bitwise equal after the reshard to tp {pm.dims.tp}: {bad[:3]}"
    losses = _train(engine, pm, 3, 5, dev)
    for a, b in zip(losses, ref["losses"]):
        assert abs(a - b) <= LOSS_TOL * abs(b), (pm.dims.tp, losses, ref["losses"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["save", "load"])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    a = ap.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if a.device == "cuda":
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    dist.init_process_group("nccl" if a.device == "cuda" else "gloo")
    try:
        from primus.backends.diffusion.diffusers import components
        from primus.backends.diffusion.diffusers.distributed.mesh import (
            build_mesh,
            resolve_dims,
        )
        from primus.backends.diffusion.diffusers.distributed.state import (
            set_parallel_mesh,
        )

        components.load_all()
        pm = build_mesh(resolve_dims(world, tp=world), a.device)
        dev = f"cuda:{torch.cuda.current_device()}" if a.device == "cuda" else "cpu"
        try:
            engine = _engine(pm, "fp32", dev)
            if a.mode == "save":
                assert pm.dims.tp == 2, pm.dims
                _save(engine, pm, a.dir, dev)
            else:
                _load(engine, pm, a.dir, dev)
        finally:
            set_parallel_mesh(None)
        dist.barrier()
        if rank == 0:
            print(f"RESHARD_{a.mode.upper()}_OK tp={pm.dims.tp}", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
