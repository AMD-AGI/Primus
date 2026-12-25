###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""CP worker, run under torchrun by test_turbo_gpu.py. Writes a JSON result on rank 0.

Compares a tiny Wan (4 heads) forward and input-gradient/weight-gradient under Ulysses CP of size
WORLD_SIZE against the same model on one device, on the Primus-Turbo kernels (or SDPA when ``BACKEND=sdpa``).
"""

import json
import os
import sys

import torch
import torch.distributed as dist

from primus.backends.diffusion.diffusers.attention import cp
from primus.backends.diffusion.diffusers.attention import diffusers_backend as db
from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm


def main():
    out_path, backend = sys.argv[1], os.environ.get("BACKEND", "flash")
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    cp_degree = int(os.environ.get("CP_DEGREE", world))  # world > cp_degree is DP x CP
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    dev = torch.device("cuda")
    cfg = dict(tm.WAN_CONFIG, num_attention_heads=4)
    torch.manual_seed(0)
    model = tm.TinyWan(**cfg).to(dev, torch.bfloat16)
    g = torch.Generator().manual_seed(1)
    x = torch.randn(1, 4, 4, 8, 8, generator=g).to(dev, torch.bfloat16)
    t = torch.tensor([0.5]).to(dev)
    cond = {
        "encoder_hidden_states": torch.randn(1, 8, tm.WAN_CONFIG["text_dim"], generator=g).to(
            dev, torch.bfloat16
        )
    }

    if backend != "sdpa":
        assert db.install_turbo_attention(backend, deterministic=True, configured_backend="flash")
        model.set_attention_backend("flash")
    else:
        model.set_attention_backend("native")

    def run(m):
        xi = x.clone().requires_grad_(True)
        m.zero_grad(set_to_none=True)
        y = m.predict(xi, t, cond)
        loss = y.float().pow(2).mean()
        loss.backward()
        return y.detach().float(), loss.item(), xi.grad.float(), m.blocks[0].attn1.to_q.weight.grad.float()

    ref = run(model)  # every rank computes the 1-device reference redundantly, before CP is enabled
    pm = None
    if cp_degree > 1:
        if world > cp_degree:
            # DP x CP: the CP groups are axes of the trainer's main mesh, which must exist before the hook (the hook
            # refuses a world larger than the CP group without it)
            from primus.backends.diffusion.diffusers.distributed.mesh import (
                build_mesh,
                resolve_dims,
            )
            from primus.backends.diffusion.diffusers.distributed.state import (
                set_parallel_mesh,
            )

            pm = build_mesh(resolve_dims(world, cp=cp_degree), "cuda")
            set_parallel_mesh(pm)
        cp.enable_context_parallel(model, ulysses_degree=cp_degree)
    y, loss, gx, gw = run(model)
    loss_cp = float(cp.cp_mean(torch.tensor(loss, device=dev)))
    # Parameters and the input are replicated while the blocks see only the local sequence shard, so the
    # gradients each rank holds are partial sums over its shard: DP-style all-reduce(sum) recovers the full
    # gradient (the trainer does this when it wraps CP).
    # (the sum is over the CP group only; DP replicas hold identical data here, so use the CP subgroup)
    cp_group = pm.cp_group if pm is not None else None
    gw_sum, gx_sum = gw.clone(), gx.clone()
    dist.all_reduce(gw_sum, group=cp_group)
    dist.all_reduce(gx_sum, group=cp_group)
    res = {
        "world": world,
        "cp": cp_degree,
        "backend": backend,
        "out_max_abs": (y - ref[0]).abs().max().item(),
        "out_ref_absmean": ref[0].abs().mean().item(),
        "loss_ref": ref[1],
        "loss_cp": loss_cp,
        "gx_max_abs": (gx_sum - ref[2]).abs().max().item(),
        "gx_ref_absmean": ref[2].abs().mean().item(),
        "gw_sum_max_abs": (gw_sum - ref[3]).abs().max().item(),
        "gw_local_max_abs": (gw - ref[3]).abs().max().item(),
        "gw_ref_absmean": ref[3].abs().mean().item(),
    }
    if rank == 0:
        json.dump(res, open(out_path, "w"))
    if pm is not None:
        from primus.backends.diffusion.diffusers.distributed.state import (
            set_parallel_mesh,
        )

        set_parallel_mesh(None)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
