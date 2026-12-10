###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of ``test_cp_fsdp.py``: FSDP2 x context parallelism on gloo CPU ranks with the real ``apply_fsdp``.

``world = dp * cp`` ranks, ``dp_shard = dp``. Every DP rank reads its own batch; the reference is one process running every
DP rank's batch on the full (no-CP) model and averaging the loss over DP. The sharded CP model must reproduce its gradients
(summed over CP shards, averaged over DP ranks: ``apply_fsdp``'s divide factor and reduce group) and, after one SGD step,
its parameters. gloo has no ``PREMUL_SUM``, so every FSDP unit forces plain-sum reductions (``set_force_sum_reduction_for_comms``,
test-only; the custom divide factor is still applied). This file holds no tests."""

import copy
import os
from datetime import timedelta

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.attention import (
    cp_equivalence_worker as base,
)

LR = 0.1


def _loss(model, latents, t, cond):
    return model.predict(latents, t, cond).square().mean()


def run(rank, world, port, out_dir, kind, dp, cp):
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    torch.set_num_threads(1)
    torch.accelerator.device_count = lambda: 1  # diffusers 0.43 divides by it on a CPU-only host
    dist.init_process_group("gloo", rank=rank, world_size=world, timeout=timedelta(seconds=120))
    try:
        from torch.distributed.fsdp import FSDPModule

        from primus.backends.diffusion.diffusers.attention import cp as cpmod
        from primus.backends.diffusion.diffusers.distributed.fsdp import apply_fsdp
        from primus.backends.diffusion.diffusers.distributed.mesh import (
            build_mesh,
            resolve_dims,
        )
        from primus.backends.diffusion.diffusers.distributed.state import (
            set_parallel_mesh,
        )

        pm = build_mesh(resolve_dims(world, cp=cp), "cpu")
        set_parallel_mesh(pm)
        assert pm.dims.dp_shard == dp and pm.dp_size == dp and pm.dims.cp == cp
        model, _, _, _ = base.build(kind)
        model.set_attention_backend("native")
        ref = copy.deepcopy(model)
        batches = [base.build(kind, data_seed=d)[1:] for d in range(dp)]

        # reference: every DP rank's batch through the full model, loss averaged over DP
        ref_loss = 0.0
        for latents, t, cond in batches:
            loss = _loss(ref, latents, t, cond) / dp
            loss.backward()
            ref_loss += float(loss.detach())
        ref_grads = {n: p.grad.detach().clone() for n, p in ref.named_parameters() if p.grad is not None}
        torch.optim.SGD(ref.parameters(), lr=LR).step()

        # CP first (hook order 260), FSDP second (400), as the build hooks do
        cpmod.enable_context_parallel(model, cp, 1)
        apply_fsdp(model, pm, reshard_after_forward=False)
        for module in model.modules():
            if isinstance(module, FSDPModule):
                module.set_force_sum_reduction_for_comms(
                    True
                )  # gloo cannot PREMUL_SUM a custom divide factor
        latents, t, cond = batches[pm.dp_rank]
        loss = _loss(model, latents, t, cond)
        loss.backward()
        grads = {n: p.grad.full_tensor().clone() for n, p in model.named_parameters() if p.grad is not None}
        torch.optim.SGD(model.parameters(), lr=LR).step()
        params = {n: p.full_tensor().clone() for n, p in model.named_parameters()}
        torch.save(
            {
                "dp_rank": pm.dp_rank,
                "loss": float(loss.detach()),
                "ref_loss": ref_loss,
                "ref_grads": ref_grads,
                "grads": grads,
                "ref_params": {n: p.detach().clone() for n, p in ref.named_parameters()},
                "params": params,
                "degree": cpmod.active_cp_degree(model),
            },
            os.path.join(out_dir, f"fsdp_{kind}_{dp}x{cp}_{rank}.pt"),
        )
        set_parallel_mesh(None)
    finally:
        dist.destroy_process_group()
