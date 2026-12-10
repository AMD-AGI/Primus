###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""gloo worker of test_ep_moe_metrics.py: ``reduce_step_stats`` over a group, 4 ranks (dp2 x cp2 as the 2x2 grid ranks r = 2*d + c)."""

import os
import socket
import tempfile

import torch
import torch.distributed as dist

from primus.backends.diffusion.diffusers.distributed import ep_token_choice as tc

E = 4
WORLD = 4


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _rank_loads(rank):
    # rank r routes (r + 1) tokens to expert 0, 2 to expert 1, nothing to expert 2, r to expert 3: distinct per rank
    return torch.tensor([rank + 1, 2, 0, rank], dtype=torch.int64)


def run(rank, port, mode, result_dir):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    try:
        cfg = tc.TokenChoiceConfig(num_experts=E, top_k=1, aux_loss_coeff=0.1)
        gate = tc.TokenChoiceGate(4, cfg)
        gate._cumulative_load = _rank_loads(rank)
        gate._aux_sum, gate._aux_n = torch.tensor(float(rank + 1)), 1
        world = dist.group.WORLD
        even, odd = dist.new_group([0, 2]), dist.new_group(
            [1, 3]
        )  # every rank creates every group, in the same order
        group = (
            (even if rank % 2 == 0 else odd) if mode == "wrong_group" else world
        )  # the mutant: the dp ranks of one cp coordinate
        loads, aux = tc.reduce_step_stats([gate], group)
        torch.save({"loads": loads, "aux": aux}, os.path.join(result_dir, f"r{rank}.pt"))
    finally:
        dist.destroy_process_group()


def spawn(mode):
    import torch.multiprocessing as mp

    with tempfile.TemporaryDirectory() as d:
        mp.spawn(run, args=(_free_port(), mode, d), nprocs=WORLD, join=True)
        return [torch.load(os.path.join(d, f"r{r}.pt")) for r in range(WORLD)]
