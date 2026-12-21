###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of ``test_wan22_trainer.py``: the Wan 2.2 A14B low-noise expert through ``DiffusersTrainer`` on 2 ranks (gloo on
CPU, NCCL when GPUs are visible), FSDP2 over the real ``latents`` source. Each rank records the model timesteps it ran;
all ranks must agree on the expert and the window, and every draw must lie inside the window."""

import json
import os

import torch


def run(rank, world, port, root, out_file):
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world),
    )
    from primus.backends.diffusion.diffusers.args import DiffusersArgBuilder
    from primus.backends.diffusion.diffusers.trainer import DiffusersTrainer

    builder = DiffusersArgBuilder()
    builder.update(
        {
            "model": {
                "name": "wan2_2_a14b",
                "impl": "diffusers",
                "config": {
                    "load_from_pretrained_path": os.path.join(root, "model"),
                    "stage": "low_noise",
                    "boundary_ratio": 0.875,
                },
            },
            "training": {"steps": 3, "output_dir": os.path.join(root, "out"), "save_steps": 0, "seed": 7},
            "data": {"source": "latents", "path": os.path.join(root, "data")},
            "optimizer": {"lr": 1e-3},
            "primus_diffusion_objective": {"timestep_scheme": "shifted", "shift": 3.0},
            "primus_diffusion_data": {"prefetch": 0, "shuffle": False},
        }
    )
    t = DiffusersTrainer.__new__(DiffusersTrainer)
    t.backend_args, t.loop, t.engine = builder.finalize(), None, None
    try:
        t.setup()
        t.init()
        assert t.engine._is_fsdp(), "the model must be FSDP-wrapped on 2 ranks"
        base = t.engine._base_model()
        seen = []
        real = type(base).predict

        def spy(self, latents, timestep, conditioning, guidance=None):
            seen.append(timestep.detach().float().cpu())
            return real(self, latents, timestep, conditioning, guidance)

        type(base).predict = spy
        try:
            t.train()
        finally:
            type(base).predict = real
        sigmas = torch.cat(seen)
        mine = {
            "stage": base.stage,
            "window": list(base.sigma_window()),
            "sampler": [t.profile.sampler.sigma_min, t.profile.sampler.sigma_max, t.profile.sampler.truncate],
            "n": int(sigmas.numel()),
            "min": float(sigmas.min()),
            "max": float(sigmas.max()),
            "loss": [m["loss"] for m in t.loop.history],
        }
        gathered = [None] * world
        torch.distributed.all_gather_object(gathered, mine)
        if rank == 0:
            with open(out_file, "w") as f:
                json.dump({"world": world, "cuda": torch.cuda.is_available(), "ranks": gathered}, f)
    finally:
        t.cleanup()
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
