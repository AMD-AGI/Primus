###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of ``test_wan22_trainer.py``: Wan 2.2 A14B low-noise expert under ``parallel.sharding: zero1`` on 2 gloo ranks.
An uninterrupted 5-step run, a 3-step run that saves, a resume of the same expert to step 5 (its steps 4-5 must be
bit-equal to the uninterrupted run's) and a resume with the other expert (must raise the expert ``ValueError``)."""

import json
import os

import torch


def _trainer(root, out, stage, steps, save_steps):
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
                    "stage": stage,
                    "boundary_ratio": 0.875,
                },
            },
            "training": {
                "steps": steps,
                "output_dir": os.path.join(root, out),
                "save_steps": save_steps,
                "seed": 7,
            },
            "data": {"source": "latents", "path": os.path.join(root, "data")},
            "optimizer": {"lr": 1e-3},
            "primus_diffusion_objective": {"timestep_scheme": "shifted", "shift": 3.0},
            "primus_diffusion_data": {"prefetch": 0, "shuffle": False},
            "primus_diffusion_parallel": {"sharding": "zero1"},
        }
    )
    t = DiffusersTrainer.__new__(DiffusersTrainer)
    t.backend_args, t.loop, t.engine = builder.finalize(), None, None
    t.setup()
    t.init()
    assert t.engine._is_zero1(), "the model must be under zero1"
    return t


def run(rank, world, port, root, out_file):
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world),
    )
    # four trainers share this process: the worker makes the group, so that no trainer's cleanup destroys it
    torch.distributed.init_process_group("gloo", rank=rank, world_size=world)
    try:
        straight = _trainer(root, "out_straight", "low_noise", 5, 0)
        straight.train()
        straight_losses = [m["loss"] for m in straight.loop.history]
        straight.cleanup()

        first = _trainer(root, "out_resume", "low_noise", 3, 3)
        first.train()
        first.cleanup()
        assert os.path.exists(os.path.join(root, "out_resume", "step_3", "trainer_state.pt"))
        torch.distributed.barrier()

        again = _trainer(root, "out_resume", "low_noise", 5, 0)
        again.train()
        resumed = [m["loss"] for m in again.loop.history]
        step = again.loop.step
        again.cleanup()
        torch.distributed.barrier()

        other = _trainer(root, "out_resume", "high_noise", 5, 0)
        msg = ""
        try:
            other.train()
        except ValueError as exc:
            msg = str(exc)
        other.cleanup()

        mine = {"straight": straight_losses, "resumed": resumed, "step": step, "other_error": msg}
        gathered = [None] * world
        torch.distributed.all_gather_object(gathered, mine)
        if rank == 0:
            with open(out_file, "w") as f:
                json.dump({"world": world, "ranks": gathered}, f)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
