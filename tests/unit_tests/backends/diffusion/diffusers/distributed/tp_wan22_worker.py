###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of ``test_tp_wan22.py``: Wan 2.2 A14B low-noise expert under ``parallelism.tp_size: 2`` (FSDP2 x TP, 2 gloo
ranks, data-parallel size 1) through ``DiffusersTrainer``. An uninterrupted 5-step run, a 3-step run that saves, a resume of the same expert to step 5 (its steps 4-5 must be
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
            "parallelism": {"tp_size": 2},
            "primus_diffusion_parallel": {"sharding": "zero3"},
            # deterministic is optional under TP; Turbo cannot import on CPU
            "primus_diffusion_attention": {"backend": "flash", "deterministic": True},
        }
    )
    # Turbo cannot import on CPU; the refusal only needs the options, so stub the hook (CPU attention stays sdpa)
    from primus.backends.diffusion.diffusers.attention import turbo as _turbo

    _turbo.AttentionBuildHook.apply = lambda self, model, config: model
    t = DiffusersTrainer.__new__(DiffusersTrainer)
    t.backend_args, t.loop, t.engine = builder.finalize(), None, None
    t.setup()
    t.init()
    from torch.distributed.tensor import DTensor

    assert t.engine._is_fsdp(), "the model must be under FSDP2"
    names = [
        n for n, p in t.engine.module.named_parameters() if isinstance(p, DTensor) and p.device_mesh.ndim == 2
    ]
    assert any("ffn.net.0.proj.weight" in n for n in names), "the FFN must be sharded over (dp_shard_cp, tp)"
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
