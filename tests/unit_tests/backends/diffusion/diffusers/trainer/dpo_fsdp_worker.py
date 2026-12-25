###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of ``test_dpo_fsdp.py``: ``DiffusersTrainer`` end to end from a YAML-shaped config on 2 ranks (gloo on CPU,
NCCL when GPUs are visible): DPO + LoRA (adapter-off reference) + FSDP2 over the real ``preference_pairs`` source."""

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
    from diffusers import WanTransformer3DModel

    from primus.backends.diffusion.diffusers import registry
    from primus.backends.diffusion.diffusers.args import DiffusersArgBuilder
    from primus.backends.diffusion.diffusers.trainer import DiffusersTrainer
    from tests.unit_tests.backends.diffusion.diffusers.fixtures.tiny_models import (
        TinyWan,
    )

    registry.register_model(WanTransformer3DModel, name="tiny-wan")(TinyWan)
    builder = DiffusersArgBuilder()
    builder.update(
        {
            "stage": "posttrain",
            "model": {
                "name": "tiny-wan",
                "impl": "diffusers",
                "config": {"load_from_pretrained_path": os.path.join(root, "model")},
            },
            "training": {"steps": 2, "output_dir": os.path.join(root, "out"), "save_steps": 0},
            "data": {
                "source": "preference_pairs",
                "path": os.path.join(root, "chosen"),
                "rejected_path": os.path.join(root, "rejected"),
            },
            "optimizer": {"lr": 1e-3},
            "primus_diffusion_objective": {"name": "dpo", "timestep_scheme": "uniform"},
            "primus_diffusion_lora": {"rank": 2},
            "primus_diffusion_data": {"prefetch": 0, "shuffle": False},
        }
    )
    t = DiffusersTrainer.__new__(DiffusersTrainer)
    t.backend_args, t.loop, t.engine = builder.finalize(), None, None
    try:
        t.setup()
        t.init()
        assert t.engine._is_fsdp(), "the model must be FSDP-wrapped on 2 ranks"
        t.train()
        hist = t.loop.history
        assert len(hist) == 2 and all("reward_margin" in m for m in hist)
        if rank == 0:
            with open(out_file, "w") as f:
                json.dump(
                    {"world": world, "cuda": torch.cuda.is_available(), "loss": [m["loss"] for m in hist]}, f
                )
    finally:
        t.cleanup()
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
