###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of ``test_validation_fsdp.py``: ``DiffusersTrainer`` from a YAML-shaped config on 2 ranks (gloo on CPU) with
FSDP2, LoRA and validation sampling every step: every rank takes part in the sharded sampling, rank 0 writes."""

import os

import torch


def run(rank, world, port, root):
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
    from primus.backends.diffusion.diffusers.generate.validation import (
        ValidationSampler,
    )
    from primus.backends.diffusion.diffusers.protocols import extension_points
    from primus.backends.diffusion.diffusers.trainer import DiffusersTrainer
    from tests.unit_tests.backends.diffusion.diffusers.fixtures.tiny_models import (
        TinyWan,
    )

    registry.register_model(WanTransformer3DModel, name="tiny-wan")(TinyWan)
    builder = DiffusersArgBuilder()
    builder.update(
        {
            "model": {
                "name": "tiny-wan",
                "impl": "diffusers",
                "config": {"load_from_pretrained_path": os.path.join(root, "model")},
            },
            "training": {"steps": 2, "output_dir": os.path.join(root, "out"), "save_steps": 0},
            "data": {"source": "latents", "path": os.path.join(root, "data")},
            "optimizer": {"lr": 1e-3},
            "primus_diffusion_objective": {"timestep_scheme": "uniform"},
            "primus_diffusion_lora": {"rank": 2},
            "primus_diffusion_data": {"prefetch": 0, "shuffle": False},
            "primus_diffusion_sampler": {"shift": 3.0},
            "primus_diffusion_validation": {
                "every_n_steps": 1,
                "num_samples": 1,
                "num_steps": 2,
                "conditioning_path": os.path.join(root, "prompts.pt"),  # the same prompt on every rank
            },
        }
    )
    t = DiffusersTrainer.__new__(DiffusersTrainer)
    t.backend_args, t.loop, t.engine = builder.finalize(), None, None
    try:
        t.setup()
        t.init()
        assert t.engine._is_fsdp(), "the model must be FSDP-wrapped on 2 ranks"
        (cb,) = [c for c in extension_points.step_callbacks if isinstance(c, ValidationSampler)]
        cb.calls.clear()
        t.train()
        assert cb.calls == [1, 2], cb.calls  # every rank sampled at both steps
        out = cb.validate(t.loop, 2)[0]
        torch.save(out, os.path.join(root, f"rank{rank}.pt"))
    finally:
        t.cleanup()
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
