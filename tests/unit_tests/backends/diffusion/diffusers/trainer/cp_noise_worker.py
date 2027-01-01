###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of ``test_cp_noise.py``: the Wan 2.2 A14B low-noise expert through ``DiffusersTrainer`` on 4 gloo CPU ranks with
``parallelism.sp_size: 2`` (dp_shard 2 x cp 2, FSDP2), 3 real steps; with ``tp=2`` it is 8 ranks (dp_shard 2 x cp 2 x tp 2, zero3). Each rank hashes what its model saw per step: the timestep
and the noised latents (the noise enters ``noisy_latents``); the parent checks CP ranks agree and DP ranks differ."""

import hashlib
import json
import os

import torch


def _h(*tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def run(rank, world, port, root, out_file, tp=1):
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world),
    )
    torch.accelerator.device_count = lambda: 1  # diffusers 0.43 divides by it on a CPU-only host
    from torch.distributed.fsdp import FSDPModule

    # gloo has no PREMUL_SUM, which apply_fsdp's CP divide factor needs: force plain-sum reductions (test-only)
    divide = FSDPModule.set_gradient_divide_factor

    def divide_and_force_sum(self, factor):
        divide(self, factor)
        self.set_force_sum_reduction_for_comms(True)

    FSDPModule.set_gradient_divide_factor = divide_and_force_sum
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
            "parallelism": {"sp_size": 2, **({"tp_size": tp} if tp > 1 else {})},
            **({"primus_diffusion_parallel": {"sharding": "zero3"}} if tp > 1 else {}),
            "primus_diffusion_attention": (
                {"backend": "flash", "deterministic": True} if tp > 1 else {"backend": "sdpa"}
            ),
        }
    )
    # Turbo cannot import on CPU; the refusal only needs the options, so stub the hook (CPU attention stays sdpa)
    from primus.backends.diffusion.diffusers.attention import turbo as _turbo

    _turbo.AttentionBuildHook.apply = lambda self, model, config: model
    t = DiffusersTrainer.__new__(DiffusersTrainer)
    t.backend_args, t.loop, t.engine = builder.finalize(), None, None
    try:
        t.setup()
        t.init()
        assert t.engine._is_fsdp(), "the model must be FSDP-wrapped"
        base = t.engine._base_model()
        seen = []
        real = type(base).predict

        def spy(self, latents, timestep, conditioning, guidance=None):
            seen.append(_h(timestep, latents))
            return real(self, latents, timestep, conditioning, guidance)

        type(base).predict = spy
        try:
            t.train()
        finally:
            type(base).predict = real
        mine = {
            "dp_rank": t.pmesh.dp_rank,
            "cp": t.pmesh.dims.cp,
            "tp": t.pmesh.dims.tp,
            "seed": t.loop._seed,
            "hashes": seen,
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
