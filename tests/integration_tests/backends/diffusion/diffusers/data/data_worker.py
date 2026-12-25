###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Torchrun worker: tiny Wan under FSDP2 through the real loop, fed by the registered ``latents`` source (built
through ``build_data_source`` with the options and the dp slice, as the trainer does).

usage: data_worker.py '<json config>'   keys: out, log, data (dataset dir), steps, save_steps, kill_rank, kill_step
(SIGKILL after that step, once), marker, async.

Every step appends ``{"step", "loss", "prompts"}`` to ``<log>.r<rank>`` (the rank's own micro-batch).
"""

import json
import os
import signal
import sys

import torch
import torch.distributed as dist

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 6))
sys.path.insert(0, ROOT)

from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)


class _Adapter:
    def adapt(self, raw):
        return raw["latents"].float(), {"encoder_hidden_states": raw["text_embeds"].float()}


class _ModelStub:
    def conditioning_adapter(self):
        return _Adapter()


def main():
    cfg = json.loads(sys.argv[1])
    from primus.backends.diffusion.diffusers import components, options
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        build_mesh,
        resolve_dims,
    )
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )
    from primus.backends.diffusion.diffusers.protocols import (
        BaseStepCallback,
        extension_points,
    )
    from primus.backends.diffusion.diffusers.trainer import TrainerLoop
    from primus.backends.diffusion.diffusers.trainer.data_source import (
        build_data_source,
    )

    components.load_all()
    options.load(
        {
            "primus_diffusion_data": {"batch_size": 2, "seed": 11, "prefetch": 2, "read_threads": 2},
            "primus_diffusion_attention": {"backend": "sdpa"},
            "primus_diffusion_resilience": {"async_checkpoint": bool(cfg.get("async"))},
            "primus_diffusion_metrics": {"peak_tflops": 2500.0},
        }
    )
    options.validate()
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    pm = build_mesh(resolve_dims(dist.get_world_size()), "cuda")
    set_parallel_mesh(pm)
    torch.manual_seed(0)
    engine = DiffusersEngine(tm.TinyWan(**tm.WAN_CONFIG), EngineConfig(lr=3e-3, device=f"cuda:{local}"))
    engine.initialize()
    data = build_data_source(
        "latents",
        model=_ModelStub(),
        config={"path": cfg["data"], "dp_rank": pm.dp_rank, "dp_size": pm.dp_size},
    )
    marker = os.path.join(cfg["out"], "injected")

    class Probe(BaseStepCallback):
        def on_step_end(self, trainer, step, metrics):
            with open(f"{cfg['log']}.r{rank}", "a") as f:
                prompts = trainer.step_batches[0]["prompts"]
                f.write(json.dumps({"step": step, "loss": metrics["loss"], "prompts": prompts}) + "\n")
            if (
                rank == cfg.get("kill_rank", -1)
                and step == cfg.get("kill_step", -2)
                and not os.path.exists(marker)
            ):
                open(marker, "w").close()
                os.kill(os.getpid(), signal.SIGKILL)

    extension_points.add_step_callback(Probe())
    loop = TrainerLoop(
        engine, FlowMatchingObjective(), data, steps=cfg["steps"], save_steps=cfg.get("save_steps", 0),
        output_dir=cfg["out"], seed=7 + pm.dp_rank,
    )  # fmt: skip
    loop.run(resume=True)
    if rank == 0:
        print(
            f"DATA_WORKER_DONE dp_size={pm.dp_size} epoch={data.epoch} position={data.position}", flush=True
        )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
