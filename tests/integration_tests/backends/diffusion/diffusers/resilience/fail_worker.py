###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Torchrun worker for the failure-injection tests: trains the tiny Wan under FSDP2 through the real loop with
the registered resilience callbacks, and injects a fault from a config.

usage: fail_worker.py '<json config>'   keys: out, log, marker, steps, save_steps, async, big, kill_rank,
kill_step (SIGKILL after that step), kill_in_save_step (SIGKILL right after that step's async save was
issued), hang_rank, hang_step (stall at the start of that step), hang_timeout (watchdog seconds),
collective_timeout (process-group timeout seconds), bench_saves.

Every rank trains on its own deterministic samples (a function of the batch index and the dp rank) with the
loop's seeded generator, so a resumed run reproduces the uninterrupted loss trajectory.
"""

import json
import os
import signal
import sys
import time

import torch
import torch.distributed as dist

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 6))
sys.path.insert(0, ROOT)

from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)


def main():
    cfg = json.loads(sys.argv[1])
    from primus.backends.diffusion.diffusers import components, options, registry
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
    from primus.backends.diffusion.diffusers.resilience import config as rconfig
    from primus.backends.diffusion.diffusers.trainer import CallableSource, TrainerLoop

    components.load_all()
    res = {
        "async_checkpoint": bool(cfg.get("async")),
        "heartbeat_interval_s": 1,
        "hang_timeout_s": cfg.get("hang_timeout", 0),
        "straggler_interval": 2,
    }
    if cfg.get("spike_index") is not None:
        res.update(spike_factor=4, spike_action="rollback", spike_min_steps=3)
    if cfg.get("collective_timeout"):
        res["collective_timeout_s"] = cfg["collective_timeout"]
    options.load(
        {
            "primus_diffusion_resilience": res,
            "primus_diffusion_attention": {"backend": "sdpa"},
            "primus_diffusion_metrics": {"peak_tflops": 2500.0},
        }
    )
    options.validate()
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    timeout = rconfig.collective_timeout()
    dist.init_process_group("nccl", **({"timeout": timeout} if timeout else {}))
    rank, world = dist.get_rank(), dist.get_world_size()
    pm = build_mesh(resolve_dims(world), "cuda")
    set_parallel_mesh(pm)
    try:
        registry.register_model(tm.WanTransformer3DModel, name="tiny-wan-fail")(tm.TinyWan)
    except Exception:  # noqa: BLE001 - already registered
        pass
    wan = dict(tm.WAN_CONFIG)
    if cfg.get("big"):  # ~130M parameters: a checkpoint of ~1.5 GB with the AdamW state
        wan.update(num_attention_heads=16, attention_head_dim=64, ffn_dim=4096, num_layers=8, text_dim=256)
    torch.manual_seed(0)
    model = tm.TinyWan(**wan)
    engine = DiffusersEngine(model, EngineConfig(lr=3e-3, device=f"cuda:{local}"))
    engine.initialize()
    text_dim = wan["text_dim"]

    def make(i):
        g = torch.Generator().manual_seed(1000 + i * pm.dp_size + pm.dp_rank)
        scale = 1e3 if i == cfg.get("spike_index") else 1.0  # a deterministic bad batch
        return {
            "latents": scale * torch.randn(1, 4, 2, 4, 4, generator=g),
            "conditioning": {"encoder_hidden_states": torch.randn(1, 5, text_dim, generator=g)},
        }

    marker = cfg.get("marker", os.path.join(cfg["out"], "injected"))

    class Inject(BaseStepCallback):
        def _first(self):
            if os.path.exists(marker):
                return False
            try:
                fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                return False
            os.write(fd, str(time.time()).encode())
            os.close(fd)
            return True

        def on_step_begin(self, trainer, step):
            if rank == cfg.get("hang_rank", -1) and step == cfg.get("hang_step", -2) and self._first():
                time.sleep(1e6)  # a stalled rank: its peers block in the next collective

        def on_step_end(self, trainer, step, metrics):
            if rank == cfg.get("kill_rank", -1) and step == cfg.get("kill_step", -2) and self._first():
                os.kill(os.getpid(), signal.SIGKILL)

        def on_checkpoint(self, trainer, step, path):
            if (
                rank == cfg.get("kill_rank", -1)
                and step == cfg.get("kill_in_save_step", -2)
                and self._first()
            ):
                os.kill(os.getpid(), signal.SIGKILL)

    extension_points.add_step_callback(Inject())

    saves = []

    class Bench(BaseStepCallback):
        def on_checkpoint(self, trainer, step, path):
            saves.append(trainer.engine.checkpoint_stats)  # the dict gains total_s when the save completes

    extension_points.add_step_callback(Bench())

    def log(step, m):
        if rank == 0:
            with open(cfg["log"], "a") as f:
                f.write(
                    json.dumps(
                        {"step": step, "loss": m["loss"], "mfu": m.get("mfu"), "skipped": m.get("skipped", 0)}
                    )
                    + "\n"
                )

    loop = TrainerLoop(
        engine,
        FlowMatchingObjective(),
        CallableSource(make),
        steps=cfg["steps"],
        save_steps=cfg.get("save_steps", 0),
        output_dir=cfg["out"],
        seed=7 + pm.dp_rank,
        log=log,
    )
    loop.run(resume=True)
    if rank == 0:
        with open(os.path.join(cfg["out"], "saves.json"), "w") as f:
            json.dump(saves, f)
        print(f"FAIL_WORKER_DONE rollbacks={loop.rollbacks}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
