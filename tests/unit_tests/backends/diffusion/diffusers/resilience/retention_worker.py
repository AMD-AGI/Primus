###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of the multi-rank retention tests: FSDP2 engine, async saves, keep_last_n, a crash, a resume, the dtype export.

Runs under ``mp.spawn`` on gloo/CPU (``test_retention_dist.py``) or under torchrun on NCCL/GPUs (``main``).
"""

import os

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm
from tests.unit_tests.backends.diffusion.diffusers.resilience.helpers import (
    build_loop,
    make_batch,
    sharded_ext,
)

CRASH_AT = 4  # micro-batch index at which the "crash" run raises (after the saves of steps 1..4 were started)


class Boom(Exception):
    pass


def _steps(out):
    return sorted(
        (n for n in os.listdir(out) if n.startswith("step_") and "." not in n), key=lambda n: int(n[5:])
    )


def run(rank, world, port, out, mode, steps, device="cpu"):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    if device == "cuda":
        torch.cuda.set_device(rank)
    dist.init_process_group("nccl" if device == "cuda" else "gloo", rank=rank, world_size=world)
    try:
        _run(rank, world, out, mode, steps, device)
    finally:
        dist.destroy_process_group()


def _run(rank, world, out, mode, steps, device):
    from primus.backends.diffusion.diffusers import components, options
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        build_mesh,
        resolve_dims,
    )
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig
    from primus.backends.diffusion.diffusers.resilience.checkpoint import (
        AsyncCheckpointCallback,
    )

    components.load_all()
    options.load({"primus_diffusion_attention": {"backend": "sdpa"}})
    pm = build_mesh(resolve_dims(world), device)
    set_parallel_mesh(pm)
    try:
        torch.manual_seed(0)
        engine = DiffusersEngine(
            tm.tiny_wan(0), EngineConfig(lr=3e-3, device=device), extension_points=sharded_ext()
        )
        engine.initialize()
        assert (
            world == 1 or engine._is_fsdp()
        ), "the engine must shard the model for these tests to mean anything"
        engine.async_checkpoint = True
        ext = engine.extension_points
        ext.add_step_callback(AsyncCheckpointCallback(True, log=lambda m: None))

        def make(i):
            return make_batch(i * world + rank)

        if mode == "dtype":
            engine.save_pretrained(os.path.join(out, "bf16"), dtype=torch.bfloat16)
            engine.save_pretrained(os.path.join(out, "fp32"))
            dist.barrier()
            if rank == 0:
                for sub, want in (("bf16", "BF16"), ("fp32", "F32")):
                    got = _dtypes(os.path.join(out, sub))
                    assert got == {want}, (sub, got)
            dist.barrier()
            return
        if mode == "retain":  # several async saves, keep_last_n=1: older ones go while the next is written
            loop = build_loop(steps, out=out, save_steps=1, ext=ext, engine=engine, make=make, keep_last_n=1)
            loop.run(resume=False)
            dist.barrier()
            assert _steps(out) == [f"step_{steps}"], _steps(out)
            assert os.path.exists(os.path.join(out, f"step_{steps}", "COMPLETE"))
        elif mode == "crash":

            def boom(i):
                if i == CRASH_AT:
                    raise Boom
                return make(i)

            loop = build_loop(steps, out=out, save_steps=1, ext=ext, engine=engine, make=boom, keep_last_n=1)
            try:
                loop.run(resume=False)
                raise AssertionError("the run should have crashed")
            except Boom:
                pass
            # the loop does not wait for a pending save on an error; finish it, then make the newest one look
            # like a save that never completed (what a kill during the write leaves behind)
            engine.wait_for_checkpoint()
            dist.barrier()
            if rank == 0:
                os.remove(os.path.join(out, _steps(out)[-1], "COMPLETE"))
            dist.barrier()
        elif mode == "resume":
            loop = build_loop(steps, out=out, save_steps=1, ext=ext, engine=engine, make=make, keep_last_n=1)
            loop.run(resume=True)
            dist.barrier()
            assert loop.step == steps
            assert _steps(out) == [f"step_{steps}"], _steps(out)
        else:
            raise ValueError(mode)
    finally:
        set_parallel_mesh(None)


def _dtypes(path):
    from safetensors import safe_open

    found = set()
    for f in os.listdir(path):
        if f.endswith(".safetensors"):
            with safe_open(os.path.join(path, f), "pt") as sf:
                found |= {sf.get_slice(k).get_dtype() for k in sf.keys()}
    return found


def main():
    """torchrun entry: ``retention_worker.py <mode> <steps> <dir>`` on NCCL; one process per GPU."""
    import sys

    mode, steps, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    os.makedirs(out, exist_ok=True)
    run(rank, world, int(os.environ.get("MASTER_PORT", "29533")), out, mode, steps, device="cuda")
    if rank == 0:
        print("RETENTION_WORKER_OK", mode, flush=True)


if __name__ == "__main__":
    main()
