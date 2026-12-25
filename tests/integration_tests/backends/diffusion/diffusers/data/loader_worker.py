###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Torchrun worker: reads the real encoded dataset (read only) through the ``latents`` source, one data-parallel
slice per rank, and measures the loader against a stated step time.

usage: loader_worker.py '<json config>'   keys: data, out, step_time_s, unthrottled, throttled, batch_size, prefetch,
read_threads, evict (drop the files this rank will read from the page cache first)

Phase 1 (unthrottled): ``unthrottled`` batches back to back, each copied to the GPU. Phase 2 (throttled): ``throttled``
batches, each followed by a sleep of ``step_time_s`` standing in for the training step; the time ``next()`` blocks
is the data stall the step would see. Per-rank results go to ``<out>/loader_r<rank>.json``.
"""

import json
import os
import sys
import time

import torch
import torch.distributed as dist

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 6))
sys.path.insert(0, ROOT)


def to_gpu(batch, dev):
    n = 0
    for t in (batch["latents"], batch["conditioning"]["text_embeds"]):
        t.to(dev, non_blocking=False)
        n += t.numel() * t.element_size()
    torch.cuda.synchronize()
    return n


def main():
    cfg = json.loads(sys.argv[1])
    from primus.backends.diffusion.diffusers.data.config import DataConfig
    from primus.backends.diffusion.diffusers.data.latents import LatentsSource

    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    dev = f"cuda:{local}"
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    t0 = time.time()
    data = LatentsSource(
        cfg["data"],
        DataConfig(
            batch_size=cfg.get("batch_size", 1), seed=3, prefetch=cfg.get("prefetch", 2),
            read_threads=cfg.get("read_threads", 4),
        ),
        dp_rank=rank, dp_size=world,
    )  # fmt: skip
    index_s = time.time() - t0
    if cfg.get(
        "evict"
    ):  # a cold read: drop these files from the page cache first (read-only open, clean pages)
        plan = data.plan.epoch(0, world)
        n = 1 + cfg["unthrottled"] + cfg["throttled"]
        for pos in range(min(n, len(plan) // world)):
            fd = os.open(data.index.path(plan.batch(pos * world + rank)[0]), os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        dist.barrier()
    it = iter(data)
    to_gpu(next(it), dev)  # warm-up: first read, thread start, allocator
    dist.barrier()
    t0, nbytes, shapes = time.time(), 0, set()
    for _ in range(cfg["unthrottled"]):
        b = next(it)
        nbytes += to_gpu(b, dev)
        shapes.add(tuple(b["latents"].shape))
    free_s = time.time() - t0
    dist.barrier()
    stalls = []
    for _ in range(cfg["throttled"]):
        t1 = time.time()
        b = next(it)
        stalls.append(time.time() - t1)
        to_gpu(b, dev)
        time.sleep(cfg["step_time_s"])
    res = {
        "rank": rank, "world": world, "samples": len(data.index), "batches_per_epoch_rank": len(data),
        "index_s": index_s, "unthrottled_batches": cfg["unthrottled"], "unthrottled_s": free_s,
        "batches_per_s": cfg["unthrottled"] / free_s, "MB_per_s": nbytes / free_s / 1e6,
        "step_time_s": cfg["step_time_s"], "stall_mean_s": sum(stalls) / len(stalls), "stall_max_s": max(stalls),
        "stalls_over_1pct_of_step": sum(s > 0.01 * cfg["step_time_s"] for s in stalls), "shapes": sorted(shapes),
        "position": data.position,
    }  # fmt: skip
    with open(os.path.join(cfg["out"], f"loader_r{rank}.json"), "w") as f:
        json.dump(res, f)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
