###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Loader throughput of the MLPerf Flux data (CPU, read only): the ``flux_precomputed`` source of the diffusers path
and, with ``--native``, the native ``FluxPrecomputedDataset`` + ``DataLoader`` on the same directory.

    export PYTHONPATH=<repo>/tools:<repo>:$PYTHONPATH   # tools/ is not a package root by default
    python -m diffusion_parity.flux_data --path <arrow dir> --batches 100 --batch-size 32 \\
        --read-threads 8 --prefetch 4 [--native --workers 8] [--prompt-dropout 0.1 --empty <dir>]

Both variants time ``batches`` batches after ``warmup`` untimed ones and print one JSON line (samples/s, seconds). The
consumer only receives each batch (no model, no H2D copy): this measures the loader, with whatever the OS page cache
holds, so compare variants run back to back on the same files and say whether the cache was warm. One process models one
data-parallel rank; a node runs eight of them on the same CPUs.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from primus.backends.diffusion.diffusers.data.config import DataConfig
from primus.backends.diffusion.diffusers.models.flux.data import (
    FluxDataConfig,
    FluxPrecomputedSource,
)


def _timed(it, batches: int, warmup: int, batch_size: int) -> dict:
    for _ in range(warmup):
        next(it)
    t0 = time.perf_counter()
    n = 0
    for _ in range(batches):
        b = next(it)
        n += int(b["mean"].shape[0] if "mean" in b else b["t5_encodings"].shape[0])
    dt = time.perf_counter() - t0
    return {"samples": n, "seconds": round(dt, 3), "samples_per_s": round(n / dt, 1)}


def run_hf(a) -> dict:
    cfg = DataConfig(
        batch_size=a.batch_size,
        prefetch=a.prefetch,
        read_threads=a.read_threads,
        shuffle=False,
        drop_last=True,
    )
    flux = FluxDataConfig(
        sharding="contiguous",
        pin_memory=not a.no_pin,
        prompt_dropout=a.prompt_dropout,
        empty_encodings_path=a.empty,
    )
    adapter = None
    if a.adapter:  # the Flux adapter on the full-size dimensions (its normalize / pack hooks keep no state)
        from primus.backends.diffusion.diffusers.models.flux.conditioning import (
            FluxConditioningAdapter,
        )
        from primus.backends.diffusion.diffusers.models.flux.model import (
            PrimusFluxTransformer as M,
        )

        adapter = FluxConditioningAdapter(
            lambda x: M.normalize_latents(None, x), lambda x: M.pack_latents(None, x)
        )
    src = FluxPrecomputedSource(a.path, cfg, flux, split=a.split, adapter=adapter)
    try:
        return _timed(iter(src), a.batches, a.warmup, a.batch_size)
    finally:
        src.close()


def run_native(a) -> dict:
    from torch.utils.data import DataLoader, default_collate

    from primus.backends.diffusion.data.flux_precomputed import FluxPrecomputedDataset
    from primus.backends.diffusion.trainers.base import ContiguousDistributedSampler

    ds = FluxPrecomputedDataset(a.path, require_timestep=a.split == "val")
    loader = DataLoader(
        ds,
        batch_size=a.batch_size,
        sampler=ContiguousDistributedSampler(ds, num_replicas=1, rank=0),
        num_workers=a.workers,
        collate_fn=default_collate,
        pin_memory=True,
        persistent_workers=a.workers > 0,
        prefetch_factor=2 if a.workers > 0 else None,
    )
    return _timed(iter(loader), a.batches, a.warmup, a.batch_size)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--path", required=True)
    p.add_argument("--split", default="train", choices=["train", "val"])
    p.add_argument("--batches", type=int, default=100)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--read-threads", type=int, default=8)
    p.add_argument("--prefetch", type=int, default=4)
    p.add_argument("--no-pin", action="store_true")
    p.add_argument("--prompt-dropout", type=float, default=0.0)
    p.add_argument("--empty", default=None)
    p.add_argument("--adapter", action="store_true", help="run the Flux conditioning adapter on every batch")
    p.add_argument("--native", action="store_true", help="time the native DataLoader instead")
    p.add_argument("--workers", type=int, default=8, help="native DataLoader workers")
    a = p.parse_args(argv)
    out = {"variant": "native" if a.native else "hf", "batch_size": a.batch_size, "torch": torch.__version__}
    out.update(run_native(a) if a.native else run_hf(a))
    out.update(
        {"workers": a.workers} if a.native else {"read_threads": a.read_threads, "prefetch": a.prefetch}
    )
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
    os._exit(
        0
    )  # daemon reader / prefetch threads may still be mid-batch: do not let interpreter teardown race them
