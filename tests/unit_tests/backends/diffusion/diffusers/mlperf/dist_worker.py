###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker for test_mlperf_eval_dist.py: the all-reduced validation mean over two gloo ranks (CPU)."""

import os
import types

import torch
import torch.distributed as dist

from primus.backends.diffusion.diffusers.mlperf import evaluation

N, BS = 64, 6


class Source:
    """This rank's contiguous half of N samples (sample i has mean value i), batches of BS (the last one short)."""

    def __init__(self, rank, world, n=N):
        per = n // world
        self.ids = list(range(rank * per, (rank + 1) * per))

    def rewind(self):
        pass

    def close(self):
        pass

    def __iter__(self):
        for i in range(0, len(self.ids), BS):
            ids = self.ids[i : i + BS]
            yield {"mean": torch.tensor(ids, dtype=torch.float32).view(-1, 1, 1, 1)}


class Engine:
    def __init__(self, group):
        self.config = types.SimpleNamespace(device="cpu")
        self._group = group
        self.model = object()

    def get_data_parallel_group(self):
        return self._group

    def infer_batch(self, batch, loss_fn, reduce_loss=True):
        loss_fn(types.SimpleNamespace(model=self.model), batch)


class Objective:
    def compute_loss(self, model, batch, generator=None):
        return types.SimpleNamespace(loss=batch["mean"].mean(), metrics={})


def run(rank, world, port, out, case):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        eng = Engine(dist.group.WORLD)
        if case == "mean":
            got = evaluation.evaluate(eng, Objective(), Source(rank, world), expected_samples=N)
            res = ("ok", got)
        elif case == "wrong_count":
            try:
                evaluation.evaluate(eng, Objective(), Source(rank, world), expected_samples=N - 1)
                res = ("no error", None)
            except RuntimeError as exc:
                res = ("raised", str(exc))
        torch.save(res, os.path.join(out, f"{case}_{rank}.pt"))
    finally:
        dist.destroy_process_group()
