###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Rank processes that are kept from one test to the next: starting them (imports, first CUDA calls) takes longer
than most multi-GPU tests here."""

import queue
import traceback

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp


def _serve(rank, fn, init_file, tasks, results):
    while (args := tasks.get()) is not None:
        try:
            fn(rank, init_file, *args)
            results.put((rank, None))
        except Exception:
            results.put((rank, traceback.format_exc()))
    if dist.is_initialized():
        dist.destroy_process_group()


class Ranks:
    """``nprocs`` processes that run ``fn(rank, init_file, *args)`` once per :meth:`run`."""

    def __init__(self, fn, nprocs: int, init_file: str):
        ctx = mp.get_context("spawn")
        self.results = ctx.Queue()
        self.tasks = [ctx.Queue() for _ in range(nprocs)]
        self.procs = [
            ctx.Process(target=_serve, args=(rank, fn, init_file, tasks, self.results), daemon=True)
            for rank, tasks in enumerate(self.tasks)
        ]
        for proc in self.procs:
            proc.start()

    def run(self, *args):
        for tasks in self.tasks:
            tasks.put(args)
        waiting = set(range(len(self.procs)))
        while waiting:
            try:
                rank, error = self.results.get(timeout=1)
            except queue.Empty:
                for rank in waiting:
                    if not self.procs[rank].is_alive():
                        pytest.fail(f"rank {rank} exited with {self.procs[rank].exitcode}", pytrace=False)
                continue
            if error is not None:
                # the other ranks may be waiting for this one
                pytest.fail(f"rank {rank}:\n{error}", pytrace=False)
            waiting.remove(rank)

    def close(self):
        for tasks in self.tasks:
            tasks.put(None)
        for proc in self.procs:
            proc.join(timeout=60)
        self.kill()

    def kill(self):
        for proc in self.procs:
            proc.kill()
            proc.join()
