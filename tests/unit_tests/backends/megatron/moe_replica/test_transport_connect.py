###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""connect_across_nodes on 4 CPU processes (gloo): an EP group on two (pretended) nodes connects every pair once,
one on a single node does nothing; nodes by host name or LOCAL_WORLD_SIZE."""

import os

import torch.distributed as dist
import torch.multiprocessing as mp

from primus.backends.megatron.core.transformer.moe.replica import transport

WORLD = 4


def _worker(rank: int, init_file: str, nodes: int, out, local=None):
    os.environ.pop("LOCAL_WORLD_SIZE", None)
    if local:
        os.environ["LOCAL_WORLD_SIZE"] = str(local)
    transport.socket.gethostname = lambda: f"node{rank * nodes // WORLD}"
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD)
    try:
        group = dist.new_group(list(range(WORLD)), backend="gloo")
        first = transport.connect_across_nodes(group)
        again = transport.connect_across_nodes(group)
        out.put((rank, first, again))
    finally:
        dist.destroy_process_group()


def _run(tmp_path, nodes, local=None):
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    procs = [
        ctx.Process(target=_worker, args=(r, str(tmp_path / "pg_init"), nodes, out, local))
        for r in range(WORLD)
    ]
    for p in procs:
        p.start()
    try:
        got = sorted(out.get(timeout=120) for _ in range(WORLD))
    finally:
        for p in procs:
            p.join(timeout=60)
            if p.is_alive():
                p.kill()
    assert [p.exitcode for p in procs] == [0] * WORLD
    return got


def test_connect_two_nodes(tmp_path):
    assert _run(tmp_path, 2) == [(r, True, False) for r in range(WORLD)]


def test_connect_one_node(tmp_path):
    assert _run(tmp_path, 1) == [(r, False, False) for r in range(WORLD)]


def test_connect_same_host_name_two_nodes(tmp_path):
    # containers that share a host name: LOCAL_WORLD_SIZE still tells the nodes apart
    assert _run(tmp_path, 1, local=2) == [(r, True, False) for r in range(WORLD)]
