###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import pytest
import torch

from primus.backends.megatron.patches import single_rank_collectives_patches as patch
from primus.core.patches import PatchContext

ReduceOp = torch.distributed.ReduceOp


class _Recorder:
    def __init__(self):
        self.calls = []

    def broadcast(self, tensor, src=None, group=None, async_op=False, **kwargs):
        self.calls.append(("broadcast", src, group, async_op, kwargs))
        return "work" if async_op else None

    def all_reduce(self, tensor, op=ReduceOp.SUM, group=None, async_op=False):
        self.calls.append(("all_reduce", op, group, async_op))
        return "work" if async_op else None


@pytest.fixture
def sizes(monkeypatch):
    world = {"one": 1, "four": 4, None: 4}
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: world[group])
    return world


def test_single_rank_sync_calls_return_without_a_collective(sizes):
    rec = _Recorder()
    broadcast, all_reduce = patch.wrap_broadcast(rec.broadcast), patch.wrap_all_reduce(rec.all_reduce)
    t = torch.ones(3)
    assert broadcast(t, 0, group="one") is None
    for op in (ReduceOp.SUM, ReduceOp.AVG, ReduceOp.MAX, ReduceOp.MIN, ReduceOp.PRODUCT):
        assert all_reduce(t, op=op, group="one") is None
    assert rec.calls == []
    assert torch.equal(t, torch.ones(3))


def test_larger_groups_async_calls_and_premul_sum_go_to_pytorch(sizes):
    rec = _Recorder()
    broadcast, all_reduce = patch.wrap_broadcast(rec.broadcast), patch.wrap_all_reduce(rec.all_reduce)
    t = torch.ones(3)
    broadcast(t, 0, group="four")
    broadcast(t, 0)  # the default group, of four ranks here
    assert broadcast(t, 0, group="one", async_op=True) == "work"
    broadcast(t, group="one", async_op=True, group_src=0)
    all_reduce(t, group="four")
    assert all_reduce(t, group="one", async_op=True) == "work"
    premul = ReduceOp._make_nccl_premul_sum(2.0) if hasattr(ReduceOp, "_make_nccl_premul_sum") else None
    if premul is not None:
        all_reduce(t, op=ReduceOp.PREMUL_SUM, group="one")
    assert [c[:4] for c in rec.calls[:6]] == [
        ("broadcast", 0, "four", False),
        ("broadcast", 0, None, False),
        ("broadcast", 0, "one", True),
        ("broadcast", None, "one", True),
        ("all_reduce", ReduceOp.SUM, "four", False),
        ("all_reduce", ReduceOp.SUM, "one", True),
    ]
    assert rec.calls[3][4] == {"group_src": 0}


def test_traced_calls_go_to_pytorch(sizes, monkeypatch):
    rec = _Recorder()
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    patch.wrap_broadcast(rec.broadcast)(torch.ones(1), 0, group="one")
    patch.wrap_all_reduce(rec.all_reduce)(torch.ones(1), group="one")
    assert [c[0] for c in rec.calls] == ["broadcast", "all_reduce"]


def test_patch_wraps_once(monkeypatch):
    rec = _Recorder()
    monkeypatch.setattr(torch.distributed, "broadcast", rec.broadcast)
    monkeypatch.setattr(torch.distributed, "all_reduce", rec.all_reduce)
    ctx = PatchContext(backend="megatron", phase="before_train")
    patch.patch_skip_single_rank_collectives(ctx)
    wrapped = torch.distributed.broadcast
    assert wrapped._primus_single_rank and torch.distributed.all_reduce._primus_single_rank
    assert wrapped.__wrapped__ == rec.broadcast
    patch.patch_skip_single_rank_collectives(ctx)
    assert torch.distributed.broadcast is wrapped
