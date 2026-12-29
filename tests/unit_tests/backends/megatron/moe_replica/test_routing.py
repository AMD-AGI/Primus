###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""ReplicaRouter on one CPU process (gloo, EP size 1), without Megatron: the expert count a dispatcher is built for,
and the routes and input tokens it hands on."""

import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from primus.backends.megatron.core.transformer.moe.replica import scheduler as sch
from primus.backends.megatron.core.transformer.moe.replica.routing import (
    ReplicaRouter,
    replica_dispatcher,
)

E, TOPK, SLOTS = 8, 2, 2


@pytest.fixture(autouse=True)
def num_microbatches(monkeypatch):
    monkeypatch.setattr(sch, "_num_microbatches", lambda: 8)


@pytest.fixture(scope="module")
def group(tmp_path_factory):
    owned = not dist.is_initialized()
    if owned:
        store = dist.FileStore(str(tmp_path_factory.mktemp("moe_replica_routing") / "store"), 1)
        dist.init_process_group("gloo", store=store, rank=0, world_size=1)
    yield dist.new_group([0], backend="gloo")
    if owned:
        dist.destroy_process_group()


def args(planner):
    return SimpleNamespace(
        moe_replica_planner=planner,
        moe_replica_placement="per_microbatch",
        moe_replica_slots=SLOTS,
        moe_replica_min_rows=1,
        moe_replica_min_gain=0.0,
        moe_replica_cost=0,
        moe_replica_scope="ep",
        moe_replica_cross_node_cost=None,
        moe_replica_block=1,
        moe_replica_replan_above=0.0,
        moe_replica_async_comm=False,
        moe_replica_log_interval=0,
        accumulate_allreduce_grads_in_fp32=True,
        params_dtype=torch.bfloat16,
    )


def routes():
    gen = torch.Generator().manual_seed(0)
    ids = torch.stack([torch.arange(16) % E, (torch.arange(16) + 3) % E], dim=1)
    probs = torch.rand(16, E, generator=gen)
    return torch.randn(16, 4, generator=gen, requires_grad=True), probs, ids


def test_without_replication_there_is_no_router(group):
    assert ReplicaRouter.from_args(args(None), E, group, tp_size=1) is None


def test_routes_are_physical(group):
    router = ReplicaRouter.from_args(args("ultraep"), E, group, tp_size=1)
    assert router.num_physical == router.scheduler.num_physical == E + SLOTS
    module = torch.nn.Linear(1, 1).train()
    router.scheduler.experts = weakref.ref(module)
    x, probs, ids = routes()
    hidden, rmap, phys_probs, phys = router.routes(x, None, probs, ids, TOPK)
    # one rank: every route stays on its owner, the physical ids are the logical ones
    assert rmap is None and torch.equal(phys, ids)
    assert torch.equal(phys_probs[:, :E], torch.zeros(16, E).scatter(1, ids, probs.gather(1, ids)))
    assert not phys_probs[:, E:].any()
    # the step ends in the backward of the input tokens (the scheduler counts that micro-batch as done)
    assert torch.equal(hidden, x) and hidden.grad_fn is not None
    hidden.sum().backward()
    assert router.scheduler.next_backward == 1


def test_replication_needs_tp1(group):
    with pytest.raises(AssertionError, match="expert tensor parallel size 1"):
        ReplicaRouter.from_args(args("ultraep"), E, group, tp_size=2)


def test_phys_routing_map(group):
    router = ReplicaRouter.from_args(args("ultraep"), E, group, tp_size=1)
    phys = torch.tensor([[0, 9], [3, 8]])
    want = torch.zeros(2, E + SLOTS, dtype=torch.bool)
    want[0, [0, 9]] = want[1, [3, 8]] = True
    assert torch.equal(router.phys_routing_map(phys), want)


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ({}, None),
        ({"moe_token_dispatcher_type": "alltoall"}, "alltoall"),
        ({"moe_token_dispatcher_type": "flex", "use_turbo_deepep": True}, "turbo_deepep"),
        ({"moe_token_dispatcher_type": "flex", "use_turbo_zero_ep": True}, "turbo_zero_ep"),
        # the ZeroEP patch sets the type to flex, so the model yaml's alltoall does not pick the alltoall dispatcher
        ({"moe_token_dispatcher_type": "alltoall", "use_turbo_zero_ep": True}, "turbo_zero_ep"),
        # unchanged for DeepEP; with both on the validation rejects the combination
        ({"moe_token_dispatcher_type": "alltoall", "use_turbo_deepep": True}, "alltoall"),
        (
            {"moe_token_dispatcher_type": "flex", "use_turbo_deepep": True, "use_turbo_zero_ep": True},
            "turbo_deepep",
        ),
        ({"moe_token_dispatcher_type": "allgather"}, None),
    ],
)
def test_replica_dispatcher(values, expected):
    assert replica_dispatcher(SimpleNamespace(**values)) == expected
