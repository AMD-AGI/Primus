###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Parameter all-gather prefetch and the sync-free MoE dispatcher at TP=EP=1 (CPU, no collectives).

* ``PRIMUS_PARAM_GATHER_PREFETCH`` parses as documented and the patch refuses the options it conflicts with.
* The patched ``finish_param_sync`` keeps N groups of the chain dispatched, in chain order, once each; stock
  (N=1) dispatches exactly the next group.
* ``disable_forward_pre_hook(param_sync=False)`` finishes every in-flight gather through Megatron's forced sync.
* ``PRIMUS_MOE_SYNC_FREE_EP1`` accepts only 0 and 1, and the sync is skipped only where nothing goes to the host.
"""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from primus.backends.megatron.patches.moe_patches import moe_alltoall_dtoh_patches as M
from primus.backends.megatron.patches.parallelism import (
    param_gather_prefetch_patches as P,
)
from primus.core.patches import PatchContext


def _ctx(**overrides):
    params = dict(
        use_distributed_optimizer=True,
        overlap_param_gather=True,
        align_param_gather=False,
        use_megatron_fsdp=False,
        overlap_param_gather_with_optimizer_step=False,
    )
    params.update(overrides)
    return PatchContext(
        backend="megatron",
        phase="before_train",
        extra={"module_config": SimpleNamespace(params=SimpleNamespace(**params))},
    )


@pytest.mark.parametrize(
    "raw,depth", [("", 1), ("0", 1), ("1", 1), ("2", 2), (" 3 ", 3), ("ALL", P._UNLIMITED)]
)
def test_prefetch_depth_parses(monkeypatch, raw, depth):
    monkeypatch.setenv(P.PREFETCH_ENV, raw)
    assert P.prefetch_depth() == depth


@pytest.mark.parametrize("raw", ["-1", "two", "1.5", "inf"])
def test_prefetch_depth_rejects(monkeypatch, raw):
    monkeypatch.setenv(P.PREFETCH_ENV, raw)
    with pytest.raises(ValueError, match=P.PREFETCH_ENV):
        P.prefetch_depth()


def test_condition_off_and_on(monkeypatch):
    monkeypatch.setenv(P.PREFETCH_ENV, "1")
    assert P.param_gather_prefetch_enabled(_ctx(overlap_param_gather=False)) is False
    monkeypatch.setenv(P.PREFETCH_ENV, "2")
    assert P.param_gather_prefetch_enabled(_ctx()) is True
    assert P.param_gather_prefetch_enabled(_ctx(align_param_gather=True)) is False


@pytest.mark.parametrize(
    "overrides",
    [
        dict(overlap_param_gather=False),
        dict(use_distributed_optimizer=False),
        dict(use_megatron_fsdp=True),
        dict(ddp_param_gather_after_optimizer=2),
        dict(overlap_param_gather_with_optimizer_step=True),
        dict(early_expert_param_gather=True),
    ],
)
def test_condition_refuses(monkeypatch, overrides):
    monkeypatch.setenv(P.PREFETCH_ENV, "2")
    with pytest.raises(ValueError, match=P.PREFETCH_ENV):
        P.param_gather_prefetch_enabled(_ctx(**overrides))


def test_condition_refuses_direct_sdma_gather(monkeypatch):
    monkeypatch.setenv(P.PREFETCH_ENV, "2")
    monkeypatch.setenv("ENABLE_SDMA_ALLGATHER", "1")
    monkeypatch.delenv("MEGATRON_PARAM_GATHER_BACKEND", raising=False)
    with pytest.raises(ValueError, match="ENABLE_SDMA_ALLGATHER"):
        P.param_gather_prefetch_enabled(_ctx())
    monkeypatch.setenv("MEGATRON_PARAM_GATHER_BACKEND", "rccl_sdma")  # the pooled SDMA backend is fine
    assert P.param_gather_prefetch_enabled(_ctx()) is True


class _Handle:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def wait(self):
        self.log.append(("wait", self.name))


class _Group:
    """Megatron's bucket-group state machine, reduced to the fields the patch reads."""

    def __init__(self, name, log):
        self.name, self.log = name, log
        self.param_gather_dispatched = False
        self.param_gather_handle = None
        self.next_param_gather_bucket_group = None

    def start_param_sync(self, force_sync=False):
        if force_sync:
            if self.param_gather_handle is not None:
                self.param_gather_handle.wait()
                self.param_gather_handle = None
                self.log.append(("post", self.name))
            return
        assert self.param_gather_handle is None
        self.log.append(("start", self.name))
        self.param_gather_handle = _Handle(self.log, self.name)
        self.param_gather_dispatched = True

    def finish_param_sync(self, skip_next_bucket_dispatch=False):
        if not self.param_gather_dispatched:
            self.start_param_sync()
        if self.param_gather_handle is not None:
            self.param_gather_handle.wait()
            self.param_gather_handle = None
            if self.next_param_gather_bucket_group is not None and not skip_next_bucket_dispatch:
                nxt = self.next_param_gather_bucket_group
                if not nxt.param_gather_dispatched:
                    nxt.start_param_sync()


def _chain(n, log):
    groups = [_Group(i, log) for i in range(n)]
    for a, b in zip(groups, groups[1:]):
        a.next_param_gather_bucket_group = b
    return groups


def _forward(groups, depth):
    finish = P.make_finish_param_sync(_Group.finish_param_sync, depth)
    for g in groups:
        finish(g)


@pytest.mark.parametrize("depth", [1, 2, 3, P._UNLIMITED])
def test_finish_param_sync_keeps_depth_ahead(depth):
    log = []
    groups = _chain(6, log)
    _forward(groups, depth)
    starts = [name for op, name in log if op == "start"]
    assert starts == list(range(6))  # every group gathered once, in chain order
    # When group k is waited on, groups up to k + depth have been dispatched.
    for k in range(6):
        wait_at = log.index(("wait", k))
        started = {name for op, name in log[:wait_at] if op == "start"}
        assert started >= set(range(min(k + 1, 6)))
        if k > 0:
            assert max(started) == min(k - 1 + depth, 5)


def test_stale_handle_is_finished_and_gathered_again():
    log = []
    groups = _chain(3, log)
    stale = _Handle(log, "stale")
    groups[1].param_gather_handle = stale  # dispatched, then the flag was reset by finish_grad_sync
    P.make_finish_param_sync(_Group.finish_param_sync, 2)(groups[0])
    assert ("wait", "stale") in log
    assert log.index(("wait", "stale")) < log.index(("start", 1))
    assert groups[1].param_gather_handle is not stale and groups[1].param_gather_dispatched


def _stub_modules(monkeypatch, modules):
    """Install stub modules (and their parent packages) under ``sys.modules`` for one test."""
    for name, attrs in modules.items():
        parts = name.split(".")
        for i in range(1, len(parts) + 1):
            mod_name = ".".join(parts[:i])
            if mod_name not in sys.modules or not getattr(sys.modules[mod_name], "_primus_stub", False):
                mod = ModuleType(mod_name)
                mod._primus_stub = True
                monkeypatch.setitem(sys.modules, mod_name, mod)
                if i > 1:
                    monkeypatch.setattr(
                        sys.modules[".".join(parts[: i - 1])], parts[i - 1], mod, raising=False
                    )
        for key, value in attrs.items():
            setattr(sys.modules[name], key, value)


def test_install_wraps_megatron_once(monkeypatch):
    class BucketGroup:
        def finish_param_sync(self, skip_next_bucket_dispatch=False):
            pass

    class DDP:
        def disable_forward_pre_hook(self, param_sync=True):
            pass

    orig_finish, orig_disable = BucketGroup.finish_param_sync, DDP.disable_forward_pre_hook
    _stub_modules(
        monkeypatch,
        {
            "megatron.core.distributed.param_and_grad_buffer": {"_ParamAndGradBucketGroup": BucketGroup},
            "megatron.core.distributed.distributed_data_parallel": {"DistributedDataParallel": DDP},
        },
    )
    monkeypatch.setenv(P.PREFETCH_ENV, "2")
    P.patch_param_gather_prefetch(_ctx())
    P.patch_param_gather_prefetch(_ctx())  # idempotent
    assert BucketGroup.finish_param_sync.__wrapped__ is orig_finish
    assert DDP.disable_forward_pre_hook.__wrapped__ is orig_disable


def test_disable_without_param_sync_finishes_in_flight_gathers():
    log = []
    groups = _chain(4, log)
    finish = P.make_finish_param_sync(_Group.finish_param_sync, 3)
    finish(groups[0])  # groups 1..3 now in flight
    calls = []
    ddp = SimpleNamespace(bucket_groups=groups, expert_parallel_bucket_groups=[])
    disable = P.make_disable_forward_pre_hook(lambda self, param_sync=True: calls.append(param_sync))
    disable(ddp, param_sync=False)
    assert calls == [False]
    assert all(g.param_gather_handle is None for g in groups)
    assert [name for op, name in log if op == "post"] == [1, 2, 3]


def test_disable_with_param_sync_leaves_it_to_megatron():
    log = []
    groups = _chain(3, log)
    P.make_finish_param_sync(_Group.finish_param_sync, 2)(groups[0])
    calls = []
    ddp = SimpleNamespace(bucket_groups=groups, expert_parallel_bucket_groups=[])
    P.make_disable_forward_pre_hook(lambda self, param_sync=True: calls.append(param_sync))(ddp)
    assert calls == [True]
    assert groups[1].param_gather_handle is not None  # Megatron's forced sync waits on it


@pytest.mark.parametrize("raw,on", [("", False), ("0", False), ("1", True)])
def test_sync_free_ep1_parses(monkeypatch, raw, on):
    monkeypatch.setenv(M.SYNC_FREE_EP1_ENV, raw)
    assert M._sync_free_ep1_enabled() is on


@pytest.mark.parametrize("raw", ["true", "2", "on"])
def test_sync_free_ep1_rejects(monkeypatch, raw):
    monkeypatch.setenv(M.SYNC_FREE_EP1_ENV, raw)
    with pytest.raises(ValueError, match=M.SYNC_FREE_EP1_ENV):
        M._sync_free_ep1_enabled()


def _dispatcher(**overrides):
    d = dict(
        ep_size=1,
        tp_size=1,
        input_splits=None,
        output_splits=None,
        output_splits_tp=None,
        num_out_tokens=4096,
        num_local_experts=32,
        config=SimpleNamespace(moe_permute_fusion=True),
    )
    d.update(overrides)
    return SimpleNamespace(**d)


def test_nothing_for_host():
    assert M._nothing_for_host(_dispatcher())
    assert M._nothing_for_host(
        _dispatcher(num_local_experts=1, config=SimpleNamespace(moe_permute_fusion=False))
    )
    assert not M._nothing_for_host(_dispatcher(ep_size=2))
    assert not M._nothing_for_host(_dispatcher(tp_size=2))
    assert not M._nothing_for_host(_dispatcher(input_splits=[1]))
    assert not M._nothing_for_host(_dispatcher(num_out_tokens=torch.tensor(4096)))
    assert not M._nothing_for_host(_dispatcher(config=SimpleNamespace(moe_permute_fusion=False)))


class _Dispatcher:
    def __init__(self, **overrides):
        self.__dict__.update(vars(_dispatcher(**overrides)))
        self.drop_and_pad = False
        self.cuda_dtoh_point = "before_permutation_1"
        self.cuda_sync_point = "before_permutation_1"
        self.num_global_tokens_per_local_expert = None


def _patched_dispatcher(monkeypatch, env):
    class AlltoAll:
        pass

    moved = []

    def maybe_move_tensor_to_cpu(t, as_numpy=False, record_stream=False):
        moved.append(t)
        return t

    _stub_modules(
        monkeypatch,
        {
            "megatron.core.transformer.moe.token_dispatcher": {
                "MoEAlltoAllTokenDispatcher": AlltoAll,
                "maybe_move_tensor_to_cpu": maybe_move_tensor_to_cpu,
            }
        },
    )
    monkeypatch.setenv(M.SYNC_FREE_EP1_ENV, env)
    M.patch_moe_alltoall_dtoh(_ctx(use_turbo_grouped_gemm=True))
    return AlltoAll._maybe_dtoh_and_synchronize, moved


def test_dispatcher_skips_copy_and_sync_at_ep1(monkeypatch):
    def no_cuda(*a, **k):
        raise AssertionError("the sync-free path must not touch CUDA streams")

    monkeypatch.setattr(M.torch.cuda, "current_stream", no_cuda)
    fn, moved = _patched_dispatcher(monkeypatch, "1")
    d = _Dispatcher()
    tpe = torch.tensor([1, 2])
    assert fn(d, d.cuda_dtoh_point, tpe) is tpe
    assert moved == []


@pytest.mark.parametrize("env,overrides", [("0", {}), ("1", {"ep_size": 2})])
def test_dispatcher_keeps_stock_path(monkeypatch, env, overrides):
    events = []

    class Stream:
        def wait_stream(self, other):
            events.append("wait_stream")

        def record_event(self):
            return SimpleNamespace(synchronize=lambda: events.append("synchronize"))

    class _Ctx:
        def __init__(self, stream):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(M.torch.cuda, "current_stream", lambda: "compute")
    monkeypatch.setattr(M.torch.cuda, "stream", _Ctx)
    fn, moved = _patched_dispatcher(monkeypatch, env)
    d = _Dispatcher(**overrides)
    d.cuda_dtoh_stream = Stream()
    tpe = torch.tensor([1, 2])
    assert fn(d, d.cuda_dtoh_point, tpe) is tpe
    assert events == ["wait_stream", "synchronize"]
    assert all(t is not tpe for t in moved)  # tokens_per_expert stays on device for the Turbo grouped GEMM


def test_invalid_sync_free_value_rejected_even_without_turbo(monkeypatch):
    monkeypatch.setenv(M.SYNC_FREE_EP1_ENV, "yes")
    with pytest.raises(ValueError, match=M.SYNC_FREE_EP1_ENV):
        M._moe_alltoall_dtoh_enabled(_ctx(use_turbo_grouped_gemm=False))
