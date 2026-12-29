###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import warnings
from types import SimpleNamespace

import pytest
import torch.distributed as dist
from torch.distributed.fsdp._fully_shard import _fsdp_collectives

import primus.backends.diffusion.trainers.fsdp2 as fsdp2
import primus.backends.megatron.core.distributed.sdma_param_gather as sdma_param_gather
import primus.core.utils.fsdp_copy_engine_gather as copy_engine_gather
from primus.backends.diffusion.trainers.fsdp2 import FSDP2Trainer


class FakeOptions:
    def __init__(self):
        self.config = SimpleNamespace(cta_policy=None)


class FakePG:
    def __init__(self, ranks):
        self.ranks = tuple(ranks)


class FakeModule:
    def __init__(self, group):
        self.group = group
        self.comm = None

    def _get_fsdp_state(self):
        return SimpleNamespace(_fsdp_param_groups=[SimpleNamespace(_all_gather_process_group=self.group)])

    def set_custom_all_gather(self, comm):
        self.comm = comm


@pytest.fixture
def fake_dist(monkeypatch):
    """World of 4 ranks seen from rank 0: FSDP groups (0, 1) and (2, 3)."""
    state = {
        "hosts": ["a", "a", "a", "a"],
        "new_group_calls": [],
        "bound_at_new_group": [],
        "default_group": None,
        "file_limit_raised": 0,
    }
    fsdp2._RCCL_SDMA_GROUPS.clear()
    monkeypatch.setattr(copy_engine_gather, "_RCCL_SDMA_ALL_GATHER_CLS", None)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 4)
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda group: list(group.ranks))

    def all_gather_object(entries, obj):
        groups = [(0, 1), (0, 1), (2, 3), (2, 3)]
        for rank in range(4):
            entries[rank] = (groups[rank], state["hosts"][rank])

    def new_group(ranks, backend=None, pg_options=None, group_desc=None):
        state["new_group_calls"].append((tuple(ranks), backend, pg_options.config.cta_policy, group_desc))
        state["bound_at_new_group"].append(getattr(state["default_group"], "bound_device_id", None))
        return FakePG(ranks)

    monkeypatch.setattr(dist, "all_gather_object", all_gather_object)
    monkeypatch.setattr(dist, "new_group", new_group)
    monkeypatch.setattr(dist, "is_backend_available", lambda name: name == "nccl-lazy")
    monkeypatch.setattr(dist, "is_initialized", lambda: state["default_group"] is not None)
    monkeypatch.setattr(dist.distributed_c10d, "_get_default_group", lambda: state["default_group"])
    monkeypatch.setattr(
        copy_engine_gather,
        "_raise_open_file_limit",
        lambda: state.__setitem__("file_limit_raised", state["file_limit_raised"] + 1),
    )
    monkeypatch.setattr(
        dist,
        "ProcessGroupNCCL",
        SimpleNamespace(Options=FakeOptions, NCCL_CTA_POLICY_ZERO="zero"),
        raising=False,
    )
    monkeypatch.setattr(fsdp2, "_CopyEngineAllGather", lambda: "copy-comm")
    monkeypatch.setattr(fsdp2, "_rccl_sdma_all_gather", lambda group: ("symm-comm", group.ranks))
    monkeypatch.setenv("FSDP_ALL_GATHER_BACKEND", "rccl_sdma")
    monkeypatch.delenv("FSDP_SDMA_MODULES", raising=False)
    monkeypatch.delenv("FSDP_ALL_GATHER_IMPL", raising=False)
    yield state
    fsdp2._RCCL_SDMA_GROUPS.clear()


def make_trainer():
    trainer = FSDP2Trainer.__new__(FSDP2Trainer)
    trainer.rank = 0
    return trainer


def test_twin_groups_are_zero_cta_nccl_lazy_in_sorted_order(fake_dist):
    fsdp2._prepare_rccl_sdma_groups(FakePG((0, 1)))
    assert fake_dist["new_group_calls"] == [
        ((0, 1), "nccl-lazy", "zero", "FLUX_RCCL_SDMA_ALL_GATHER"),
        ((2, 3), "nccl-lazy", "zero", "FLUX_RCCL_SDMA_ALL_GATHER"),
    ]
    fsdp2._prepare_rccl_sdma_groups(FakePG((0, 1)))
    assert len(fake_dist["new_group_calls"]) == 2


def test_twins_are_created_with_the_default_group_unbound(fake_dist):
    # AutoModel binds the default group to a device; new_group would then split the twin from it.
    fake_dist["default_group"] = SimpleNamespace(bound_device_id="cuda:0")
    fsdp2._prepare_rccl_sdma_groups(FakePG((0, 1)))
    assert fake_dist["bound_at_new_group"] == [None, None]
    assert fake_dist["default_group"].bound_device_id == "cuda:0"


def test_unbound_default_group_is_left_unbound(fake_dist):
    fake_dist["default_group"] = SimpleNamespace(bound_device_id=None)
    fsdp2._prepare_rccl_sdma_groups(FakePG((0, 1)))
    assert fake_dist["default_group"].bound_device_id is None


def test_bound_device_is_restored_when_new_group_raises(fake_dist, monkeypatch):
    fake_dist["default_group"] = SimpleNamespace(bound_device_id="cuda:0")

    def failing_new_group(*args, **kwargs):
        raise RuntimeError("no communicator")

    monkeypatch.setattr(dist, "new_group", failing_new_group)
    with pytest.raises(RuntimeError, match="no communicator"):
        fsdp2._prepare_rccl_sdma_groups(FakePG((0, 1)))
    assert fake_dist["default_group"].bound_device_id == "cuda:0"


def test_open_file_limit_is_raised_once_per_new_group_set(fake_dist):
    fsdp2._prepare_rccl_sdma_groups(FakePG((0, 1)))
    fsdp2._prepare_rccl_sdma_groups(FakePG((0, 1)))
    assert fake_dist["file_limit_raised"] == 1


@pytest.mark.parametrize(
    "limits, expected",
    [((1024, 524288), [(524288, 524288)]), ((524288, 524288), [])],
)
def test_raise_open_file_limit_lifts_soft_to_hard(monkeypatch, limits, expected):
    import resource

    calls = []
    monkeypatch.setattr(resource, "getrlimit", lambda which: limits)
    monkeypatch.setattr(resource, "setrlimit", lambda which, value: calls.append(value))
    copy_engine_gather._raise_open_file_limit()
    assert calls == expected


def test_raise_open_file_limit_survives_a_refused_setrlimit(monkeypatch, caplog):
    import resource

    def refuse(which, value):
        raise ValueError("not allowed to raise the limit")

    monkeypatch.setattr(resource, "getrlimit", lambda which: (1024, 524288))
    monkeypatch.setattr(resource, "setrlimit", refuse)
    with caplog.at_level("WARNING"):
        copy_engine_gather._raise_open_file_limit()
    assert "Could not raise the open-file limit" in caplog.text


def test_default_uses_rccl_twin_group_within_one_node(fake_dist):
    module = FakeModule(FakePG((0, 1)))
    make_trainer()._maybe_attach_sdma_all_gather(module, "single_blocks.0")
    assert module.comm == ("symm-comm", (0, 1))


def test_default_uses_rccl_twin_group_across_nodes(fake_dist):
    fake_dist["hosts"] = ["a", "b", "a", "b"]
    module = FakeModule(FakePG((0, 1)))
    make_trainer()._maybe_attach_sdma_all_gather(module, "single_blocks.0")
    assert module.comm == ("symm-comm", (0, 1))


def test_copy_within_one_node_uses_hip_ipc(fake_dist, monkeypatch):
    monkeypatch.setenv("FSDP_ALL_GATHER_IMPL", "copy")
    module = FakeModule(FakePG((0, 1)))
    make_trainer()._maybe_attach_sdma_all_gather(module, "single_blocks.0")
    assert module.comm == "copy-comm"


def test_copy_across_nodes_is_rejected(fake_dist, monkeypatch):
    fake_dist["hosts"] = ["a", "b", "a", "b"]
    monkeypatch.setenv("FSDP_ALL_GATHER_IMPL", "copy")
    with pytest.raises(ValueError, match="cannot reach GPUs on other nodes"):
        make_trainer()._maybe_attach_sdma_all_gather(FakeModule(FakePG((0, 1))), "single_blocks.0")


def test_unknown_impl_is_rejected(fake_dist, monkeypatch):
    monkeypatch.setenv("FSDP_ALL_GATHER_IMPL", "auto")
    with pytest.raises(ValueError, match="symm or copy"):
        make_trainer()._maybe_attach_sdma_all_gather(FakeModule(FakePG((0, 1))), "single_blocks.0")


def test_rccl_all_gather_runs_on_its_own_group(monkeypatch):
    calls = []

    class FakeSymmMemAllGather:
        def __init__(self, group, backend):
            self._group = group

        def __call__(self, output_tensor, input_tensor, group, async_op=False):
            calls.append((group, async_op))

    monkeypatch.setattr(_fsdp_collectives, "SymmMemAllGather", FakeSymmMemAllGather, raising=False)
    # The cache lives in the common module that the trainer imports these names from.
    monkeypatch.setattr(copy_engine_gather, "_RCCL_SDMA_ALL_GATHER_CLS", None)
    monkeypatch.setattr(copy_engine_gather, "_on_default_stream", lambda: False)
    comm = fsdp2._rccl_sdma_all_gather("twin")
    comm("out", "in", "fsdp-mesh-group", True)
    assert calls == [("twin", True)]


def test_rccl_all_gather_outputs_come_from_one_shared_ring_per_size(monkeypatch):
    made = []

    class FakeSymmMemAllGather:
        def __init__(self, group, backend):
            self._group = group

        def allocate(self, size, *, dtype, device):
            made.append(size)
            return f"buf{len(made) - 1}"

    monkeypatch.setattr(_fsdp_collectives, "SymmMemAllGather", FakeSymmMemAllGather, raising=False)
    monkeypatch.setattr(copy_engine_gather, "_RCCL_SDMA_ALL_GATHER_CLS", None)
    monkeypatch.setattr(copy_engine_gather, "_SYMM_RINGS", {})
    monkeypatch.setattr(copy_engine_gather, "_SYMM_RING_NEXT", {})
    # Two FSDP modules of the same size share the ring; the base allocator runs once per slot.
    first, second = fsdp2._rccl_sdma_all_gather("twin"), fsdp2._rccl_sdma_all_gather("twin")
    got = [(first if i % 2 == 0 else second).allocate((8,), dtype="bf16", device="cuda:0") for i in range(7)]
    assert got == ["buf0", "buf1", "buf2", "buf0", "buf1", "buf2", "buf0"]
    assert made == [(8,), (8,), (8,)]
    # Another size has its own ring.
    assert first.allocate((4,), dtype="bf16", device="cuda:0") == "buf3"
    assert first.allocate((8,), dtype="bf16", device="cuda:0") == "buf1"


@pytest.fixture
def fresh_ring(monkeypatch):
    monkeypatch.setattr(copy_engine_gather, "_SYMM_RING_SIZE", copy_engine_gather._SYMM_RING_MIN)
    monkeypatch.setattr(copy_engine_gather, "_SYMM_RINGS", {})
    monkeypatch.setattr(copy_engine_gather, "_SYMM_RING_NEXT", {})


def test_the_ring_has_three_slots_by_default(fresh_ring):
    assert copy_engine_gather._SYMM_RING_SIZE == 3


@pytest.mark.parametrize("depth, size", [(0, 3), (1, 3), (2, 4), (4, 6)])
def test_reserve_symm_ring_depth_sizes_the_ring_to_depth_plus_two_with_a_minimum_of_three(
    fresh_ring, depth, size
):
    assert copy_engine_gather.reserve_symm_ring_depth(depth) == size
    assert copy_engine_gather._SYMM_RING_SIZE == size


def test_reserve_symm_ring_depth_never_shrinks_the_ring(fresh_ring):
    copy_engine_gather.reserve_symm_ring_depth(3)
    assert copy_engine_gather.reserve_symm_ring_depth(1) == 5


def test_a_deeper_ring_gives_each_gather_its_own_slot_for_depth_plus_two_gathers(fresh_ring, monkeypatch):
    made = []

    class FakeSymmMemAllGather:
        def __init__(self, group, backend):
            self._group = group

        def allocate(self, size, *, dtype, device):
            made.append(size)
            return f"buf{len(made) - 1}"

    monkeypatch.setattr(_fsdp_collectives, "SymmMemAllGather", FakeSymmMemAllGather, raising=False)
    monkeypatch.setattr(copy_engine_gather, "_RCCL_SDMA_ALL_GATHER_CLS", None)
    copy_engine_gather.reserve_symm_ring_depth(2)
    comm = fsdp2._rccl_sdma_all_gather("twin")
    got = [comm.allocate((8,), dtype="bf16", device="cuda:0") for _ in range(5)]
    assert got == ["buf0", "buf1", "buf2", "buf3", "buf0"]


def test_reserve_symm_ring_depth_after_a_ring_was_allocated_with_fewer_slots_raises(fresh_ring):
    copy_engine_gather._SYMM_RINGS[("group", (8,), "bf16", "cuda:0")] = ["buf0", "buf1", "buf2"]
    with pytest.raises(RuntimeError, match="before the first all-gather"):
        copy_engine_gather.reserve_symm_ring_depth(2)
    assert copy_engine_gather._SYMM_RING_SIZE == 3
    # A depth the ring already covers is not an error.
    assert copy_engine_gather.reserve_symm_ring_depth(1) == 3


def test_trainer_and_common_module_share_the_twin_groups():
    """The trainer's names are the common module's, so both backends see one set of twin groups."""
    assert fsdp2._RCCL_SDMA_GROUPS is copy_engine_gather._RCCL_SDMA_GROUPS
    assert fsdp2._prepare_rccl_sdma_groups is copy_engine_gather._prepare_rccl_sdma_groups
    assert fsdp2._CopyEngineAllGather is copy_engine_gather._CopyEngineAllGather


def test_sdma_fallback_warns_once_per_reason(monkeypatch):
    monkeypatch.setattr(sdma_param_gather, "_FALLBACK_REASONS_WARNED", set())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sdma_param_gather._warn_fallback_once("no symmetric memory")
        sdma_param_gather._warn_fallback_once("no symmetric memory")
        sdma_param_gather._warn_fallback_once("no group name")
    assert [str(w.message) for w in caught] == [
        "SDMA all-gather is using torch.distributed.all_gather_into_tensor: no symmetric memory",
        "SDMA all-gather is using torch.distributed.all_gather_into_tensor: no group name",
    ]


class _Stream:
    def __init__(self, handle):
        self.cuda_stream = handle


@pytest.mark.parametrize("handle,expected", [(0, True), (94_000_000, False)])
def test_default_stream_is_the_null_stream(monkeypatch, handle, expected):
    monkeypatch.setattr(copy_engine_gather.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(copy_engine_gather.torch.cuda, "current_stream", lambda: _Stream(handle))
    assert copy_engine_gather._on_default_stream() is expected


def test_no_gpu_is_not_the_default_stream(monkeypatch):
    monkeypatch.setattr(copy_engine_gather.torch.cuda, "is_available", lambda: False)
    assert copy_engine_gather._on_default_stream() is False


@pytest.mark.parametrize("impl", ["symm", "copy"])
def test_gather_on_the_default_stream_falls_back_to_the_standard_all_gather_and_logs_once(
    monkeypatch, caplog, impl
):
    standard, copy_calls, symm_calls = [], [], []

    class FakeSymmMemAllGather:
        def __init__(self, group, backend):
            self._group = group

        def __call__(self, output_tensor, input_tensor, group, async_op=False):
            symm_calls.append((group, async_op))

    class FakeHandle:
        def wait(self):
            pass

    monkeypatch.setattr(_fsdp_collectives, "SymmMemAllGather", FakeSymmMemAllGather, raising=False)
    monkeypatch.setattr(copy_engine_gather, "_RCCL_SDMA_ALL_GATHER_CLS", None)
    monkeypatch.setattr(copy_engine_gather, "_DEFAULT_STREAM_FALLBACK_LOGGED", False)
    monkeypatch.setattr(
        copy_engine_gather,
        "_sdma_all_gather",
        lambda: lambda *args, **kwargs: copy_calls.append(kwargs) or FakeHandle(),
    )
    monkeypatch.setattr(
        dist,
        "all_gather_into_tensor",
        lambda out, inp, group=None, async_op=False: standard.append((out, inp, group, async_op)) or "work",
    )
    comm = (
        fsdp2._rccl_sdma_all_gather("twin") if impl == "symm" else copy_engine_gather._CopyEngineAllGather()
    )

    monkeypatch.setattr(copy_engine_gather, "_on_default_stream", lambda: True)
    with caplog.at_level("WARNING", logger=copy_engine_gather.logger.name):
        assert comm("out", "in", "fsdp-mesh-group", True) == "work"
        assert comm("out2", "in2", "fsdp-mesh-group", True) == "work"
    # The ordinary collective ran on FSDP's own group; the copy-engine path did not run.
    assert standard == [
        ("out", "in", "fsdp-mesh-group", True),
        ("out2", "in2", "fsdp-mesh-group", True),
    ]
    assert symm_calls == [] and copy_calls == []
    assert len([r for r in caplog.records if "default stream" in r.getMessage()]) == 1

    # On any other stream the copy-engine path runs.
    monkeypatch.setattr(copy_engine_gather, "_on_default_stream", lambda: False)
    comm("out3", "in3", "fsdp-mesh-group", True)
    assert len(standard) == 2
    assert len(symm_calls) + len(copy_calls) == 1
