###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_parallel.all_gather_backend`` / ``sdma_modules``: option wiring, refusals, the zero-CTA twin groups
and the attach to the selected wrap units (CPU, fake process groups, fake ``fully_shard``)."""

import logging
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

import torch.distributed as dist  # noqa: E402

from primus.backends.diffusion.diffusers import components, options  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ddp,
    fsdp,
    sdma_all_gather,
)

PMESH = SimpleNamespace(fsdp_mesh="m", mesh="m", dims=SimpleNamespace(cp=1, dp_replicate=1))


@pytest.fixture(autouse=True)
def _declared(fresh_options):
    components.load_all()
    yield


def _load(**parallel):
    options.load({"primus_diffusion_parallel": parallel} if parallel else {})
    options.validate()


# ------------------------------------------------------------------------------------------------ options


def test_default_is_the_kernel_all_gather():
    _load()
    assert sdma_all_gather.all_gather_backend_from_options() == "nccl"
    assert sdma_all_gather.sdma_modules_from_options() == ()


@pytest.mark.parametrize("value", [None, "", "  ", "nccl", "NCCL"])
def test_nccl_spellings(value):
    _load(**({} if value is None else {"all_gather_backend": value}))
    assert sdma_all_gather.all_gather_backend_from_options() == "nccl"


def test_rccl_sdma_resolves():
    _load(all_gather_backend="RCCL_SDMA", sdma_modules=["single_transformer_blocks"])
    assert sdma_all_gather.all_gather_backend_from_options() == "rccl_sdma"


def test_unknown_backend_is_refused():
    _load(all_gather_backend="sdma")
    with pytest.raises(ValueError, match="all_gather_backend must be one of"):
        sdma_all_gather.all_gather_backend_from_options()


@pytest.mark.parametrize(
    "value, expected",
    [
        (["single_transformer_blocks"], ("single_transformer_blocks",)),
        (
            "single_transformer_blocks, transformer_blocks",
            ("single_transformer_blocks", "transformer_blocks"),
        ),
        (["a", " ", "b "], ("a", "b")),
    ],
)
def test_sdma_modules_list_or_comma_string(value, expected):
    _load(all_gather_backend="rccl_sdma", sdma_modules=value)
    assert sdma_all_gather.sdma_modules_from_options() == expected


def test_both_keys_are_declared_so_a_misspelling_still_fails():
    _load(all_gather_backend="rccl_sdma", sdma_modules=["x"])  # declared: validate() passes
    options.load({"primus_diffusion_parallel": {"all_gather_backends": "rccl_sdma"}})
    with pytest.raises(ValueError, match="all_gather_backends"):
        options.validate()


def test_modules_without_the_backend_is_refused():
    with pytest.raises(ValueError, match="would be ignored"):
        sdma_all_gather.validate_options("nccl", ("single_transformer_blocks",))


def test_backend_without_modules_is_refused():
    with pytest.raises(ValueError, match="needs primus_diffusion_parallel.sdma_modules"):
        sdma_all_gather.validate_options("rccl_sdma", ())


def test_valid_pairs_pass():
    sdma_all_gather.validate_options("nccl", ())
    sdma_all_gather.validate_options("rccl_sdma", ("single_transformer_blocks",))


@pytest.mark.parametrize("sharding", ["ddp", "zero1"])
def test_replicated_sharding_refuses_the_backend(sharding):
    _load(sharding=sharding, all_gather_backend="rccl_sdma", sdma_modules=["x"])
    with pytest.raises(ValueError, match="no FSDP parameter all-gather"):
        ddp.validate_sharding(sharding, 1, 1, 1, False)


def test_replicated_sharding_without_the_backend_is_unchanged():
    _load(sharding="ddp")
    ddp.validate_sharding("ddp", 1, 1, 1, False)


def test_mlperf_disclosure_accounts_for_both_keys():
    from primus.backends.diffusion.diffusers.mlperf import logging as mlperf_logging

    mlperf_logging.check_understood(
        {"primus_diffusion_parallel": {"all_gather_backend": "rccl_sdma", "sdma_modules": ["x"]}}
    )


# ------------------------------------------------------------------------------------------------ unit selection

NAMES = [
    "transformer_blocks.0",
    "transformer_blocks.1",
    "single_transformer_blocks.0",
    "single_transformer_blocks.1",
    "single_transformer_blocks.10",
]


def _units():
    return [(n, SimpleNamespace(name=n)) for n in NAMES]


def test_select_by_prefix_keeps_model_order():
    got = sdma_all_gather.select_units(_units(), ("single_transformer_blocks",))
    assert [n for n, _m in got] == NAMES[2:]


def test_select_matches_whole_path_components_only():
    got = sdma_all_gather.select_units(_units(), ("single_transformer_blocks.1",))
    assert [n for n, _m in got] == ["single_transformer_blocks.1"]  # not ...blocks.10


def test_select_two_prefixes():
    got = sdma_all_gather.select_units(_units(), ("transformer_blocks.0", "single_transformer_blocks.10"))
    assert [n for n, _m in got] == ["transformer_blocks.0", "single_transformer_blocks.10"]


def test_select_refuses_a_prefix_that_matches_nothing():
    with pytest.raises(ValueError, match=r"\['single_blocks'\] matches no FSDP wrap unit"):
        sdma_all_gather.select_units(_units(), ("single_blocks",))


def test_select_refuses_a_partly_misspelt_list():
    with pytest.raises(ValueError, match=r"\['singel_transformer_blocks'\]"):
        sdma_all_gather.select_units(_units(), ("single_transformer_blocks", "singel_transformer_blocks"))


# ------------------------------------------------------------------------------------------------ twin groups + attach


class FakeOptions:
    def __init__(self):
        self.config = SimpleNamespace(cta_policy=None)


class FakePG:
    def __init__(self, ranks):
        self.ranks = tuple(ranks)


class FakeModule:
    def __init__(self, group, groups=1):
        self.group = group
        self.n_groups = groups
        self.comm = None

    def _get_fsdp_state(self):
        return SimpleNamespace(
            _fsdp_param_groups=[SimpleNamespace(_all_gather_process_group=self.group)] * self.n_groups
        )

    def set_custom_all_gather(self, comm):
        self.comm = comm


@pytest.fixture
def fake_dist(monkeypatch):
    """World of 4 ranks seen from rank 0: FSDP groups (0, 1) and (2, 3); the runtime pieces present."""
    state = {"hosts": ["a", "a", "a", "a"], "new_group_calls": [], "atexit": []}
    monkeypatch.setattr(sdma_all_gather, "_TWIN_GROUPS", {})
    monkeypatch.setattr(sdma_all_gather, "_ALL_GATHER_CLS", None)
    monkeypatch.setattr(sdma_all_gather, "_PIN_REGISTERED", False)
    monkeypatch.setattr(sdma_all_gather, "require_runtime", lambda: None)
    monkeypatch.setattr(
        sdma_all_gather, "open_file_limit_warning", lambda: None
    )  # the container's soft limit is 1024
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 4)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 1)  # not rank 0: no log line, nothing to stub
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda group: list(group.ranks))

    def all_gather_object(entries, obj):
        groups = [(0, 1), (0, 1), (2, 3), (2, 3)]
        for rank in range(4):
            entries[rank] = (groups[rank], state["hosts"][rank])

    def new_group(ranks, backend=None, pg_options=None, group_desc=None):
        state["new_group_calls"].append((tuple(ranks), backend, pg_options.config.cta_policy, group_desc))
        return FakePG(ranks)

    monkeypatch.setattr(dist, "all_gather_object", all_gather_object)
    monkeypatch.setattr(dist, "new_group", new_group)
    monkeypatch.setattr(dist, "is_backend_available", lambda name: name == "nccl-lazy")
    monkeypatch.setattr(
        dist,
        "ProcessGroupNCCL",
        SimpleNamespace(Options=FakeOptions, NCCL_CTA_POLICY_ZERO="zero"),
        raising=False,
    )
    monkeypatch.setattr(
        sdma_all_gather, "_all_gather_class", lambda: lambda group, backend: ("symm", group.ranks)
    )
    import atexit

    monkeypatch.setattr(atexit, "register", lambda fn, *a, **k: state["atexit"].append(fn))
    return state


def test_twin_groups_are_zero_cta_nccl_lazy_in_sorted_order(fake_dist):
    group, spans = sdma_all_gather.prepare_groups(FakePG((0, 1)))
    assert fake_dist["new_group_calls"] == [
        ((0, 1), "nccl-lazy", "zero", sdma_all_gather.GROUP_DESC),
        ((2, 3), "nccl-lazy", "zero", sdma_all_gather.GROUP_DESC),
    ]
    assert group.ranks == (0, 1) and spans is False
    sdma_all_gather.prepare_groups(FakePG((0, 1)))
    assert len(fake_dist["new_group_calls"]) == 2  # cached: no second collective


def test_twin_group_spanning_nodes_is_reported(fake_dist):
    fake_dist["hosts"] = ["a", "b", "a", "b"]
    _group, spans = sdma_all_gather.prepare_groups(FakePG((0, 1)))
    assert spans is True


def test_attach_binds_each_unit_to_the_twin_of_its_own_group(fake_dist):
    a, b = FakeModule(FakePG((0, 1))), FakeModule(FakePG((2, 3)))
    assert (
        sdma_all_gather.attach([("single_transformer_blocks.0", a), ("single_transformer_blocks.1", b)]) == 2
    )
    assert a.comm == ("symm", (0, 1)) and b.comm == ("symm", (2, 3))


def test_attach_registers_the_pool_pin_once(fake_dist):
    sdma_all_gather.attach([("x.0", FakeModule(FakePG((0, 1)))), ("x.1", FakeModule(FakePG((0, 1))))])
    assert fake_dist["atexit"] == [sdma_all_gather.pin_symm_mem_pools]


def test_attach_refuses_a_unit_with_several_parameter_groups(fake_dist):
    with pytest.raises(ValueError, match=r"single_transformer_blocks.0 .* 2 FSDP parameter groups"):
        sdma_all_gather.attach([("single_transformer_blocks.0", FakeModule(FakePG((0, 1)), groups=2))])


def test_attach_refuses_a_unit_without_parameter_groups(fake_dist):
    with pytest.raises(ValueError, match="0 FSDP parameter groups"):
        sdma_all_gather.attach([("x.0", FakeModule(FakePG((0, 1)), groups=0))])


def test_attach_logs_the_count_on_rank_0(fake_dist, monkeypatch, caplog):
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    lines = []
    monkeypatch.setattr(sdma_all_gather, "_log_rank_0", lines.append)
    with caplog.at_level(logging.INFO, logger=sdma_all_gather.__name__):
        sdma_all_gather.attach([("x.0", FakeModule(FakePG((0, 1))))])
    assert lines == ["FSDP2/SDMA: copy-engine all-gather (symm) attached to 1 modules"]


def test_a_low_open_file_limit_is_warned_about(monkeypatch):
    import resource

    monkeypatch.setattr(resource, "getrlimit", lambda which: (1024, 524288))
    text = sdma_all_gather.open_file_limit_warning()
    assert "soft open-file limit of 1024" in text and "ulimit -n" in text


@pytest.mark.parametrize("soft", [65536, 524288, -1])
def test_a_high_open_file_limit_is_silent(monkeypatch, soft):
    import resource

    monkeypatch.setattr(
        resource, "getrlimit", lambda which: (resource.RLIM_INFINITY if soft == -1 else soft, 524288)
    )
    assert sdma_all_gather.open_file_limit_warning() is None


def test_attach_warns_on_rank_0_when_the_limit_is_low(fake_dist, monkeypatch, caplog):
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    lines = []
    monkeypatch.setattr(sdma_all_gather, "_log_rank_0", lines.append)
    monkeypatch.setattr(sdma_all_gather, "open_file_limit_warning", lambda: "low limit")
    with caplog.at_level(logging.WARNING, logger=sdma_all_gather.__name__):
        sdma_all_gather.attach([("x.0", FakeModule(FakePG((0, 1))))])
    assert lines[0] == "warning: low limit"
    assert "low limit" in caplog.text


def test_all_gather_runs_on_its_own_group(monkeypatch):
    from torch.distributed.fsdp._fully_shard import _fsdp_collectives

    calls = []

    class FakeSymmMemAllGather:
        def __init__(self, group, backend):
            self._group = group

        def __call__(self, output_tensor, input_tensor, group, async_op=False):
            calls.append((group, async_op))

    monkeypatch.setattr(_fsdp_collectives, "SymmMemAllGather", FakeSymmMemAllGather, raising=False)
    monkeypatch.setattr(sdma_all_gather, "_ALL_GATHER_CLS", None)
    comm = sdma_all_gather._all_gather_class()("twin", "NCCL")
    comm("out", "in", "fsdp-mesh-group", True)
    assert calls == [("twin", True)]


def test_a_torch_without_the_pieces_is_refused(monkeypatch):
    monkeypatch.setattr(dist, "ProcessGroupNCCL", SimpleNamespace(), raising=False)
    with pytest.raises(RuntimeError, match="NCCL_CTA_POLICY_ZERO"):
        sdma_all_gather.require_runtime()


def test_a_torch_without_the_symmetric_memory_pools_is_refused(monkeypatch):
    """``pin_symm_mem_pools`` reads ``_symm_mem_pools`` and does nothing when it is gone, which would bring the abort at
    interpreter exit back without a message: ``require_runtime`` names it instead."""
    from torch.distributed import _symmetric_memory as symm_mem

    monkeypatch.delattr(symm_mem, "_symm_mem_pools", raising=False)
    with pytest.raises(RuntimeError, match=r"_symmetric_memory\._symm_mem_pools"):
        sdma_all_gather.require_runtime()


# ------------------------------------------------------------------------------------------------ apply_fsdp wiring


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(2, 2)


class _Toy(torch.nn.Module):
    """Two kinds of units, like Flux: ``transformer_blocks`` and ``single_transformer_blocks``."""

    def __init__(self):
        super().__init__()
        self.transformer_blocks = torch.nn.ModuleList(_Block() for _ in range(2))
        self.single_transformer_blocks = torch.nn.ModuleList(_Block() for _ in range(3))

    def fsdp_wrap_units(self):
        return list(self.transformer_blocks) + list(self.single_transformer_blocks)

    def activation_checkpoint_units(self):
        return list(self.single_transformer_blocks)


@pytest.fixture
def wrapped(monkeypatch):
    """Recording fake ``fully_shard`` and ``attach``."""
    import torch.distributed.fsdp as tfsdp

    shard_log, attach_log = [], []
    monkeypatch.setattr(
        tfsdp, "fully_shard", lambda module, mesh, mp_policy, reshard_after_forward: shard_log.append(module)
    )
    monkeypatch.setattr(sdma_all_gather, "attach", lambda units: attach_log.append(list(units)) or len(units))
    return shard_log, attach_log


def test_default_attaches_nothing(wrapped):
    shard_log, attach_log = wrapped
    fsdp.apply_fsdp(_Toy(), PMESH)
    assert len(shard_log) == 6 and attach_log == []


def test_selected_units_are_attached_after_every_fully_shard(wrapped):
    shard_log, attach_log = wrapped
    model = _Toy()
    fsdp.apply_fsdp(model, PMESH, all_gather_backend="rccl_sdma", sdma_modules=("single_transformer_blocks",))
    assert len(shard_log) == 6  # five units and the root
    (units,) = attach_log
    assert [n for n, _m in units] == [f"single_transformer_blocks.{i}" for i in range(3)]
    assert [m for _n, m in units] == list(model.single_transformer_blocks)
    assert model not in [m for _n, m in units]  # the root keeps the kernel gather


def test_checkpoint_wrapped_units_are_found_by_the_wrapper_name(wrapped):
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl,
        checkpoint_wrapper,
    )

    shard_log, attach_log = wrapped
    model = _Toy()
    for i, block in enumerate(list(model.single_transformer_blocks)):
        model.single_transformer_blocks[i] = checkpoint_wrapper(
            block, checkpoint_impl=CheckpointImpl.NO_REENTRANT
        )
    # a model that keeps its unit list (fsdp_wrap_units() returns the original blocks): the wrapper is what is sharded
    originals = list(model.transformer_blocks) + [
        m._checkpoint_wrapped_module for m in model.single_transformer_blocks
    ]
    model.fsdp_wrap_units = lambda: originals
    fsdp.apply_fsdp(model, PMESH, all_gather_backend="rccl_sdma", sdma_modules=("single_transformer_blocks",))
    (units,) = attach_log
    assert [n for n, _m in units] == [f"single_transformer_blocks.{i}" for i in range(3)]
    assert all(
        type(m).__name__.startswith("CheckpointWrapper") or hasattr(m, "_checkpoint_wrapped_module")
        for _n, m in units
    )


def test_a_prefix_that_matches_no_unit_is_refused(wrapped):
    with pytest.raises(ValueError, match="matches no FSDP wrap unit"):
        fsdp.apply_fsdp(_Toy(), PMESH, all_gather_backend="rccl_sdma", sdma_modules=("single_blocks",))


def test_modules_with_the_default_backend_are_refused_before_any_wrap(wrapped):
    shard_log, _ = wrapped
    with pytest.raises(ValueError, match="would be ignored"):
        fsdp.apply_fsdp(_Toy(), PMESH, sdma_modules=("single_transformer_blocks",))
    assert shard_log == []


def test_the_build_hook_passes_the_options_through(monkeypatch, wrapped):
    _shard_log, attach_log = wrapped
    monkeypatch.setattr(fsdp, "get_parallel_mesh", lambda: PMESH)
    _load(all_gather_backend="rccl_sdma", sdma_modules="single_transformer_blocks")
    hook = fsdp.FsdpBuildHook()
    assert hook.applies(None, None)
    hook.apply(_Toy(), SimpleNamespace(autocast_dtype=None))
    (units,) = attach_log
    assert len(units) == 3


def test_a_single_process_warns_that_the_keys_are_ignored(monkeypatch, caplog):
    _load(all_gather_backend="rccl_sdma", sdma_modules=["single_transformer_blocks"])
    with caplog.at_level(logging.WARNING):
        assert fsdp.FsdpBuildHook().applies(None, None) is False
    assert "all_gather_backend, sdma_modules ignored" in caplog.text
