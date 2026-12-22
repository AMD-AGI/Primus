###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Unit tests for the copy-engine FSDP2 collectives (``distributed/ce_*.py``), on the CPU.

WHAT THESE ARE DEFENDING:
  The copy-engine all-gather and reduce-scatter must refuse to install without the kernel and the
  environment RCCL reads at start-up, and read their module prefixes as written. Both hook FSDP2's
  internals, so their patches must also decline on runs that shard with DDP or Megatron-FSDP, where
  they would do nothing while logging that they are installed. They must refuse torch 2.14, where
  FSDP2's backward all-gathers hang. Where a symmetric-memory rendezvous fails (torch's legacy
  ProcessGroupNCCL on ROCm), or FSDP2's internals are not what they read, they must leave every unit
  on RCCL's kernels rather than fail at the first all-gather, and name the engine that works. They
  must still install, with a warning, when HIP has fewer than 4 hardware queues, where their stream
  can share one with compute. Module prefixes match whole path components, and units without
  exactly one parameter group are skipped. The reduce-scatter's comm must reduce the ranks' copies
  (mean or sum) over the right axis, hand other calls to RCCL with a warning, register its staging
  buffer again only when it grows, order every call after the previous one's use of that buffer,
  and compare only the first n calls with RCCL's. The collectives themselves need several GPUs and
  are not run here: the reduce-scatter's comm runs with ``dist``, ``symm_mem`` and the CUDA stream
  calls replaced.
"""

import contextlib
import importlib
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")

from primus.core.patches import PatchContext  # noqa: E402

CE_PATCHES = [
    ("fsdp_ce_all_gather_patches", "primus_perf.fsdp_ce_all_gather"),
    ("fsdp_ce_reduce_scatter_patches", "primus_perf.fsdp_ce_reduce_scatter"),
]


def _ctx(**sections):
    params = SimpleNamespace(**{name: SimpleNamespace(**keys) for name, keys in sections.items()})
    return PatchContext(
        backend="automodel",
        phase="before_train",
        extra={"module_config": SimpleNamespace(params=params)},
    )


def _condition(module_name):
    return importlib.import_module(f"primus.backends.automodel.patches.{module_name}")._enabled


def _collective(module_name):
    return importlib.import_module(f"primus.backends.automodel.distributed.{module_name}")


class TestCopyEngineConditions:
    @pytest.mark.parametrize("module_name,flag", CE_PATCHES)
    def test_off_by_default(self, module_name, flag):
        assert _condition(module_name)(_ctx(fsdp={})) is False

    @pytest.mark.parametrize("module_name,flag", CE_PATCHES)
    def test_applies_to_fsdp2(self, module_name, flag, set_option):
        set_option(flag, True)
        assert _condition(module_name)(_ctx(fsdp={})) is True
        assert _condition(module_name)(_ctx()) is True

    @pytest.mark.parametrize("module_name,flag", CE_PATCHES)
    @pytest.mark.parametrize(
        "sections",
        [
            {"fsdp": {"backend": "megatron_fsdp"}},
            {"fsdp": {"backend": "mfsdp"}},
            {"ddp": {"backend": "nccl"}},
        ],
    )
    def test_declines_without_fsdp2(self, module_name, flag, sections, set_option):
        set_option(flag, True)
        assert _condition(module_name)(_ctx(**sections)) is False


class TestCopyEngineHelpers:
    def test_mismatched_env_names_what_is_wrong(self, monkeypatch):
        from primus.backends.automodel.distributed import ce_common

        monkeypatch.setenv("NCCL_CTA_POLICY", "1")
        monkeypatch.delenv("NCCL_CUMEM_ENABLE", raising=False)
        assert ce_common.mismatched_env() == ["NCCL_CTA_POLICY=1", "NCCL_CUMEM_ENABLE=None"]
        monkeypatch.setenv("NCCL_CTA_POLICY", "2")
        monkeypatch.setenv("NCCL_CUMEM_ENABLE", "1")
        assert ce_common.mismatched_env() == []

    def test_module_prefixes(self):
        from primus.backends.automodel.distributed import ce_common

        assert ce_common.module_prefixes("") == []
        assert ce_common.module_prefixes(" transformer_blocks, single_transformer_blocks.0 ,") == [
            "transformer_blocks",
            "single_transformer_blocks.0",
        ]

    @pytest.mark.parametrize(
        "release,ok", [("6.8.0-138-generic", True), ("6.11.2", True), ("5.15.0-91", False)]
    )
    def test_kernel_supported(self, monkeypatch, release, ok):
        from primus.backends.automodel.distributed import ce_common

        monkeypatch.setattr(ce_common.platform, "release", lambda: release)
        assert ce_common.kernel_supported() is ok

    @pytest.mark.parametrize(
        "version,ok",
        [
            ("2.14.0+rocm10.1.0", False),
            ("2.15.0a0+git1234567", False),
            ("2.15.0+rocm10.3.0rc0", True),
            ("2.16.0a0+rocm10.3.0a20261111", True),
        ],
    )
    def test_torch_supported(self, monkeypatch, version, ok):
        import torch

        from primus.backends.automodel.distributed import ce_common

        monkeypatch.setattr(torch, "__version__", version)
        assert ce_common.torch_supported() is ok

    @pytest.mark.parametrize("engine,names_fix", [("ProcessGroupNCCL", True), ("ProcessGroupNCCL2", False)])
    def test_legacy_engine_hint(self, engine, names_fix):
        from primus.backends.automodel.distributed import ce_common

        group = SimpleNamespace(_get_backend=lambda device: type(engine, (), {})())
        assert ("TORCH_DIST_USE_NCCL2=1" in ce_common.legacy_engine_hint(group)) is names_fix
        assert ce_common.legacy_engine_hint(_Group()) == ""

    @pytest.mark.parametrize("value,few", [(None, None), ("2", 2), ("4", None), ("8", None), ("x", None)])
    def test_few_hw_queues(self, monkeypatch, value, few):
        from primus.backends.automodel.distributed import ce_common

        if value is None:
            monkeypatch.delenv("GPU_MAX_HW_QUEUES", raising=False)
        else:
            monkeypatch.setenv("GPU_MAX_HW_QUEUES", value)
        assert ce_common.few_hw_queues() == few

    def test_pinning_warns_without_the_pools(self, monkeypatch, caplog):
        from torch.distributed import _symmetric_memory as symm_mem

        from primus.backends.automodel.distributed import ce_common

        monkeypatch.delattr(symm_mem, "_symm_mem_pools", raising=False)
        with caplog.at_level("WARNING"):
            ce_common.pin_symm_mem_pools()
        assert any("_symm_mem_pools" in r.getMessage() for r in caplog.records)


@pytest.fixture
def installable(monkeypatch):
    """Requirements met on any CPU host; install()'s patching of FSDP2 and its exit hook undone afterwards."""
    import torch
    from torch.distributed.fsdp._fully_shard._fsdp_state import FSDPState

    from primus.backends.automodel.distributed import ce_common

    monkeypatch.setattr(ce_common, "_installed", set())
    monkeypatch.setattr(ce_common, "_register_pool_pinning", lambda: None)
    monkeypatch.setattr(FSDPState, "_lazy_init", FSDPState._lazy_init)
    monkeypatch.setattr(ce_common, "kernel_supported", lambda: True)
    monkeypatch.setattr(torch, "__version__", "2.15.0+rocm10.3.0rc0")
    for name, value in ce_common.REQUIRED_ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("GPU_MAX_HW_QUEUES", raising=False)
    return monkeypatch


class TestCopyEngineInstall:
    @pytest.mark.parametrize("module_name", ["ce_all_gather", "ce_reduce_scatter"])
    def test_declines_on_torch_2_14(self, module_name, installable):
        import torch

        installable.setattr(torch, "__version__", "2.14.0+rocm10.1.0")
        assert _collective(module_name).install() is False

    @pytest.mark.parametrize("module_name", ["ce_all_gather", "ce_reduce_scatter"])
    def test_declines_on_old_kernels_naming_the_minimum(self, module_name, installable, caplog):
        from primus.backends.automodel.distributed import ce_common

        installable.setattr(ce_common, "kernel_supported", lambda: False)
        with caplog.at_level("WARNING"):
            assert _collective(module_name).install() is False
        assert any("kernel 6.8 or newer" in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize("module_name", ["ce_all_gather", "ce_reduce_scatter"])
    @pytest.mark.parametrize("queues,warns", [("2", True), ("4", False), (None, False)])
    def test_installs_and_warns_below_four_hw_queues(self, module_name, queues, warns, installable, caplog):
        if queues is not None:
            installable.setenv("GPU_MAX_HW_QUEUES", queues)
        with caplog.at_level("WARNING"):
            assert _collective(module_name).install() is True
        assert any("GPU_MAX_HW_QUEUES" in r.getMessage() for r in caplog.records) is warns


class _Group:
    group_name = "0"


class _Unit:
    all_gather = reduce_scatter = None

    def set_custom_all_gather(self, comm):
        self.all_gather = comm

    def set_custom_reduce_scatter(self, comm):
        self.reduce_scatter = comm


def _fsdp_tree(n_units, group, groups_per_unit=None):
    """A root FSDP2 state over units ``blocks.0`` ... that all-gather and reduce-scatter on ``group``;
    ``groups_per_unit`` maps a unit index to its number of parameter groups (default 1)."""
    root_module, units = _Unit(), [_Unit() for _ in range(n_units)]
    root_module.named_modules = lambda: [("", root_module)] + [
        (f"blocks.{i}", u) for i, u in enumerate(units)
    ]
    param_group = SimpleNamespace(_all_gather_process_group=group, _reduce_scatter_process_group=group)
    root = SimpleNamespace(_modules=[root_module])
    states = [
        SimpleNamespace(_modules=[u], _fsdp_param_groups=[param_group] * (groups_per_unit or {}).get(i, 1))
        for i, u in enumerate(units)
    ]
    root._state_ctx = SimpleNamespace(all_states=[root] + states)
    return root, units


@pytest.fixture
def fake_comms(monkeypatch):
    """Both collectives' comms replaced by ("<kind>", group) and every rendezvous succeeding."""
    from primus.backends.automodel.distributed import (
        ce_all_gather,
        ce_common,
        ce_reduce_scatter,
    )

    monkeypatch.setattr(ce_common, "rendezvous_error", lambda group: None)
    monkeypatch.setattr(ce_all_gather, "_comm_factory", lambda: lambda group: ("all_gather", group))
    monkeypatch.setattr(
        ce_reduce_scatter, "_comm_class", lambda checks: lambda group: ("reduce_scatter", group)
    )
    return monkeypatch


KINDS = [("all_gather", "ce_all_gather"), ("reduce_scatter", "ce_reduce_scatter")]


class TestCopyEngineAttach:
    @pytest.mark.parametrize("error", [None, "NCCL host communicator for group 0 not found."])
    @pytest.mark.parametrize("kind", ["all_gather", "reduce_scatter"])
    def test_attaches_only_where_symmetric_memory_rendezvouses(self, kind, error, monkeypatch):
        from torch.distributed.fsdp._fully_shard import _fsdp_collectives

        from primus.backends.automodel.distributed import (
            ce_all_gather,
            ce_common,
            ce_reduce_scatter,
        )

        group = _Group()
        monkeypatch.setattr(ce_common, "rendezvous_error", lambda g: error)
        if kind == "all_gather":
            if not hasattr(_fsdp_collectives, "SymmMemAllGather"):
                pytest.skip("this torch's FSDP2 has no SymmMemAllGather")
            monkeypatch.setattr(_fsdp_collectives, "SymmMemAllGather", lambda g, backend: ("all_gather", g))
        else:
            monkeypatch.setattr(
                ce_reduce_scatter, "_comm_class", lambda checks: lambda g: ("reduce_scatter", g)
            )
        root, units = _fsdp_tree(3, group)
        (ce_all_gather if kind == "all_gather" else ce_reduce_scatter)._attach(root, [])
        assert [getattr(u, kind) for u in units] == [None if error else (kind, group)] * 3

    @pytest.mark.parametrize("kind,module_name", KINDS)
    def test_prefixes_match_whole_path_components(self, kind, module_name, fake_comms):
        group = _Group()
        root, units = _fsdp_tree(12, group)
        _collective(module_name)._attach(root, ["blocks.1"])
        assert [i for i, u in enumerate(units) if getattr(u, kind)] == [1]

    @pytest.mark.parametrize("kind,module_name", KINDS)
    def test_warns_about_prefixes_that_match_no_unit(self, kind, module_name, fake_comms, caplog):
        root, units = _fsdp_tree(3, _Group())
        with caplog.at_level("WARNING"):
            _collective(module_name)._attach(root, ["blocks.1", "blocks.99"])
        assert [i for i, u in enumerate(units) if getattr(u, kind)] == [1]
        assert any("blocks.99 matches no FSDP2 unit" in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize("kind,module_name", KINDS)
    def test_warns_when_no_unit_attaches(self, kind, module_name, fake_comms, caplog):
        root, units = _fsdp_tree(3, _Group())
        with caplog.at_level("WARNING"):
            _collective(module_name)._attach(root, ["transformer_blocks"])
        assert all(getattr(u, kind) is None for u in units)
        assert any("attached to no FSDP2 unit" in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize("kind,module_name", KINDS)
    def test_skips_units_without_exactly_one_parameter_group(self, kind, module_name, fake_comms, caplog):
        root, units = _fsdp_tree(4, _Group(), groups_per_unit={1: 2, 2: 0})
        with caplog.at_level("INFO"):
            _collective(module_name)._attach(root, [])
        assert [i for i, u in enumerate(units) if getattr(u, kind)] == [0, 3]
        assert any("skipped 2 without exactly one parameter group" in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize("kind,module_name", KINDS)
    def test_declines_when_fsdp2_internals_differ(self, kind, module_name, fake_comms, caplog):
        root, units = _fsdp_tree(3, _Group())
        del root._state_ctx.all_states[2]._fsdp_param_groups
        with caplog.at_level("WARNING"):
            _collective(module_name)._attach(root, [])
        assert all(getattr(u, kind) is None for u in units)
        assert any("not applied" in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize("kind,module_name", KINDS)
    def test_attaches_nothing_when_a_unit_lacks_the_setter(self, kind, module_name, fake_comms):
        root, units = _fsdp_tree(3, _Group())
        bare = SimpleNamespace()
        root._state_ctx.all_states[3]._modules = [bare]
        _collective(module_name)._attach(root, [])
        assert all(getattr(u, kind) is None for u in units[:2])


class _Stream:
    def __init__(self):
        self.waited = []

    def wait_event(self, event):
        self.waited.append(event)


class _Event:
    def __init__(self, *args, **kwargs):
        self.recorded_on = []

    def record(self, stream=None):
        self.recorded_on.append(stream)


WORLD = 4


@pytest.fixture
def rs(monkeypatch):
    """The reduce-scatter's comm on the CPU, over a group of ``WORLD`` ranks: ``dist``, ``symm_mem`` and
    the CUDA stream calls replaced by recorders. The all-to-all writes ``env.received`` (one row per rank:
    the chunks this rank would receive) into the staging buffer; RCCL's reduce-scatter zero-fills."""
    import torch
    import torch.distributed as dist
    from torch.distributed import _symmetric_memory as symm_mem

    from primus.backends.automodel.distributed import ce_reduce_scatter

    env = SimpleNamespace(rendezvous=[], all_to_all=0, rccl=[], received=None)
    env.default, env.side, env.other = _Stream(), _Stream(), _Stream()
    env.current = env.side

    def all_to_all_single(out, inp, group=None):
        env.all_to_all += 1
        out.copy_(env.received.reshape(-1).to(out.dtype))

    def reduce_scatter_tensor(out, inp, group=None, op=None, async_op=False):
        env.rccl.append((op, async_op))
        out.zero_()

    monkeypatch.setattr(symm_mem, "set_backend", lambda backend: None)
    monkeypatch.setattr(symm_mem, "get_mem_pool", lambda device: None)
    monkeypatch.setattr(symm_mem, "rendezvous", lambda buf, group: env.rendezvous.append(buf.numel()))
    monkeypatch.setattr(dist, "barrier", lambda group=None: None)
    monkeypatch.setattr(dist, "all_to_all_single", all_to_all_single)
    monkeypatch.setattr(dist, "reduce_scatter_tensor", reduce_scatter_tensor)
    monkeypatch.setattr(torch.cuda, "use_mem_pool", lambda pool: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: env.current)
    monkeypatch.setattr(torch.cuda, "default_stream", lambda: env.default)
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(ce_reduce_scatter, "_fallbacks_logged", set())
    try:
        env.comm_class = ce_reduce_scatter._comm_class
        env.comm_class(0)
    except ImportError as exc:
        pytest.skip(f"this torch's FSDP2 lacks what the comm builds on: {exc}")
    env.group = SimpleNamespace(size=lambda: WORLD, group_name="0")

    def call(comm, shard, op=dist.ReduceOp.AVG, async_op=False, received=None):
        env.received = (
            received
            if received is not None
            else torch.arange(WORLD * shard, dtype=torch.float32).reshape(WORLD, -1)
        )
        out = torch.empty(shard, dtype=torch.bfloat16)
        comm(out, torch.zeros(WORLD * shard, dtype=torch.bfloat16), env.group, op, async_op=async_op)
        return out

    env.call = call
    return env


class TestCopyEngineReduceScatterCall:
    @pytest.mark.parametrize("op_name,reduce", [("AVG", "mean"), ("SUM", "sum")])
    def test_reduces_the_ranks_copies(self, rs, op_name, reduce):
        import torch
        import torch.distributed as dist

        comm = rs.comm_class(0)(rs.group)
        received = torch.tensor([[1.0, 2.0, 3.0], [5.0, 6.0, 7.0], [9.0, 10.0, 11.0], [13.0, 14.0, 15.0]])
        out = rs.call(comm, 3, op=getattr(dist.ReduceOp, op_name), received=received)
        assert torch.equal(out, getattr(received, reduce)(dim=0).to(torch.bfloat16))
        assert (rs.all_to_all, rs.rccl) == (1, [])

    @pytest.mark.parametrize("case", ["async", "op", "default_stream"])
    def test_hands_other_calls_to_rccl_and_warns_once(self, rs, case, caplog):
        import torch.distributed as dist

        comm = rs.comm_class(0)(rs.group)
        kwargs = {"async": {"async_op": True}, "op": {"op": dist.ReduceOp.MAX}, "default_stream": {}}[case]
        if case == "default_stream":
            rs.current = rs.default
        with caplog.at_level("WARNING"):
            rs.call(comm, 3, **kwargs)
            rs.call(comm, 3, **kwargs)
        assert rs.all_to_all == 0 and len(rs.rccl) == 2
        assert len([r for r in caplog.records if "use RCCL's reduce-scatter" in r.getMessage()]) == 1

    def test_registers_the_staging_buffer_again_only_when_it_grows(self, rs):
        comm = rs.comm_class(0)(rs.group)
        for shard in (3, 5, 3, 5):
            rs.call(comm, shard)
        assert rs.rendezvous == [WORLD * 3 * 2, WORLD * 5 * 2]

    def test_waits_for_the_previous_call_on_any_stream(self, rs):
        comm = rs.comm_class(0)(rs.group)
        rs.call(comm, 3)
        rs.current = rs.other
        rs.call(comm, 3)
        rs.current = rs.side
        rs.call(comm, 3)
        event = comm._staging_free
        assert event.recorded_on == [rs.side, rs.other, rs.side]
        assert (rs.side.waited, rs.other.waited) == ([event], [event])

    def test_debug_check_compares_only_the_first_n_calls(self, rs, caplog):
        comm = rs.comm_class(2)(rs.group)
        with caplog.at_level("INFO"):
            for _ in range(3):
                rs.call(comm, 3)
        assert len(rs.rccl) == 2
        assert len([r for r in caplog.records if "max |diff| / max |RCCL|" in r.getMessage()]) == 2
