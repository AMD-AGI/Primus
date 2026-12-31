###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Unit tests for the copy-engine FSDP2 collectives (``distributed/ce_*.py``), on the CPU.

WHAT THESE ARE DEFENDING:
  The copy-engine all-gather and reduce-scatter must refuse to install without the kernel, the torch
  release and the environment RCCL reads at start-up, and read their module prefixes as written; the
  reduce-scatter reads its debug-check count at install, so that a malformed value fails there.
  Both hook FSDP2's internals, so their patches must also decline, with a warning, on runs that
  shard with DDP or Megatron-FSDP, and under pipeline parallelism, whose stages would not reach the
  vote at the first forward together. They must refuse torch 2.14, where FSDP2's backward all-gathers
  hang, and 2.15 pre-releases, which may lack the fix. A rank that declines must still install the
  hook, which runs only at the root's first lazy init and passes the prefixes, so that it votes: no
  rank attaches unless every rank is ready, has read its units and has rendezvoused. Where a
  symmetric-memory rendezvous fails (torch's legacy ProcessGroupNCCL on ROCm), or FSDP2's internals
  are not what they read, they must leave every unit on RCCL's kernels rather than fail at the first
  all-gather, and name the engine that works. They must still install, with a warning, when HIP has
  fewer than 4 hardware queues, where their stream can share one with compute. Module prefixes match
  whole path components, and units without exactly one parameter group are skipped. The
  reduce-scatter's comm must reduce the chunk every rank sends it (mean, sum or premultiplied sum,
  accumulated in FP32), hand other calls to RCCL as they came, with a warning, register its staging
  buffer again only when it grows, order every call after the previous one's use of that buffer, and
  compare only the process's first n calls with RCCL's, keeping its own result. The collectives
  themselves need several GPUs and are not run here: the comm runs with ``dist``, ``symm_mem`` and
  the CUDA stream calls replaced. The FSDP2 internals the attaching reads (the root's lazy init at
  the first forward, the units' states, their parameter groups, process groups and comm setters)
  are also read from torch's own ``fully_shard``, on one CPU rank with gloo.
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
COLLECTIVES = ["ce_all_gather", "ce_reduce_scatter"]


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
        assert _condition(module_name)(_ctx(fsdp={"pp_size": 1})) is True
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
    def test_declines_without_fsdp2_naming_the_setting(self, module_name, flag, sections, set_option, caplog):
        set_option(flag, True)
        with caplog.at_level("WARNING"):
            assert _condition(module_name)(_ctx(**sections)) is False
        assert any(f"{flag} needs FSDP2" in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize("module_name,flag", CE_PATCHES)
    @pytest.mark.parametrize("pp_size", [2, "2"])
    def test_declines_under_pipeline_parallelism_naming_the_setting(
        self, module_name, flag, pp_size, set_option, caplog
    ):
        set_option(flag, True)
        with caplog.at_level("WARNING"):
            assert _condition(module_name)(_ctx(fsdp={"pp_size": pp_size})) is False
        assert any(f"{flag} does not support pipeline parallelism" in r.getMessage() for r in caplog.records)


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
            ("2.15.0rc1", False),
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

    @pytest.mark.parametrize("value,below", [(None, None), ("2", 2), ("4", None), ("8", None), ("x", None)])
    def test_hw_queues_below_minimum(self, monkeypatch, value, below):
        from primus.backends.automodel.distributed import ce_common

        if value is None:
            monkeypatch.delenv("GPU_MAX_HW_QUEUES", raising=False)
        else:
            monkeypatch.setenv("GPU_MAX_HW_QUEUES", value)
        assert ce_common.hw_queues_below_minimum() == below

    def test_pinning_warns_without_the_pools(self, monkeypatch, caplog):
        from torch.distributed import _symmetric_memory as symm_mem

        from primus.backends.automodel.distributed import ce_common

        monkeypatch.delattr(symm_mem, "_symm_mem_pools", raising=False)
        with caplog.at_level("WARNING"):
            ce_common.pin_symm_mem_pools()
        assert any("_symm_mem_pools" in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize(
        "raised,error",
        [
            (None, None),
            (
                RuntimeError("NCCL host communicator for group 0 not found.\ndetails"),
                "NCCL host communicator for group 0 not found.",
            ),
            (ValueError(""), "ValueError"),
        ],
    )
    def test_rendezvous_error_reports_any_exception_by_its_first_line(self, monkeypatch, raised, error):
        import torch
        from torch.distributed import _symmetric_memory as symm_mem

        from primus.backends.automodel.distributed import ce_common

        empty = torch.empty

        def rendezvous(buf, group):
            if raised is not None:
                raise raised

        monkeypatch.setattr(torch, "empty", lambda *args, device=None, **kwargs: empty(*args, **kwargs))
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "use_mem_pool", lambda pool: contextlib.nullcontext())
        monkeypatch.setattr(symm_mem, "get_mem_pool", lambda device: None)
        monkeypatch.setattr(symm_mem, "rendezvous", rendezvous)
        monkeypatch.setattr(ce_common, "_check_buffers", [])
        group = SimpleNamespace(size=lambda: 4, group_name="0")
        assert ce_common.rendezvous_error(group) == error
        assert len(ce_common._check_buffers) == (1 if error is None else 0)


@pytest.fixture
def installable(monkeypatch):
    """Requirements met on any CPU host; install()'s patching of FSDP2, its exit hook and the debug-check
    count it reads undone afterwards."""
    import torch
    from torch.distributed.fsdp._fully_shard._fsdp_state import FSDPState

    from primus.backends.automodel.distributed import ce_common, ce_reduce_scatter

    monkeypatch.setattr(ce_common, "_installed", {})
    monkeypatch.setattr(ce_reduce_scatter, "_check_calls", [0])
    monkeypatch.setattr(ce_common, "_register_pool_pinning", lambda: None)
    monkeypatch.setattr(FSDPState, "_lazy_init", FSDPState._lazy_init)
    monkeypatch.setattr(ce_common, "kernel_supported", lambda: True)
    monkeypatch.setattr(torch, "__version__", "2.15.0+rocm10.3.0rc0")
    for name, value in ce_common.REQUIRED_ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("GPU_MAX_HW_QUEUES", raising=False)
    return monkeypatch


@pytest.fixture
def hooked(installable):
    """``installable``, with FSDP2's own lazy init and each collective's ``_attach`` replaced by recorders."""
    from torch.distributed.fsdp._fully_shard._fsdp_state import FSDPState

    env = SimpleNamespace(lazy_inits=[], attached=[])
    installable.setattr(FSDPState, "_lazy_init", lambda state: env.lazy_inits.append(state))
    for module_name in COLLECTIVES:
        installable.setattr(
            _collective(module_name),
            "_attach",
            lambda state, prefixes, ready: env.attached.append((state, prefixes, ready)),
        )
    env.lazy_init = lambda state: FSDPState._lazy_init(state)
    return env


class TestCopyEngineInstall:
    @pytest.mark.parametrize("module_name", COLLECTIVES)
    def test_declines_on_torch_2_14(self, module_name, installable):
        import torch

        installable.setattr(torch, "__version__", "2.14.0+rocm10.1.0")
        assert _collective(module_name).install() is False

    @pytest.mark.parametrize("module_name", COLLECTIVES)
    def test_declines_on_old_kernels_naming_the_minimum(self, module_name, installable, caplog):
        from primus.backends.automodel.distributed import ce_common

        installable.setattr(ce_common, "kernel_supported", lambda: False)
        with caplog.at_level("WARNING"):
            assert _collective(module_name).install() is False
        assert any("kernel 6.8 or newer" in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize("module_name", COLLECTIVES)
    @pytest.mark.parametrize("name,value", [("NCCL_CTA_POLICY", "1"), ("NCCL_CUMEM_ENABLE", None)])
    def test_declines_without_the_nccl_environment_naming_it(
        self, module_name, name, value, installable, caplog
    ):
        if value is None:
            installable.delenv(name)
        else:
            installable.setenv(name, value)
        with caplog.at_level("WARNING"):
            assert _collective(module_name).install() is False
        assert any(f"{name}={value}" in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize("module_name", COLLECTIVES)
    @pytest.mark.parametrize("queues,warns", [("2", True), ("4", False), (None, False)])
    def test_installs_and_warns_below_four_hw_queues(self, module_name, queues, warns, installable, caplog):
        if queues is not None:
            installable.setenv("GPU_MAX_HW_QUEUES", queues)
        with caplog.at_level("WARNING"):
            assert _collective(module_name).install() is True
        assert any("GPU_MAX_HW_QUEUES" in r.getMessage() for r in caplog.records) is warns

    @pytest.mark.parametrize("module_name", COLLECTIVES)
    def test_the_hook_attaches_once_at_the_roots_lazy_init(self, module_name, hooked, set_option):
        collective = _collective(module_name)
        set_option(collective.SPEC.modules_setting, "blocks.1, blocks.2")
        assert collective.install() is True
        unit, root = SimpleNamespace(_is_root=False), SimpleNamespace(_is_root=True)
        for state in (unit, root, root):
            hooked.lazy_init(state)
        assert hooked.lazy_inits == [unit, root, root]
        assert hooked.attached == [(root, ["blocks.1", "blocks.2"], True)]

    @pytest.mark.parametrize("module_name", COLLECTIVES)
    def test_a_rank_that_declines_still_installs_the_hook_to_vote(self, module_name, hooked, installable):
        from primus.backends.automodel.distributed import ce_common

        installable.setattr(ce_common, "kernel_supported", lambda: False)
        assert _collective(module_name).install() is False
        root = SimpleNamespace(_is_root=True)
        hooked.lazy_init(root)
        assert hooked.attached == [(root, [], False)]

    def test_a_malformed_debug_check_count_fails_at_install(self, hooked, set_option):
        from primus.backends.automodel.distributed import ce_reduce_scatter

        set_option("primus_perf.fsdp_ce_reduce_scatter_debug_check_calls", "two")
        with pytest.raises(ValueError, match="fsdp_ce_reduce_scatter_debug_check_calls must be an integer"):
            ce_reduce_scatter.install()
        hooked.lazy_init(SimpleNamespace(_is_root=True))
        assert hooked.attached == []

    def test_the_debug_check_count_is_read_at_install(self, installable, fake_comms, set_option):
        from primus.backends.automodel.distributed import ce_reduce_scatter

        counts = []
        installable.setattr(ce_reduce_scatter, "_comm_class", lambda checks: counts.append(checks) or _Comm)
        set_option("primus_perf.fsdp_ce_reduce_scatter_debug_check_calls", "3")
        assert ce_reduce_scatter.install() is True
        set_option("primus_perf.fsdp_ce_reduce_scatter_debug_check_calls", "5")
        root, _ = _fsdp_tree(2, _Group())
        ce_reduce_scatter._attach(root, [], True)
        assert counts == [3]


class _Group:
    group_name = "0"


class _Unit:
    all_gather = reduce_scatter = None

    def set_custom_all_gather(self, comm):
        self.all_gather = comm

    def set_custom_reduce_scatter(self, comm):
        self.reduce_scatter = comm


class _Comm:
    def __init__(self, group, backend="NCCL"):
        self.group = group


def _param_group(group):
    return SimpleNamespace(_all_gather_process_group=group, _reduce_scatter_process_group=group)


def _fsdp_tree(n_units, group, groups_per_unit=None):
    """A root FSDP2 state over units ``blocks.0`` ... that all-gather and reduce-scatter on ``group``;
    ``groups_per_unit`` maps a unit index to its number of parameter groups (default 1)."""
    root_module, units = _Unit(), [_Unit() for _ in range(n_units)]
    root_module.named_modules = lambda: [("", root_module)] + [
        (f"blocks.{i}", u) for i, u in enumerate(units)
    ]
    root = SimpleNamespace(_modules=[root_module])
    states = [
        SimpleNamespace(
            _modules=[u], _fsdp_param_groups=[_param_group(group)] * (groups_per_unit or {}).get(i, 1)
        )
        for i, u in enumerate(units)
    ]
    root._state_ctx = SimpleNamespace(all_states=[root] + states)
    return root, units


@pytest.fixture
def fake_comms(monkeypatch):
    """Both collectives' comms replaced by ``_Comm(group)``, every rendezvous succeeding and every vote
    returning this rank's answer; ``votes`` records them."""
    from primus.backends.automodel.distributed import (
        ce_all_gather,
        ce_common,
        ce_reduce_scatter,
    )

    env = SimpleNamespace(votes=[], answers=None, monkeypatch=monkeypatch)

    def all_ranks(ok):
        env.votes.append(ok)
        return ok if env.answers is None else next(env.answers)

    monkeypatch.setattr(ce_common, "all_ranks", all_ranks)
    monkeypatch.setattr(ce_common, "rendezvous_error", lambda group: None)
    monkeypatch.setattr(ce_all_gather, "_comm_factory", lambda: _Comm)
    monkeypatch.setattr(ce_reduce_scatter, "_comm_class", lambda checks: _Comm)
    return env


KINDS = [("all_gather", "ce_all_gather"), ("reduce_scatter", "ce_reduce_scatter")]


class TestCopyEngineAttach:
    @pytest.mark.parametrize("error", [None, "NCCL host communicator for group 0 not found."])
    @pytest.mark.parametrize("kind,module_name", KINDS)
    def test_attaches_only_where_symmetric_memory_rendezvouses(self, kind, module_name, error, monkeypatch):
        from torch.distributed.fsdp._fully_shard import _fsdp_collectives

        from primus.backends.automodel.distributed import ce_common, ce_reduce_scatter

        votes, group = [], _Group()
        monkeypatch.setattr(ce_common, "all_ranks", lambda ok: votes.append(ok) or ok)
        monkeypatch.setattr(ce_common, "rendezvous_error", lambda g: error)
        if kind == "all_gather":
            monkeypatch.setattr(_fsdp_collectives, "SymmMemAllGather", _Comm, raising=False)
        else:
            monkeypatch.setattr(ce_reduce_scatter, "_comm_class", lambda checks: _Comm)
        root, units = _fsdp_tree(3, group)
        _collective(module_name)._attach(root, [], True)
        comms = [getattr(u, kind) for u in units]
        if error:
            assert comms == [None] * 3
        else:
            assert all(c is comms[0] for c in comms) and comms[0].group is group
        assert votes == [True, error is None]

    @pytest.mark.parametrize("kind,module_name", KINDS)
    def test_prefixes_match_whole_path_components(self, kind, module_name, fake_comms):
        root, units = _fsdp_tree(12, _Group())
        _collective(module_name)._attach(root, ["blocks.1"], True)
        assert [i for i, u in enumerate(units) if getattr(u, kind)] == [1]

    @pytest.mark.parametrize("kind,module_name", KINDS)
    def test_warns_about_prefixes_that_match_no_unit(self, kind, module_name, fake_comms, caplog):
        root, units = _fsdp_tree(3, _Group())
        with caplog.at_level("WARNING"):
            _collective(module_name)._attach(root, ["blocks.1", "blocks.99"], True)
        assert [i for i, u in enumerate(units) if getattr(u, kind)] == [1]
        assert any("blocks.99 matches no FSDP2 unit" in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize("kind,module_name", KINDS)
    def test_warns_when_no_unit_attaches(self, kind, module_name, fake_comms, caplog):
        root, units = _fsdp_tree(3, _Group())
        with caplog.at_level("WARNING"):
            _collective(module_name)._attach(root, ["transformer_blocks"], True)
        assert all(getattr(u, kind) is None for u in units)
        assert any("attached to no FSDP2 unit" in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize("kind,module_name", KINDS)
    def test_skips_units_without_exactly_one_parameter_group(self, kind, module_name, fake_comms, caplog):
        root, units = _fsdp_tree(4, _Group(), groups_per_unit={1: 2, 2: 0})
        with caplog.at_level("INFO"):
            _collective(module_name)._attach(root, [], True)
        assert [i for i, u in enumerate(units) if getattr(u, kind)] == [0, 3]
        assert any("skipped 2 without exactly one parameter group" in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize("kind,module_name", KINDS)
    def test_declines_when_fsdp2_internals_differ(self, kind, module_name, fake_comms, caplog):
        root, units = _fsdp_tree(3, _Group())
        del root._state_ctx.all_states[2]._fsdp_param_groups
        with caplog.at_level("WARNING"):
            _collective(module_name)._attach(root, [], True)
        assert all(getattr(u, kind) is None for u in units)
        assert any("not applied" in r.getMessage() for r in caplog.records)
        assert fake_comms.votes == [False]

    @pytest.mark.parametrize("kind,module_name", KINDS)
    def test_attaches_nothing_when_a_unit_lacks_the_setter(self, kind, module_name, fake_comms):
        root, units = _fsdp_tree(3, _Group())
        root._state_ctx.all_states[3]._modules = [SimpleNamespace()]
        _collective(module_name)._attach(root, [], True)
        assert all(getattr(u, kind) is None for u in units[:2])

    @pytest.mark.parametrize("kind,module_name", KINDS)
    def test_a_rank_that_is_not_ready_only_votes(self, kind, module_name, fake_comms):
        _collective(module_name)._attach(SimpleNamespace(), [], False)
        assert fake_comms.votes == [False]

    @pytest.mark.parametrize("kind,module_name", KINDS)
    @pytest.mark.parametrize(
        "answers,message",
        [([False], "another rank cannot use"), ([True, False], "cannot rendezvous on another rank")],
    )
    def test_attaches_nothing_when_another_rank_cannot(
        self, kind, module_name, answers, message, fake_comms, caplog
    ):
        fake_comms.answers = iter(answers)
        root, units = _fsdp_tree(3, _Group())
        with caplog.at_level("WARNING"):
            _collective(module_name)._attach(root, [], True)
        assert fake_comms.votes == [True] * len(answers)
        assert all(getattr(u, kind) is None for u in units)
        assert any(message in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize("kind,module_name", KINDS)
    def test_rendezvouses_every_group_before_voting(self, kind, module_name, fake_comms):
        from primus.backends.automodel.distributed import ce_common

        first, second, tried = _Group(), _Group(), []
        fake_comms.monkeypatch.setattr(
            ce_common, "rendezvous_error", lambda g: tried.append(g) or ("failed" if g is first else None)
        )
        root, units = _fsdp_tree(2, first)
        root._state_ctx.all_states[2]._fsdp_param_groups = [_param_group(second)]
        _collective(module_name)._attach(root, [], True)
        assert tried == [first, second]
        assert fake_comms.votes == [True, False]
        assert all(getattr(u, kind) is None for u in units)


@pytest.fixture
def real_fsdp2():
    """A one-rank gloo process group and a CPU model whose blocks and root are ``fully_shard``-ed."""
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList(torch.nn.Linear(4, 4) for _ in range(3))
            self.head = torch.nn.Linear(4, 4)

        def forward(self, x):
            for block in self.blocks:
                x = block(x)
            return self.head(x)

    if dist.is_initialized():
        pytest.skip("this process already has a default process group")
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,))
        model = Model()
        for block in model.blocks:
            fully_shard(block, mesh=mesh)
        fully_shard(model, mesh=mesh)
        yield SimpleNamespace(
            model=model,
            root_state=fully_shard.state(model),
            group=mesh.get_group(),
            forward=lambda: model(torch.randn(2, 4)),
        )
    finally:
        dist.destroy_process_group()


class TestCopyEngineOnRealFSDP2:
    @pytest.mark.parametrize("module_name", COLLECTIVES)
    def test_the_hook_attaches_once_at_the_first_forward(self, module_name, installable, real_fsdp2):
        collective, attached = _collective(module_name), []
        installable.setattr(
            collective, "_attach", lambda state, prefixes, ready: attached.append((state, prefixes, ready))
        )
        assert collective.install() is True
        real_fsdp2.forward()
        real_fsdp2.forward()
        assert attached == [(real_fsdp2.root_state, [], True)]

    @pytest.mark.parametrize("prefixes,expected", [([], [0, 1, 2]), (["blocks.1"], [1])])
    @pytest.mark.parametrize("module_name", COLLECTIVES)
    def test_reads_the_units_their_groups_and_setters(self, module_name, prefixes, expected, real_fsdp2):
        from primus.backends.automodel.distributed import ce_common

        real_fsdp2.forward()
        units, not_single_group, unmatched = ce_common._units(
            _collective(module_name).SPEC, real_fsdp2.root_state, prefixes
        )
        blocks = real_fsdp2.model.blocks
        assert [(name, module) for name, module, _ in units] == [(f"blocks.{i}", blocks[i]) for i in expected]
        assert all(group is real_fsdp2.group for _, _, group in units)
        assert not_single_group == [] and unmatched == []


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


WORLD, RANK = 4, 1


def _rank_inputs(shard):
    """Every rank's reduce-scatter input, ``WORLD`` chunks of ``shard``, exact in BF16 and different in
    every chunk. The first element of the chunk this rank reduces is 1 on rank 0 and 2**-8 on the
    others: their FP32 sum rounds to 1.015625, while adding in BF16 would round each step to 1."""
    import torch

    ranks = torch.arange(WORLD, dtype=torch.float32)[:, None]
    inputs = 16 * ranks + torch.arange(WORLD * shard, dtype=torch.float32)
    inputs[:, RANK * shard] = torch.tensor([1.0] + [2.0**-8] * (WORLD - 1))
    return inputs.to(torch.bfloat16)


def _reference(inputs, op):
    """This rank's share of the reduce-scatter of ``inputs``, reduced in float64 and rounded once."""
    import torch
    import torch.distributed as dist

    received = inputs.double().reshape(WORLD, WORLD, -1)[:, RANK]
    if op == dist.ReduceOp.AVG:
        reduced = received.mean(dim=0)
    elif op == dist.ReduceOp.SUM:
        reduced = received.sum(dim=0)
    elif op == dist.ReduceOp.MAX:
        reduced = received.max(dim=0).values
    else:
        reduced = received.sum(dim=0) * op.factor
    return reduced.to(torch.bfloat16)


@pytest.fixture
def rs(monkeypatch):
    """The reduce-scatter's comm on the CPU as rank ``RANK`` of ``WORLD``: ``dist``, ``symm_mem`` and the
    CUDA stream calls replaced by recorders. The all-to-all hands this rank every rank's chunk of
    ``env.inputs``; RCCL's reduce-scatter returns ``_reference`` plus ``env.rccl_offset``."""
    import torch
    import torch.distributed as dist
    from torch.distributed import _symmetric_memory as symm_mem

    from primus.backends.automodel.distributed import ce_common, ce_reduce_scatter

    env = SimpleNamespace(rendezvous=[], all_to_all=0, rccl=[], recorded=[], rccl_offset=0.0, work=object())
    env.side, env.other = _Stream(), _Stream()
    env.current = env.side

    def all_to_all_single(out, inp, group=None):
        env.all_to_all += 1
        assert torch.equal(inp, env.inputs[RANK])
        out.view(WORLD, -1).copy_(env.inputs.reshape(WORLD, WORLD, -1)[:, RANK])

    def reduce_scatter_tensor(out, inp, group=None, op=None, async_op=False):
        env.rccl.append((op, async_op))
        out.copy_(_reference(env.inputs, op) + env.rccl_offset)
        return env.work if async_op else None

    monkeypatch.setattr(symm_mem, "set_backend", lambda backend: None)
    monkeypatch.setattr(symm_mem, "get_mem_pool", lambda device: None)
    monkeypatch.setattr(symm_mem, "rendezvous", lambda buf, group: env.rendezvous.append(buf.numel()))
    monkeypatch.setattr(dist, "barrier", lambda group=None: None)
    monkeypatch.setattr(dist, "all_to_all_single", all_to_all_single)
    monkeypatch.setattr(dist, "reduce_scatter_tensor", reduce_scatter_tensor)
    monkeypatch.setattr(torch.cuda, "use_mem_pool", lambda pool: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: env.current)
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda tensor, stream: env.recorded.append(stream))
    monkeypatch.setattr(ce_common, "_fallbacks_warned", set())
    monkeypatch.setattr(ce_reduce_scatter, "_checked", [0])
    try:
        env.comm_class = ce_reduce_scatter._comm_class
        env.comm_class(0)
    except ImportError as exc:
        pytest.skip(f"this torch's FSDP2 lacks what the comm builds on: {exc}")
    env.group = SimpleNamespace(size=lambda: WORLD, group_name="0")

    def call(comm, op=dist.ReduceOp.AVG, async_op=False, shard=3):
        env.inputs = _rank_inputs(shard)
        out = torch.empty(shard, dtype=torch.bfloat16)
        result = comm(out, env.inputs[RANK].clone(), env.group, op, async_op=async_op)
        return out, result

    env.call = call
    return env


class TestCopyEngineReduceScatterCall:
    @pytest.mark.parametrize(
        "op_name,first", [("AVG", 0.25390625), ("SUM", 1.015625), ("PREMUL_SUM", 0.126953125)]
    )
    def test_reduces_the_chunk_every_rank_sends_in_fp32(self, rs, op_name, first):
        import torch
        import torch.distributed as dist

        op = dist._make_nccl_premul_sum(0.125) if op_name == "PREMUL_SUM" else getattr(dist.ReduceOp, op_name)
        out, result = rs.call(rs.comm_class(0)(rs.group), op=op)
        assert (result, rs.all_to_all, rs.rccl) == (None, 1, [])
        assert torch.equal(out, _reference(rs.inputs, op))
        assert out[0].item() == first

    @pytest.mark.parametrize("case", ["async", "op"])
    def test_hands_other_calls_to_rccl_as_they_came_and_warns_once(self, rs, case, caplog):
        import torch
        import torch.distributed as dist

        op, async_op = {"async": (dist.ReduceOp.AVG, True), "op": (dist.ReduceOp.MAX, False)}[case]
        comm = rs.comm_class(0)(rs.group)
        with caplog.at_level("WARNING"):
            results = [rs.call(comm, op=op, async_op=async_op) for _ in range(2)]
        assert rs.all_to_all == 0 and rs.rccl == [(op, async_op)] * 2
        for out, result in results:
            assert result is (rs.work if async_op else None)
            assert torch.equal(out, _reference(rs.inputs, op))
        assert len([r for r in caplog.records if "use RCCL's reduce-scatter" in r.getMessage()]) == 1

    def test_registers_the_staging_buffer_again_only_when_it_grows(self, rs):
        comm = rs.comm_class(0)(rs.group)
        for shard in (3, 5, 3, 5):
            rs.call(comm, shard=shard)
        assert rs.rendezvous == [WORLD * 3 * 2, WORLD * 5 * 2]

    def test_orders_every_call_after_the_previous_one_on_any_stream(self, rs):
        comm = rs.comm_class(0)(rs.group)
        for stream in (rs.side, rs.other, rs.side):
            rs.current = stream
            rs.call(comm)
        event = comm._staging_free
        assert event.recorded_on == [rs.side, rs.other, rs.side]
        assert (rs.side.waited, rs.other.waited) == ([event], [event])
        assert rs.recorded == [rs.side, rs.other, rs.side]

    def test_debug_check_compares_the_first_n_calls_and_keeps_its_own_result(self, rs, caplog):
        import torch
        import torch.distributed as dist

        rs.rccl_offset = 1.0
        comm = rs.comm_class(2)(rs.group)
        with caplog.at_level("INFO"):
            outs = [rs.call(comm)[0] for _ in range(3)]
        assert len(rs.rccl) == 2
        checks = [r.getMessage() for r in caplog.records if "max |diff| / max |RCCL|" in r.getMessage()]
        assert len(checks) == 2 and not any(m.endswith("= 0.00e+00") for m in checks)
        assert all(torch.equal(out, _reference(rs.inputs, dist.ReduceOp.AVG)) for out in outs)

    def test_debug_check_counts_the_calls_of_the_whole_process(self, rs):
        first, second = rs.comm_class(2)(rs.group), rs.comm_class(2)(rs.group)
        for comm in (first, second, first):
            rs.call(comm)
        assert len(rs.rccl) == 2
