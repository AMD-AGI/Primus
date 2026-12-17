###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""CPU tests for the FLUX copy-engine weight all-gather (``primus_perf.flux_fsdp_copy_engine_gather``).

FSDP modules are stand-ins with ``set_custom_all_gather`` and ``_get_fsdp_state``, the two members
``install`` uses; the all-gather objects, the node check and the exit hook are stubbed, so nothing here
needs a GPU or a process group.
"""

import logging
import sys
import types

import pytest

from primus.backends.automodel.models.flux import copy_engine_gather as gather
from primus.backends.automodel.models.flux import parallelize as flux
from primus.core.utils import fsdp_copy_engine_gather as common
from tests.unit_tests.backends.automodel.parallelize._support import (
    FakeMeshContext,
    install_stub_automodel,
)

DUAL_BLOCKS, SINGLE_BLOCKS = 19, 38
FSDP_MODULES = DUAL_BLOCKS + SINGLE_BLOCKS + 1  # every block, then the root


class FakeFSDPModule:
    def __init__(self, groups=1, prefetch=None, backward_prefetch=None):
        self.calls = []
        self._groups = [types.SimpleNamespace(_all_gather_process_group=f"pg{i}") for i in range(groups)]
        self._prefetch = prefetch
        self._backward_prefetch = backward_prefetch

    def _get_fsdp_state(self):
        state = types.SimpleNamespace(_fsdp_param_groups=self._groups)
        if self._prefetch is not None:
            state._states_to_forward_prefetch = self._prefetch
        if self._backward_prefetch is not None:
            state._states_to_backward_prefetch = self._backward_prefetch
        return state

    def set_custom_all_gather(self, comm):
        self.calls.append(comm)


class FakeFlux:
    """A FLUX shaped like AutoModel leaves it: a sharded root and one FSDP module per block."""

    def __init__(self, multi_group=()):
        self.root = FakeFSDPModule()
        self.blocks = {}
        lists = (("transformer_blocks", DUAL_BLOCKS), ("single_transformer_blocks", SINGLE_BLOCKS))
        for attr, count in lists:
            for i in range(count):
                name = f"{attr}.{i}"
                self.blocks[name] = FakeFSDPModule(groups=2 if name in multi_group else 1)

    def named_modules(self):
        yield "", self.root
        yield "transformer_blocks", object()  # the ModuleLists are not FSDP modules
        for name, module in self.blocks.items():
            yield name, module
            yield f"{name}._checkpoint_wrapped_module", object()

    def fsdp_modules(self):
        return [self.root, *self.blocks.values()]


@pytest.fixture
def stubs(monkeypatch):
    """Stub the all-gather objects and everything collective or process-wide."""
    made = []
    monkeypatch.setattr(gather, "_rank", lambda: 0)
    monkeypatch.setattr(gather, "_copy_spans_nodes", lambda group: False)
    monkeypatch.setattr(gather, "_pin_pools_at_exit", lambda: None)
    monkeypatch.setattr(gather, "_copy_all_gather", lambda: made.append("copy") or "copy-comm")
    monkeypatch.setattr(
        gather, "_symm_all_gather", lambda group: made.append(("symm", group)) or ("symm", group)
    )
    monkeypatch.setattr(gather, "_reported_fallbacks", set())
    # The shared symmetric-buffer ring is process-wide state: give each test a fresh one.
    monkeypatch.setattr(common, "_SYMM_RING_SIZE", common._SYMM_RING_MIN)
    monkeypatch.setattr(common, "_SYMM_RINGS", {})
    return made


def install_line(caplog):
    prefix = gather.LOG_PREFIX + " installed"
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith(prefix)]
    assert len(lines) == 1, lines
    return lines[0]


class TestSidecar:
    @pytest.fixture
    def automodel(self, monkeypatch):
        return install_stub_automodel(monkeypatch)

    @pytest.mark.parametrize("value", [None, False, "false", "off", ""])
    def test_key_off_installs_nothing(self, automodel, set_option, monkeypatch, stubs, caplog, value):
        """With the key off the sidecar class and its logs are today's: install is never called."""
        called = []
        monkeypatch.setattr(gather, "install", lambda *a, **k: called.append(a))
        set_option(gather.KEY, value)
        flux.install()
        parallelizer = automodel.registry["FluxTransformer2DModel"]
        assert "CopyEngineGather" not in type(parallelizer).__name__
        model = FakeFlux()
        with caplog.at_level(logging.INFO):
            parallelizer.parallelize(model, FakeMeshContext())
        assert called == []
        assert all(m.calls == [] for m in model.fsdp_modules())
        assert gather.LOG_PREFIX not in caplog.text

    @pytest.mark.parametrize("value, impl", [("copy", "copy"), ("symm", "symm"), (True, "symm")])
    def test_key_on_installs_once_per_fsdp_module_after_upstream(
        self, automodel, set_option, stubs, caplog, value, impl
    ):
        set_option(gather.KEY, value)
        flux.install()
        model = FakeFlux()
        context = FakeMeshContext()
        with caplog.at_level(logging.INFO):
            automodel.registry["FluxTransformer2DModel"].parallelize(model, context)
        assert automodel.parallelize == [context], "upstream parallelizes first, unchanged"
        assert [len(m.calls) for m in model.fsdp_modules()] == [1] * FSDP_MODULES
        assert len(stubs) == FSDP_MODULES
        if impl == "symm":
            assert all(m.calls[0] == ("symm", "pg0") for m in model.fsdp_modules())
        else:
            assert all(m.calls[0] == "copy-comm" for m in model.fsdp_modules())
        assert install_line(caplog) == f"{gather.LOG_PREFIX} installed on 58 of 58 FSDP modules ({impl})"

    @pytest.mark.parametrize("reshard, slots", [(True, 5), (False, 3)])
    def test_the_sidecar_passes_the_configured_reshard_setting(
        self, automodel, set_option, stubs, reshard, slots
    ):
        set_option(gather.KEY, "symm")
        flux.install()
        model = FakeFlux()
        model.blocks["transformer_blocks.0"]._backward_prefetch = ["b"] * 3
        context = FakeMeshContext(strategy_config=types.SimpleNamespace(reshard_after_forward=reshard))
        automodel.registry["FluxTransformer2DModel"].parallelize(model, context)
        assert common._SYMM_RING_SIZE == slots

    @pytest.mark.parametrize("value", ["auto", "sym", "2"])
    def test_a_misspelt_value_stops_the_run_from_the_install_path(self, automodel, set_option, value):
        """``run_patches`` swallows an ``Exception`` from a patch and trains on without it, here without the
        block-checkpointing sidecar, so a misspelt value must leave install as ``SystemExit``."""
        set_option(gather.KEY, value)
        with pytest.raises(SystemExit, match="copy, symm, true or false"):
            flux.install()
        assert "FluxTransformer2DModel" not in automodel.registry


class TestInstall:
    def test_multi_group_modules_are_skipped_and_named(self, stubs, caplog):
        model = FakeFlux(multi_group=("transformer_blocks.3", "single_transformer_blocks.7"))
        with caplog.at_level(logging.INFO):
            assert gather.install(model, "copy")[:2] == (56, 58)
        assert model.blocks["transformer_blocks.3"].calls == []
        assert model.blocks["single_transformer_blocks.7"].calls == []
        assert install_line(caplog) == (
            f"{gather.LOG_PREFIX} installed on 56 of 58 FSDP modules (copy); not on 2: "
            "more than one parameter group (transformer_blocks.3, single_transformer_blocks.7)"
        )

    def test_module_prefixes_select_like_fsdp_sdma_modules(self, stubs, caplog):
        model = FakeFlux()
        with caplog.at_level(logging.INFO):
            installed, total, skipped = gather.install(model, "symm", ("single_transformer_blocks",))
        assert (installed, total) == (SINGLE_BLOCKS, FSDP_MODULES)
        assert model.root.calls == [] and model.blocks["transformer_blocks.0"].calls == []
        expected = ["<root>"] + [f"transformer_blocks.{i}" for i in range(DUAL_BLOCKS)]
        assert skipped == {f"not in {gather.MODULES_KEY}": expected}
        assert install_line(caplog) == (
            f"{gather.LOG_PREFIX} installed on 38 of 58 FSDP modules (symm); not on 20: "
            f"not in {gather.MODULES_KEY} (<root>, transformer_blocks.0, transformer_blocks.1, "
            "transformer_blocks.2, transformer_blocks.3, transformer_blocks.4, transformer_blocks.5, "
            "transformer_blocks.6 and 12 more)"
        )

    def test_a_rejected_module_is_reported_not_raised(self, stubs, caplog):
        model = FakeFlux()

        def reject(comm):
            raise ValueError("set_custom_all_gather is not supported with multiple param groups")

        model.root.set_custom_all_gather = reject
        with caplog.at_level(logging.INFO):
            assert gather.install(model, "copy")[:2] == (57, 58)
        assert install_line(caplog).endswith(
            "; not on 1: set_custom_all_gather failed: "
            "set_custom_all_gather is not supported with multiple param groups (<root>)"
        )

    def test_symm_without_explicit_prefetch_keeps_three_ring_slots(self, stubs, caplog):
        with caplog.at_level(logging.INFO):
            gather.install(FakeFlux(), "symm")
        assert common._SYMM_RING_SIZE == 3
        assert "symmetric-buffer ring" not in caplog.text

    def test_symm_sizes_the_ring_from_the_deepest_forward_prefetch_chain(self, stubs, caplog):
        model = FakeFlux()
        model.blocks["transformer_blocks.0"]._prefetch = ["next", "next-but-one"]
        model.blocks["transformer_blocks.1"]._prefetch = ["next"]
        with caplog.at_level(logging.INFO):
            gather.install(model, "symm")
        assert common._SYMM_RING_SIZE == 4
        assert f"{gather.LOG_PREFIX} symmetric-buffer ring of 4 slots" in caplog.text

    @pytest.mark.parametrize(
        "forward, backward, reshard, slots",
        [
            (2, None, False, 4),  # forward prefetch only
            (2, None, True, 4),
            (2, 3, True, 5),  # backward deeper and it gathers: the ring grows
            (2, 3, None, 5),  # AutoModel's per-layer heuristic re-gathers too
            (2, 3, False, 4),  # backward deeper but nothing gathers in it: unchanged
            (3, 2, True, 5),  # forward deeper: unchanged by the backward
            (None, None, True, 3),  # no attribute recorded: depth 0, three slots
            (None, None, False, 3),
        ],
    )
    def test_symm_ring_covers_the_deeper_prefetch_that_gathers(
        self, stubs, caplog, forward, backward, reshard, slots
    ):
        model = FakeFlux()
        block = model.blocks["transformer_blocks.0"]
        if forward is not None:
            block._prefetch = ["f"] * forward
        if backward is not None:
            block._backward_prefetch = ["b"] * backward
        with caplog.at_level(logging.INFO):
            gather.install(model, "symm", reshard_after_forward=reshard)
        assert common._SYMM_RING_SIZE == slots

    def test_regathers_in_backward_follows_the_reshard_setting(self):
        assert [gather.regathers_in_backward(v) for v in (False, True, None, 2)] == [False, True, True, True]

    def test_copy_does_not_touch_the_ring(self, stubs):
        model = FakeFlux()
        model.blocks["transformer_blocks.0"]._prefetch = ["a", "b", "c"]
        gather.install(model, "copy")
        assert common._SYMM_RING_SIZE == 3

    def test_only_rank_0_logs_the_install_line(self, stubs, monkeypatch, caplog):
        monkeypatch.setattr(gather, "_rank", lambda: 3)
        with caplog.at_level(logging.INFO):
            gather.install(FakeFlux(), "copy")
        assert gather.LOG_PREFIX not in caplog.text

    def test_copy_across_nodes_is_rejected(self, stubs, monkeypatch):
        monkeypatch.setattr(gather, "_copy_spans_nodes", lambda group: True)
        with pytest.raises(ValueError, match="cannot reach GPUs on other nodes"):
            gather.install(FakeFlux(), "copy")

    def test_unknown_impl_is_rejected(self, stubs):
        with pytest.raises(ValueError, match="must be one of"):
            gather.install(FakeFlux(), "auto")


class TestFallbackVisibility:
    @pytest.mark.parametrize("impl", ["copy", "symm"])
    def test_install_does_not_look_for_primus_turbo(self, stubs, monkeypatch, caplog, impl):
        """Installing predicts no fallback: it neither imports a Primus-Turbo module nor logs one. The
        reasons come from the gather itself at its first call."""
        for name in [m for m in sys.modules if m == "primus_turbo" or m.startswith("primus_turbo.")]:
            monkeypatch.delitem(sys.modules, name)
        monkeypatch.setitem(sys.modules, "primus_turbo", None)  # an import of any of its modules raises
        with caplog.at_level(logging.WARNING):
            gather.install(FakeFlux(), impl)
        assert gather.FALLBACK_MARK not in caplog.text

    def test_each_new_runtime_fallback_reason_is_logged_once(self, monkeypatch, caplog):
        monkeypatch.setattr(gather, "_reported_fallbacks", set())
        reasons = set()
        with caplog.at_level(logging.WARNING):
            gather.report_new_fallbacks(reasons)
            reasons.add("the process group has no name")
            gather.report_new_fallbacks(reasons)
            gather.report_new_fallbacks(reasons)
        lines = [r.getMessage() for r in caplog.records]
        assert lines == [
            f"{gather.FALLBACK_MARK}: plain all-gather on RCCL kernels, not the copy engines: "
            "the process group has no name"
        ]


class TestSetting:
    @pytest.mark.parametrize(
        "value, impl",
        [
            (None, None),
            ("", None),
            (False, None),
            ("off", None),
            ("0", None),
            (True, "symm"),
            ("true", "symm"),
            ("on", "symm"),
            ("copy", "copy"),
            ("SYMM", "symm"),
            (" copy ", "copy"),
        ],
    )
    def test_values(self, set_option, value, impl):
        set_option(gather.KEY, value)
        assert gather.configured_impl() == impl

    def test_other_values_raise(self, set_option):
        set_option(gather.KEY, "auto")
        with pytest.raises(ValueError, match="copy, symm, true or false"):
            gather.configured_impl()

    def test_prefixes(self, set_option):
        assert gather.configured_prefixes() == ()
        set_option(gather.MODULES_KEY, " single_transformer_blocks, transformer_blocks ,")
        assert gather.configured_prefixes() == ("single_transformer_blocks", "transformer_blocks")

    def test_keys_are_declared(self, set_option):
        from primus.backends.automodel import options

        set_option(gather.KEY, "copy")
        set_option(gather.MODULES_KEY, "single_transformer_blocks")
        assert options.undeclared() == []

    def test_install_line_format(self):
        assert gather.install_line("copy", 58, 58, {}) == (
            "[PrimusFluxCopyEngineGather] installed on 58 of 58 FSDP modules (copy)"
        )
        assert gather.install_line("symm", 55, 58, {"no parameter group": ["a"], "x": ["b", "c"]}) == (
            "[PrimusFluxCopyEngineGather] installed on 55 of 58 FSDP modules (symm); "
            "not on 3: no parameter group (a), x (b, c)"
        )
