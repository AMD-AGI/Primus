###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Which Primus-Turbo FlyDSL backward kernels the Muse Spark regions run (``turbo_kernels.py``): gfx1250 when the
module imports, gfx950 only when the build has the feature for gfx950 in ``primus_turbo.capabilities``, nothing
elsewhere; the SwiGLU and norm gates ask once per process. CPU only: the kernel modules are stand-ins."""

import sys
import types

import pytest

from primus.backends.megatron.core.transformer.muse_spark import turbo_kernels

SWIGLU = ("activation.muse_swiglu_bwd_kernel", "activation.flydsl.muse_swiglu_bwd")
NORM = ("normalization.muse_norm_bwd_kernel", "normalization.flydsl.muse_norm_bwd")


def _on(monkeypatch, arch, has_it):
    queries, warnings = [], []
    monkeypatch.setattr(turbo_kernels, "is_gfx950", lambda: arch == "gfx950")
    monkeypatch.setattr(turbo_kernels, "is_gfx1250", lambda: arch == "gfx1250")
    monkeypatch.setattr(turbo_kernels, "turbo_has", lambda feature, a: queries.append((feature, a)) or has_it)
    monkeypatch.setattr(turbo_kernels, "warning_rank_0", warnings.append)
    return queries, warnings


@pytest.mark.parametrize("module, feature", [SWIGLU, NORM])
@pytest.mark.parametrize(
    "arch, has_it, runs",
    [
        ("gfx950", True, True),
        (
            "gfx950",
            False,
            False,
        ),  # a Primus-Turbo from before AMD-AGI/Primus-Turbo#983: gfx1250's kernels only
        ("gfx1250", False, True),  # gfx1250 keeps asking the module: older builds list no such feature
        ("gfx942", True, False),
        ("", True, False),
    ],
)
def test_kernels_by_arch_and_capability(monkeypatch, module, feature, arch, has_it, runs):
    stub = types.ModuleType(f"primus_turbo.flydsl.{module}")
    stub.is_gfx950 = lambda: True  # what the old probe looked for; it decides nothing now
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    queries, warnings = _on(monkeypatch, arch, has_it)
    assert (turbo_kernels.flydsl_kernels(module, feature) is stub) is runs
    assert queries == ([(feature, "gfx950")] if arch == "gfx950" else [])
    assert len(warnings) == (arch == "gfx950" and not has_it)


@pytest.mark.parametrize("arch, warned", [("gfx950", 1), ("gfx1250", 0)])
def test_a_module_that_does_not_import(monkeypatch, arch, warned):
    module, feature = SWIGLU
    monkeypatch.setitem(sys.modules, f"primus_turbo.flydsl.{module}", None)
    _, warnings = _on(monkeypatch, arch, True)
    assert turbo_kernels.flydsl_kernels(module, feature) is None
    assert len(warnings) == warned


@pytest.mark.parametrize("gate", ["swiglu", "norm"])
def test_the_gates_ask_once(monkeypatch, gate):
    if gate == "swiglu":
        from primus.backends.megatron.core.transformer.muse_spark import moe as mod

        cache, call, asked = "_FLYDSL_SWIGLU", lambda: mod._flydsl_swiglu_bwd(object()), SWIGLU
        kernels = types.SimpleNamespace(muse_swiglu_bwd_supported=lambda x: True)
    else:
        from primus.backends.megatron.core.transformer.muse_spark import (
            norm_wgrad_accum as mod,
        )

        cache, call, asked = "_FLYDSL_BWD", lambda: mod._flydsl_bwd(object()), NORM
        kernels = types.SimpleNamespace(muse_norm_bwd_supported=lambda x: True)
    calls = []
    monkeypatch.setattr(mod, cache, [])
    monkeypatch.setattr(mod, "flydsl_kernels", lambda *a: calls.append(a) or kernels)
    assert call() is kernels and call() is kernels
    assert calls == [asked]
    monkeypatch.setattr(mod, cache, [None])
    assert call() is None
