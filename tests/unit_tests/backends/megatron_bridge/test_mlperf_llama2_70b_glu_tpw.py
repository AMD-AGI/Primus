###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The MLPerf Llama2-70B recipe pins the fused glu-quant MXFP4 GEMM to one tile per workgroup.

Since Primus-Turbo #633, ``primus_turbo.flydsl.gemm.gemm_mxfp4_kernel`` is a dispatcher: it imports one
implementation module as ``_implementation`` and forwards other names to the stock module through a
module ``__getattr__``. The glu-quant kernel's build reads ``_mxfp4_tiles_per_wg`` from the module that
defines it, so the pin must land there, and must still work on a Turbo where the module is not a
dispatcher. CPU only: the Turbo modules are faked.
"""

import sys
import types

import pytest

pytest.importorskip("torch")

from primus.backends.megatron_bridge.recipes.mlperf_llama2_70b import (  # noqa: E402
    turbo_fp4_frozen,
)

_KM = "primus_turbo.flydsl.gemm.gemm_mxfp4_kernel"


def _orig_tiles_per_wg(n_pids, K, persist):
    return 4


def _module(name, **attrs):
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    return mod


def _fake_turbo(monkeypatch, layout):
    def glu_kernel(*_a, **_k):
        return None

    stock = _module(_KM + "_stock", _mxfp4_tiles_per_wg=_orig_tiles_per_wg)
    glu_kernel.__module__ = stock.__name__
    stock.gemm_mxfp4_glu_quant_flydsl_kernel = glu_kernel
    if layout == "plain_module":
        stock.__name__ = _KM
        glu_kernel.__module__ = _KM
        km = stock
    else:
        # The P3 implementation has its own plain GEMM but neither the glu-quant kernel nor
        # _mxfp4_tiles_per_wg; the dispatcher resolves those names to the stock module.
        impl = stock if layout == "dispatcher_stock" else _module(_KM + "_p3")
        km = _module(_KM, _implementation=impl, _stock=stock)

        def __getattr__(name):
            try:
                return getattr(impl, name)
            except AttributeError:
                return getattr(stock, name)

        km.__getattr__ = __getattr__
        monkeypatch.setitem(sys.modules, stock.__name__, stock)
        monkeypatch.setitem(sys.modules, impl.__name__, impl)
    for name in ("primus_turbo", "primus_turbo.flydsl", "primus_turbo.flydsl.gemm"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, _KM, km)
    monkeypatch.setattr(sys.modules["primus_turbo.flydsl.gemm"], "gemm_mxfp4_kernel", km, raising=False)
    monkeypatch.setattr(turbo_fp4_frozen, "_GLU_BUILD", [False])
    return stock


@pytest.mark.parametrize("layout", ["dispatcher_stock", "dispatcher_p3", "plain_module"])
def test_glu_one_tile_per_wg_reaches_the_kernel_module(monkeypatch, layout):
    stock = _fake_turbo(monkeypatch, layout)
    turbo_fp4_frozen._one_tile_per_wg_for_glu()

    # The glu-quant kernel's build reads the global of the module that defines it.
    assert stock._mxfp4_tiles_per_wg(4096, 8192, True) == 4  # not a glu build: unchanged
    turbo_fp4_frozen._GLU_BUILD[0] = True
    assert stock._mxfp4_tiles_per_wg(4096, 8192, True) == 1  # glu build: one tile per WG
    turbo_fp4_frozen._GLU_BUILD[0] = False

    # Idempotent: a second call does not wrap the wrapper.
    patched = stock._mxfp4_tiles_per_wg
    turbo_fp4_frozen._one_tile_per_wg_for_glu()
    assert stock._mxfp4_tiles_per_wg is patched
