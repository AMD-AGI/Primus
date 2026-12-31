###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The MLPerf Llama2-70B recipe pins the fused glu-quant MXFP4 GEMM to one tile per workgroup.

Since Primus-Turbo #633, ``primus_turbo.flydsl.gemm.gemm_mxfp4_kernel`` is a dispatcher: it imports one
implementation module as ``_implementation`` and forwards other names to it, then to the stock module,
through a module ``__getattr__``. The glu-quant kernel's build reads ``_mxfp4_tiles_per_wg`` from the
globals of the module that defines it, so the pin must land there, and must still work on a Turbo where
the module is not a dispatcher. Turbo main also added a ``tpw_max`` argument to ``_mxfp4_tiles_per_wg``.

CPU only: the Turbo modules are faked, and their kernels "build" by calling ``_mxfp4_tiles_per_wg``
through their module globals, as Turbo's builder does. The fused MLP's real forward runs with its
quantize and plain GEMMs stubbed. The pin reports to stderr, since the recipe runs with warnings ignored.
"""

import importlib.util
import sys
import threading
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

_RECIPE = Path(__file__).resolve().parents[4] / "primus/backends/megatron_bridge/recipes/mlperf_llama2_70b"
if str(_RECIPE) not in sys.path:
    sys.path.insert(0, str(_RECIPE))


def _load_recipe(name):
    spec = importlib.util.spec_from_file_location(name, _RECIPE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# Load by file path, as the recipe imports it. Importing the recipe package also imports the
# Megatron backend and its patches, which these checks do not need.
turbo_fp4_frozen = _load_recipe("turbo_fp4_frozen")

_KM = "primus_turbo.flydsl.gemm.gemm_mxfp4_kernel"
_IMPL = "primus_turbo.pytorch.kernels.gemm.gemm_fp4_impl"

# Turbo 324383f: three arguments.
_TILES_3 = """
def _mxfp4_tiles_per_wg(n_pids, K, persist):
    return _MXFP4_TPW_MAX if persist else 1


def _build(kind, K, tpw_max):
    tpw = _mxfp4_tiles_per_wg((32, 224), K, True)
    BUILDS.append((kind, tpw))
"""

# Turbo main (#767): a tpw_max cap, passed positionally by the builder.
_TILES_4 = """
def _mxfp4_tiles_per_wg(n_pids, K, persist, tpw_max=_MXFP4_TPW_MAX):
    return tpw_max if persist else 1


def _build(kind, K, tpw_max):
    tpw = _mxfp4_tiles_per_wg((32, 224), K, True, tpw_max)
    BUILDS.append((kind, tpw))
"""

_KERNELS = """
def gemm_mxfp4_glu_quant_flydsl_kernel(K):
    _build("glu", K, _MXFP4_TPW_MAX)


def gemm_mxfp4_flydsl_kernel(K, max_tiles_per_wg=_MXFP4_TPW_MAX):
    _build("plain", K, max_tiles_per_wg)
"""


def _source_module(name, source):
    mod = types.ModuleType(name)
    mod.__dict__.update(_MXFP4_TPW_MAX=4, BUILDS=[])
    exec(compile(source, name, "exec"), mod.__dict__)
    return mod


def _fake_turbo(monkeypatch, layout, signature, glu_impl=None, stock_src=None):
    """Fake Turbo; returns (dispatcher, stock, impl). ``glu_impl`` replaces the fake glu-quant impl."""
    src = stock_src or ((_TILES_3 if signature == 3 else _TILES_4) + _KERNELS)
    if layout == "plain_module":
        stock = _source_module(_KM, src)
        km, impl = stock, stock
    else:
        stock = _source_module(_KM + "_stock", src)
        # The P3 implementation has its own plain GEMM but neither the glu-quant kernel nor
        # _mxfp4_tiles_per_wg; the dispatcher resolves those names to the stock module.
        impl = (
            stock
            if layout == "dispatcher_stock"
            else _source_module(_KM + "_p3", "def gemm_mxfp4_flydsl_kernel(K):\n    pass\n")
        )
        km = types.ModuleType(_KM)
        km._implementation, km._stock = impl, stock

        def __getattr__(name):
            try:
                return getattr(impl, name)
            except AttributeError:
                return getattr(stock, name)

        km.__getattr__ = __getattr__
        monkeypatch.setitem(sys.modules, stock.__name__, stock)
        monkeypatch.setitem(sys.modules, impl.__name__, impl)

    def glu_quant_impl(a, *_args):
        km.gemm_mxfp4_glu_quant_flydsl_kernel(8192)
        return a, a, None, None, None

    impl_mod = types.ModuleType(_IMPL)
    impl_mod.gemm_fp4_glu_quant_impl = glu_impl or glu_quant_impl
    for name in (
        "primus_turbo",
        "primus_turbo.flydsl",
        "primus_turbo.flydsl.gemm",
        _KM,
        "primus_turbo.pytorch",
        "primus_turbo.pytorch.kernels",
        "primus_turbo.pytorch.kernels.gemm",
        _IMPL,
    ):
        mod = {_KM: km, _IMPL: impl_mod}.get(name) or types.ModuleType(name)
        monkeypatch.setitem(sys.modules, name, mod)
        parent = sys.modules.get(name.rpartition(".")[0])
        if parent is not None and name.startswith(parent.__name__ + "."):
            setattr(parent, name.rpartition(".")[2], mod)

    # The fused MLP's forward with its quantize and plain GEMMs stubbed out.
    monkeypatch.setattr(turbo_fp4_frozen, "_recipes", lambda _sr: (None, None, None))
    monkeypatch.setattr(turbo_fp4_frozen, "_quantize_row", lambda x, *_a: (x, None))
    monkeypatch.setattr(turbo_fp4_frozen, "_gemm_nt", lambda h, *_a: h)
    # raising=False: so that the file as on main, which has no _GLU_PIN, fails on the pin, not here.
    monkeypatch.setattr(
        turbo_fp4_frozen, "_GLU_PIN", {"state": None, "hits": 0, "checked": False}, raising=False
    )
    return km, stock, impl


class _Ctx:
    def save_for_backward(self, *tensors):
        self.saved = tensors


def _forward():
    config = types.SimpleNamespace(use_gradient_sr=False, scale_rounding_mode=0)
    x = torch.zeros(4, 8)
    return turbo_fp4_frozen._FrozenFusedMLP.forward(_Ctx(), x, *([None] * 8), config)


@pytest.mark.parametrize("signature", [3, 4])
@pytest.mark.parametrize("layout", ["dispatcher_stock", "dispatcher_p3", "plain_module"])
def test_glu_build_gets_one_tile_per_wg(monkeypatch, capsys, layout, signature):
    km, stock, impl = _fake_turbo(monkeypatch, layout, signature)
    _forward()
    pinned = stock._mxfp4_tiles_per_wg
    _forward()  # second forward: no second wrap
    assert stock._mxfp4_tiles_per_wg is pinned
    assert "WARNING" not in capsys.readouterr().err

    # The glu-quant build inside the fused MLP forward got one tile per WG.
    assert stock.BUILDS == [("glu", 1), ("glu", 1)]

    # Builds outside the glu-quant call keep Turbo's count, and Turbo main's cap reaches it.
    stock.BUILDS.clear()
    stock.gemm_mxfp4_glu_quant_flydsl_kernel(8192)
    stock.gemm_mxfp4_flydsl_kernel(8192, max_tiles_per_wg=2)
    assert stock.BUILDS == [("glu", 4), ("plain", 2 if signature == 4 else 4)]

    # Only the module that defines the glu-quant kernel is patched.
    if layout != "plain_module":
        assert "_mxfp4_tiles_per_wg" not in vars(km)
    if layout == "dispatcher_p3":
        assert not hasattr(impl, "_mxfp4_tiles_per_wg")


def _try_lock_from_another_thread():
    got = []

    def probe():
        ok = turbo_fp4_frozen._GLU_PIN_LOCK.acquire(blocking=False)
        got.append(ok)
        if ok:
            turbo_fp4_frozen._GLU_PIN_LOCK.release()

    t = threading.Thread(target=probe, daemon=True)
    t.start()
    t.join(timeout=5)
    return got[0]


def test_concurrent_glu_calls_do_not_clear_each_others_flag(monkeypatch):
    seen = {"calls": 0}

    def glu_quant_impl(a, *_args):
        seen["calls"] += 1
        if seen["calls"] == 1:
            # A second thread's fused MLP forward starts while this glu call is building: it waits
            # for this call to finish (the lock is held here), so it cannot clear the flag this
            # build is reading.
            seen["lock_free_elsewhere"] = _try_lock_from_another_thread()
            other = threading.Thread(target=_forward, daemon=True)
            other.start()
            seen["other"] = other
        km.gemm_mxfp4_glu_quant_flydsl_kernel(8192)
        return a, a, None, None, None

    km, stock, _ = _fake_turbo(monkeypatch, "dispatcher_stock", 4, glu_impl=glu_quant_impl)
    monkeypatch.setattr(turbo_fp4_frozen, "_GLU_BUILD", [False])
    _forward()
    seen["other"].join(timeout=5)
    assert seen["lock_free_elsewhere"] is False
    assert stock.BUILDS == [("glu", 1), ("glu", 1)]
    assert turbo_fp4_frozen._GLU_BUILD == [False]


def test_forward_restores_the_flag_it_found(monkeypatch):
    km, stock, _ = _fake_turbo(monkeypatch, "dispatcher_stock", 4)
    monkeypatch.setattr(turbo_fp4_frozen, "_GLU_BUILD", [True])  # an enclosing glu window
    _forward()
    assert turbo_fp4_frozen._GLU_BUILD == [True]


@pytest.mark.parametrize("signature", [3, 4])
def test_caller_writing_the_flag_by_index(monkeypatch, signature):
    # A recipe that replaces the fused MLP's forward sets and clears _GLU_BUILD[0] around its own
    # glu-quant call after calling _one_tile_per_wg_for_glu(), as the row-only glu forward does.
    km, stock, _ = _fake_turbo(monkeypatch, "dispatcher_stock", signature)
    monkeypatch.setattr(turbo_fp4_frozen, "_GLU_BUILD", [False])
    tf = turbo_fp4_frozen
    tf._one_tile_per_wg_for_glu()
    tf._GLU_BUILD[0] = True
    try:
        km.gemm_mxfp4_glu_quant_flydsl_kernel(8192)
    finally:
        tf._GLU_BUILD[0] = False
    km.gemm_mxfp4_glu_quant_flydsl_kernel(8192)
    assert stock.BUILDS == [("glu", 1), ("glu", 4)]


@pytest.mark.parametrize(
    "stock_src, reason",
    [
        (_TILES_4, "no gemm_mxfp4_glu_quant_flydsl_kernel"),
        ("_MXFP4_TPW_MAX = 4\n" + _KERNELS, "has no _mxfp4_tiles_per_wg"),
    ],
    ids=["no_glu_kernel", "no_tiles_per_wg"],
)
def test_unexpected_turbo_warns_and_leaves_it_unpatched(monkeypatch, capsys, stock_src, reason):
    def glu_quant_impl(a, *_args):
        return a, a, None, None, None

    _, stock, _ = _fake_turbo(
        monkeypatch, "dispatcher_stock", 4, glu_impl=glu_quant_impl, stock_src=stock_src
    )
    original = getattr(stock, "_mxfp4_tiles_per_wg", None)
    _forward()
    assert reason in capsys.readouterr().err
    assert getattr(stock, "_mxfp4_tiles_per_wg", None) is original
    _forward()
    assert capsys.readouterr().err == ""  # warned once


def test_kernel_reading_other_globals_is_not_patched(monkeypatch, capsys):
    km, stock, _ = _fake_turbo(monkeypatch, "dispatcher_stock", 4)
    # A wrapper defined elsewhere that claims the stock module's name: patching that module's
    # global would not reach the build, so the pin refuses it.
    real = stock.gemm_mxfp4_glu_quant_flydsl_kernel
    stock.gemm_mxfp4_glu_quant_flydsl_kernel = lambda K: real(K)
    stock.gemm_mxfp4_glu_quant_flydsl_kernel.__module__ = stock.__name__
    _forward()
    assert "does not read the globals" in capsys.readouterr().err
    assert stock.BUILDS == [("glu", 4)]


def test_warns_when_the_glu_call_builds_nothing_through_the_pin(monkeypatch, capsys):
    def glu_quant_impl(a, *_args):  # e.g. the kernel was already built before the pin
        return a, a, None, None, None

    _fake_turbo(monkeypatch, "dispatcher_stock", 4, glu_impl=glu_quant_impl)
    _forward()
    assert "built no kernel through the tile pin" in capsys.readouterr().err
    _forward()
    assert capsys.readouterr().err == ""  # checked once
