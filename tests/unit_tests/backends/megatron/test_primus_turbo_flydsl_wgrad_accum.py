###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which ``main_grad`` the FlyDSL BF16 grouped wgrad can add into, by Primus-Turbo build.

A pinned backend that cannot accumulate raises in Turbo rather than fall back, so Primus turns the expert
wgrad fusion off for it. FlyDSL adds into a ``main_grad`` of whole 256 x 256 tiles that Turbo's accumulate
gate admits: an fp32 one, and another dtype from the build whose gate takes ``out_dtype``.
"""

import importlib
import inspect
import os
import sys
import types

import pytest
import torch

try:
    from primus.backends.megatron.core.extensions import primus_turbo as ext
except ImportError as e:
    pytest.skip(f"Primus-Turbo extensions not importable: {e}", allow_module_level=True)
except RuntimeError as e:  # Primus-Turbo's import needs a GPU; with one, the error is real
    if torch.cuda.is_available():
        raise
    pytest.skip(f"Primus-Turbo extensions not importable without a GPU: {e}", allow_module_level=True)

SHAPE = (2, 512, 768)
GATE = "grouped_gemm_bf16_variable_k_accum_supported"
KERNEL_MODULE = "primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel_gfx1250"


def _installed_kernel_module():
    try:
        return importlib.import_module(KERNEL_MODULE)
    except ImportError:
        return None


@pytest.fixture
def kernel_module(monkeypatch):
    """The FlyDSL gfx1250 kernel module, or a stand-in where this Primus-Turbo build has none, for the tests
    that only replace its gate; the build is taken to have the gate whatever turbo_has cached for it."""
    monkeypatch.setattr(ext, "turbo_has", lambda feature, arch: True)
    module = _installed_kernel_module()
    if module is None:
        module = types.ModuleType(KERNEL_MODULE)
        monkeypatch.setitem(sys.modules, KERNEL_MODULE, module)
    return module


@pytest.fixture
def on_gfx1250(monkeypatch):
    monkeypatch.setattr(ext, "is_gfx950", lambda: False)
    monkeypatch.setattr(ext, "_is_gfx1250", lambda: True)


@pytest.fixture
def flydsl_pinned():
    """The grouped GEMM backend pinned to FlyDSL the way Primus publishes it (Primus-Turbo caches the
    variable at its first read since AMD-AGI/Primus-Turbo#605), restored afterwards."""
    from primus_turbo.pytorch.core.backend import (
        BackendType,
        GlobalBackendManager,
        PrecisionType,
    )

    if not hasattr(GlobalBackendManager, "reset"):
        pytest.skip("this Primus-Turbo's backend manager cannot be reset")
    name = "PRIMUS_TURBO_GROUPED_GEMM_BACKEND"
    saved = os.environ.pop(name, None)
    GlobalBackendManager.reset()
    ext._set_turbo_env(name, "bf16:flydsl")
    choice = GlobalBackendManager.get_grouped_gemm_backend(PrecisionType.BF16_FP16_FP32)
    # an older Primus-Turbo returns the BackendType itself
    assert getattr(choice, "backend", choice) == BackendType.FLYDSL
    yield
    os.environ.pop(name, None)
    if saved is not None:
        os.environ[name] = saved
    GlobalBackendManager.reset()


def test_installed_turbo_admits_fp32_and_its_own_dtypes(on_gfx1250):
    gfx1250 = _installed_kernel_module()
    if gfx1250 is None:
        pytest.skip("this Primus-Turbo has no FlyDSL gfx1250 grouped GEMM")
    gate = getattr(gfx1250, GATE, None)
    fp32 = ext._flydsl_bf16_wgrad_can_accumulate(torch.zeros(SHAPE, dtype=torch.float32))
    bf16 = ext._flydsl_bf16_wgrad_can_accumulate(torch.zeros(SHAPE, dtype=torch.bfloat16))
    if gate is None:  # a Primus-Turbo without the accumulate gate: no fusion at all
        assert not fp32 and not bf16
        return
    assert fp32 == bool(gate(SHAPE[-2], SHAPE[-1]))
    takes_dtype = "out_dtype" in inspect.signature(gate).parameters
    assert bf16 == (takes_dtype and bool(gate(SHAPE[-2], SHAPE[-1], out_dtype=torch.bfloat16)))


def test_turbo_that_claims_the_gate_without_it_raises(on_gfx1250, monkeypatch):
    monkeypatch.setattr(ext, "turbo_has", lambda feature, arch: True)
    monkeypatch.setitem(sys.modules, KERNEL_MODULE, None)
    with pytest.raises(ImportError):
        ext._flydsl_bf16_wgrad_can_accumulate(torch.zeros(SHAPE, dtype=torch.float32))


def test_older_turbo_takes_fp32_only(on_gfx1250, monkeypatch, kernel_module):
    monkeypatch.setattr(kernel_module, GATE, lambda out_m, out_n, avg_m=0: True, raising=False)
    assert ext._flydsl_bf16_wgrad_can_accumulate(torch.zeros(SHAPE, dtype=torch.float32))
    assert not ext._flydsl_bf16_wgrad_can_accumulate(torch.zeros(SHAPE, dtype=torch.bfloat16))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("admits", [True, False])
def test_follows_the_turbo_gate(on_gfx1250, monkeypatch, kernel_module, dtype, admits):
    calls = []

    def gate(out_m, out_n, avg_m=0, out_dtype=torch.float32):
        calls.append((out_m, out_n, out_dtype))
        return admits

    monkeypatch.setattr(kernel_module, GATE, gate, raising=False)
    assert ext._flydsl_bf16_wgrad_can_accumulate(torch.zeros(SHAPE, dtype=dtype)) is admits
    assert calls == [(SHAPE[-2], SHAPE[-1], dtype)]


def test_bf16_main_grad_fused_wgrad_matches_the_separate_add(flydsl_pinned):
    """With the FlyDSL backend pinned and a bf16 ``main_grad`` the gate admits, the grouped GEMM's beta=1 wgrad
    over two micro-batches on top of an existing gradient matches the wgrad plus the framework's add."""
    turbo = pytest.importorskip("primus_turbo.pytorch")
    if not torch.cuda.is_available() or not (ext.is_gfx950() or ext._is_gfx1250()):
        pytest.skip("needs gfx950 or gfx1250")
    G, rows, n, k = 4, 256, 512, 512
    gate = getattr(_installed_kernel_module(), GATE, None)
    if ext.is_gfx950():
        takes_bf16 = ext._flydsl_gfx950_wgrad_accumulates()
    else:
        takes_bf16 = gate is not None and "out_dtype" in inspect.signature(gate).parameters
    if not takes_bf16:
        pytest.skip("this Primus-Turbo's FlyDSL wgrad does not add into a bf16 main_grad")
    assert ext._bf16_grouped_wgrad_can_accumulate(torch.zeros(G, n, k, dtype=torch.bfloat16, device="cuda"))
    gen = torch.Generator(device="cuda").manual_seed(0)
    weight_data = torch.randn(G, n, k, device="cuda", dtype=torch.bfloat16, generator=gen) / 16
    inputs = [
        torch.randn(G * rows, k, device="cuda", dtype=torch.bfloat16, generator=gen) / 16 for _ in range(2)
    ]
    grad_outputs = [
        torch.randn(G * rows, n, device="cuda", dtype=torch.bfloat16, generator=gen) / 16 for _ in range(2)
    ]
    initial = torch.randn(G, n, k, device="cuda", dtype=torch.bfloat16, generator=gen) / 16
    group_lens = torch.full((G,), rows, dtype=torch.int64, device="cuda")

    results = {}
    for fused in (True, False):
        weight = torch.nn.Parameter(weight_data.clone())
        weight.main_grad = initial.clone()
        weight.grad_added_to_main_grad = False
        for x, dy in zip(inputs, grad_outputs):
            out = turbo.ops.grouped_gemm(
                x.clone().requires_grad_(True),
                weight,
                group_lens,
                trans_b=True,
                fuse_bgrad_accum_pattern="megatron" if fused else None,
            )
            out.backward(dy)
            if not fused:
                weight.main_grad.add_(weight.grad)
                weight.grad = None
        results[fused] = weight.main_grad
    assert not torch.equal(results[True], initial)
    torch.testing.assert_close(results[True], results[False], rtol=1e-2, atol=5e-3)


@pytest.mark.parametrize("accumulates", [True, False])
def test_gfx950_follows_the_kernel_not_the_gfx1250_gate(monkeypatch, accumulates):
    monkeypatch.setattr(ext, "is_gfx950", lambda: True)
    monkeypatch.setattr(ext, "_flydsl_gfx950_wgrad_accumulates", lambda: accumulates)
    for dtype in (torch.float32, torch.bfloat16):
        assert ext._flydsl_bf16_wgrad_can_accumulate(torch.zeros(2, 256, 320, dtype=dtype)) is accumulates
    assert not ext._flydsl_bf16_wgrad_can_accumulate(torch.zeros(2, 256, 320, dtype=torch.float16))
    assert not ext._flydsl_bf16_wgrad_can_accumulate(None)


def test_declines_partial_tiles_and_other_archs(on_gfx1250, monkeypatch):
    assert not ext._flydsl_bf16_wgrad_can_accumulate(torch.zeros(2, 256, 320))
    assert not ext._flydsl_bf16_wgrad_can_accumulate(torch.zeros(2, 256, 320, dtype=torch.bfloat16))
    assert not ext._flydsl_bf16_wgrad_can_accumulate(None)
    monkeypatch.setattr(ext, "_is_gfx1250", lambda: False)
    assert not ext._flydsl_bf16_wgrad_can_accumulate(torch.zeros(SHAPE))
