###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which ``main_grad`` the FlyDSL BF16 grouped wgrad can add into, by Primus-Turbo build.

A pinned backend that cannot accumulate raises in Turbo rather than fall back, so Primus turns the expert
wgrad fusion off for it. Where the build has ``grouped_gemm.flydsl.bf16.wgrad_accum`` for the architecture,
FlyDSL adds into, on gfx950, a contiguous, aligned ``[experts, rows, cols]`` fp32 or bf16 ``main_grad`` on the
GPU of any size; on gfx1250, a ``main_grad`` of whole 256 x 256 tiles that Turbo's accumulate gate admits: an
fp32 one, and another dtype from the build whose gate takes ``out_dtype``.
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
    monkeypatch.setattr(ext, "_is_gfx950", lambda: False)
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


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("n, k", [(512, 512), (320, 448)])
def test_fused_wgrad_matches_the_separate_add(flydsl_pinned, dtype, n, k):
    """With the FlyDSL backend pinned and a ``main_grad`` the gate admits, the grouped GEMM's beta=1 wgrad over two
    micro-batches on top of an existing gradient matches the wgrad plus the framework's add; on gfx950 also for
    partial 256 x 256 tiles."""
    turbo = pytest.importorskip("primus_turbo.pytorch")
    if not torch.cuda.is_available() or not (ext._is_gfx950() or ext._is_gfx1250()):
        pytest.skip("needs gfx950 or gfx1250")
    G, rows = 4, 256
    if ext._is_gfx950():
        admitted = ext.turbo_has("grouped_gemm.flydsl.bf16.wgrad_accum", "gfx950")
    elif n % 256 or k % 256:
        pytest.skip("gfx1250's FlyDSL wgrad adds into whole 256 x 256 tiles only")
    else:
        gate = getattr(_installed_kernel_module(), GATE, None)
        admitted = gate is not None and (
            dtype == torch.float32 or "out_dtype" in inspect.signature(gate).parameters
        )
    if not admitted:
        pytest.skip(f"this Primus-Turbo's FlyDSL wgrad does not add into a {dtype} main_grad")
    assert ext._bf16_grouped_wgrad_can_accumulate(torch.zeros(G, n, k, dtype=dtype, device="cuda"))
    gen = torch.Generator(device="cuda").manual_seed(0)
    weight_data = torch.randn(G, n, k, device="cuda", dtype=torch.bfloat16, generator=gen) / 16
    inputs = [
        torch.randn(G * rows, k, device="cuda", dtype=torch.bfloat16, generator=gen) / 16 for _ in range(2)
    ]
    grad_outputs = [
        torch.randn(G * rows, n, device="cuda", dtype=torch.bfloat16, generator=gen) / 16 for _ in range(2)
    ]
    initial = (torch.randn(G, n, k, device="cuda", dtype=torch.bfloat16, generator=gen) / 16).to(dtype)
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
                weight.main_grad.add_(weight.grad.to(dtype))
                weight.grad = None
        results[fused] = weight.main_grad
    assert not torch.equal(results[True], initial)
    torch.testing.assert_close(results[True], results[False], rtol=1e-2, atol=5e-3)


class _OnGPU(torch.Tensor):
    """A host tensor that says it is on the GPU, for the gate's device check without one."""

    @property
    def is_cuda(self):
        return True


@pytest.mark.parametrize("has_it", [True, False])
def test_gfx950_asks_turbo_for_the_feature_and_mirrors_its_backend(monkeypatch, has_it):
    """On gfx950 the gate is ``grouped_gemm.flydsl.bf16.wgrad_accum`` in primus_turbo.capabilities for gfx950,
    and the buffer Turbo's backend admits (any size: no whole-tile rule); gfx1250's gate is not consulted."""
    queries = []
    monkeypatch.setattr(ext, "_is_gfx950", lambda: True)
    monkeypatch.setattr(ext, "_is_gfx1250", lambda: pytest.fail("gfx1250's gate asked on gfx950"))
    monkeypatch.setattr(ext, "turbo_has", lambda feature, arch: queries.append((feature, arch)) or has_it)
    for dtype in (torch.float32, torch.bfloat16):
        main_grad = torch.zeros(2, 256, 320, dtype=dtype).as_subclass(_OnGPU)
        assert ext._flydsl_bf16_wgrad_can_accumulate(main_grad) is has_it
    assert set(queries) == {("grouped_gemm.flydsl.bf16.wgrad_accum", "gfx950")}

    monkeypatch.setattr(ext, "turbo_has", lambda feature, arch: True)
    misaligned = torch.zeros(2 * 256 * 320 + 1)[1:].view(2, 256, 320)
    for declined in (
        torch.zeros(2, 256, 320, dtype=torch.float16).as_subclass(_OnGPU),  # neither fp32 nor bf16
        torch.zeros(2, 320, 256).transpose(1, 2).as_subclass(_OnGPU),  # not contiguous
        torch.zeros(256, 320).as_subclass(_OnGPU),  # not [experts, rows, cols]
        misaligned.as_subclass(_OnGPU),  # not 16-byte aligned
        torch.zeros(2, 256, 320),  # on the host
        None,
    ):
        assert not ext._flydsl_bf16_wgrad_can_accumulate(declined)


def test_declines_partial_tiles_and_other_archs(on_gfx1250, monkeypatch):
    assert not ext._flydsl_bf16_wgrad_can_accumulate(torch.zeros(2, 256, 320))
    assert not ext._flydsl_bf16_wgrad_can_accumulate(torch.zeros(2, 256, 320, dtype=torch.bfloat16))
    assert not ext._flydsl_bf16_wgrad_can_accumulate(None)
    monkeypatch.setattr(ext, "_is_gfx1250", lambda: False)
    assert not ext._flydsl_bf16_wgrad_can_accumulate(torch.zeros(SHAPE))
