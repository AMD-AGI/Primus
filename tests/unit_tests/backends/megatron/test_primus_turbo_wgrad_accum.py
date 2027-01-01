# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Guards for Primus-Turbo fused weight-gradient accumulation."""

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from tests.unit_tests.backends.megatron.conftest import requires_mxfp4
from tests.utils import skip_if_no_cuda

skip_if_no_cuda()

import primus_turbo.pytorch as primus_turbo_torch  # noqa: E402  isort:skip
from primus_turbo.pytorch.core.backend import (  # noqa: E402  isort:skip
    BackendType,
    GlobalBackendManager,
)

import primus.backends.megatron.core.extensions.primus_turbo as primus_turbo_ext  # noqa: E402  isort:skip
from primus.backends.megatron.core.extensions.primus_turbo import (  # noqa: E402  isort:skip
    Format,
    PrimusTurboGroupedLinear,
    PrimusTurboLowPrecisionGlobalStateManager,
    PrimusTurboQuantConfig,
    PrimusTurboQuantizedTensorPair,
    ScaleDtype,
    ScalingGranularity,
    _bf16_grouped_wgrad_can_accumulate,
    _bridge_weight_grad,
    _fuse_wgrad_accum_pattern,
    _maybe_create_quantized_weight_buffers,
    _step_fuse_wgrad_accum_pattern,
    float4_e2m1fn_x2,
)


class _FakeMXFP4QuantConfig:
    def __init__(self, *, mxfp4=True, use_preshuffle=False, expose_preshuffle=True):
        self._mxfp4 = mxfp4
        values = {"use_preshuffle": use_preshuffle} if expose_preshuffle else {}
        self._data = SimpleNamespace(**values)

    def mxfp4_scaling(self):
        return self._mxfp4

    def data(self):
        return self._data


@pytest.fixture(autouse=True)
def _turbo_fp4_state(monkeypatch):
    manager = PrimusTurboLowPrecisionGlobalStateManager
    monkeypatch.setattr(manager, "PRIMUS_TURBO_FP4_ENABLED", True)
    monkeypatch.setattr(manager, "PRIMUS_TURBO_FP8_ENABLED", False)
    monkeypatch.setattr(manager, "PRIMUS_TURBO_QUANT_CONFIG", _FakeMXFP4QuantConfig())


def _weight(*, dtype=torch.bfloat16, main_grad_dtype=None):
    weight = torch.nn.Parameter(torch.empty(8, 8, dtype=dtype))
    weight.main_grad = torch.zeros_like(weight, dtype=dtype if main_grad_dtype is None else main_grad_dtype)
    weight.grad_added_to_main_grad = False
    return weight


def _accumulate_mxfp4_wgrad(weight, inputs, grad_outputs, quant_config, *, fused):
    quantized_weight, quantized_weight_trans = _maybe_create_quantized_weight_buffers(
        weight,
        float4_e2m1fn_x2,
        quant_config,
        disable_parameter_transpose_cache=False,
    )

    for x, grad_output in zip(inputs, grad_outputs):
        bridged_x, bridged_weight = _bridge_weight_grad(
            x.detach().clone().requires_grad_(True),
            weight,
            PrimusTurboQuantizedTensorPair(
                data=quantized_weight,
                data_t=quantized_weight_trans,
            ),
            fuse_wgrad_accum=fused,
        )
        output = primus_turbo_torch.ops.gemm_fp4(
            bridged_x,
            bridged_weight,
            trans_b=True,
            config=quant_config.data(),
            fuse_bgrad_accum_pattern="megatron" if fused else None,
        )
        output.backward(grad_output)

    return weight.main_grad


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mxfp4_matching_16bit_main_grad_enables_fusion(dtype):
    config = SimpleNamespace(gradient_accumulation_fusion=True)

    assert _fuse_wgrad_accum_pattern(config, _weight(dtype=dtype)) == "megatron"


@requires_mxfp4
def test_mxfp4_fused_wgrad_matches_multi_microbatch_reference(monkeypatch):
    """Exercise the real beta=1 GEMM path with an existing gradient in place."""
    quant_config = PrimusTurboQuantConfig(
        format=Format.E2M1_X2,
        granularity=ScalingGranularity.MX_BLOCKWISE,
        scale_dtype=ScaleDtype.E8M0,
        block_size=32,
        use_gradient_sr=False,
    )
    monkeypatch.setattr(
        PrimusTurboLowPrecisionGlobalStateManager,
        "PRIMUS_TURBO_QUANT_CONFIG",
        quant_config,
    )

    torch.manual_seed(42)
    weight_data = torch.randn(256, 256, dtype=torch.bfloat16, device="cuda") / 16
    inputs = [torch.randn(128, 256, dtype=torch.bfloat16, device="cuda") / 16 for _ in range(2)]
    grad_outputs = [torch.randn(128, 256, dtype=torch.bfloat16, device="cuda") / 16 for _ in range(2)]
    initial_main_grad = torch.randn_like(weight_data) / 16

    fused_weight = torch.nn.Parameter(weight_data.clone())
    fused_weight.main_grad = initial_main_grad.clone()
    fused_weight.grad_added_to_main_grad = False
    fused_main_grad = _accumulate_mxfp4_wgrad(
        fused_weight,
        inputs,
        grad_outputs,
        quant_config,
        fused=True,
    )

    reference_weight = torch.nn.Parameter(weight_data.clone())
    reference_weight.main_grad = initial_main_grad.clone()
    reference_weight.grad_added_to_main_grad = False
    reference_main_grad = _accumulate_mxfp4_wgrad(
        reference_weight,
        inputs,
        grad_outputs,
        quant_config,
        fused=False,
    )

    assert fused_weight.grad_added_to_main_grad
    assert reference_weight.grad_added_to_main_grad
    torch.testing.assert_close(fused_main_grad, reference_main_grad, rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize(
    "quant_config",
    [
        None,
        _FakeMXFP4QuantConfig(mxfp4=False),
        _FakeMXFP4QuantConfig(use_preshuffle=True),
        _FakeMXFP4QuantConfig(expose_preshuffle=False),
    ],
)
def test_mxfp4_unsupported_quantization_fails_closed(monkeypatch, quant_config):
    monkeypatch.setattr(
        PrimusTurboLowPrecisionGlobalStateManager,
        "PRIMUS_TURBO_QUANT_CONFIG",
        quant_config,
    )
    config = SimpleNamespace(gradient_accumulation_fusion=True)

    assert _fuse_wgrad_accum_pattern(config, _weight()) is None


@pytest.mark.parametrize(
    "weight_dtype,main_grad_dtype",
    [
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.float32),
    ],
)
def test_mxfp4_unsupported_accumulator_dtype_fails_closed(weight_dtype, main_grad_dtype):
    config = SimpleNamespace(gradient_accumulation_fusion=True)
    weight = _weight(dtype=weight_dtype, main_grad_dtype=main_grad_dtype)

    assert _fuse_wgrad_accum_pattern(config, weight) is None


def test_mxfp4_non_tensor_main_grad_fails_closed():
    config = SimpleNamespace(gradient_accumulation_fusion=True)
    weight = _weight()
    weight.main_grad = None

    assert _fuse_wgrad_accum_pattern(config, weight) is None


def test_mxfp4_gradient_accumulation_fusion_flag_still_controls_gate():
    config = SimpleNamespace(gradient_accumulation_fusion=False)

    assert _fuse_wgrad_accum_pattern(config, _weight()) is None


@pytest.mark.parametrize(
    "choice, global_auto_tune, can_accumulate",
    [
        (None, False, True),
        (SimpleNamespace(backend=None, auto_tune=False), False, True),
        (SimpleNamespace(backend=BackendType.TRITON, auto_tune=False), False, True),
        (SimpleNamespace(backend=BackendType.HIPBLASLT, auto_tune=False), False, True),
        (SimpleNamespace(backend=BackendType.FLYDSL, auto_tune=False), False, False),
        (SimpleNamespace(backend=BackendType.CK, auto_tune=False), False, False),
        (BackendType.FLYDSL, False, False),  # an older Primus-Turbo returns the BackendType itself
        (BackendType.TRITON, False, True),
        (SimpleNamespace(backend=None, auto_tune=True), False, False),
        (None, True, False),
    ],
)
def test_bf16_grouped_wgrad_can_accumulate(monkeypatch, choice, global_auto_tune, can_accumulate):
    """Triton, hipBLASLt or the dispatcher's own pick add the wgrad into main_grad; a pinned CK or
    FlyDSL raises instead, and auto-tune has tuned the accumulating wgrad on main_grad itself."""
    monkeypatch.setattr(GlobalBackendManager, "get_grouped_gemm_backend", classmethod(lambda cls, p: choice))
    monkeypatch.setattr(GlobalBackendManager, "auto_tune_enabled", classmethod(lambda cls: global_auto_tune))
    assert _bf16_grouped_wgrad_can_accumulate() is can_accumulate


@pytest.mark.parametrize(
    "gfx1250, turbo_has_it, gate_takes_out_dtype, shape, dtype, asked, expected",
    [
        (True, True, True, (2, 512, 256), torch.float32, True, True),
        (True, True, True, (2, 512, 256), torch.bfloat16, True, True),  # the gate takes out_dtype (0.7.1)
        (True, True, True, (2, 512, 200), torch.bfloat16, False, False),  # not whole 256 x 256 tiles
        (True, True, False, (2, 512, 256), torch.float32, True, True),
        (True, True, False, (2, 512, 256), torch.bfloat16, True, False),  # an older gate: fp32 only
        (True, False, True, (2, 512, 256), torch.float32, True, False),  # a Primus-Turbo without the gate
        (False, True, True, (2, 512, 256), torch.float32, False, False),  # other architectures do not ask
    ],
)
def test_flydsl_bf16_wgrad_accumulates_only_where_turbo_admits_main_grad(
    monkeypatch, gfx1250, turbo_has_it, gate_takes_out_dtype, shape, dtype, asked, expected
):
    queries = []
    monkeypatch.setattr(primus_turbo_ext, "_is_gfx950", lambda: False)
    monkeypatch.setattr(primus_turbo_ext, "_is_gfx1250", lambda: gfx1250)
    monkeypatch.setattr(
        primus_turbo_ext, "turbo_has", lambda feature, arch: queries.append((feature, arch)) or turbo_has_it
    )
    if gate_takes_out_dtype:

        def gate(out_m, out_n, avg_m=0, out_dtype=torch.float32):
            return out_m % 256 == 0 and out_n % 256 == 0

    else:

        def gate(out_m, out_n, avg_m=0):
            return out_m % 256 == 0 and out_n % 256 == 0

    module = types.ModuleType("primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel_gfx1250")
    module.grouped_gemm_bf16_variable_k_accum_supported = gate
    monkeypatch.setitem(sys.modules, module.__name__, module)
    main_grad = torch.zeros(shape, dtype=dtype)
    assert primus_turbo_ext._flydsl_bf16_wgrad_can_accumulate(main_grad) is expected
    assert queries == ([("grouped_gemm.flydsl.bf16.wgrad_accum", "gfx1250")] if asked else [])


@pytest.mark.parametrize("can_accumulate", [True, False])
def test_bf16_prepare_weights_keeps_ddp_add_where_the_wgrad_cannot_accumulate(monkeypatch, can_accumulate):
    """prepare_weights drops the pattern of a BF16 grouped GEMM whose wgrad cannot add into main_grad."""
    monkeypatch.setattr(PrimusTurboLowPrecisionGlobalStateManager, "PRIMUS_TURBO_FP4_ENABLED", False)
    monkeypatch.setattr(
        primus_turbo_ext, "_bf16_grouped_wgrad_can_accumulate", lambda main_grad=None: can_accumulate
    )
    weight = _weight()
    layer = SimpleNamespace(
        _ensure_weight_views=lambda: None,
        weights=weight,
        is_first_microbatch=True,
        config=SimpleNamespace(gradient_accumulation_fusion=True),
    )
    _, prepared, pattern = PrimusTurboGroupedLinear.prepare_weights(
        layer, torch.zeros(2, 8, dtype=weight.dtype)
    )
    assert prepared is weight
    assert pattern == ("megatron" if can_accumulate else None)


def _pattern_weight(main_grad_dtype=torch.bfloat16):
    weight = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.bfloat16))
    weight.main_grad = torch.zeros(4, 4, dtype=main_grad_dtype)
    weight.grad_added_to_main_grad = False
    return weight


def test_step_pattern_takes_a_two_argument_replacement_and_keeps_it_while_its_inputs_hold(monkeypatch):
    # a recipe may replace _fuse_wgrad_accum_pattern with a (config, weight) wrapper (mlperf_llama2_70b's
    # _fuse_wgrad_accum_pattern_if_trainable): the non-grouped call sites call it with two arguments. The pattern is
    # kept across micro-batches and resolved again on a step's first one
    calls = []

    def two_args(config, weight):
        calls.append((config, weight))
        return f"pattern{len(calls)}"

    monkeypatch.setattr(primus_turbo_ext, "_fuse_wgrad_accum_pattern", two_args)
    module, weight = SimpleNamespace(config=object()), _pattern_weight()
    assert _step_fuse_wgrad_accum_pattern(module, weight, True) == "pattern1"
    assert _step_fuse_wgrad_accum_pattern(module, weight, False) == "pattern1"
    assert _step_fuse_wgrad_accum_pattern(module, weight, None) == "pattern1"
    assert calls == [(module.config, weight)]
    assert _step_fuse_wgrad_accum_pattern(module, weight, True) == "pattern2"
    # unresolved: the first call resolves even without the first-micro-batch flag
    assert _step_fuse_wgrad_accum_pattern(SimpleNamespace(config=object()), weight, False) == "pattern3"


def test_step_pattern_is_resolved_again_when_what_it_reads_changes_without_a_first_microbatch(monkeypatch):
    # BF16 / Turbo-only FP8 / FP4 modules see is_first_microbatch only on their first forward (Megatron sets it
    # again only under its fp8 / fp4 / kitchen), so a change of the pattern's inputs must not wait for it
    calls = []
    monkeypatch.setattr(
        primus_turbo_ext, "_fuse_wgrad_accum_pattern", lambda config, weight: calls.append(1) or len(calls)
    )
    manager = PrimusTurboLowPrecisionGlobalStateManager
    module, weight = SimpleNamespace(config=object()), _pattern_weight()
    assert _step_fuse_wgrad_accum_pattern(module, weight, True) == 1
    assert _step_fuse_wgrad_accum_pattern(module, weight, False) == 1
    monkeypatch.setattr(manager, "PRIMUS_TURBO_FP8_ENABLED", True)  # the Turbo FP8 switch flips
    assert _step_fuse_wgrad_accum_pattern(module, weight, False) == 2
    monkeypatch.setattr(manager, "PRIMUS_TURBO_QUANT_CONFIG", _FakeMXFP4QuantConfig(use_preshuffle=True))
    assert _step_fuse_wgrad_accum_pattern(module, weight, False) == 3
    weight.main_grad = torch.zeros(4, 4, dtype=torch.float32)  # main_grad re-set up in another dtype
    assert _step_fuse_wgrad_accum_pattern(module, weight, False) == 4
    del weight.main_grad
    assert _step_fuse_wgrad_accum_pattern(module, weight, False) == 5
    assert _step_fuse_wgrad_accum_pattern(module, weight, False) == 5


def test_step_pattern_passes_grouped_through(monkeypatch):
    seen = []
    monkeypatch.setattr(
        primus_turbo_ext, "_fuse_wgrad_accum_pattern", lambda *args: seen.append(args[2:]) or "grouped"
    )
    module = SimpleNamespace(config=object())
    assert _step_fuse_wgrad_accum_pattern(module, _pattern_weight(), True, grouped=True) == "grouped"
    assert seen == [(True,)]
