# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""``turbo_grouped_gemm_cache_quantized_weights`` selects between the per-step FP8 weight cache and bf16 weights."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from tests.utils import skip_if_no_cuda

skip_if_no_cuda()

import primus.backends.megatron.core.extensions.primus_turbo as pt  # noqa: E402  isort:skip

_MANAGER = pt.PrimusTurboLowPrecisionGlobalStateManager


def _linear(**attrs):
    linear = SimpleNamespace(
        weights=torch.nn.Parameter(torch.randn(2, 8, 8, dtype=torch.bfloat16)),
        is_first_microbatch=True,
        config=SimpleNamespace(gradient_accumulation_fusion=False),
        disable_parameter_transpose_cache=False,
        quantized_weight_buffer=None,
        quantized_weight_t_buffer=None,
        _ensure_weight_views=lambda: None,
    )
    for name, value in attrs.items():
        setattr(linear, name, value)
    return linear


@pytest.fixture
def fp8_microbatches(monkeypatch):
    calls = []

    def fake_cache(weight, dtype, quant_config, **kwargs):
        calls.append(weight)
        return object(), object()

    def fake_bridge(x, weight, pair, fuse_wgrad_accum):
        return x, pair

    monkeypatch.setattr(_MANAGER, "PRIMUS_TURBO_FP8_ENABLED", True)
    monkeypatch.setattr(_MANAGER, "PRIMUS_TURBO_FP4_ENABLED", False)
    monkeypatch.setattr(
        _MANAGER,
        "PRIMUS_TURBO_QUANT_CONFIG",
        SimpleNamespace(current_scaling=lambda: False, data=lambda: SimpleNamespace(granularity=None)),
    )
    monkeypatch.setattr(pt, "get_num_microbatches", lambda: 4)
    monkeypatch.setattr(pt, "_maybe_create_quantized_weight_buffers", fake_cache)
    monkeypatch.setattr(pt, "_turbo_fp8_weight_pad", lambda *args: {})
    monkeypatch.setattr(pt, "_fuse_wgrad_accum_pattern", lambda *args, **kwargs: None)
    monkeypatch.setattr(pt, "_bridge_weight_grad", fake_bridge)
    return calls


def test_cache_on_builds_the_per_step_buffers(fp8_microbatches):
    linear = _linear(cache_quantized_weights=True)
    x = torch.zeros(4, 8)

    _, weight, _ = pt.PrimusTurboGroupedLinear.prepare_weights(linear, x)

    assert len(fp8_microbatches) == 1
    assert linear.quantized_weight_buffer is not None
    assert weight is not linear.weights


def test_cache_defaults_on_when_the_module_has_no_switch(fp8_microbatches):
    linear = _linear()

    pt.PrimusTurboGroupedLinear.prepare_weights(linear, torch.zeros(4, 8))

    assert len(fp8_microbatches) == 1


def test_cache_on_reuses_the_buffers_on_later_micro_batches(fp8_microbatches):
    linear = _linear(cache_quantized_weights=True)

    pt.PrimusTurboGroupedLinear.prepare_weights(linear, torch.zeros(4, 8))
    buffers = (linear.quantized_weight_buffer, linear.quantized_weight_t_buffer)
    for _ in range(3):
        pt.PrimusTurboGroupedLinear.prepare_weights(linear, torch.zeros(4, 8))

    assert len(fp8_microbatches) == 1
    assert (linear.quantized_weight_buffer, linear.quantized_weight_t_buffer) == buffers

    linear.is_first_microbatch = True
    pt.PrimusTurboGroupedLinear.prepare_weights(linear, torch.zeros(4, 8))

    assert len(fp8_microbatches) == 2


def test_cache_off_hands_the_bf16_weights_to_the_op(fp8_microbatches):
    linear = _linear(cache_quantized_weights=False)

    _, weight, fuse_pattern = pt.PrimusTurboGroupedLinear.prepare_weights(linear, torch.zeros(4, 8))

    assert fp8_microbatches == []
    assert linear.quantized_weight_buffer is None
    assert linear.quantized_weight_t_buffer is None
    assert weight is linear.weights
    assert fuse_pattern is None
    assert linear.is_first_microbatch is False


def test_cache_off_hands_the_bf16_weights_on_every_micro_batch(fp8_microbatches):
    linear = _linear(cache_quantized_weights=False)

    for _ in range(4):
        _, weight, _ = pt.PrimusTurboGroupedLinear.prepare_weights(linear, torch.zeros(4, 8))
        assert weight is linear.weights

    assert fp8_microbatches == []
    assert linear.quantized_weight_buffer is None


def test_cache_off_keeps_the_fused_wgrad_pattern(fp8_microbatches, monkeypatch):
    monkeypatch.setattr(pt, "_fuse_wgrad_accum_pattern", lambda *args, **kwargs: "megatron")
    linear = _linear(cache_quantized_weights=False)

    _, weight, fuse_pattern = pt.PrimusTurboGroupedLinear.prepare_weights(linear, torch.zeros(4, 8))

    assert weight is linear.weights
    assert fuse_pattern == "megatron"


def test_switch_is_a_turbo_config_key_that_defaults_on():
    config = Path(pt.__file__).parents[4] / "configs/modules/megatron/primus_turbo.yaml"
    assert yaml.safe_load(config.read_text())["turbo_grouped_gemm_cache_quantized_weights"] is True
