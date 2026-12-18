###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``quantization/wgrad_args.py``: the call-site arguments of the fused MXFP6 ops for a weight gradient that goes into
``main_grad``. Nothing sets ``FUSED_WGRAD_FLAG`` in a run without that key, so every helper must be a no-op there: no keyword
arguments, and the weight cast as before. CPU, no Primus-Turbo."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("diffusers")

from primus.backends.diffusion.diffusers.quantization import (  # noqa: E402
    wgrad_args as wa,
)


def _linear(fused: bool, dtype=torch.float32):
    linear = torch.nn.Linear(4, 4).to(dtype)
    if fused:
        setattr(linear, wa.FUSED_WGRAD_FLAG, True)
    return linear


def test_without_the_flag_every_helper_is_a_no_op():
    a, b, c = _linear(False), _linear(False), _linear(False)
    assert wa.fused_wgrad(a) is False and wa.fused_wgrad() is True
    assert wa.gemm_wgrad_kwargs(a) == {}
    assert wa.mlp_wgrad_kwargs(a, b) == {}
    assert wa.mlp_proj_wgrad_kwargs(a, b, c) == {}


def test_weight_in_casts_as_before_unless_the_weight_is_fused_and_already_in_the_dtype():
    plain = _linear(False)
    assert wa.weight_in(plain, torch.bfloat16).dtype == torch.bfloat16
    assert torch.equal(wa.weight_in(plain, torch.float32), plain.weight)
    fused = _linear(True, torch.bfloat16)
    assert wa.weight_in(fused, torch.bfloat16) is fused.weight  # the Parameter itself: it carries main_grad
    assert wa.weight_in(fused, torch.float32).dtype == torch.float32


def test_one_unfused_linear_keeps_the_whole_call_unfused():
    a, b, c = _linear(True), _linear(True), _linear(False)
    assert wa.mlp_wgrad_kwargs(a, b) != {} and wa.mlp_wgrad_kwargs(a, c) == {}
    assert wa.mlp_proj_wgrad_kwargs(a, b, c) == {}


def test_the_keyword_arguments_of_the_three_ops():
    a, b, c = _linear(True), _linear(True), _linear(True)
    assert wa.gemm_wgrad_kwargs(a) == {"fuse_bgrad_accum_pattern": "megatron", "wgrad_overwrite": True}
    assert wa.mlp_wgrad_kwargs(a, b) == {
        "fuse_bgrad_accum_pattern": "megatron",
        "wgrad_overwrite": (True, False, True),
        "bgrad_into_main_grad": False,
    }
    assert wa.mlp_proj_wgrad_kwargs(a, b, c)["wgrad_overwrite"] == (True, False, True, True)
