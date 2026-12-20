###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The Triton expert SwiGLU against the ``torch.compile`` region it replaces."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("triton")
pytest.importorskip("megatron.core")

from primus.backends.megatron.core.fusions import bitwise_check  # noqa: E402
from primus.backends.megatron.core.transformer.muse_spark import (  # noqa: E402
    swiglu_kernels as sk,
)
from primus.backends.megatron.core.transformer.muse_spark.compiled_norms import (  # noqa: E402
    compiled,
    swiglu_math,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels need a GPU")


@pytest.fixture(autouse=True)
def _fresh_checks(monkeypatch):
    monkeypatch.setattr(bitwise_check, "_results", {})


def _x(rows, width, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = (4 * torch.randn(rows, width, device="cuda", generator=gen)).bfloat16()
    edge = [0.0, -0.0, 100.0, -100.0, float("inf"), float("-inf"), 1e-30, -1e-30]
    x[0, : len(edge)] = torch.tensor(edge, device="cuda").bfloat16()
    return x


@pytest.mark.parametrize("rows, width", [(300, 2048), (7, 384)])
def test_kernels_are_bitwise_the_compiled_region(require_bitwise, rows, width):
    x = _x(rows, width)
    assert sk.usable(x)
    got = bitwise_check.outputs_and_grads(sk.swiglu, x)
    want = bitwise_check.outputs_and_grads(compiled(swiglu_math), x)
    same = len(got) == len(want) == 2 and all(bitwise_check.same_bits(a, b) for a, b in zip(got, want))
    require_bitwise(same, f"muse_spark_triton_swiglu {rows}x{width}")


def test_check_accepts_the_kernels_and_rejects_a_mismatch(require_bitwise):
    reference = compiled(swiglu_math)
    # too few rows for every bf16 bit pattern: nothing is decided
    assert not sk.matches_compiled(_x(64, 1024), reference) and not bitwise_check._results
    require_bitwise(sk.matches_compiled(_x(128, 1024), reference), "muse_spark_triton_swiglu 128x1024")
    assert sk.matches_compiled(_x(64, 1024), reference)  # decided: a small input takes the kernels too
    # another width is another case; a wrong reference is refused
    assert not sk.matches_compiled(_x(256, 512), lambda t: reference(t) * 2)


def test_usable_refuses_what_the_kernels_do_not_cover():
    x = _x(8, 256)
    assert sk.usable(x)
    assert not sk.usable(x.float())
    assert not sk.usable(x.cpu())
    assert not sk.usable(x[:, ::2])  # not contiguous
    assert not sk.usable(x[:0])  # no row
    assert not sk.usable(_x(8, 100))  # half width 50: no block of 64 columns divides it


def _mlp(triton_swiglu):
    config = SimpleNamespace(
        muse_spark_compile_norms=True,
        muse_spark_triton_swiglu=triton_swiglu,
        gated_linear_unit=True,
        use_te_activation_func=False,
        bias_activation_fusion=False,
        activation_func_clamp_value=None,
        glu_linear_offset=0,
    )
    return SimpleNamespace(config=config, activation_func=F.silu)


def test_bias_act_func_takes_the_kernels_only_with_the_switch_and_a_passed_check(monkeypatch):
    from primus.backends.megatron.core.transformer.muse_spark import moe

    x = _x(32, 512)
    calls = []
    monkeypatch.setattr(sk, "swiglu", lambda t: calls.append("kernels") or compiled(swiglu_math)(t))
    act = moe._PostExpertNormMixin.bias_act_func
    want = compiled(swiglu_math)(x)
    same = bitwise_check.same_bits  # the edge values give NaN outputs
    monkeypatch.setattr(sk, "matches_compiled", lambda t, reference: True)
    assert same(act(_mlp(True), x, None, None), want) and calls == ["kernels"]
    assert same(act(_mlp(False), x, None, None), want) and calls == ["kernels"]
    monkeypatch.setattr(sk, "matches_compiled", lambda t, reference: False)
    assert same(act(_mlp(True), x, None, None), want) and calls == ["kernels"]
