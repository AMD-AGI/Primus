###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``turbo_swiglu_fused_amax``: the SwiGLU kernels' abs-max partials give the same FP8 bytes and scales
as Turbo's SwiGLU followed by the experts' own quantize, and fc1 -> SwiGLU -> fc2 gives the same
output and gradients."""

import pytest
import torch

from tests.utils import skip_if_no_cuda

skip_if_no_cuda()

import primus_turbo.pytorch as pt  # noqa: E402  isort:skip
from primus_turbo.pytorch.core.low_precision import (  # noqa: E402  isort:skip
    Float8QuantConfig,
    Format,
    ScalingGranularity,
    float8_e4m3,
    float8_e5m2,
)
from primus_turbo.pytorch.core.quantized_tensor import QuantizedTensor  # noqa: E402  isort:skip

from primus.backends.megatron.core.extensions.primus_turbo import (  # noqa: E402  isort:skip
    grouped_gemm_fp8_tensorwise_fp8_grad,
)
from primus.backends.megatron.core.fusions.swiglu_fused_amax import (  # noqa: E402  isort:skip
    swiglu_bwd_amax,
    swiglu_fwd_amax,
    swiglu_with_probs_fp8,
)

CFG = Float8QuantConfig(format=Format.HYBRID, granularity=ScalingGranularity.TENSORWISE)


def _inputs(counts, ffn=2880, pad_rows=0):
    torch.manual_seed(0)
    group_lens = torch.tensor(counts, device="cuda", dtype=torch.int64)
    m = sum(counts) + pad_rows
    x = torch.randn(m, 2 * ffn, device="cuda", dtype=torch.bfloat16)
    probs = torch.rand(m, device="cuda", dtype=torch.float32)
    return x, probs, group_lens


def _quantize(t, dtype, group_lens):
    return QuantizedTensor.quantize(
        t, dtype, ScalingGranularity.TENSORWISE, axis=-1, group_lens=group_lens, pad_align_last=128
    )


@pytest.mark.parametrize("clamp", [None, 7.0])
@pytest.mark.parametrize("counts", [[700, 0, 333, 1024], [1, 2, 3, 4]])
def test_partials_match_quantize(counts, clamp):
    x, probs, group_lens = _inputs(counts)
    row_mask = pt.ops.tokens_per_expert_to_mask(group_lens, x.shape[0])

    ref = pt.ops.swiglu_with_probs(x, probs, row_mask, clamp_limit=clamp)
    out, amax = swiglu_fwd_amax(x, probs, row_mask, clamp)
    assert torch.equal(out, ref)
    assert amax.max() == ref.abs().max().float()

    grad = torch.randn_like(ref)
    from primus_turbo.pytorch.kernels.activation.swiglu_impl import (
        swiglu_bwd_with_probs,
    )

    ref_gx, ref_gp = swiglu_bwd_with_probs(grad, x, probs, row_mask, clamp)
    gx, gp, gamax = swiglu_bwd_amax(grad, x, probs, row_mask, clamp)
    assert torch.equal(gx, ref_gx) and torch.equal(gp, ref_gp)
    assert gamax.max() == ref_gx.abs().max().float()


def _mlp(x, probs, group_lens, w1, w2, fused):
    x = x.detach().requires_grad_()
    probs = probs.detach().requires_grad_()
    w1 = w1.detach().requires_grad_()
    w2 = w2.detach().requires_grad_()
    h = grouped_gemm_fp8_tensorwise_fp8_grad(x, w1, group_lens, CFG)
    if fused:
        a = swiglu_with_probs_fp8(h, probs, group_lens, None, float8_e4m3, float8_e5m2)
    else:
        row_mask = pt.ops.tokens_per_expert_to_mask(group_lens, h.shape[0])
        a = pt.ops.swiglu_with_probs(h, probs, row_mask)
    y = grouped_gemm_fp8_tensorwise_fp8_grad(a, w2, group_lens, CFG)
    torch.manual_seed(1)
    y.backward(torch.randn_like(y))
    return y, x.grad, probs.grad, w1.grad, w2.grad


def test_fp8_operands_bitwise():
    counts = [300, 0, 517, 211]
    hidden, ffn = 2880, 2880
    torch.manual_seed(0)
    group_lens = torch.tensor(counts, device="cuda", dtype=torch.int64)
    x = torch.randn(sum(counts), hidden, device="cuda", dtype=torch.bfloat16)
    probs = torch.rand(sum(counts), device="cuda", dtype=torch.float32)
    w1 = (torch.randn(len(counts), 2 * ffn, hidden, device="cuda") * 0.02).to(torch.bfloat16)
    w2 = (torch.randn(len(counts), hidden, ffn, device="cuda") * 0.02).to(torch.bfloat16)

    ref = _mlp(x, probs, group_lens, w1, w2, fused=False)
    new = _mlp(x, probs, group_lens, w1, w2, fused=True)
    for name, a, b in zip(("out", "dx", "dprobs", "dw1", "dw2"), ref, new):
        assert torch.equal(a, b), name


def test_fused_output_is_fp8_quantized_tensor():
    x, probs, group_lens = _inputs([64, 64])
    q = swiglu_with_probs_fp8(x, probs, group_lens, None, float8_e4m3, float8_e5m2)
    row_mask = pt.ops.tokens_per_expert_to_mask(group_lens, x.shape[0])
    ref = _quantize(pt.ops.swiglu_with_probs(x, probs, row_mask), float8_e4m3, group_lens)
    assert isinstance(q, QuantizedTensor) and q._is_grouped_tensor
    assert torch.equal(q.qdata.view(torch.uint8), ref.qdata.view(torch.uint8))
    assert torch.equal(q.scale_inv, ref.scale_inv)
