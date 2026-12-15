###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``turbo_deepep_fp8_dispatch_bwd``: permuting an output gradient already cast to FP8 under one
tensorwise scale and handing it to fc2 gives the same dgrad and wgrad as permuting the BF16 gradient
and letting the FP8 grouped GEMM quantize the permuted copy with that scale."""

import torch

from tests.utils import skip_if_no_cuda

skip_if_no_cuda()

from primus_turbo.pytorch.core.backend import BackendType  # noqa: E402  isort:skip
from primus_turbo.pytorch.core.low_precision import (  # noqa: E402  isort:skip
    Float8QuantConfig,
    Format,
    ScalingGranularity,
    float8_e5m2,
)
from primus_turbo.pytorch.ops.moe.moe_permute import moe_permute, moe_unpermute  # noqa: E402  isort:skip
import primus_turbo.pytorch as pt  # noqa: E402  isort:skip

from primus.backends.megatron.core.extensions.primus_turbo import (  # noqa: E402  isort:skip
    _FP8GradUnpermute,
    _fp8_cast_rows,
    _tensorwise_fp8,
    grouped_gemm_fp8_tensorwise_fp8_grad,
)

CFG = Float8QuantConfig(format=Format.HYBRID, granularity=ScalingGranularity.TENSORWISE)


class _FP8Grad(torch.autograd.Function):
    """Stands in for the combine: backward casts the BF16 gradient with ``amax`` (the dispatch moves bytes)."""

    @staticmethod
    def forward(ctx, x, amax):
        ctx.amax = amax
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        data, scale_inv = _fp8_cast_rows(grad.contiguous(), ctx.amax, float8_e5m2)
        return _tensorwise_fp8(data, scale_inv, grad.shape[0], grad.shape[1], grad.dtype, float8_e5m2), None


def _setup(num_tokens=512, hidden=2880, ffn=2048, num_local_experts=4, topk=4):
    """fc2 of 4 local experts (ffn -> hidden; hidden is not a multiple of 128, ffn differs from it)."""
    torch.manual_seed(0)
    indices = torch.rand(num_tokens, 2 * num_local_experts, device="cuda").topk(topk, dim=-1).indices
    indices = indices.masked_fill(indices >= num_local_experts, -1)
    tokens = torch.randn(num_tokens, ffn, device="cuda", dtype=torch.bfloat16)
    act, row_id_map, counts, *_ = moe_permute(
        tokens,
        topk_indices=indices,
        num_local_experts=num_local_experts,
        num_topk=topk,
        backend=BackendType.TURBO,
    )
    w2 = (torch.randn(num_local_experts, hidden, ffn, device="cuda") * 0.02).to(torch.bfloat16)
    grad = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
    routed = (indices >= 0).any(dim=-1)  # tokens with a local expert: the rows the permute keeps
    return act, row_id_map, counts, w2, grad, routed


def test_fp8_grad_unpermute_gives_same_fc2_grads():
    act, row_id_map, counts, w2, grad, routed = _setup()
    num_tokens, hidden = grad.shape

    a_ref, w_ref = act.clone().requires_grad_(), w2.clone().requires_grad_()
    out = pt.ops.grouped_gemm_fp8(a_ref, w_ref, counts, trans_b=True, config=CFG)
    y, _ = moe_unpermute(
        out,
        row_id_map,
        restore_shape=torch.Size((num_tokens, hidden)),
        num_local_experts=4,
        backend=BackendType.TURBO,
    )
    y.backward(grad)

    # the scale today's path takes: the amax of the permuted gradient, i.e. of the routed rows
    amax = grad[routed].abs().amax().float().reshape(1)
    a_new, w_new = act.clone().requires_grad_(), w2.clone().requires_grad_()
    out = grouped_gemm_fp8_tensorwise_fp8_grad(a_new, w_new, counts, CFG)
    y_new = _FP8GradUnpermute.apply(out, row_id_map, torch.Size((num_tokens, hidden)), 4, 0)
    _FP8Grad.apply(y_new, amax).backward(grad)

    assert torch.equal(y_new, y)
    assert torch.equal(a_new.grad, a_ref.grad)
    assert torch.equal(w_new.grad, w_ref.grad)


def test_bf16_grad_takes_bf16_permute():
    act, row_id_map, counts, w2, grad, _ = _setup()
    num_tokens, hidden = grad.shape
    a_ref, a_new = act.clone().requires_grad_(), act.clone().requires_grad_()
    out_ref = pt.ops.grouped_gemm_fp8(a_ref, w2, counts, trans_b=True, config=CFG)
    moe_unpermute(
        out_ref,
        row_id_map,
        restore_shape=torch.Size((num_tokens, hidden)),
        num_local_experts=4,
        backend=BackendType.TURBO,
    )[0].backward(grad)
    out_new = grouped_gemm_fp8_tensorwise_fp8_grad(a_new, w2, counts, CFG)
    _FP8GradUnpermute.apply(out_new, row_id_map, torch.Size((num_tokens, hidden)), 4, 0).backward(grad)
    assert torch.equal(a_new.grad, a_ref.grad)
