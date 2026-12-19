###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``turbo_deepep_fp8_dispatch``: permuting rows already cast to FP8 under one tensorwise scale
gives the same grouped FP8 expert input, probs and input gradient as permuting the BF16 rows and
quantizing the permuted copy with that scale (Turbo's ``moe_permute(quantize_dtype=...)``)."""

import pytest
import torch

from tests.utils import skip_if_no_cuda

skip_if_no_cuda()

from primus.backends.megatron.core.extensions.deepep_fp8_dispatch_utils import (  # noqa: E402  isort:skip
    FP8_DISPATCH_TURBO_SYMBOLS,
    missing_turbo_internals,
)

if missing_turbo_internals(FP8_DISPATCH_TURBO_SYMBOLS):
    pytest.skip("this Primus-Turbo predates the FP8 dispatch's internals", allow_module_level=True)

from primus_turbo.pytorch.core.backend import BackendType  # noqa: E402  isort:skip
from primus_turbo.pytorch.core.low_precision import (  # noqa: E402  isort:skip
    ScalingGranularity,
    float8_e4m3,
)
from primus_turbo.pytorch.kernels.quantization.quantization_impl import (  # noqa: E402  isort:skip
    quantize_fp8_tensorwise_pad_impl,
)
from primus_turbo.pytorch.ops.moe.moe_permute import moe_permute  # noqa: E402  isort:skip

from primus.backends.megatron.core.extensions.primus_turbo import (  # noqa: E402  isort:skip
    PrimusTurboQuantizedTensor,
    _FP8Permute,
)


def _routed_indices(num_tokens, num_local_experts, topk):
    """Distinct experts per token, as DeepEP delivers them: top-k over twice the local experts, the
    other rank's experts marked -1."""
    indices = torch.rand(num_tokens, 2 * num_local_experts, device="cuda").topk(topk, dim=-1).indices
    return indices.masked_fill(indices >= num_local_experts, -1)


@pytest.mark.parametrize("hidden", [2880, 4096])
def test_fp8_permute_matches_quantize_after_permute(hidden):
    torch.manual_seed(0)
    num_tokens, num_local_experts, topk = 1024, 4, 4
    tokens = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
    indices = _routed_indices(num_tokens, num_local_experts, topk)
    probs = torch.rand(num_tokens, topk, device="cuda").masked_fill(indices < 0, 0.0)

    ref, _, ref_counts, _, _, ref_probs = moe_permute(
        tokens.clone().requires_grad_(),
        topk_indices=indices,
        num_local_experts=num_local_experts,
        num_topk=topk,
        probs=probs,
        probs_layout="topk",
        backend=BackendType.TURBO,
        quantize_dtype=float8_e4m3,
    )

    # Turbo's reference scales by the routed tokens' amax (a token routed to no local expert is not
    # permuted); give the FP8 path the same amax, so the bytes must match exactly.
    routed = (indices >= 0).any(dim=-1)
    amax = tokens[routed].abs().amax().float().reshape(1)
    data, scale_inv = quantize_fp8_tensorwise_pad_impl(tokens, float8_e4m3, k_align=128, amax_partials=amax)
    fp8_tokens = PrimusTurboQuantizedTensor(
        data,
        scale_inv,
        shape=tokens.shape,
        orig_dtype=tokens.dtype,
        dest_dtype=float8_e4m3,
        granularity=ScalingGranularity.TENSORWISE,
        quantized_axis=-1,
    )
    out, _, counts, out_probs = _FP8Permute.apply(fp8_tokens, probs, indices, num_local_experts, topk, 0, -1)

    assert out._is_grouped_tensor
    assert torch.equal(counts, ref_counts)
    assert torch.equal(out_probs, ref_probs)
    assert torch.equal(out._scale_inv, ref._scale_inv)
    assert torch.equal(out._data.view(torch.uint8), ref._data.view(torch.uint8))


def test_fp8_permute_backward_is_bf16_unpermute():
    torch.manual_seed(0)
    num_tokens, hidden, num_local_experts, topk = 512, 2880, 4, 4
    tokens = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
    indices = _routed_indices(num_tokens, num_local_experts, topk)
    probs = torch.rand(num_tokens, topk, device="cuda").masked_fill(indices < 0, 0.0)

    x_ref = tokens.clone().requires_grad_()
    p_ref = probs.clone().requires_grad_()
    ref, _, _, _, _, ref_probs = moe_permute(
        x_ref,
        topk_indices=indices,
        num_local_experts=num_local_experts,
        num_topk=topk,
        probs=p_ref,
        probs_layout="topk",
        backend=BackendType.TURBO,
    )
    grad = torch.randn_like(ref)
    grad_p = torch.randn_like(ref_probs)
    torch.autograd.backward([ref, ref_probs], [grad, grad_p])

    data, scale_inv = quantize_fp8_tensorwise_pad_impl(tokens, float8_e4m3, k_align=128)
    fp8_tokens = PrimusTurboQuantizedTensor(
        data,
        scale_inv,
        shape=tokens.shape,
        orig_dtype=tokens.dtype,
        dest_dtype=float8_e4m3,
        granularity=ScalingGranularity.TENSORWISE,
        quantized_axis=-1,
        requires_grad=True,
    )
    p_new = probs.clone().requires_grad_()
    out, _, _, out_probs = _FP8Permute.apply(fp8_tokens, p_new, indices, num_local_experts, topk, 0, -1)
    grad_x, grad_probs = torch.autograd.grad([out, out_probs], [fp8_tokens, p_new], [grad, grad_p])

    assert torch.equal(grad_x, x_ref.grad)
    assert torch.equal(grad_probs, p_ref.grad)
