###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""The fused sigmoid top-k routing kernels (``extensions/_triton/router_topk.py``) against the eager ops they
replace, bit for bit: Megatron's ``topk_routing_with_score_function`` (sigmoid, expert bias, scaling) and
``_apply_expert_bias``, the experts Mega MoE (``topk`` of the routing map) and DeepEP (stable sort of the map)
derive, the probs they gather, and the gradient of the raw logits through either consumer."""

import pytest
import torch

from primus.core.utils.gpu_arch import is_gfx1250

# The kernels replay torch.topk's tie order as it runs on gfx1250 (the only arch the fused routing serves);
# other archs order ties differently.
needs_amd_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None or not is_gfx1250(),
    reason="the fused routing serves gfx1250",
)

K = 8


def _eager(z, bias, scale, tpe):
    num_tokens, num_experts = z.shape
    scores = torch.sigmoid(z.float())
    _, top = torch.topk(scores + bias.float(), k=K, dim=1, sorted=True)
    s = torch.gather(scores, 1, top)
    probs = s / (s.sum(dim=-1, keepdim=True) + 1e-20)
    if scale:
        probs = probs * scale
    probs = probs.type_as(z)
    routing_probs = torch.zeros_like(z).scatter(1, top, probs)
    routing_map = torch.zeros_like(z).int().scatter(1, top, 1).bool()
    with torch.no_grad():
        tpe += routing_map.sum(dim=0)
    mega_idx = routing_map.to(routing_probs.dtype).topk(K, dim=-1).indices
    mega_w = routing_probs.gather(1, mega_idx).float()
    _, sorted_ids = routing_map.to(torch.int8).sort(dim=-1, descending=True, stable=True)
    deepep_idx = sorted_ids[:, :K]
    return routing_probs, routing_map, mega_idx, mega_w, deepep_idx


def _inputs(num_tokens, num_experts, scale, ties, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    z = torch.randn(num_tokens, num_experts, device="cuda", generator=g) * scale
    bias = torch.randn(num_experts, device="cuda", generator=g) * 1e-2
    if ties == "saturated":
        z[:, ::5] = 400.0  # sigmoid saturates to 1.0 (the bias still separates the biased scores)
    elif ties == "exact":
        # few distinct logits and no bias: equal biased scores among the selected and at the cut, which
        # torch.topk's bitonic sort reorders
        z = torch.randint(-3, 4, (num_tokens, num_experts), device="cuda", generator=g).float() * scale
        bias = torch.zeros(num_experts, device="cuda")
    return z, bias


@needs_amd_gpu
@pytest.mark.parametrize("num_tokens, num_experts", [(4096, 256), (1000, 64), (37, 512)])
@pytest.mark.parametrize("logit_scale, ties", [(0.7, None), (3.0, None), (1.0, "saturated"), (0.5, "exact")])
@pytest.mark.parametrize("scale", [1.0, 2.5])
def test_fused_sigmoid_topk_bitwise(num_tokens, num_experts, logit_scale, ties, scale):
    from primus.backends.megatron.core.extensions._triton import router_topk

    z, bias = _inputs(num_tokens, num_experts, logit_scale, ties, seed=num_tokens + num_experts)
    assert router_topk.supported(z, K)
    tpe_ref, tpe = torch.zeros(num_experts, device="cuda"), torch.zeros(num_experts, device="cuda")

    z_ref = z.clone().requires_grad_()
    ref = _eager(z_ref, bias, scale, tpe_ref)
    z_fused = z.clone().requires_grad_()
    probs, rmap, asc, order, w, aw = router_topk.fused_sigmoid_topk(z_fused, bias, 1.0, scale, K, tpe)

    assert torch.equal(probs, ref[0])
    assert torch.equal(rmap, ref[1])
    assert torch.equal(order, ref[2])
    assert torch.equal(w, ref[3])
    assert torch.equal(asc, ref[4])
    assert torch.equal(aw, ref[0].gather(1, ref[4]).float())
    assert torch.equal(tpe, tpe_ref)

    g = torch.Generator(device="cuda").manual_seed(7)
    # Mega MoE consumes the probs of its experts; DeepEP gathers the dense probs at its experts
    gw = torch.randn(num_tokens, K, device="cuda", generator=g)
    (want,) = torch.autograd.grad(ref[3], z_ref, gw, retain_graph=True)
    (got,) = torch.autograd.grad(w, z_fused, gw, retain_graph=True)
    assert torch.equal(got, want)
    (want,) = torch.autograd.grad(ref[0].gather(1, ref[4]), z_ref, gw, retain_graph=True)
    (got,) = torch.autograd.grad(probs.gather(1, asc), z_fused, gw, retain_graph=True)
    assert torch.equal(got, want)
    (got,) = torch.autograd.grad(aw, z_fused, gw)
    assert torch.equal(got, want)


@needs_amd_gpu
def test_the_multiplier_folds_into_the_kernel():
    """``logits = z * mult`` inside the kernel equals the eager multiply before it (forward and gradient)."""
    from primus.backends.megatron.core.extensions._triton import router_topk

    mult = 0.17677669529663687
    z, bias = _inputs(512, 256, 4.0, None, seed=3)
    z_ref = z.clone().requires_grad_()
    ref = _eager(z_ref * mult, bias, 1.0, torch.zeros(256, device="cuda"))
    z_fused = z.clone().requires_grad_()
    _, _, _, order, w, _ = router_topk.fused_sigmoid_topk(z_fused, bias, mult, 1.0, K, None)
    assert torch.equal(order, ref[2]) and torch.equal(w, ref[3])
    gw = torch.randn_like(w)
    (want,) = torch.autograd.grad(ref[3], z_ref, gw)
    (got,) = torch.autograd.grad(w, z_fused, gw)
    assert torch.equal(got, want)


def test_tie_orders():
    """The bitonic-sort orders: no ties keep the stable order; all-tied is Mega MoE's order of the k ones."""
    from primus.backends.megatron.core.extensions._triton import router_topk

    t = router_topk.tie_orders(8)
    assert len(t) == 128 and t[0] == list(range(8)) and t[-1] == [7, 6, 4, 5, 1, 0, 2, 3]
    assert all(sorted(r) == list(range(8)) for r in t)


@needs_amd_gpu
def test_supported():
    from primus.backends.megatron.core.extensions._triton import router_topk

    z = torch.zeros(16, 256, device="cuda")
    assert router_topk.supported(z, 8)
    assert not router_topk.supported(z, 4)  # the reduction order is that of k = 8
    assert not router_topk.supported(z.double(), 8)
    assert not router_topk.supported(torch.zeros(16, 96, device="cuda"), 8)
