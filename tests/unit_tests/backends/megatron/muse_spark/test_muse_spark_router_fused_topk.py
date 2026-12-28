###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""``MuseSparkTopKRouter`` with the fused top-k routing (``extensions/_triton/router_topk.py``) against the same
router on Megatron's eager routing, bit for bit, over several micro-batches: probs, routing map, the expert-bias
token counts (``local_tokens_per_expert``), the experts / probs each dispatcher takes (Mega MoE: topk of the map;
DeepEP: stable sort of the map), and the router weight and input gradients."""

from types import SimpleNamespace

import pytest
import torch

from primus.core.utils.gpu_arch import is_gfx1250

pytestmark = pytest.mark.skipif(not is_gfx1250(), reason="the fused routing serves gfx1250")

E, K, H = 256, 8, 1024


def _router(seed, count_dtype=torch.float32):
    from primus.backends.megatron.core.transformer.muse_spark.moe import (
        MuseSparkTopKRouter,
    )

    g = torch.Generator(device="cuda").manual_seed(seed)
    r = MuseSparkTopKRouter.__new__(MuseSparkTopKRouter)
    torch.nn.Module.__init__(r)
    r.config = SimpleNamespace(
        moe_router_dtype="fp32",
        muse_spark_router_bf16x3_gemm=True,
        moe_input_jitter_eps=None,
        moe_router_force_load_balancing=False,
        moe_router_force_biased=None,
        num_moe_experts=E,
        moe_router_topk=K,
        moe_z_loss_coeff=None,
        moe_aux_loss_coeff=0.0,
        moe_router_pre_softmax=False,
        moe_router_num_groups=None,
        moe_router_group_topk=None,
        moe_router_topk_scaling_factor=1.0,
        moe_router_fusion=False,
        moe_expert_capacity_factor=None,
    )
    r.topk, r.routing_type, r.score_function = K, "none", "sigmoid"
    r.router_replay, r.input_jitter, r.frozen_expert_bias = None, None, False
    r.enable_expert_bias = True
    r.output_multiplier = 0.17677669529663687
    r.weight = torch.nn.Parameter(torch.randn(E, H, device="cuda", generator=g) * H**-0.5)
    r.bias = None
    r.register_buffer("expert_bias", torch.randn(E, device="cuda", generator=g) * 1e-3)
    # Float16Module casts this non-persistent buffer to bf16 in a bf16 model (only expert_bias is kept fp32)
    r.register_buffer("local_tokens_per_expert", torch.zeros(E, device="cuda", dtype=count_dtype))
    r.train()
    return r


def _step(r, x, gseed):
    """One micro-batch: the router forward, both dispatchers' inputs as the MoE layer derives them, a backward."""
    from primus.backends.megatron.core.transformer.muse_spark.moe import (
        DISPATCH_TOPK_ATTR,
    )

    x = x.clone().requires_grad_()
    probs, rmap = r(x)
    fused = getattr(rmap, DISPATCH_TOPK_ATTR, None)
    if fused is not None:
        deepep_idx, mega_idx, mega_w, deepep_p, dense = fused
        assert dense is probs
    else:
        mega_idx = rmap.to(probs.dtype).topk(K, dim=-1).indices
        mega_w = probs.gather(1, mega_idx).float()
        deepep_idx = rmap.to(torch.int8).sort(dim=-1, descending=True, stable=True)[1][:, :K]
        deepep_p = probs.gather(1, deepep_idx)
    g = torch.Generator(device="cuda").manual_seed(gseed)
    (mega_w * torch.randn(mega_w.shape, device="cuda", generator=g)).sum().backward(retain_graph=True)
    (deepep_p * torch.randn(deepep_p.shape, device="cuda", generator=g)).sum().backward()
    return [probs.detach(), rmap, mega_idx, mega_w.detach(), deepep_idx, deepep_p.detach(), x.grad]


@pytest.mark.parametrize("count_dtype", [torch.bfloat16, torch.float32])
def test_fused_routing_matches_the_eager_router_over_micro_batches(monkeypatch, count_dtype):
    from primus.backends.megatron.core.transformer.muse_spark import moe

    runs = {}
    for fused in (False, True):
        if not fused:
            monkeypatch.setattr(moe, "_fused_topk_available", lambda: False)
        else:
            monkeypatch.setattr(moe, "_fused_topk_available", lambda: True)
        r = _router(0, count_dtype)
        outs = []
        for mb in range(6):  # enough tokens that a bf16 count buffer rounds (above 256 per expert)
            g = torch.Generator(device="cuda").manual_seed(100 + mb)
            x = (torch.randn(4096, 1, H, device="cuda", generator=g)).bfloat16()
            outs.append(_step(r, x, 200 + mb))
        runs[fused] = (outs, r.local_tokens_per_expert.clone(), r.weight.grad.clone(), r.expert_bias.clone())
    (eo, et, ew, eb), (fo, ft, fw, fb) = runs[False], runs[True]
    names = ("probs", "routing_map", "mega_idx", "mega_w", "deepep_idx", "deepep_probs", "dx")
    for mb, (a, b) in enumerate(zip(eo, fo)):
        for n, x, y in zip(names, a, b):
            assert x.shape == y.shape and torch.equal(x, y), f"micro-batch {mb}: {n}"
    assert et.dtype == ft.dtype == count_dtype and float(et.max()) > 256
    assert torch.equal(et, ft), "local_tokens_per_expert"
    assert torch.equal(ew, fw), "router weight grad"
    assert torch.equal(eb, fb), "expert_bias"


def test_routing_takes_upstream_paths_for_cpu_logits():
    """No GPU logits, no config needed: the fused routing declines before reading anything."""
    from primus.backends.megatron.core.transformer.muse_spark.moe import (
        MuseSparkTopKRouter,
    )

    r = MuseSparkTopKRouter.__new__(MuseSparkTopKRouter)
    torch.nn.Module.__init__(r)
    assert r._fused_topk_routing(torch.zeros(1, 2), False) is None
