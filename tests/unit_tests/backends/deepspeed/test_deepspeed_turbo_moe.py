###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Unit tests for primus.backends.deepspeed.turbo_moe / turbo_attention (CPU-safe parts)."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from primus.backends.deepspeed.turbo_moe import check_supported  # noqa: E402


def _layer(**kw):
    experts = SimpleNamespace(w1=0, w2=0, w3=0, activation="swiglu")
    base = dict(
        ep_size=8,
        score_apply="post",
        folding_group_handles=None,
        comm_backend="comm",
        dw_staging=None,
        experts=experts,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def test_supported_layer_passes():
    check_supported(_layer())


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"ep_size": 1}, "ep_size=1"),
        ({"score_apply": "pre"}, "score_apply"),
        ({"folding_group_handles": object()}, "folding"),
        ({"comm_backend": "deepep"}, "comm_backend"),
        ({"dw_staging": object()}, "dw_staging"),
        ({"experts": SimpleNamespace(w1=0, w2=0, w3=0, activation="swiglu_oai")}, "activation"),
        ({"experts": SimpleNamespace()}, "no w1/w2/w3"),
    ],
)
def test_unsupported_layers_rejected(kw, match):
    with pytest.raises(ValueError, match=match):
        check_supported(_layer(**kw))


def test_turbo_attention_rejects_masks_and_weights():
    from primus.backends.deepspeed.turbo_attention import turbo_flash_attention_forward

    q = torch.zeros(1, 2, 4, 8)
    with pytest.raises(NotImplementedError, match="unpadded causal"):
        turbo_flash_attention_forward(torch.nn.Module(), q, q, q, torch.ones(1, 1, 4, 4))
    with pytest.raises(NotImplementedError, match="attention weights"):
        turbo_flash_attention_forward(torch.nn.Module(), q, q, q, None, output_attentions=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (Triton kernel)")
@pytest.mark.parametrize("m, inter", [(0, 768), (1, 768), (1237, 768), (4099, 96)])
def test_swiglu_with_probs_matches_reference(m, inter):
    from primus.backends.deepspeed.swiglu_probs import swiglu_with_probs

    torch.manual_seed(0)
    x = torch.randn(m, 2 * inter, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    p = torch.rand(m, device="cuda", dtype=torch.float32, requires_grad=True)
    dout = torch.randn(m, inter, device="cuda", dtype=torch.bfloat16)

    out = swiglu_with_probs(x, p)
    out.backward(dout)

    xr, pr = x.detach().float().requires_grad_(), p.detach().clone().requires_grad_()
    g, u = xr.chunk(2, dim=-1)
    ref = torch.nn.functional.silu(g) * u * pr[:, None]
    ref.backward(dout.float())

    assert out.dtype == torch.bfloat16 and out.shape == (m, inter)
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(x.grad.float(), xr.grad, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(p.grad, pr.grad, atol=1e-3 * max(1, inter ** 0.5), rtol=1e-3)


def _expert_mlp_reference(x, w1, w2, w3, lens, probs):
    """fp32 per-expert SwiGLU MLP with routing weights: the math of both grouped-GEMM paths."""
    out, s = [], 0
    for e, m in enumerate(lens):
        xe = x[s : s + m]
        g, u = xe @ w1[e].t(), xe @ w3[e].t()
        out.append((torch.nn.functional.silu(g) * u * probs[s : s + m, None]) @ w2[e].t())
        s += m
    return torch.cat(out)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (grouped_gemm / Triton kernels)")
@pytest.mark.parametrize(
    "lens",
    [
        [37, 64, 5, 128],  # no empty expert
        [0, 64, 5, 128],  # empty first
        [37, 0, 0, 128],  # empty in the middle (the case Turbo's HIPBLASLT backend gets wrong)
        [37, 64, 5, 0],  # empty last
        [0, 0, 211, 0],  # a single non-empty expert
        [0, 0, 0, 0],  # no rows at all on this rank
    ],
)
def test_gmm_expert_mlp_matches_reference_with_empty_experts(lens):
    pytest.importorskip("grouped_gemm")
    from primus.backends.deepspeed.turbo_moe import gmm_grouped_swiglu_mlp

    torch.manual_seed(0)
    E, H, inter, m = len(lens), 256, 96, sum(lens)
    dev, bf = "cuda", torch.bfloat16
    w1 = (torch.randn(E, inter, H, device=dev) * 0.05).to(bf).requires_grad_()
    w3 = (torch.randn(E, inter, H, device=dev) * 0.05).to(bf).requires_grad_()
    w2 = (torch.randn(E, H, inter, device=dev) * 0.05).to(bf).requires_grad_()
    x = torch.randn(m, H, device=dev, dtype=bf, requires_grad=True)
    p = torch.rand(m, device=dev, dtype=torch.float32, requires_grad=True)
    dout = torch.randn(m, H, device=dev, dtype=bf)
    experts = SimpleNamespace(w1=w1, w2=w2, w3=w3)

    out = gmm_grouped_swiglu_mlp(experts, x, torch.tensor(lens), p)
    out.backward(dout)

    leaves = [t.detach().float().requires_grad_() for t in (x, w1, w2, w3, p)]
    ref = _expert_mlp_reference(*leaves[:4], lens, leaves[4])
    ref.backward(dout.float())

    assert out.shape == (m, H) and out.dtype == bf

    def close(a, b, name):
        # relative to the reference norm: bf16 GEMMs, fp32 reference
        err = (a.float() - b).norm() / b.norm().clamp_min(1e-6)
        assert err < 2e-2, f"{name}: relative error {err:.3e} (lens={lens})"

    if m:
        close(out, ref, "out")
        close(x.grad, leaves[0].grad, "dx")
        close(p.grad, leaves[4].grad, "dprobs")
    for t, r, name in ((w1, leaves[1], "dw1"), (w2, leaves[2], "dw2"), (w3, leaves[3], "dw3")):
        assert t.grad is not None, f"{name} missing"
        for e, n in enumerate(lens):
            if n == 0:  # empty experts must get exactly zero weight gradient, not garbage
                assert torch.count_nonzero(t.grad[e]) == 0, f"{name}[{e}] non-zero for an empty expert"
            else:
                close(t.grad[e], r.grad[e], f"{name}[{e}]")
