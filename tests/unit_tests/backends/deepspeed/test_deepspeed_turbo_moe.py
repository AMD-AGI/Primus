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
