"""The relative-bias gradient kernel (rel_bias_grad.py) at Inkling Large's attention shapes.

1. the kernel against a dense fp32 reference of ``dS`` gathered on the band;
2. Inkling's flex attention with the gradient split out against flex with the
   bias buffer's own (atomic-scatter) gradient: output and the grads of q, k,
   v, rel_states and rel_proj, forward and backward.
"""

import pytest
import torch

from primus.backends.megatron.core.transformer.inkling import attention as ia
from primus.backends.megatron.core.transformer.inkling.rel_bias_grad import (
    rel_bias_grad,
    rel_bias_grad_reference,
)

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
    pytest.mark.skipif(ia.flex_attention is None, reason="torch has no flex_attention"),
]

# (name, heads, kv groups, window, rel_extent, log scaling): Inkling Large, seq 4096, head dim 128, d_rel 16
LAYERS = [("sliding", 64, 16, 512, 512, False), ("global", 64, 8, None, 1024, True)]
S, D, D_REL = 4096, 128, 16


@pytest.mark.parametrize("name,h,g,window,extent,log", LAYERS)
def test_kernel_matches_dense_reference(name, h, g, window, extent, log):
    torch.manual_seed(0)
    dev, dt, b = "cuda", torch.bfloat16, 1
    q = torch.randn(b, h, S, D, device=dev, dtype=dt)
    k = torch.randn(b, g, S, D, device=dev, dtype=dt)
    v = torch.randn(b, g, S, D, device=dev, dtype=dt)
    rel = torch.randn(S, b, h, extent, device=dev, dtype=dt).permute(1, 2, 0, 3)  # the model's strides
    dout = torch.randn(b, h, S, D, device=dev, dtype=dt)
    scale = 1.0 / D
    # out and lse from the dense softmax, so the reference is self-consistent
    heads = 8
    out = torch.empty_like(q)
    lse = torch.empty(b, h, S, device=dev, dtype=torch.float32)
    pos = torch.arange(S, device=dev)
    dist = pos[:, None] - pos[None, :]
    allowed = (dist >= 0) if window is None else (dist >= 0) & (dist < window)
    for h0 in range(0, h, heads):
        sl = slice(h0, h0 + heads)
        kk = k.float().repeat_interleave(h // g, dim=1)[:, sl]
        vv = v.float().repeat_interleave(h // g, dim=1)[:, sl]
        idx = dist.clamp(0, extent - 1).expand(b, heads, S, S)
        bias = torch.where((dist >= 0) & (dist < extent), rel[:, sl].float().gather(-1, idx), 0.0)
        sc = torch.matmul(q[:, sl].float(), kk.transpose(-1, -2)) * scale + bias
        sc = sc.masked_fill(~allowed, float("-inf"))
        lse[:, sl] = torch.logsumexp(sc, -1)
        out[:, sl] = torch.matmul(torch.softmax(sc, -1), vv).to(dt)
        del kk, vv, idx, bias, sc

    got = rel_bias_grad(
        q, k, v, out, dout, lse, rel, scale, extent if window is None else min(extent, window)
    )
    for h0 in range(0, h, heads):
        sl = slice(h0, h0 + heads)
        gsl = slice(h0 // (h // g), (h0 + heads) // (h // g))
        ref = rel_bias_grad_reference(
            q[:, sl], k[:, gsl], v[:, gsl], out[:, sl], dout[:, sl], lse[:, sl], rel[:, sl], scale, extent
        )
        err = (got[:, sl].float() - ref.float()).abs().max().item()
        mag = ref.float().abs().max().item()
        assert err <= 1e-2 * mag + 1e-3, (name, h0, err, mag)
    # nothing written outside the band
    t = torch.arange(S, device=dev)[:, None]
    d = torch.arange(extent, device=dev)[None, :]
    assert got[0, 0][d > t].abs().max().item() == 0.0


def _attention_module(window, extent, log):
    class Cfg:
        log_scaling_n_floor = 1024  # small floor so the log scaling is active at seq 4096
        log_scaling_alpha = 0.1

    c = ia.InklingCoreAttention.__new__(ia.InklingCoreAttention)
    torch.nn.Module.__init__(c)
    c.config = Cfg()
    c.softmax_scale = 1.0 / D
    c.window = window
    c.rel_extent = extent
    c.is_sliding = window is not None
    c.log_scaling = log
    c.training = True
    c.dropout_p = 0.0
    return c


def _run(c, inputs, gout, split):
    saved = ia._split_rel_bias_grad
    if not split:
        ia._split_rel_bias_grad = lambda *a: False
    try:
        xs = [t.detach().clone().requires_grad_(True) for t in inputs]
        out = c._flex(*xs, None)
        out.backward(gout)
        return out.detach(), [x.grad for x in xs]
    finally:
        ia._split_rel_bias_grad = saved


@pytest.mark.parametrize("name,h,g,window,extent,log", LAYERS)
def test_flex_split_grad_matches_buffer_grad(name, h, g, window, extent, log):
    torch.manual_seed(0)
    dev, dt, b = "cuda", torch.bfloat16, 1
    inputs = [
        torch.randn(S, b, h, D, device=dev, dtype=dt),
        torch.randn(S, b, g, D, device=dev, dtype=dt),
        torch.randn(S, b, g, D, device=dev, dtype=dt),
        torch.randn(S, b, h, D_REL, device=dev, dtype=dt),
        torch.randn(D_REL, extent, device=dev, dtype=dt) * 0.1,
    ]
    gout = torch.randn(S, b, h * D, device=dev, dtype=dt)
    c = _attention_module(window, extent, log)
    assert ia._split_rel_bias_grad(inputs[0], inputs[3].clone().requires_grad_(True), None)
    new_out, new_grads = _run(c, inputs, gout, split=True)
    old_out, old_grads = _run(c, inputs, gout, split=False)
    torch.testing.assert_close(new_out, old_out, atol=0, rtol=0)  # same forward kernel
    for nm, a, r in zip(("query", "key", "value", "rel_states", "rel_proj"), new_grads, old_grads):
        assert torch.isfinite(a).all(), nm
        err = (a.float() - r.float()).abs().max().item()
        mag = r.float().abs().max().item()
        # q/k/v grads come from the same flex backward; rel_states/rel_proj differ by bf16 rounding of dS
        assert err <= 2e-2 * mag + 1e-3, (name, nm, err, mag)
