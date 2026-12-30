"""Fused Triton short conv vs the F.conv1d formulation, at Inkling Large's shapes, forward and backward."""

import pytest
import torch

from primus.backends.megatron.core.transformer.inkling.short_conv import (
    short_conv,
    short_conv_reference,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _inputs(s, b, c, k, strided, dtype=torch.bfloat16):
    torch.manual_seed(0)
    if strided:  # K/V come out of a split of the fused qkv projection
        base = torch.randn(s, b, 3 * c, device="cuda", dtype=dtype)
        x = base[:, :, c : 2 * c]
    else:
        x = torch.randn(s, b, c, device="cuda", dtype=dtype)
    w = torch.randn(c, 1, k, device="cuda", dtype=dtype) * 0.3
    return x, w


@pytest.mark.parametrize(
    "s,b,c,strided",
    [(4096, 1, 6144, False), (4096, 1, 2048, True), (4096, 2, 2048, False), (1000, 1, 300, True)],
)
def test_short_conv_matches_reference(s, b, c, strided):
    k = 4
    x, w = _inputs(s, b, c, k, strided)
    g = torch.randn(s, b, c, device="cuda", dtype=x.dtype)

    xr = x.detach().clone().requires_grad_(True)
    wr = w.detach().clone().requires_grad_(True)
    yr = short_conv_reference(xr, wr)
    yr.backward(g)

    xt = x.detach().clone().requires_grad_(True)
    wt = w.detach().clone().requires_grad_(True)
    yt = short_conv(xt, wt)  # the Triton kernel on a GPU
    yt.backward(g)

    # fp32 reference in float64 for the weight grad
    torch.testing.assert_close(yt.float(), yr.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(xt.grad.float(), xr.grad.float(), atol=1e-2, rtol=1e-2)
    x64 = x.double().permute(1, 2, 0)
    w64 = w.double().requires_grad_(True)
    y64 = torch.nn.functional.conv1d(x64, w64, padding=k - 1, groups=c)[..., :s]
    y64.backward(g.double().permute(1, 2, 0))
    err_t = (wt.grad.double() - w64.grad).abs().max().item()
    err_r = (wr.grad.double() - w64.grad).abs().max().item()
    scale = w64.grad.abs().max().item()
    assert err_t <= max(2 * err_r, 1e-2 * scale), (err_t, err_r, scale)
    # exact forward when computed the same way: bitwise rounding diffs only
    assert (yt.float() - yr.float()).abs().max().item() < 0.05
