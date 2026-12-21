###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Fused LeRoPE kernel (``lerope_kernel``) against the eager path, forward and backward
(``x`` and the inverse frequencies, so ``alpha``). The kernel cases run on a GPU only."""

import pytest
import torch

# isort: split
# the modules under test import Megatron-LM: skip (not error) where it is not installed
pytest.importorskip("megatron.core")
# isort: split

from primus.backends.megatron.core.transformer.mistral_large4.lerope_kernel import (
    fused_lerope_available,
    lerope_rotary,
    lerope_rotary_reference,
)
from primus.backends.megatron.core.transformer.mistral_large4.rotary import (
    yarn_inv_freq,
)

GPU = torch.cuda.is_available()


def _inputs(s, b, h, dim, dtype, device, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(s, b, h, dim, generator=g).to(device=device, dtype=dtype)
    pos = torch.cat([torch.tensor([0, 511, 4095]), torch.randint(0, 1 << 16, (s,), generator=g)])[:s]
    alpha = (torch.randn(dim // 2, generator=g) * 0.3).to(device)
    return x, pos.to(device), alpha


def _inv(alpha):
    return yarn_inv_freq(alpha.numel() * 2, 10000.0, 2048.0, 512, 32.0, 1.0).to(alpha.device) * alpha.exp()


def test_reference_is_the_interleaved_rotation():
    """The eager path rotates pairs (x[2i], x[2i+1]) by pos * inv_freq[i], output [evens | odds]."""
    x, pos, alpha = _inputs(5, 2, 3, 8, torch.float64, "cpu")
    inv = _inv(alpha).double()
    y = lerope_rotary_reference(x, pos, inv)
    # the model computes the angles in fp32 (positions.float() * inv_freq.float())
    ang = (pos.float()[:, None] * inv.float()[None, :]).double()
    c, s = ang.cos()[:, None, None, :], ang.sin()[:, None, None, :]
    x0, x1 = x[..., 0::2], x[..., 1::2]
    torch.testing.assert_close(y, torch.cat([x0 * c - x1 * s, x1 * c + x0 * s], -1))


def test_cpu_falls_back_to_the_reference_and_alpha_gets_a_gradient():
    x, pos, alpha = _inputs(6, 1, 2, 8, torch.float32, "cpu")
    alpha.requires_grad_(True)
    assert not fused_lerope_available(x)
    y = lerope_rotary(x, pos, _inv(alpha))
    y.square().sum().backward()
    assert alpha.grad is not None and torch.isfinite(alpha.grad).all() and alpha.grad.abs().sum() > 0
    # the values and the gradient are the reference's
    ref_alpha = alpha.detach().clone().requires_grad_(True)
    y_ref = lerope_rotary_reference(x, pos, _inv(ref_alpha))
    y_ref.square().sum().backward()
    torch.testing.assert_close(y, y_ref)
    torch.testing.assert_close(alpha.grad, ref_alpha.grad)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if GPU else []))
def test_empty_sequence_returns_empty(device):
    x = torch.empty(0, 2, 3, 8, device=device)
    alpha = torch.zeros(4, device=device)
    y = lerope_rotary(x, torch.empty(0, dtype=torch.long, device=device), _inv(alpha))
    assert y.shape == x.shape


def test_bad_width_or_inv_freq_refused_on_every_path():
    """An odd width or an inv_freq of the wrong length is refused before dispatch, so the eager
    (CPU) path errors exactly like the kernel instead of rotating part of the slice."""
    x, pos, alpha = _inputs(4, 1, 2, 8, torch.float32, "cpu")
    with pytest.raises(ValueError, match="must be even"):
        lerope_rotary(x[..., :7], pos, _inv(alpha)[:3])
    with pytest.raises(ValueError, match="inverse frequencies"):
        lerope_rotary(x, pos, _inv(alpha)[:3])


def test_positions_must_match_the_rows():
    x, pos, alpha = _inputs(4, 1, 1, 8, torch.float32, "cpu")
    with pytest.raises(ValueError, match="positions"):
        lerope_rotary(x, pos[:3], _inv(alpha))


@pytest.mark.skipif(not GPU, reason="the fused kernel runs on a GPU")
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 2e-2)])
@pytest.mark.parametrize("shape", [(64, 2, 16, 64), (37, 1, 33, 64), (1, 1, 1, 64), (19, 3, 1, 64)])
# alpha frozen (the model's buffer: the kernel's NEED_DINV=False path, dx only) or trainable
@pytest.mark.parametrize("alpha_grad", [False, True])
def test_kernel_matches_reference_forward_and_backward(shape, dtype, tol, alpha_grad, monkeypatch):
    from primus.backends.megatron.core.transformer.mistral_large4 import lerope_kernel

    need_dinv = []  # NEED_DINV of every backward launch of the fused kernel
    real_bwd = lerope_kernel._lerope_bwd_kernel

    class _Spy:
        def __getitem__(self, grid):
            launch = real_bwd[grid]

            def run(*a, **k):
                need_dinv.append(k["NEED_DINV"])
                return launch(*a, **k)

            return run

    monkeypatch.setattr(lerope_kernel, "_lerope_bwd_kernel", _Spy())
    s, b, h, dim = shape
    x, pos, alpha = _inputs(s, b, h, dim, dtype, "cuda", seed=s + h)
    # the comparison is only meaningful if lerope_rotary takes the fused kernel (Triton present)
    assert fused_lerope_available(x), "Triton is missing: lerope_rotary would run the eager path"
    dy = torch.randn(x.shape, generator=torch.Generator(device="cpu").manual_seed(1)).to("cuda", dtype)
    outs = []
    for fn in (lerope_rotary, lerope_rotary_reference):
        xx = x.clone().requires_grad_(True)
        aa = alpha.clone().requires_grad_(alpha_grad)
        xr = xx if fn is lerope_rotary else xx.float()  # reference in fp32, as an L2 spec runs it
        y = fn(xr, pos, _inv(aa))
        (y.float() * dy.float()).sum().backward()
        out = (y.float(), xx.grad.float())
        if alpha_grad:
            out += (aa.grad.float(),)
        else:
            assert aa.grad is None
        outs.append(out)
    for got, ref in zip(outs[0], outs[1]):
        scale = ref.abs().max().clamp_min(1e-12)
        assert float((got - ref).abs().max() / scale) <= tol
    # the fused backward ran once, with NEED_DINV only when alpha takes a gradient
    assert need_dinv == [alpha_grad]


@pytest.mark.skipif(not GPU, reason="the fused kernel runs on a GPU")
def test_kernel_backward_is_deterministic():
    x, pos, alpha = _inputs(128, 2, 16, 64, torch.bfloat16, "cuda")
    assert fused_lerope_available(x), "Triton is missing: lerope_rotary would run the eager path"
    grads = []
    for _ in range(3):
        aa = alpha.clone().requires_grad_(True)
        lerope_rotary(x, pos, _inv(aa)).float().square().sum().backward()
        grads.append(aa.grad.clone())
    assert all(torch.equal(grads[0], g) for g in grads[1:])


@pytest.mark.skipif(not GPU, reason="the fused kernel runs on a GPU")
@pytest.mark.parametrize("layout", ["slice", "expand"])
def test_kernel_on_mla_strided_inputs_at_nonzero_positions(layout):
    """The inputs MLA passes: the strided rope slice q[..., nope:] of a wider head, and a k_pe
    expanded over the heads; one row at a nonzero position (angle != 0), so a kernel that ignored
    inv_freq or never wrote dinv would differ from the reference."""
    g = torch.Generator(device="cpu").manual_seed(7)
    s, b, h, nope, rope = 5, 2, 4, 64, 64
    if layout == "slice":
        full = torch.randn(s, b, h, nope + rope, generator=g).to("cuda")
        x = full[..., nope:]  # not contiguous
    else:
        x = torch.randn(s, b, 1, rope, generator=g).to("cuda").expand(s, b, h, rope)
    assert not x.is_contiguous()
    pos = torch.tensor([3, 100, 511, 4095, 70000], device="cuda")
    alpha = (torch.randn(rope // 2, generator=g) * 0.3).to("cuda")
    grads, ys, dxs = [], [], []
    for fn in (lerope_rotary, lerope_rotary_reference):
        aa = alpha.clone().requires_grad_(True)
        if layout == "slice":
            # a fresh leaf of the full head width each time; the kernel gets its strided slice
            # (pub-96a566701e: a clone would be contiguous and hide a row-stride bug)
            leaf = full.detach().clone().requires_grad_(True)
            xx = leaf[..., nope:]
            assert not xx.is_contiguous()
        else:
            leaf = None
            xx = x
        y = fn(xx, pos, _inv(aa))
        y.square().sum().backward()
        ys.append(y)
        grads.append(aa.grad)
        dxs.append(None if leaf is None else leaf.grad)
    torch.testing.assert_close(ys[0], ys[1], rtol=1e-5, atol=1e-5)
    assert grads[1].abs().sum() > 0
    torch.testing.assert_close(grads[0], grads[1], rtol=1e-4, atol=1e-4)
    if layout == "slice":
        # dx of the strided slice equals the reference's; the nope columns get no gradient
        torch.testing.assert_close(dxs[0], dxs[1], rtol=1e-5, atol=1e-5)
        assert dxs[0][..., :nope].abs().sum() == 0


def test_one_dim_input_is_refused():
    """A 1-D x of length 2F with 2F positions passes the width and position checks; it is refused
    (the fused path would otherwise return an unwritten tensor)."""
    alpha = torch.zeros(4)
    with pytest.raises(ValueError, match="at least 2 dims"):
        lerope_rotary(torch.randn(8), torch.arange(8), _inv(alpha))
