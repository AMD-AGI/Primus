###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Qwen4-MoE training numerics that must round like the SGLang rollout (CPU)."""

import torch
import torch.nn.functional as F


def _reference_rope(x, positions, inv_freq):
    """SGLang ``triton_mrope_fused`` for text: fp32 cos/sin, fp32 rotation, one cast."""
    half = inv_freq.shape[0]
    freqs = positions.double().unsqueeze(-1) * inv_freq.double().unsqueeze(0)
    cos, sin = freqs.cos().float().unsqueeze(-2), freqs.sin().float().unsqueeze(-2)
    x1, x2 = x[..., :half].float(), x[..., half : 2 * half].float()
    rot = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)
    return torch.cat([rot, x[..., 2 * half :]], dim=-1)


def test_partial_rope_rotates_in_fp32_and_casts_once():
    from primus.backends.megatron.core.transformer.qwen4_moe.rope import (
        apply_partial_neox_rope,
        rope_inv_freq,
    )

    torch.manual_seed(0)
    head_dim, rotary_dim = 128, 64
    inv_freq = rope_inv_freq(rotary_dim, 1.0e7)
    positions = torch.tensor([0, 1, 7, 2047, 2048, 8191, 11263])
    x = torch.randn(positions.numel(), 4, head_dim).to(torch.bfloat16)

    out = apply_partial_neox_rope(x, positions, inv_freq)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out[..., rotary_dim:], x[..., rotary_dim:])
    ref = _reference_rope(x, positions, inv_freq)
    # fp32 vs fp64 angles may flip a last-bit rounding; bf16 cos/sin math is off by far more.
    assert (out.float() - ref.float()).abs().max() <= 2**-7 * ref.float().abs().max()
    assert (out != ref).float().mean() < 0.01


def test_gdn_decay_uses_bf16_rounded_dt_bias_and_keeps_its_gradient():
    from primus.backends.megatron.core.transformer.qwen4_moe.gdn import gdn_decay

    torch.manual_seed(0)
    A_log = torch.randn(8, dtype=torch.float32, requires_grad=True)
    dt_bias = (torch.ones(8) + 1e-3 * torch.arange(1, 9)).requires_grad_()  # not bf16-representable
    alpha = torch.randn(5, 8).to(torch.bfloat16)

    g = gdn_decay(A_log, dt_bias, alpha)
    rounded = dt_bias.detach().to(torch.bfloat16).float()
    assert not torch.equal(rounded, dt_bias.detach())
    expected = -A_log.detach().exp() * F.softplus(alpha.float() + rounded)
    assert g.dtype == torch.float32
    assert torch.equal(g, expected)

    g.sum().backward()
    rd = rounded.clone().requires_grad_()
    (-A_log.detach().exp() * F.softplus(alpha.float() + rd)).sum().backward()
    assert torch.allclose(dt_bias.grad, rd.grad)
    assert A_log.grad is not None
