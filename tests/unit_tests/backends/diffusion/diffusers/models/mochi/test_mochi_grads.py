###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Mochi-1: which parameters get an all-zero gradient (CPU, tiny random model).

The last block is built with ``context_pre_only``: its text output is dropped, so the text query of its attention is in
the graph with a gradient of exactly zero. ``grad_zero_prefixes()`` declares it; the set is measured here, not assumed."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.models.mochi.model import (  # noqa: E402
    PrimusMochiTransformer,
)

CFG = dict(
    patch_size=2, num_attention_heads=3, attention_head_dim=16, num_layers=3, pooled_projection_dim=48,
    in_channels=12, text_embed_dim=32, time_embed_dim=16,
)  # fmt: skip


def _model_with_live_paths(seed=1, scale=0.05):
    """diffusers zero-initialises some output layers, which would hide gradient paths: draw every weight."""
    torch.manual_seed(0)
    m = PrimusMochiTransformer(**CFG)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() >= 2 or not bool(p.abs().sum()):
                p.copy_(torch.randn(p.shape, generator=g) * scale)
    return m


def _batch(m, b=2):
    g = torch.Generator().manual_seed(100)
    raw = {
        "latents": torch.randn(b, CFG["in_channels"], 2, 4, 4, generator=g),
        "prompt_embeds": torch.randn(b, 5, CFG["text_embed_dim"], generator=g),
    }
    x, cond = m.conditioning_adapter().adapt(raw)
    return x, torch.full((b,), 0.4), cond


def test_declared_set_equals_the_measured_zero_gradients():
    m = _model_with_live_paths()
    x, t, cond = _batch(m)
    out = m.predict(x, t, cond)
    torch.nn.functional.mse_loss(
        out, torch.randn(out.shape, generator=torch.Generator().manual_seed(7))
    ).backward()
    none = {n for n, p in m.named_parameters() if p.grad is None}
    zero = {n for n, p in m.named_parameters() if p.grad is not None and not bool(p.grad.any())}
    declared = {
        n for n, _ in m.named_parameters() if n.startswith(tuple(f"{p}." for p in m.grad_zero_prefixes()))
    }
    last = f"transformer_blocks.{CFG['num_layers'] - 1}.attn1"
    assert zero == declared == {f"{last}.add_q_proj.weight", f"{last}.norm_added_q.weight"}
    assert not none  # every other parameter is reached by the loss: nothing to declare as gradient-free
    assert not hasattr(m, "grad_free_prefixes")


def test_the_flops_count_does_not_read_the_declaration(monkeypatch):
    """The zero-gradient modules still run their backward: declaring them must not lower the FLOPs count."""
    m = PrimusMochiTransformer(**CFG)
    x, t, cond = _batch(m)
    flops = m.flops_per_sample(x, cond)
    monkeypatch.setattr(type(m), "grad_zero_prefixes", lambda self: ())
    assert m.flops_per_sample(x, cond) == flops
