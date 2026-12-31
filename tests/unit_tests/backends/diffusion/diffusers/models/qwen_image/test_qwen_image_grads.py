###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Qwen-Image: which parameters get no gradient and which get an all-zero one (CPU, tiny random model).

The last block computes a text stream whose output stock diffusers drops. ``grad_free_prefixes()`` names what no
gradient reaches (``.grad`` stays ``None``); ``grad_zero_prefixes()`` names what is in the graph but gets a zero
gradient by construction (the text query of the joint attention). Both sets are measured here, not assumed."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from tests.unit_tests.backends.diffusion.diffusers.fixtures.tiny_models import (  # noqa: E402
    qwen_batch,
    tiny_qwen_image,
)


def _with_live_paths(model, seed=1, scale=0.05):
    """diffusers zero-initialises some output layers, which would hide gradient paths: draw every weight."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() >= 2 or not bool(p.abs().sum()):
                p.copy_(torch.randn(p.shape, generator=g) * scale)
    return model


def _by_prefix(model, prefixes):
    return {n for n, _ in model.named_parameters() if n.startswith(tuple(f"{p}." for p in prefixes))}


def _backward(model):
    x, t, cond = qwen_batch(batch_size=2)
    out = model.predict(x, t, cond)
    target = torch.randn(out.shape, generator=torch.Generator().manual_seed(7))
    torch.nn.functional.mse_loss(out, target).backward()


def test_declared_sets_equal_the_measured_none_and_zero_gradients():
    m = _with_live_paths(tiny_qwen_image())
    _backward(m)
    none = {n for n, p in m.named_parameters() if p.grad is None}
    zero = {n for n, p in m.named_parameters() if p.grad is not None and not bool(p.grad.any())}
    last = f"transformer_blocks.{m.config.num_layers - 1}.attn"
    assert none == _by_prefix(m, m.grad_free_prefixes()) and len(none) == 6
    assert zero == _by_prefix(m, m.grad_zero_prefixes())
    assert zero == {f"{last}.add_q_proj.weight", f"{last}.add_q_proj.bias", f"{last}.norm_added_q.weight"}
    assert not (none & zero)


def test_the_flops_count_reads_only_the_no_backward_declaration(monkeypatch):
    """The zero-gradient modules still run their backward, so declaring them must not lower the FLOPs count."""
    m = tiny_qwen_image()
    x, t, cond = qwen_batch(batch_size=1)
    flops = m.flops_per_sample(x, cond)
    monkeypatch.setattr(type(m), "grad_zero_prefixes", lambda self: ())
    assert m.flops_per_sample(x, cond) == flops
    monkeypatch.setattr(type(m), "grad_free_prefixes", lambda self: ())
    assert m.flops_per_sample(x, cond) > flops  # the other declaration does lower it
