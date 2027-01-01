###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Shared pieces of the LayerNorm + modulation op tests: a plain-torch stand-in for the fused op (its documented forward and a
hand-written single-pass backward, not autograd of the forward), the block counts of the tiny Flux model, and the helpers
that run one forward + backward and compare two runs."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

from primus.backends.diffusion.diffusers import options  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)
from tests.unit_tests.backends.diffusion.diffusers.models.flux import (  # noqa: E402
    test_flux_fused_ops as fo,
)

DUAL_BLOCKS, SINGLE_BLOCKS = fo.CFG["num_layers"], fo.CFG["num_single_layers"]
#: op calls of one forward: norm1 + norm1_context (+ norm2 + norm2_context unless fused_adaln_dual takes them) per dual block,
#: norm per single block
CALLS_ALONE = 4 * DUAL_BLOCKS + SINGLE_BLOCKS
CALLS_WITH_DUAL = 2 * DUAL_BLOCKS + SINGLE_BLOCKS


class _FakeAdaLNModulate(torch.autograd.Function):
    """Forward as ``primus_turbo.pytorch.ops.adaln_bsh.AdaLNModulate``; backward as the single-pass operator does it."""

    @staticmethod
    def forward(ctx, x, scale_p1, shift, eps, alias):
        H = x.shape[2]
        out, mean, rstd = torch.native_layer_norm(x.float(), (H,), None, None, eps)
        y = (out * scale_p1 + shift).to(x.dtype)
        ctx.save_for_backward(x, mean, rstd, scale_p1)
        ctx.alias = alias
        return (y, x.view_as(x)) if alias else y

    #: per backward call: whether the alias output received a (non-zero) gradient, i.e. the block's residual path read it
    alias_grad_seen = []

    @staticmethod
    def backward(ctx, gy, galias=None):
        x, mean, rstd, scale_p1 = ctx.saved_tensors
        if ctx.alias and not torch.compiler.is_compiling():  # a log of the eager runs only
            _FakeAdaLNModulate.alias_grad_seen.append(galias is not None and bool((galias != 0).any()))
        g = gy.float()
        xhat = (x.float() - mean) * rstd
        gs = g * scale_p1
        dx = rstd * (gs - gs.mean(-1, keepdim=True) - xhat * (gs * xhat).mean(-1, keepdim=True))
        if (
            ctx.alias and galias is not None
        ):  # the residual path's gradient, added to dx in registers by the kernel
            dx = dx + galias.float()
        dscale = (g * xhat).sum(1, keepdim=True)  # [B, 1, H]
        dshift = g.sum(1, keepdim=True)
        return dx.to(x.dtype), dscale, dshift, None, None


def _as_b1h(t, x):  # as the real op: a [B, H] modulation tensor becomes a [B, 1, H] view
    return (
        t.unsqueeze(1)
        if isinstance(t, torch.Tensor) and x.dim() == 3 and t.shape == (x.shape[0], x.shape[2])
        else t
    )


@pytest.fixture
def load(fresh_options):
    def setter(**sections):
        options.load(sections)

    return setter


@pytest.fixture
def declines(monkeypatch):
    """The messages of the once-only decline report (``primus.core.utils.module_utils.warning_rank_0`` collected in a list)."""
    from primus.core.utils import module_utils

    messages = []
    monkeypatch.setattr(module_utils, "warning_rank_0", messages.append)
    return messages


def run(model, seed=0, latents_grad=True):
    """One forward + backward; returns ``(output, parameter grads, grad of the latents)``."""
    latents, t, cond = tm.flux_batch(seed=seed)
    latents.requires_grad_(latents_grad)
    out = model.predict(latents, t, cond)
    out.pow(2).mean().backward()
    return out, {n: p.grad.clone() for n, p in model.named_parameters()}, latents.grad


def assert_close_all(got, want, rtol=1e-4, atol=1e-5):
    (out_g, grads_g, lat_g), (out_w, grads_w, lat_w) = got, want
    torch.testing.assert_close(out_g, out_w, rtol=rtol, atol=1e-6)
    torch.testing.assert_close(lat_g, lat_w, rtol=rtol, atol=atol, msg="latents grad")
    assert set(grads_g) == set(grads_w)
    for k in grads_w:
        torch.testing.assert_close(grads_g[k], grads_w[k], rtol=rtol, atol=atol, msg=k)


# ---- the key and the binding ---------------------------------------------------------------------------
