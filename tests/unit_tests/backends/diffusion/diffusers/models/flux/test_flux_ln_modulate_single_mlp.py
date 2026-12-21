###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""``primus_diffusion_flux.fused_ln_modulate`` together with ``fused_single_mlp``, CPU, tiny 256-aligned Flux, a fake
Primus-Turbo.

Both keys bind a forward on the single blocks. With both on, ``fused_single_mlp`` owns the single block's forward and takes
the LayerNorm + modulation as ``adaln_modulate_bsh_alias`` itself (``fused_ops`` leaves the single blocks alone), so the
build neither refuses (an instance forward already on the block) nor drops one of the two. Defended: which hook binds the
single blocks, that the model equals the stock MXFP6 model in output and every gradient (the exact fakes), the op counts of
one forward (one modulate op per dual-block norm and per single block, one ``mlp_proj_fp6`` per single block), and the
per-call fallback to ``self.norm`` when the op does not take the stream.
"""

from collections import Counter

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

from primus.backends.diffusion.diffusers import (  # noqa: E402
    components,
    models,
    options,
)
from primus.backends.diffusion.diffusers.models.flux import (  # noqa: E402
    fused_forwards,
    fused_ops,
    fused_single_mlp,
)
from primus.backends.diffusion.diffusers.protocols import extension_points  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.models.flux.test_flux_fused_ln_modulate import (  # noqa: E402
    OP,
    install_bsh_ops,
)
from tests.unit_tests.backends.diffusion.diffusers.models.flux.test_flux_fused_single_mlp import (  # noqa: E402,F401  (a fixture)
    FLUX,
    MXFP6,
    SINGLE,
    flux,
    run,
    singles,
    stock_named,
    turbo_fake,
)

HOOKS = ("flux_fused_ops", "quantization", "flux_fused_mlp", "flux_fused_single_mlp")
DUAL = 2  # double blocks of the tiny model
BOTH = {FLUX: {"fused_ln_modulate": True, "fused_single_mlp": True}}


@pytest.fixture
def stack(monkeypatch, turbo_fake):  # noqa: F811
    """``turbo_fake`` (exact ``gemm_fp6``, ``mlp_proj_fp6``) plus the fake ``adaln_modulate_bsh_alias`` and the lifted CUDA /
    BF16 guard of the fused forwards; returns ``(proj_calls, gemm_calls, modulate_calls)``."""
    proj_calls, gemm_calls = turbo_fake
    calls = Counter()
    install_bsh_ops(monkeypatch, calls)
    monkeypatch.setattr(fused_forwards, "_bf16_cuda", lambda x: True)
    return proj_calls, gemm_calls, calls


def build(model, **sections):
    options.load(sections)
    models.load_all(strict=True)
    components.load_all()
    hooks = sorted((h for h in extension_points.model_build_hooks if h.name in HOOKS), key=lambda h: h.order)
    assert [h.name for h in hooks] == list(HOOKS)
    for h in hooks:
        if h.applies(model, None):
            h.apply(model, None)
    return model


def test_both_keys_build_and_single_mlp_owns_the_single_blocks_forward(fresh_options, stack):
    model = build(flux(seed=2), **MXFP6, **BOTH)
    assert all(fused_single_mlp.is_bound(b) for b in singles(model)) and len(singles(model)) == SINGLE
    assert all(fused_ops.is_bound(blk) for blk in model.transformer_blocks)  # the dual blocks stay fused_ops'
    options.reset_for_tests()
    only_mod = build(flux(seed=2), **MXFP6, **{FLUX: {"fused_ln_modulate": True}})
    assert all(fused_ops.is_bound(b) and not fused_single_mlp.is_bound(b) for b in singles(only_mod))


def test_both_keys_equal_the_stock_mxfp6_model_and_count_the_ops(fresh_options, stack):
    proj_calls, gemm_calls, calls = stack
    stock = build(flux(seed=3), **MXFP6)
    gemm_calls.clear()
    out_s, grads_s = run(stock)
    assert calls[OP] == 0 and proj_calls == []

    options.reset_for_tests()
    model = build(flux(seed=3), **MXFP6, **BOTH)
    out_f, grads_f = run(model)
    # norm1 + norm1_context of a dual block (the dual key is off: norm2 / norm2_context too) and the single norm
    assert calls[OP] == 4 * DUAL + SINGLE
    assert len(proj_calls) == fused_single_mlp.call_count() == SINGLE
    torch.testing.assert_close(out_f, out_s, rtol=1e-4, atol=1e-6)
    stock_grads = stock_named(model, grads_f)
    assert stock_grads.keys() == grads_s.keys()
    for name, g in stock_grads.items():
        torch.testing.assert_close(g, grads_s[name], rtol=1e-3, atol=1e-5, msg=name)


def test_a_stream_the_modulate_op_does_not_take_keeps_the_stock_norm(fresh_options, stack, monkeypatch):
    """The per-call guard: no BF16 CUDA stream (the CPU FP32 case without the lifted guard) runs ``self.norm`` and the
    fused MLP op still serves the block."""
    proj_calls, _, calls = stack
    model = build(flux(seed=4), **MXFP6, **BOTH)
    monkeypatch.setattr(fused_forwards, "_bf16_cuda", lambda x: False)
    run(model)
    assert calls[OP] == 0  # every modulate site (dual and single) declined: the stock norms ran
    assert len(proj_calls) == SINGLE
