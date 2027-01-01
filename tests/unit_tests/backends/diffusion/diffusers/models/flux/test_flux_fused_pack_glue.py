###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""``fused_single_act_pack`` together with ``fused_gated_residual`` / ``fused_bias_colsum``: CPU, tiny 256-aligned Flux, a
fake Primus-Turbo.

The single block's ``mlp_proj_fp6`` is called with the arguments of every key that is on (``merged_act_pack`` for the pack
key, ``triton_colsum`` for the colsum key), and the block's outputs go through ``gated_bias_residual`` when the gated
residual key is on. These tests defend that the three keys compose: each combination passes exactly the arguments of its
keys to the op (an argument whose key is off is not passed at all), the model equals the stock model in output and every
gradient, a Turbo that lacks one of the two arguments is refused at build for the key that needs it even when the other keys
are on, and a key whose block key is missing is an error and not a silent no-op. The real kernels are checked on a GPU (the
Turbo tests and the whole-block check), not here.
"""

import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.models.flux import (  # noqa: E402
    fused_mlp,
    fused_single_mlp,
)
from tests.unit_tests.backends.diffusion.diffusers.models.flux.test_flux_fused_single_mlp import (  # noqa: E402,F401
    MXFP6,
    SINGLE,
    batch,
    build,
    flux,
    run,
    singles,
    turbo_fake,
)

FLUX = "primus_diffusion_flux"
BASE = {"fused_adaln_dual": True, "fused_mlp": True, "fused_single_mlp": True}
PACK, GATED, COLSUM = (
    {"fused_single_act_pack": True},
    {"fused_gated_residual": True},
    {"fused_bias_colsum": True},
)


@pytest.fixture
def int1_fake(turbo_fake):  # noqa: F811
    """``turbo_fake`` plus MLP ops that take ``triton_colsum`` (and ``mlp_proj_fp6`` that also takes ``merged_act_pack``) and
    a ``gated_bias_residual``; returns the call records. A key that is off must not appear as an argument, so each record is
    the set of keyword arguments the call passed."""
    ops = sys.modules["primus_turbo.pytorch.ops"]
    rec = {"gbr": 0, "mlp": [], "proj": []}
    inner_mlp, inner_proj = ops.mlp_fp6, ops.mlp_proj_fp6

    def mlp_fp6(x, w1, b1, w2, b2=None, config=None, *, triton_colsum=False):
        rec["mlp"].append({"triton_colsum": triton_colsum})
        return inner_mlp(x, w1, b1, w2, b2, config)

    def mlp_proj_fp6(
        x, w1, b1, o, w_o, w_2, b_out=None, config=None, *, merged_act_pack=False, triton_colsum=False
    ):
        rec["proj"].append({"merged_act_pack": merged_act_pack, "triton_colsum": triton_colsum})
        return inner_proj(x, w1, b1, o, w_o, w_2, b_out, config, merged_act_pack=merged_act_pack)

    def gated_bias_residual(resid, y, gate, bias=None, split=None):
        rec["gbr"] += 1
        out = resid + gate.unsqueeze(1) * (y if bias is None else y + bias)
        return out if split is None else (out[:, :split].clone(), out[:, split:].clone())

    ops.mlp_fp6, ops.mlp_proj_fp6 = mlp_fp6, mlp_proj_fp6
    ops.gated_bias_residual = gated_bias_residual
    ops.gated_bias_residual_shape_error = lambda *args: None
    return rec


#: image tokens whose padded token count (b = 2, 6 text tokens) is four tiles of 256 rows, the smallest the merged pack takes
PACK_TOKENS = dict(img=400)


def _reference(seed):
    """The stock fused single block (the three block keys only) in output and gradients."""
    out, grads = run(build(flux(seed=seed), **MXFP6, **{FLUX: BASE}), **PACK_TOKENS)
    options.reset_for_tests()
    return out, grads


@pytest.mark.parametrize(
    "extra, pack, colsum, gated",
    [
        (PACK, True, False, False),
        ({**PACK, **COLSUM}, True, True, False),
        ({**PACK, **GATED}, True, False, True),
        ({**PACK, **GATED, **COLSUM}, True, True, True),
        (GATED, False, False, True),  # each dyfold key without the pack key: as before the integration
        (COLSUM, False, True, False),
        ({**GATED, **COLSUM}, False, True, True),
    ],
    ids=["pack", "pack+colsum", "pack+gated", "all", "gated", "colsum", "gated+colsum"],
)
def test_the_keys_compose(fresh_options, int1_fake, extra, pack, colsum, gated):
    ref_out, ref_grads = _reference(seed=11)
    int1_fake["proj"].clear()
    int1_fake["mlp"].clear()
    int1_fake["gbr"] = 0

    model = build(flux(seed=11), **MXFP6, **{FLUX: {**BASE, **extra}})
    out, grads = run(model, **PACK_TOKENS)

    assert len(int1_fake["proj"]) == SINGLE and len(int1_fake["mlp"]) > 0
    # exactly the arguments of the keys that are on: one per call, none for a key that is off
    assert all(
        call["merged_act_pack"] is pack and call["triton_colsum"] is colsum for call in int1_fake["proj"]
    )
    assert all(
        call["triton_colsum"] is colsum for call in int1_fake["mlp"]
    )  # the double blocks' MLP: colsum only
    # one folded gated residual per single block per forward, and one per double-block feed-forward (two each)
    assert (int1_fake["gbr"] > 0) is gated
    assert all(fused_single_mlp.is_bound(b) for b in singles(model))
    # the wiring changes no operand: the model is the stock one (the fake ops ignore the flags, the fake gated residual is
    # the expression it replaces)
    torch.testing.assert_close(out, ref_out, rtol=1e-5, atol=1e-6)
    assert grads.keys() == ref_grads.keys()
    for name, g in grads.items():
        torch.testing.assert_close(g, ref_grads[name], rtol=1e-4, atol=1e-6, msg=name)


def test_the_pack_key_does_not_change_the_dyfold_call_pattern(fresh_options, int1_fake):
    """With the glue keys on, switching the pack key on changes only the pack argument: the same number of folded gated
    residuals, the same colsum flags, the same outputs bit for bit (the fake op ignores the pack)."""
    both = {**GATED, **COLSUM}
    out_a, grads_a = run(build(flux(seed=12), **MXFP6, **{FLUX: {**BASE, **both}}))
    calls_a = (int1_fake["gbr"], [c["triton_colsum"] for c in int1_fake["proj"]])
    options.reset_for_tests()
    int1_fake["proj"].clear()
    int1_fake["mlp"].clear()
    int1_fake["gbr"] = 0
    out_b, grads_b = run(build(flux(seed=12), **MXFP6, **{FLUX: {**BASE, **both, **PACK}}))
    calls_b = (int1_fake["gbr"], [c["triton_colsum"] for c in int1_fake["proj"]])
    assert calls_a == calls_b
    torch.testing.assert_close(out_a, out_b, rtol=0, atol=0)
    for name, g in grads_b.items():
        torch.testing.assert_close(g, grads_a[name], rtol=0, atol=0, msg=name)


def test_a_turbo_without_one_argument_is_refused_with_all_keys_on(fresh_options, int1_fake):
    ops = sys.modules["primus_turbo.pytorch.ops"]
    full = ops.mlp_proj_fp6
    all_keys = {FLUX: {**BASE, **PACK, **GATED, **COLSUM}}

    ops.mlp_proj_fp6 = lambda x, w1, b1, o, w_o, w_2, b_out=None, config=None, *, triton_colsum=False: full(
        x, w1, b1, o, w_o, w_2, b_out, config, merged_act_pack=False, triton_colsum=triton_colsum
    )  # an op with triton_colsum but without merged_act_pack
    model = flux()
    with pytest.raises(ValueError, match="fused_single_act_pack: .* has no merged_act_pack"):
        build(model, **MXFP6, **all_keys)
    assert not any(fused_single_mlp.is_bound(b) for b in singles(model))
    options.reset_for_tests()

    ops.mlp_proj_fp6 = lambda x, w1, b1, o, w_o, w_2, b_out=None, config=None, *, merged_act_pack=False: full(
        x, w1, b1, o, w_o, w_2, b_out, config, merged_act_pack=merged_act_pack
    )  # an op with merged_act_pack but without triton_colsum
    model = flux()
    with pytest.raises(ValueError, match="fused_bias_colsum: .* has no triton_colsum"):
        build(model, **MXFP6, **all_keys)
    assert not any(fused_single_mlp.is_bound(b) for b in singles(model))


def test_the_pack_key_without_the_single_mlp_key_is_refused_with_the_glue_keys(fresh_options, int1_fake):
    model = flux()
    hook = fused_single_mlp.FusedSingleMlpBuildHook()
    options.load({FLUX: {**PACK, **COLSUM}, **MXFP6})
    assert hook.applies(model, None) is True
    with pytest.raises(
        ValueError, match=r"fused_single_act_pack needs primus_diffusion_flux\.fused_single_mlp"
    ):
        hook.apply(model, None)
    options.reset_for_tests()
    # the gated residual without a block key it folds is refused too (dyfold's rule still holds beside the pack key)
    with pytest.raises(ValueError, match="also turn on"):
        build(flux(), **MXFP6, **{FLUX: {"fused_single_mlp": True, **PACK, **GATED}})


def test_the_build_log_names_every_key_that_is_on(fresh_options, int1_fake, monkeypatch):
    lines = []
    monkeypatch.setattr(fused_single_mlp, "log", lines.append)
    build(flux(), **MXFP6, **{FLUX: {**BASE, **PACK, **GATED, **COLSUM}})
    text = " ".join(lines)
    for name in ("fused_single_act_pack", "fused_bias_colsum", "fused_gated_residual"):
        assert name in text
    assert fused_mlp.option() is True
