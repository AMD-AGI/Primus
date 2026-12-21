###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""The glue keys of the diffusers-path Flux together: ``fused_single_act_pack``, ``fused_gated_residual``,
``fused_bias_colsum``, ``joint_single_stream``, ``fused_ln_modulate_bwd`` and ``primus_diffusion_precision.
mxfp6_prequant_gather``. CPU, tiny 256-aligned Flux, a fake Primus-Turbo.

Each key has its own test file; this file defends that they compose. The four block-level key sets (the glue keys alone, + joint,
+ joint + LayerNorm op, + LayerNorm op) are built in turn: in each the single block's ``mlp_proj_fp6``
gets exactly the arguments of the keys that are on, the folded gated residual gets the residual in the shape the stream has
(two halves with ``resid2`` in the pair mode with the LayerNorm op, one tensor without a split in the joint stream), the
LayerNorm op hands the residual over as halves only where the stream is a pair, and the model equals the stock model in output
and every gradient. The pre-quantized gather is a model-build hook of the FSDP2 wrap (it changes where the weights are packed,
not the block's operands): here the whole set of keys passes validation together, the hook chain is in order, and the recipe
it needs is checked next to the block keys. The kernels run on a GPU (the Primus-Turbo tests and the whole-block bench), the
FSDP2 mechanics on real process groups in ``distributed/test_mx6_prequant_fsdp_cpu.py``.
"""

import sys
import types
from collections import Counter

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
# the keys below land in the Flux glue change (joint_single_stream, the glue keys, fused_ln_modulate_bwd): without it this module is not collected
pytest.importorskip("primus.backends.diffusion.diffusers.models.flux.joint_single")
import torch.nn.functional as F  # noqa: E402

from primus.backends.diffusion.diffusers import (  # noqa: E402
    components,
    models,
    options,
)
from primus.backends.diffusion.diffusers.models.flux import (  # noqa: E402
    fused_forwards,
    fused_ops,
    fused_single_mlp,
    joint_single,
)
from primus.backends.diffusion.diffusers.protocols import extension_points  # noqa: E402
from primus.backends.diffusion.diffusers.quantization import (  # noqa: E402
    precision as prec,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures.fake_ln_modulate import (  # noqa: E402,F401
    CALLS_WITH_DUAL,
    DUAL_BLOCKS,
    SINGLE_BLOCKS,
)
from tests.unit_tests.backends.diffusion.diffusers.models.flux import (  # noqa: E402
    test_flux_fused_single_mlp as single_mlp,
)
from tests.unit_tests.backends.diffusion.diffusers.models.flux.test_flux_fused_ln_modulate_bwd import (  # noqa: E402,F401
    OP,
    SPLIT_OP,
    install_rows_ops,
)
from tests.unit_tests.backends.diffusion.diffusers.models.flux.test_flux_fused_single_mlp import (  # noqa: E402,F401
    MXFP6,
    PREC,
    flux,
    singles,
    stock_named,
    turbo_fake,
)

FLUX = "primus_diffusion_flux"
HOOKS = (
    "flux_fused_ops",
    "quantization",
    "flux_fused_mlp",
    "flux_fused_single_mlp",
    "flux_joint_single_stream",
)
BASE = {"fused_adaln_dual": True, "fused_mlp": True, "fused_single_mlp": True}
GLUE = {"fused_single_act_pack": True, "fused_gated_residual": True, "fused_bias_colsum": True}
JOINT = {"joint_single_stream": True}
LNBWD = {"fused_ln_modulate_bwd": True}
#: the block-level key sets: the glue keys alone, + joint, + joint + LayerNorm op, + LayerNorm op (pair mode)
KEY_SETS = {
    "glue": GLUE,
    "glue_joint": {**GLUE, **JOINT},
    "glue_joint_lnbwd": {**GLUE, **JOINT, **LNBWD},
    "glue_lnbwd": {**GLUE, **LNBWD},
}
DUAL_OP = "gated_residual_adaln"
#: the tiny batch's text and image lengths. 2 x (6 + 400) tokens pad to 4 tiles of 256 rows, a count ``merged_act_pack`` takes (an even
#: number of at least four tiles): fewer tokens would make the op get no ``merged_act_pack``, with ``fused_single_act_pack`` on
TEXT, IMAGE = 6, 400


def run(model, seed=0):
    return single_mlp.run(model, seed, img=IMAGE)


@pytest.fixture
def all_keys_fake(monkeypatch, turbo_fake):  # noqa: F811
    """``turbo_fake`` + the fake LayerNorm ops and ``gated_residual_adaln`` (``fused_adaln_dual``) with the CUDA / BF16 guard
    lifted + MLP ops that take ``merged_act_pack`` / ``triton_colsum`` + a ``gated_bias_residual`` that takes ``resid2``.
    Returns ``(ln_calls, rec)``: the counter of the LayerNorm ops and ``gated_residual_adaln`` and the records of the MLP /
    gated-residual calls (the keyword arguments each call was given)."""
    ops = sys.modules["primus_turbo.pytorch.ops"]
    ln_calls = Counter()
    install_rows_ops(monkeypatch, ln_calls)

    def gated_residual_adaln(x_i, a_i, g_i, s_i, h_i, x_t, a_t, g_t, s_t, h_t, eps):
        ln_calls[DUAL_OP] += 1
        outs = []
        for x, a, g, s, h in ((x_i, a_i, g_i, s_i, h_i), (x_t, a_t, g_t, s_t, h_t)):
            x1 = x + g[:, None] * a
            outs += [x1, F.layer_norm(x1, x1.shape[-1:], eps=eps) * (1 + s[:, None]) + h[:, None]]
        return outs[0], outs[1], outs[2], outs[3]

    ops.gated_residual_adaln = gated_residual_adaln
    utils = types.ModuleType("primus_turbo.pytorch.core.utils")
    utils.is_gfx950 = lambda: True
    monkeypatch.setitem(sys.modules, "primus_turbo.pytorch.core.utils", utils)
    monkeypatch.setattr(fused_forwards, "_bf16_cuda", lambda x: True)
    rec = {"gbr": [], "mlp": [], "proj": []}
    inner_mlp, inner_proj = ops.mlp_fp6, ops.mlp_proj_fp6

    def mlp_fp6(x, w1, b1, w2, b2=None, config=None, *, triton_colsum=False):
        rec["mlp"].append({"triton_colsum": triton_colsum})
        return inner_mlp(x, w1, b1, w2, b2, config)

    def mlp_proj_fp6(
        x, w1, b1, o, w_o, w_2, b_out=None, config=None, *, merged_act_pack=False, triton_colsum=False
    ):
        rec["proj"].append({"merged_act_pack": merged_act_pack, "triton_colsum": triton_colsum})
        return inner_proj(x, w1, b1, o, w_o, w_2, b_out, config, merged_act_pack=merged_act_pack)

    def gated_bias_residual(resid, y, gate, bias=None, split=None, resid2=None):
        rec["gbr"].append(
            dict(
                resid=tuple(resid.shape),
                y=tuple(y.shape),
                bias=None if bias is None else tuple(bias.shape),
                split=split,
                **({} if resid2 is None else {"resid2": tuple(resid2.shape)}),
            )
        )
        if resid2 is not None:
            resid = torch.cat((resid, resid2), dim=1)
        out = resid + gate.unsqueeze(1) * (y if bias is None else y + bias)
        return out if split is None else (out[:, :split].clone(), out[:, split:].clone())

    ops.mlp_fp6, ops.mlp_proj_fp6 = mlp_fp6, mlp_proj_fp6
    ops.gated_bias_residual = gated_bias_residual
    ops.gated_bias_residual_shape_error = lambda *args: None
    return ln_calls, rec


def build(model, **sections):
    """The five block-level hooks in order (what the trainer runs); the pre-quantized gather is not one of them (FSDP2)."""
    options.load(sections)
    models.load_all(strict=True)
    components.load_all()
    hooks = sorted((h for h in extension_points.model_build_hooks if h.name in HOOKS), key=lambda h: h.order)
    assert [h.name for h in hooks] == sorted(HOOKS, key=lambda n: next(h.order for h in hooks if h.name == n))
    for h in hooks:
        if h.applies(model, None):
            h.apply(model, None)
    return model


def _single_calls(rec, joint):
    """The folded gated residual of the single blocks: the pair mode passes a split, the joint stream's residual is the
    joint tensor [B, text + image, H]."""
    if joint:
        return [c for c in rec["gbr"] if c["resid"][1] == TEXT + IMAGE]
    return [c for c in rec["gbr"] if c["split"] is not None]


@pytest.mark.parametrize("key_set", list(KEY_SETS), ids=list(KEY_SETS))
def test_the_key_sets_compose_and_equal_the_stock_model(fresh_options, all_keys_fake, key_set):
    ln_calls, rec = all_keys_fake
    keys = KEY_SETS[key_set]
    joint, lnbwd = "joint_single_stream" in keys, "fused_ln_modulate_bwd" in keys

    stock = build(flux(seed=21), **MXFP6)
    out_s, grads_s = run(stock)
    options.reset_for_tests()
    for r in rec.values():
        r.clear()
    ln_calls.clear()

    model = build(flux(seed=21), **MXFP6, **{FLUX: {**BASE, **keys}})
    out, grads = run(model)

    assert (
        all(fused_single_mlp.is_bound(b) for b in singles(model))
        and joint_single.is_installed(model) is joint
    )
    # the single block's op: one call per block, the arguments of the keys that are on, both of them here
    assert len(rec["proj"]) == SINGLE_BLOCKS
    assert all(c == {"merged_act_pack": True, "triton_colsum": True} for c in rec["proj"])
    assert rec["mlp"] and all(
        c == {"triton_colsum": True} for c in rec["mlp"]
    )  # the double blocks' feed-forwards
    # the folded gated residual: one per single block, in the shape the stream has
    singles_calls = _single_calls(rec, joint)
    assert len(singles_calls) == SINGLE_BLOCKS
    for c in singles_calls:
        if joint:
            assert c["split"] is None and "resid2" not in c and c["y"] == c["resid"] == (2, TEXT + IMAGE, 256)
        elif lnbwd:
            assert c["split"] == TEXT and c["resid"][1] == TEXT and c["resid2"][1] == c["y"][1] - TEXT
        else:
            assert c["split"] == TEXT and "resid2" not in c
        assert c["bias"] == (256,)
    # one folded gated residual per feed-forward of a dual block as well (``fused_adaln_dual`` calls them)
    assert len(rec["gbr"]) == SINGLE_BLOCKS + 2 * DUAL_BLOCKS
    # ``fused_adaln_dual``'s op replaces the second norm pair of each dual block; the LayerNorm op takes the first pair and a
    # split pair for each single block, with residual halves only where the stream is a pair
    assert ln_calls[DUAL_OP] == DUAL_BLOCKS
    assert ln_calls[OP] == (CALLS_WITH_DUAL - SINGLE_BLOCKS if lnbwd else 0)
    assert ln_calls[SPLIT_OP] == (SINGLE_BLOCKS if lnbwd else 0)
    assert (ln_calls[SPLIT_OP + "_res_rows"] > 0) is (lnbwd and not joint)
    assert all(
        fused_ops.is_bound(b) for b in model.transformer_blocks
    )  # bound by fused_adaln_dual or the LayerNorm op
    # nothing the keys change is an operand: the model is the stock one
    torch.testing.assert_close(out, out_s, rtol=1e-4, atol=1e-6)
    stock_grads = stock_named(model, grads)
    assert stock_grads.keys() == grads_s.keys()
    for name, g in stock_grads.items():
        torch.testing.assert_close(g, grads_s[name], rtol=1e-3, atol=1e-5, msg=name)


def test_the_joint_stream_changes_nothing_but_the_layout_with_every_other_key_on(
    fresh_options, all_keys_fake
):
    """The pair mode and the joint stream with all the keys on: the same arithmetic on the same values, so the same
    outputs and gradients bit for bit (the fake ops are exact; the compiled kernels are compared on a GPU)."""
    out_p, grads_p = run(build(flux(seed=22), **MXFP6, **{FLUX: {**BASE, **KEY_SETS["glue_lnbwd"]}}))
    options.reset_for_tests()
    out_j, grads_j = run(build(flux(seed=22), **MXFP6, **{FLUX: {**BASE, **KEY_SETS["glue_joint_lnbwd"]}}))
    torch.testing.assert_close(out_j, out_p, rtol=1e-5, atol=1e-6)
    assert grads_j.keys() == grads_p.keys()
    for name, g in grads_j.items():
        torch.testing.assert_close(g, grads_p[name], rtol=1e-4, atol=1e-6, msg=name)


def test_with_the_residual_halves_off_the_pair_mode_passes_one_whole_residual(
    fresh_options, all_keys_fake, monkeypatch
):
    """``LN_RESIDUAL_HALVES`` off: the pair mode with the LayerNorm op passes one whole residual (no ``resid2``), as the
    joint stream does."""
    ln_calls, rec = all_keys_fake
    monkeypatch.setattr(fused_single_mlp, "LN_RESIDUAL_HALVES", False)
    run(build(flux(seed=23), **MXFP6, **{FLUX: {**BASE, **KEY_SETS["glue_lnbwd"]}}))
    singles_calls = _single_calls(rec, joint=False)
    assert len(singles_calls) == SINGLE_BLOCKS and all("resid2" not in c for c in singles_calls)
    assert ln_calls[SPLIT_OP] == SINGLE_BLOCKS and SPLIT_OP + "_res_rows" not in ln_calls


def test_the_whole_set_of_keys_passes_validation_together(fresh_options):
    """The keys of the combined recipe: validated as one set, the precision recipe the pre-quantized gather needs is the
    recipe's own, and every flux key is declared."""
    components.load_all()
    models.load_all(strict=True)
    flux_keys = {**BASE, **GLUE, **JOINT, **LNBWD, "fused_qkv": True, "fused_qk_norm_rope": True}
    precision = {**MXFP6[PREC], "mxfp6_prequant_gather": True}
    options.load({FLUX: flux_keys, PREC: precision})
    options.validate()
    assert prec.Precision.from_options().mxfp6_prequant_gather is True
    assert fused_ops.ln_modulate_bwd_option() is True and joint_single.option() is True


def test_the_hook_chain_with_every_key_is_in_order(fresh_options):
    """Quantization 200 < the double blocks' feed-forward < the single blocks' < the joint stream < LoRA 250 < checkpointing
    300 < the pre-quantized gather 350 < FSDP 400 < the A6W4 copy-out 450 < compile 500."""
    components.load_all()
    models.load_all(strict=True)
    order = {h.name: h.order for h in extension_points.model_build_hooks}
    chain = [
        "quantization",
        "flux_fused_mlp",
        "flux_fused_single_mlp",
        "flux_joint_single_stream",
        "activation_checkpointing",
        "mxfp6_prequant_gather",
        "fsdp",
        "mxfp6_a6w4_copy_out",
        "compile",
    ]
    assert all(name in order for name in chain), [n for n in chain if n not in order]
    assert [order[n] for n in chain] == sorted(order[n] for n in chain)
    assert len({order[n] for n in chain}) == len(chain)
    assert order["flux_fused_ops"] < order["flux_fused_single_mlp"] or order["flux_fused_ops"] == min(
        order.values()
    )


@pytest.mark.parametrize(
    "change, match",
    [
        ({"mxfp6_backend": "default"}, "mxfp6_backend: flydsl_hybrid"),
        ({"mxfp6_backward": "mxfp6"}, "mxfp6_backward: mxfp4"),
        ({"eval_precision": "bf16"}, "eval_precision: bf16"),
    ],
)
def test_the_gather_recipe_is_still_checked_beside_the_block_keys(fresh_options, change, match):
    components.load_all()
    models.load_all(strict=True)
    options.load(
        {
            FLUX: {**BASE, **GLUE, **JOINT, **LNBWD},
            PREC: {**MXFP6[PREC], "mxfp6_prequant_gather": True, **change},
        }
    )
    options.validate()
    with pytest.raises(ValueError, match=match):
        prec.Precision.from_options()
