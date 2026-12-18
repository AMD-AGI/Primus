###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""``fused_attn_out_bias`` next to the other Flux keys (``fused_ln_modulate_bwd``, the glue keys and the
MXFP6 recipe): CPU, tiny Flux, a fake Primus-Turbo.

``test_flux_fused_attn_out_bias.py`` builds the key with ``fused_qkv`` / ``fused_qk_norm_rope`` / ``fused_adaln_dual`` only, and
``test_flux_fused_ln_modulate_bwd.py`` builds the LayerNorm op without it; ``dual_block_forward`` carries both (``mod_ops`` and
``pre_bias``), and the fall-back paths of the one must not drop what the other does. Defended here:

* with the LayerNorm op, the attention still returns the out-projections without their biases, ``gated_residual_adaln`` gets
  them, the LayerNorm op takes the same norms as without the key, and the output and every gradient equal the model without
  the key;
* the three ways a call leaves ``gated_residual_adaln`` while the LayerNorm op is on (the LayerNorm op declines the first
  norms, ``gated_residual_adaln`` declines the call, the attention processor does not take ``pre_bias``) all end with the
  biases added exactly once, by the op or by the attention that ran;
* with the keys of the block-level key sets and the MXFP6 recipe, the out-projections (``Float6Linear``) stay MXFP6 GEMMs, the biases
  reach the op, and the model equals the same model without the key.
"""

import sys
from collections import Counter

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
# the keys below land in the Flux glue change (fused_attn_out_bias, fused_ln_modulate_bwd): without it this module is not collected
pytest.importorskip("primus.backends.diffusion.diffusers.models.flux.joint_single")

from diffusers.models.transformers.transformer_flux import (  # noqa: E402
    FluxAttnProcessor,
)

from primus.backends.diffusion.diffusers import (  # noqa: E402
    components,
    models,
    options,
)
from primus.backends.diffusion.diffusers.models.flux import (  # noqa: E402
    fused_forwards,
    fused_ops,
)
from primus.backends.diffusion.diffusers.protocols import extension_points  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.models.flux import (  # noqa: E402
    test_flux_fused_attn_out_bias as ob,
)
from tests.unit_tests.backends.diffusion.diffusers.models.flux.test_flux_all_keys_compose import (  # noqa: E402,F401  (a fixture)
    BASE,
    DUAL_OP,
    KEY_SETS,
    all_keys_fake,
)
from tests.unit_tests.backends.diffusion.diffusers.models.flux.test_flux_fused_attn_out_bias import (  # noqa: E402,F401  (a fixture)
    FLUX,
    ON,
    gated_residual_adaln_with_biases,
    turbo,
    without_key,
)
from tests.unit_tests.backends.diffusion.diffusers.models.flux.test_flux_fused_ln_modulate_bwd import (  # noqa: E402
    OP,
    SPLIT_OP,
    install_rows_ops,
)
from tests.unit_tests.backends.diffusion.diffusers.models.flux.test_flux_fused_qk_norm_rope import (  # noqa: E402
    RefOp,
)
from tests.unit_tests.backends.diffusion.diffusers.models.flux.test_flux_fused_single_mlp import (  # noqa: E402,F401  (a fixture)
    MXFP6,
    flux,
    run,
    turbo_fake,
)
from tests.unit_tests.backends.diffusion.diffusers.quantization import (  # noqa: E402
    test_mxfp6_precision as mx,
)

DUAL, SINGLE = ob.CFG["num_layers"], ob.CFG["num_single_layers"]
LNBWD = "fused_ln_modulate_bwd"
TOL = dict(rtol=1e-4, atol=1e-6)
GRAD_TOL = dict(rtol=1e-3, atol=1e-5)


@pytest.fixture
def both(turbo, monkeypatch):  # noqa: F811
    """The fake Turbo of ``test_flux_fused_attn_out_bias.py`` (``gated_residual_adaln`` with the bias arguments, ``dit_qk_norm_rope``) + the LayerNorm op's fakes.
    Returns ``(gated_residual_adaln call records, LayerNorm op call counter)``."""
    calls = Counter()
    install_rows_ops(monkeypatch, calls)
    return turbo, calls


def build(seed=0, keys=ON, **use):
    """The tiny model with the LayerNorm op on (the key and the build argument, as the hook passes them)."""
    return ob.build(seed, {**keys, LNBWD: True}, ln_modulate_bwd=True, **use)


def reference(seed, rec, calls):
    """The same model without ``fused_attn_out_bias`` (the LayerNorm op on): its outputs and gradients."""
    options.reset_for_tests()
    rec.clear()
    calls.clear()
    return ob.run(build(seed, keys=without_key()))


def assert_equal(got, want):
    torch.testing.assert_close(got[0], want[0], **TOL)
    assert got[1].keys() == want[1].keys()
    for name, grad in want[1].items():
        torch.testing.assert_close(got[1][name], grad, msg=name, **GRAD_TOL)


def assert_biases_reach_the_op(model, rec, blocks):
    """One op call per bound block, with that block's biases (stream dtype)."""
    assert len(rec) == len(blocks)
    for index, call in zip(blocks, rec):
        attn = model.transformer_blocks[index].attn
        assert torch.equal(call["bias_img"], attn.to_out[0].bias)
        assert torch.equal(call["bias_txt"], attn.to_add_out.bias)


# ---- the LayerNorm op + the key, tiny model ------------------------------------------------------------------------------


def test_with_the_layer_norm_op_the_op_gets_the_biases_and_the_model_equals_the_one_without_the_key(both):
    rec, calls = both
    model = build(seed=31)
    got = ob.run(model)
    assert_biases_reach_the_op(model, rec, range(DUAL))
    # the LayerNorm op takes the first norms of the dual blocks and the norm of each single block, as without the key
    assert calls[OP] == 2 * DUAL + SINGLE and calls[SPLIT_OP] == 0
    ops_calls = dict(calls)
    seen = list(rec)
    want = reference(31, rec, calls)
    assert dict(calls) == ops_calls
    assert len(rec) == DUAL and all(c["bias_img"] is None and c["bias_txt"] is None for c in rec)
    for block, call, plain in zip(model.transformer_blocks, seen, rec):
        for a, bias, plain_a in (
            (call["a_img"], block.attn.to_out[0].bias, plain["a_img"]),
            (call["a_txt"], block.attn.to_add_out.bias, plain["a_txt"]),
        ):
            torch.testing.assert_close(a.detach() + bias.detach(), plain_a.detach(), rtol=1e-4, atol=1e-5)
            assert not torch.allclose(a.detach(), plain_a.detach())  # the bias is not in the op's ``a``
    assert_equal(got, want)


def test_a_layer_norm_op_that_declines_the_first_norms_keeps_the_biases_in_the_op(both, monkeypatch):
    """``_modulate_streams_decline``: the call goes to ``dual_alone`` (``gated_residual_adaln`` without the LayerNorm op),
    which must carry ``pre_bias`` too."""
    rec, calls = both
    monkeypatch.setattr(fused_forwards, "_modulate_streams_decline", lambda block, h, e: "forced by the test")
    model = build(seed=32)
    got = ob.run(model)
    assert_biases_reach_the_op(model, rec, range(DUAL))
    assert calls[OP] == SINGLE  # the single blocks only
    want = reference(32, rec, calls)
    assert calls[OP] == SINGLE
    assert_equal(got, want)


def test_a_call_gated_residual_adaln_declines_adds_the_biases_in_the_attention(both):
    """The shape predicate refuses the call: ``modulate_dual_block_forward`` takes it, calls the processor without
    ``pre_bias`` and the attention adds the biases (nothing reaches ``gated_residual_adaln``)."""
    rec, calls = both
    ops = sys.modules["primus_turbo.pytorch.ops"]
    seen = []
    ops.gated_residual_adaln_shape_error = lambda *args: (seen.append(len(args)) or "token count not tiled")
    got = ob.run(build(seed=33))
    assert rec == [] and seen == [12] * DUAL  # the 10 operands and the two biases
    assert calls[OP] == 4 * DUAL + SINGLE  # all four norms of each dual block are the LayerNorm op's
    del ops.gated_residual_adaln_shape_error
    want = reference(33, rec, calls)
    assert_equal(got, want)


def test_a_processor_without_pre_bias_is_served_by_the_layer_norm_fallback_with_its_bias(both):
    rec, calls = both
    model = build(seed=34)
    model.transformer_blocks[1].attn.processor = FluxAttnProcessor()  # no ``pre_bias``
    got = ob.run(model)
    assert_biases_reach_the_op(model, rec, [0])
    assert calls[OP] == 2 + 4 + SINGLE  # block 0: first norms; block 1: all four norms; the single blocks
    want = reference(34, rec, calls)
    assert_equal(got, want)


def test_the_layer_norm_op_off_changes_nothing_about_the_key(both):
    """The mirror: the key without the LayerNorm op still gets the biases to the op (the case ``test_flux_fused_attn_out_bias.py`` tests), here with
    the LayerNorm op's fakes installed and unused."""
    rec, calls = both
    model = ob.build(35, ON)
    ob.run(model)
    assert_biases_reach_the_op(model, rec, range(DUAL))
    assert calls[OP] == 0 and calls[SPLIT_OP] == 0


# ---- with the block-level key sets and the MXFP6 recipe ---------------------------------------------------------------

HOOKS = (
    "projection_fusion",
    "flux_fused_ops",
    "quantization",
    "flux_fused_mlp",
    "flux_fused_single_mlp",
    "flux_joint_single_stream",
)
QK = {"fused_qkv": True, "fused_qk_norm_rope": True}


@pytest.fixture
def attn_bias_fake(monkeypatch, all_keys_fake):  # noqa: F811
    """The all-keys fakes + ``gated_residual_adaln`` with the bias arguments (still counted in ``ln_calls[DUAL_OP]``; the
    biases are recorded in ``rec["adaln"]``) + the fake ``dit_qk_norm_rope``."""
    ln_calls, rec = all_keys_fake
    rec["adaln"] = []
    ops = sys.modules["primus_turbo.pytorch.ops"]
    inner = gated_residual_adaln_with_biases(rec["adaln"])

    def gated_residual_adaln(
        x_i, a_i, g_i, s_i, h_i, x_t, a_t, g_t, s_t, h_t, eps, bias_img=None, bias_txt=None
    ):  # the named bias arguments: the key's check reads the op's signature, which ``*args`` would hide
        ln_calls[DUAL_OP] += 1
        return inner(x_i, a_i, g_i, s_i, h_i, x_t, a_t, g_t, s_t, h_t, eps, bias_img, bias_txt)

    ops.gated_residual_adaln = gated_residual_adaln
    ops.dit_qk_norm_rope = RefOp()
    return ln_calls, rec


def build_with_hooks(model, **sections):
    """The block-level hooks in order (what the trainer runs): the projection fusion, the fused ops (``fused_attn_out_bias`` is
    decided here, while the out-projections are plain linears), the quantization (it converts them to ``Float6Linear``), the
    two fused-MLP hooks and the joint stream."""
    options.load(sections)
    models.load_all(strict=True)
    components.load_all()
    hooks = sorted((h for h in extension_points.model_build_hooks if h.name in HOOKS), key=lambda h: h.order)
    assert [h.name for h in hooks] == list(HOOKS)  # order 150 < 160 < 200 < ... as the trainer sorts them
    for h in hooks:
        if h.applies(model, None):
            h.apply(model, None)
    return model


@pytest.mark.parametrize("key_set", ["glue", "glue_joint_lnbwd"], ids=["glue", "glue_joint_lnbwd"])
def test_the_key_changes_only_where_the_bias_is_added_with_the_block_level_keys_and_mxfp6(
    fresh_options, attn_bias_fake, key_set
):
    """The glue and the glue + joint + LayerNorm-op key sets with the q/k key and the MXFP6 recipe, with and without ``fused_attn_out_bias``."""
    ln_calls, rec = attn_bias_fake
    keys = {**BASE, **KEY_SETS[key_set], **QK}
    want_model = build_with_hooks(flux(seed=41), **MXFP6, **{FLUX: keys})
    for block in want_model.transformer_blocks:
        assert (
            type(block.attn.to_out[0]).__name__ == "Float6Linear"
        )  # the key reads the bias of a quantized linear
    want = run(want_model)
    off_calls, off_gemms = dict(ln_calls), len(mx.calls)
    assert len(rec["adaln"]) == DUAL and all(c["bias_img"] is None for c in rec["adaln"])
    options.reset_for_tests()
    for r in rec.values():
        r.clear()
    ln_calls.clear()
    mx.calls.clear()

    model = build_with_hooks(flux(seed=41), **MXFP6, **{FLUX: {**keys, "fused_attn_out_bias": True}})
    assert fused_ops.is_bound(model.transformer_blocks[0])
    got = run(model)
    assert len(rec["adaln"]) == DUAL
    for block, call in zip(model.transformer_blocks, rec["adaln"]):
        assert type(block.attn.to_out[0]).__name__ == "Float6Linear"
        assert torch.equal(call["bias_img"], block.attn.to_out[0].bias)
        assert torch.equal(call["bias_txt"], block.attn.to_add_out.bias)
    # the key moves two bias adds into the op: every op and every GEMM runs as often as without it
    assert dict(ln_calls) == off_calls
    assert len(mx.calls) == off_gemms
    torch.testing.assert_close(got[0], want[0], **TOL)
    assert got[1].keys() == want[1].keys()
    for name, grad in want[1].items():
        torch.testing.assert_close(got[1][name], grad, msg=name, **GRAD_TOL)


def test_the_key_with_the_mxfp6_recipe_is_refused_without_its_companions_like_on_plain_linears(
    fresh_options, attn_bias_fake
):
    with pytest.raises(ValueError, match=r"also turn on .*fused_adaln_dual.*fused_qk_norm_rope"):
        build_with_hooks(flux(seed=42), **MXFP6, **{FLUX: {"fused_qkv": True, "fused_attn_out_bias": True}})
