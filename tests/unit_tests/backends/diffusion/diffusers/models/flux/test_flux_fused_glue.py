###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""``primus_diffusion_flux.fused_gated_residual`` / ``fused_bias_colsum``: the backward glue of
the Flux blocks as Turbo ops, CPU, tiny 256-aligned Flux, a fake Primus-Turbo.

The fake ``gated_bias_residual`` is the expression ``resid + gate * (y + bias)`` in plain torch (its pair of clones for
``split``), and the fake MLP ops take ``triton_colsum`` and record it, so what these tests defend is the wiring: the
refusals of a combination that cannot be honoured (never a silently ignored key), that the key off leaves the calls as they were
(no ``triton_colsum`` argument, the projection's bias added outside), that the single blocks and the double-block
feed-forwards hand the op the right operands (the projection output without the bias, the gate, the bias, the text length) and
equal the stock model in output and every gradient, that the folded single block does not clone its outputs a second time, and
what falls back per call. The real kernels are not run here: Turbo has its own op tests, and the wiring on the real
kernels needs a GPU run of the model with the key on.
"""

import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.models.flux import (  # noqa: E402
    fused_forwards,
    fused_mlp,
    fused_ops,
    fused_single_mlp,
)
from tests.unit_tests.backends.diffusion.diffusers.models.flux.test_flux_fused_single_mlp import (  # noqa: E402,F401
    MXFP6,
    batch,
    build,
    flux,
    run,
    singles,
    turbo_fake,
)

FLUX = "primus_diffusion_flux"
BASE = {"fused_adaln_dual": True, "fused_mlp": True, "fused_single_mlp": True}
GLUE = {**BASE, "fused_gated_residual": True}


@pytest.fixture
def glue_fake(turbo_fake):  # noqa: F811
    """``turbo_fake`` plus a ``gated_bias_residual`` and MLP ops that take ``triton_colsum``; returns the call records."""
    ops = sys.modules["primus_turbo.pytorch.ops"]
    rec = {"gbr": [], "mlp": [], "proj": [], "error": None}
    inner_mlp, inner_proj = ops.mlp_fp6, ops.mlp_proj_fp6

    # the records are eager-only (see ``install_fake_ops``)
    def mlp_fp6(x, w1, b1, w2, b2=None, config=None, *, triton_colsum=False):
        if not torch.compiler.is_compiling():
            rec["mlp"].append(triton_colsum)
        return inner_mlp(x, w1, b1, w2, b2, config)

    def mlp_proj_fp6(x, w1, b1, o, w_o, w_2, b_out=None, config=None, *, triton_colsum=False):
        if not torch.compiler.is_compiling():
            rec["proj"].append(triton_colsum)
        return inner_proj(x, w1, b1, o, w_o, w_2, b_out, config)

    def gated_bias_residual(resid, y, gate, bias=None, split=None, resid2=None):
        if not torch.compiler.is_compiling():
            rec["gbr"].append(
                dict(
                    resid=tuple(resid.shape),
                    y=tuple(y.shape),
                    gate=tuple(gate.shape),
                    bias=None if bias is None else tuple(bias.shape),
                    split=split,
                    dtypes={
                        k: None if t is None else t.dtype
                        for k, t in (("resid", resid), ("y", y), ("gate", gate), ("bias", bias))
                    },
                    **({} if resid2 is None else {"resid2": tuple(resid2.shape)}),
                )
            )
        if resid2 is not None:  # the residual as two parts (the LayerNorm op's res_rows views)
            resid = torch.cat((resid, resid2), dim=1)
        out = resid + gate.unsqueeze(1) * (y if bias is None else y + bias)
        return out if split is None else (out[:, :split].clone(), out[:, split:].clone())

    ops.mlp_fp6, ops.mlp_proj_fp6 = mlp_fp6, mlp_proj_fp6
    ops.gated_bias_residual = gated_bias_residual
    ops.gated_bias_residual_shape_error = lambda *args: rec["error"]
    return rec


# ---- registration, default off -------------------------------------------------------------------------------


def test_the_keys_are_declared_default_off(fresh_options):
    from primus.backends.diffusion.diffusers import components, models

    models.load_all(strict=True)
    components.load_all()
    for key in ("fused_gated_residual", "fused_bias_colsum"):
        assert options.flag(f"{FLUX}.{key}", False) is False
    options.load({FLUX: {"fused_gated_residual": True, "fused_bias_colsum": True}})
    options.validate()  # both are declared: no "unknown option" failure


def test_without_the_keys_the_op_calls_are_what_they_were(fresh_options, glue_fake):
    model = build(flux(seed=1), **MXFP6, **{FLUX: BASE})
    run(model)
    assert glue_fake["gbr"] == []
    assert set(glue_fake["mlp"]) == {False} and set(glue_fake["proj"]) == {
        False
    }  # triton_colsum is not even passed
    assert all(
        getattr(ff, "gated_residual_forward", None) is None
        for b in model.transformer_blocks
        for ff in (b.ff, b.ff_context)
    )
    assert all(fused_single_mlp.is_bound(b) for b in singles(model))


# ---- refusals ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("missing", ["fused_adaln_dual", "fused_mlp", "fused_single_mlp"])
def test_the_gated_residual_needs_the_three_block_keys(fresh_options, glue_fake, missing):
    keys = {**GLUE, missing: False}
    options.load({FLUX: keys})
    with pytest.raises(ValueError, match=f"also turn on .*{missing}"):
        fused_ops.check_glue_keys()


def test_the_colsum_needs_one_mlp_key(fresh_options, glue_fake):
    options.load({FLUX: {"fused_bias_colsum": True}})
    with pytest.raises(ValueError, match="turn one on"):
        fused_ops.check_glue_keys()
    options.load({FLUX: {"fused_bias_colsum": True, "fused_mlp": True}})
    fused_ops.check_glue_keys()


def test_a_build_refuses_what_it_cannot_honour(fresh_options, glue_fake):
    ops = sys.modules["primus_turbo.pytorch.ops"]
    for hook_keys in (GLUE, {**BASE, "fused_bias_colsum": True}):
        saved = ops.gated_bias_residual
        del ops.gated_bias_residual
        try:
            if "fused_gated_residual" in hook_keys:
                with pytest.raises(ValueError, match="has no gated_bias_residual"):
                    build(flux(seed=2), **MXFP6, **{FLUX: hook_keys})
        finally:
            ops.gated_bias_residual = saved
        options.reset_for_tests()
    inner = ops.mlp_fp6
    ops.mlp_fp6 = lambda x, w1, b1, w2, b2=None, config=None: inner(
        x, w1, b1, w2, b2, config
    )  # an op without triton_colsum
    with pytest.raises(ValueError, match="no triton_colsum argument"):
        build(flux(seed=2), **MXFP6, **{FLUX: {**BASE, "fused_bias_colsum": True}})
    options.reset_for_tests()
    with pytest.raises(ValueError, match="also turn on"):
        build(flux(seed=2), **MXFP6, **{FLUX: {"fused_single_mlp": True, "fused_gated_residual": True}})


# ---- what the keys do --------------------------------------------------------------------------------------------


def test_the_colsum_key_passes_triton_colsum_to_both_mlp_ops(fresh_options, glue_fake):
    model = build(flux(seed=3), **MXFP6, **{FLUX: {**BASE, "fused_bias_colsum": True}})
    out, grads = run(model)
    assert glue_fake["mlp"] and set(glue_fake["mlp"]) == {True}
    assert glue_fake["proj"] and set(glue_fake["proj"]) == {True}
    assert glue_fake["gbr"] == []  # the gated residual is not folded
    options.reset_for_tests()
    ref_out, ref_grads = run(build(flux(seed=3), **MXFP6, **{FLUX: BASE}))
    torch.testing.assert_close(
        out, ref_out, rtol=0, atol=0
    )  # the fake ops ignore the flag: nothing else changed
    assert grads.keys() == ref_grads.keys()


def test_the_folded_single_blocks_equal_the_stock_model(fresh_options, glue_fake):
    ref_out, ref_grads = run(build(flux(seed=4), **MXFP6, **{FLUX: BASE}))
    options.reset_for_tests()
    glue_fake["gbr"].clear()
    model = build(flux(seed=4), **MXFP6, **{FLUX: GLUE})
    out, grads = run(model)

    calls = glue_fake["gbr"]
    assert len(calls) == len(singles(model))  # one op per single block per forward
    for call in calls:
        # the projection's output [B, S, H] without proj_out's bias, the joint residual, the gate [B, H], the text length
        assert call["y"] == call["resid"] and call["y"][2] == 256 and call["gate"] == (2, 256)
        assert call["bias"] == (256,) and call["split"] == 6
    torch.testing.assert_close(out, ref_out, rtol=1e-5, atol=1e-6)
    assert grads.keys() == ref_grads.keys()
    for name, g in grads.items():
        torch.testing.assert_close(g, ref_grads[name], rtol=1e-4, atol=1e-6, msg=name)


def test_the_folded_single_block_does_not_clone_its_outputs_again(fresh_options, glue_fake):
    from primus.backends.diffusion.diffusers.models.flux import fused_ops as fo

    model = build(flux(seed=5), **MXFP6, **{FLUX: GLUE})
    block = singles(model)[0]
    hidden = torch.randn(2, 14, 256)
    enc = torch.randn(2, 6, 256)
    temb = torch.randn(2, 256)
    for clone_flag in (False, True):  # prepare_for_compile sets it on the blocks of a compiled run
        setattr(block, fo.CLONE_FLAG, clone_flag)
        before = len(glue_fake["gbr"])
        out_enc, out_hid = block(hidden, enc, temb)
        assert len(glue_fake["gbr"]) == before + 1
        # the op's outputs are the ones returned: contiguous, own storage, not views of one tensor
        assert out_enc.is_contiguous() and out_hid.is_contiguous()
        assert out_enc.untyped_storage().data_ptr() != out_hid.untyped_storage().data_ptr()


def test_a_call_the_op_does_not_take_is_the_stock_expression(fresh_options, glue_fake, monkeypatch):
    ref_out, ref_grads = run(build(flux(seed=6), **MXFP6, **{FLUX: BASE}))
    options.reset_for_tests()
    model = build(flux(seed=6), **MXFP6, **{FLUX: GLUE})
    glue_fake["error"] = "y is not contiguous"  # gated_bias_residual_shape_error says no
    out, grads = run(model)
    assert glue_fake["gbr"] == []
    torch.testing.assert_close(out, ref_out, rtol=1e-5, atol=1e-6)
    for name, g in grads.items():
        torch.testing.assert_close(g, ref_grads[name], rtol=1e-4, atol=1e-6, msg=name)

    glue_fake["error"] = None
    monkeypatch.setattr(
        fused_single_mlp, "taken", lambda hidden_states, dtype: False
    )  # mlp_proj_fp6 not taken either
    monkeypatch.setattr(fused_mlp, "taken", lambda hidden_states, dtype: False)
    out, _ = run(model)
    assert glue_fake["gbr"] == []
    torch.testing.assert_close(out, ref_out, rtol=1e-4, atol=1e-5)


def test_a_folded_single_block_in_the_fallback_still_returns_fresh_outputs_when_asked(
    fresh_options, glue_fake
):
    model = build(flux(seed=7), **MXFP6, **{FLUX: GLUE})
    block = singles(model)[0]
    setattr(block, fused_ops.CLONE_FLAG, True)
    glue_fake["error"] = "declined"
    enc, hid = block(torch.randn(2, 14, 256), torch.randn(2, 6, 256), torch.randn(2, 256))
    assert enc.is_contiguous() and hid.is_contiguous()
    assert (
        enc.untyped_storage().data_ptr() != hid.untyped_storage().data_ptr()
    )  # cloned: not slices of one tensor
    setattr(block, fused_ops.CLONE_FLAG, False)
    enc, hid = block(torch.randn(2, 14, 256), torch.randn(2, 6, 256), torch.randn(2, 256))
    assert enc.untyped_storage().data_ptr() == hid.untyped_storage().data_ptr()  # slices of the joint tensor


# ---- the double-block feed-forward -------------------------------------------------------------------------------


def test_the_feed_forward_gated_residual_equals_the_stock_expression(fresh_options, glue_fake):
    model = build(flux(seed=8), **MXFP6, **{FLUX: GLUE})
    ff = model.transformer_blocks[0].ff
    assert ff.gated_residual_forward is not None
    x = torch.randn(2, 128, 256, requires_grad=True)
    resid = torch.randn(2, 128, 256, requires_grad=True)
    gate = torch.randn(2, 6 * 256, requires_grad=True)
    gate_chunk = gate.chunk(6, dim=1)[5]  # a chunk of the modulation embedding, as the block hands it over

    out = fused_forwards.gated_ff(ff, x, resid, gate_chunk)
    call = glue_fake["gbr"][-1]
    assert (
        call["y"] == (2, 128, 256)
        and call["bias"] == (256,)
        and call["split"] is None
        and call["gate"] == (2, 256)
    )
    ref = resid + gate_chunk.unsqueeze(1) * ff(x)  # fc2's bias inside the stock forward
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    out.pow(2).mean().backward(retain_graph=True)
    grads = [t.grad.clone() for t in (x, resid, gate)] + [ff.net[2].bias.grad.clone()]
    for t in (x, resid, gate):
        t.grad = None
    ff.net[2].bias.grad = None
    ref.pow(2).mean().backward()
    for got, want in zip(grads, [x.grad, resid.grad, gate.grad, ff.net[2].bias.grad]):
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)


def test_gated_ff_without_the_key_is_the_stock_expression(fresh_options, glue_fake):
    model = build(flux(seed=9), **MXFP6, **{FLUX: BASE})
    ff = model.transformer_blocks[0].ff
    x, resid, gate = torch.randn(2, 128, 256), torch.randn(2, 128, 256), torch.randn(2, 256)
    torch.testing.assert_close(fused_forwards.gated_ff(ff, x, resid, gate), resid + gate.unsqueeze(1) * ff(x))
    assert glue_fake["gbr"] == []


@pytest.mark.parametrize("form", ["whole", "halves", "joint"])
def test_fp32_masters_under_bf16_autocast_give_the_gated_residual_bf16_operands_and_the_gradients_reach_the_masters(
    fresh_options, glue_fake, monkeypatch, form
):
    """The production configuration: FP32 master weights, BF16 stream operands, BF16 autocast. The projection op and
    ``gated_bias_residual`` get BF16 operands (the projection's bias cast to the compute dtype), the output is BF16, and the
    differentiable casts bring every weight and bias gradient back to its FP32 master; for the residual as one tensor, as its
    two ``res_rows`` parts and for the joint stream. (CUDA autocast is emulated through the two functions the call reads; the
    op's CUDA guard is the dtype test of the real one.)"""
    model = build(flux(seed=14), **MXFP6, **{FLUX: GLUE})
    block = singles(model)[0]
    proj_mlp, attn_half, mlp_half = block.proj_mlp, block.proj_out_attn, block.proj_out_mlp
    assert proj_mlp.weight.dtype == attn_half.weight.dtype == attn_half.bias.dtype == torch.float32
    monkeypatch.setattr(fused_single_mlp, "taken", lambda hidden_states, dtype: dtype == torch.bfloat16)
    ops = sys.modules["primus_turbo.pytorch.ops"]
    g = torch.Generator().manual_seed(5)
    batch_size, text, image, width = 2, 6, 16, 256

    def bf16(*shape):
        return torch.randn(*shape, generator=g).bfloat16().requires_grad_(True)

    seq = text + image
    x, o, gate = (
        bf16(batch_size, seq, width),
        bf16(batch_size, seq, attn_half.in_features),
        bf16(batch_size, width),
    )
    residual = (
        (bf16(batch_size, text, width), bf16(batch_size, image, width))
        if form == "halves"
        else bf16(batch_size, seq, width)
    )
    glue_fake["gbr"].clear()
    glue_fake["proj"].clear()
    with monkeypatch.context() as autocast:  # what ``torch.autocast("cuda", dtype=torch.bfloat16)`` reports on a GPU
        autocast.setattr(torch, "is_autocast_enabled", lambda device=None: device == "cuda")
        autocast.setattr(torch, "get_autocast_dtype", lambda device=None: torch.bfloat16)
        out, fresh = fused_single_mlp.single_gated_outputs(
            block, ops, ops, x, o, gate, residual, None if form == "joint" else text
        )
    assert len(glue_fake["proj"]) == 1 and len(glue_fake["gbr"]) == 1  # the op ran: no fallback
    assert glue_fake["gbr"][0]["dtypes"]["gate"] == torch.bfloat16
    assert glue_fake["gbr"][0]["dtypes"]["y"] == glue_fake["gbr"][0]["dtypes"]["bias"] == torch.bfloat16
    assert glue_fake["gbr"][0]["dtypes"]["resid"] == torch.bfloat16
    parts = (out,) if form == "joint" else out
    assert all(p.dtype == torch.bfloat16 for p in parts)
    sum(p.float().pow(2).sum() for p in parts).backward()
    for param in (proj_mlp.weight, proj_mlp.bias, attn_half.weight, attn_half.bias, mlp_half.weight):
        assert param.grad is not None and param.grad.dtype == torch.float32 and param.grad.abs().sum() > 0
    assert x.grad is not None and gate.grad is not None and gate.grad.dtype == torch.bfloat16
