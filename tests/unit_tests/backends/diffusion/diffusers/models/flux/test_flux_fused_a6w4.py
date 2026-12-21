###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""The Flux fused MLP keys on the A6W4 forward (``primus_diffusion_precision.mxfp6_fprop_weight: mxfp4``), CPU, a tiny
Flux whose linears take the A6W4 operand rules (in-features a multiple of 1024), a fake Primus-Turbo.

The fake ``mlp_fp6`` / ``mlp_proj_fp6`` are the unfused chains on an exact ``gemm_fp6`` (a plain matmul) that keep the
contract of Turbo's A6W4 branches: ``mlp_proj_fp6`` takes ``proj_out``'s WHOLE ``[H, Ko + F]`` weight as ``w_o`` with
``w_2=None`` (and raises for the split halves under A6W4, and for ``w_2=None`` under A6W6), and both raise for the
``main_grad`` arguments. What these tests defend is therefore the wiring on the A6W4 side: the key set is accepted,
``proj_out`` is NOT split (parameter names, the model's split flag, exports, ``save_pretrained`` and the resume record are the
stock ones), the op gets the whole weight in place and the linears' A6W4 config, the single block's four glue sites and its
fallbacks read ``proj_out`` rather than the halves, the keys that ride on the ops (``fused_single_act_pack``,
``fused_bias_colsum``, ``fused_gated_residual``, ``joint_single_stream``) compose, and the A6W6 layout is untouched (the
split tests are in ``test_flux_fused_single_mlp.py``). With ``mxfp6_prequant_gather: true`` the linears' weights are Turbo's
pre-quantized A6W4 weights (a stand-in tensor subclass on which a cast raises): the fused ops get those objects unchanged. The kernels
are checked on a GPU, not here.
"""

import copy
import functools
import sys
import types
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

import torch.nn.functional as F  # noqa: E402
from diffusers import FluxTransformer2DModel  # noqa: E402

from primus.backends.diffusion.diffusers import (  # noqa: E402
    components,
    models,
    options,
)
from primus.backends.diffusion.diffusers.export.exporter import (  # noqa: E402
    export_tensors,
)
from primus.backends.diffusion.diffusers.models.flux import (  # noqa: E402
    fused_forwards,
    fused_mlp,
    fused_ops,
    fused_single_mlp,
    joint_single,
    split_proj_out,
)
from primus.backends.diffusion.diffusers.models.flux.model import (  # noqa: E402
    PrimusFluxTransformer,
)
from primus.backends.diffusion.diffusers.protocols import extension_points  # noqa: E402
from primus.backends.diffusion.diffusers.quantization import turbo  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.quantization import (  # noqa: E402
    test_mxfp6_precision as mx,
)

FLUX = "primus_diffusion_flux"
PREC = "primus_diffusion_precision"
HOOKS = ("quantization", "flux_fused_mlp", "flux_fused_single_mlp", "flux_joint_single_stream")
#: A6W4's operand rules need in-features a multiple of 1024: width 8 x 128 = 1024, MLP 4096, 1 double and 2 single blocks
#: (the single block's proj_out is 1024 x 5120)
CFG = dict(
    in_channels=64,
    num_layers=1,
    num_single_layers=2,
    attention_head_dim=128,
    num_attention_heads=8,
    joint_attention_dim=256,
    pooled_projection_dim=256,
    axes_dims_rope=(16, 56, 56),
    guidance_embeds=False,
)
DUAL, SINGLE = CFG["num_layers"], CFG["num_single_layers"]
DIM, MLP = 1024, 4096
A6W4 = {PREC: {"linear": "mxfp6", "mxfp6_backward": "mxfp4", "mxfp6_fprop_weight": "mxfp4"}}
A6W6 = {PREC: {"linear": "mxfp6", "mxfp6_backward": "mxfp4", "mxfp6_backend": "flydsl_hybrid"}}
SINGLE_KEY = {FLUX: {"fused_single_mlp": True}}
BOTH_KEYS = {FLUX: {"fused_mlp": True, "fused_single_mlp": True}}
#: every key that rides on the fused ops (the build hook of ``fused_adaln_dual`` is not in ``HOOKS``: the key is only a flag
#: for ``check_glue_keys`` here, as in the other fused-key tests)
ALL_KEYS = {
    FLUX: {
        "fused_adaln_dual": True,
        "fused_mlp": True,
        "fused_single_mlp": True,
        "fused_single_act_pack": True,
        "fused_gated_residual": True,
        "fused_bias_colsum": True,
        "joint_single_stream": True,
    }
}


def flux(seed=0):
    torch.manual_seed(seed)
    return PrimusFluxTransformer(**CFG)


def batch(seed=0, b=2):
    g = torch.Generator().manual_seed(seed)
    latents = torch.randn(b, 16, 64, generator=g)
    cond = {
        "encoder_hidden_states": torch.randn(b, 6, 256, generator=g),
        "pooled_projections": torch.randn(b, 256, generator=g),
    }
    return latents, torch.rand(b, generator=g), cond


def build(model, **sections):
    """The quantization, double-block, single-block and joint-stream hooks in order (what the trainer runs)."""
    options.load(sections)
    models.load_all(strict=True)
    components.load_all()
    hooks = sorted((h for h in extension_points.model_build_hooks if h.name in HOOKS), key=lambda h: h.order)
    for h in hooks:
        if h.applies(model, None):
            h.apply(model, None)
    return model


def run(model, seed=0):
    latents, t, cond = batch(seed)
    out = model.predict(latents, t, cond)
    out.pow(2).mean().backward()
    return out.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def singles(model):
    return list(model.single_transformer_blocks)


@pytest.fixture
def a6w4_fake(monkeypatch):
    """A fake ``primus_turbo`` whose Float6QuantConfig has ``fprop_weight_format``, an exact ``gemm_fp6``, the two MLP ops with
    Turbo's A6W4 contract and a ``gated_bias_residual``; the per-call CUDA / BF16 guards are lifted so the fakes run on CPU in
    FP32. Returns the call records."""
    lp = mx.install_fake_turbo(monkeypatch, with_fprop_weight=True)
    ops = sys.modules["primus_turbo.pytorch.ops"]
    rec = SimpleNamespace(mlp=[], proj=[], gbr=[], gemm=[], grad_o=[], error=None)

    def a6w4(config):
        return getattr(config, "fprop_weight_format", None) == lp.Format.E2M1_X2

    def gemm_fp6(a, b, trans_a=False, trans_b=False, out_dtype=None, config=None, **kw):
        rec.gemm.append(dict(a=tuple(a.shape), b=tuple(b.shape), config=config, **kw))
        return (a.t() if trans_a else a) @ (b.t() if trans_b else b)

    def refuse_main_grad(name, fuse_bgrad_accum_pattern, wgrad_overwrite):
        if fuse_bgrad_accum_pattern is not None or wgrad_overwrite is not None:
            raise ValueError(f"{name}: the main_grad arguments are not supported by the A6W4 recipe")

    def operand_rules(name, tensors, m, h, ks):
        """Turbo's A6W4 operand rules: contiguous operands, M (not padded by the op) and H multiples of 256, every K of a
        GEMM (the contractions) a multiple of 1024."""
        for label, t in tensors:
            if not t.is_contiguous():
                raise ValueError(f"{name}: {label} must be contiguous")
        if m <= 0 or m % 256 or h % 256 or any(k % 1024 for k in ks):
            raise ValueError(f"{name}: operand rules not met (M={m}, H={h}, K={ks})")

    def mlp_fp6(
        x,
        w1,
        b1,
        w2,
        b2=None,
        config=None,
        *,
        triton_colsum=False,
        fuse_bgrad_accum_pattern=None,
        wgrad_overwrite=None,
        bgrad_into_main_grad=True,
    ):
        if a6w4(config):
            refuse_main_grad("mlp_fp6", fuse_bgrad_accum_pattern, wgrad_overwrite)
            operand_rules(
                "mlp_fp6",
                (("x", x), ("w1", w1), ("w2", w2)),
                x.shape[0],
                w2.shape[0],
                (x.shape[1], w1.shape[0]),
            )
        rec.mlp.append(
            dict(
                x=tuple(x.shape),
                w1=tuple(w1.shape),
                b1=None if b1 is None else tuple(b1.shape),
                w2=tuple(w2.shape),
                b2=b2,
                config=config,
                triton_colsum=triton_colsum,
            )
        )
        y1 = gemm_fp6(x, w1, trans_b=True, config=config)
        out = gemm_fp6(
            F.gelu(y1 if b1 is None else y1 + b1, approximate="tanh"), w2, trans_b=True, config=config
        )
        return out if b2 is None else out + b2

    def mlp_proj_fp6(
        x,
        w1,
        b1,
        o,
        w_o,
        w_2,
        b_out=None,
        config=None,
        *,
        merged_act_pack=False,
        triton_colsum=False,
        fuse_bgrad_accum_pattern=None,
        wgrad_overwrite=None,
        bgrad_into_main_grad=True,
    ):
        whole = a6w4(config)
        if whole:  # the A6W4 form: w_o is the whole [H, Ko + F] weight and there is no second half
            refuse_main_grad("mlp_proj_fp6", fuse_bgrad_accum_pattern, wgrad_overwrite)
            if w_2 is not None:
                raise ValueError("mlp_proj_fp6: the A6W4 recipe takes the whole weight as w_o and w_2=None")
            if w_o.shape[1] != o.shape[1] + w1.shape[0]:
                raise ValueError("mlp_proj_fp6: w_o must be the whole [H, Ko + F] weight")
            operand_rules(
                "mlp_proj_fp6",
                (("x", x), ("w1", w1), ("o", o), ("w_o", w_o)),
                x.shape[0],
                w_o.shape[0],
                (x.shape[1], w1.shape[0], o.shape[1]),
            )
        elif w_2 is None:
            raise NotImplementedError("mlp_proj_fp6: w_2=None (a whole weight) is an A6W4 form")
        rec.proj.append(
            dict(
                x=tuple(x.shape),
                o=tuple(o.shape),
                w_o=tuple(w_o.shape),
                w_2=None if w_2 is None else tuple(w_2.shape),
                w_o_ptr=w_o.data_ptr(),
                b1=None if b1 is None else tuple(b1.shape),
                b_out=b_out,
                config=config,
                merged_act_pack=merged_act_pack,
                triton_colsum=triton_colsum,
                dtypes=tuple(t.dtype for t in (x, w1, o, w_o)),
            )
        )
        act = F.gelu(gemm_fp6(x, w1, trans_b=True, config=config) + b1, approximate="tanh")
        if whole:
            if (
                o.requires_grad
            ):  # Turbo returns grad_o as a column view of the [M, Ko + F] input gradient, like cat's backward
                o.register_hook(lambda g: rec.grad_o.append((tuple(g.shape), g.stride(), g.is_contiguous())))
            out = gemm_fp6(torch.cat([o, act], dim=1), w_o, trans_b=True, config=config)
        else:
            out = gemm_fp6(o, w_o, trans_b=True, config=config) + gemm_fp6(
                act, w_2, trans_b=True, config=config
            )
        return out if b_out is None else out + b_out

    def gated_bias_residual(resid, y, gate, bias=None, split=None, resid2=None):
        rec.gbr.append(
            dict(
                resid=tuple(resid.shape),
                y=tuple(y.shape),
                bias=None if bias is None else tuple(bias.shape),
                split=split,
            )
        )
        if resid2 is not None:
            resid = torch.cat((resid, resid2), dim=1)
        out = resid + gate.unsqueeze(1) * (y if bias is None else y + bias)
        return out if split is None else (out[:, :split].clone(), out[:, split:].clone())

    ops.gemm_fp6, ops.mlp_fp6, ops.mlp_proj_fp6 = gemm_fp6, mlp_fp6, mlp_proj_fp6
    ops.gated_bias_residual = gated_bias_residual
    ops.gated_bias_residual_shape_error = lambda *args: rec.error
    monkeypatch.setattr(fused_single_mlp, "taken", lambda hidden_states, dtype: True)
    monkeypatch.setattr(fused_mlp, "taken", lambda hidden_states, dtype: True)
    # the dispatcher ops a Turbo with the A6W4 branches (and their pre-quantized forms) registers: the build probe reads them
    rec.registered = {name for names in turbo.A6W4_FUSED_OPS.values() for name in names}
    monkeypatch.setattr(turbo, "turbo_registers", lambda name: name in rec.registered)
    fused_single_mlp.reset_calls()
    fused_mlp.reset_calls()
    rec.format = lp.Format.E2M1_X2
    return rec


def reference(seed, rec, **sections):
    """``(out, grads)`` of the unfused A6W4 model (the swap only: every linear is a ``gemm_fp6`` call), and the records cleared."""
    out, grads = run(build(flux(seed=seed), **A6W4, **sections))
    options.reset_for_tests()
    for name in ("mlp", "proj", "gbr", "gemm", "grad_o"):
        getattr(rec, name).clear()
    fused_single_mlp.reset_calls()
    fused_mlp.reset_calls()
    return out, grads


def assert_same(out, grads, ref_out, ref_grads, rtol=1e-5, atol=1e-6):
    torch.testing.assert_close(out, ref_out, rtol=rtol, atol=atol)
    assert grads.keys() == ref_grads.keys()
    for name, g in grads.items():
        torch.testing.assert_close(g, ref_grads[name], rtol=1e-4, atol=1e-6, msg=name)


# ---- the double blocks (fused_mlp) ---------------------------------------------------------------------------------


def test_the_double_block_feed_forwards_run_mlp_fp6_with_the_a6w4_config(
    fresh_options, a6w4_fake, monkeypatch
):
    ref_out, ref_grads = reference(1, a6w4_fake)
    messages = []
    monkeypatch.setattr(fused_mlp, "log", messages.append)
    model = build(flux(seed=1), **A6W4, **{FLUX: {"fused_mlp": True}})
    assert all(fused_mlp.is_bound(ff) for b in model.transformer_blocks for ff in (b.ff, b.ff_context))
    assert not any(fused_single_mlp.is_bound(b) for b in singles(model))
    assert len(messages) == 1 and "A6W4 forward" in messages[0]
    out, grads = run(model)

    assert len(a6w4_fake.mlp) == fused_mlp.call_count() == 2 * DUAL  # one op per feed-forward per forward
    first = a6w4_fake.mlp[0]
    ff = model.transformer_blocks[0].ff
    assert (
        first["config"] is ff.net[0].proj.config and first["config"].fprop_weight_format == a6w4_fake.format
    )
    assert (
        first["x"] == (256, DIM) and first["w1"] == (MLP, DIM) and first["w2"] == (DIM, MLP)
    )  # tokens padded
    assert first["b1"] == (MLP,) and all(
        call["b2"] is None for call in a6w4_fake.mlp
    )  # fc2's bias is the caller's
    assert not any(call["triton_colsum"] for call in a6w4_fake.mlp)
    assert_same(out, grads, ref_out, ref_grads)


def test_without_the_keys_nothing_is_bound_under_a6w4(fresh_options, a6w4_fake):
    model = build(flux(seed=2), **A6W4)
    assert not any(fused_single_mlp.is_bound(b) for b in singles(model))
    assert not any(fused_mlp.is_bound(ff) for b in model.transformer_blocks for ff in (b.ff, b.ff_context))
    assert all(hasattr(b, "proj_out") and not hasattr(b, "proj_out_attn") for b in singles(model))
    run(model)
    assert a6w4_fake.mlp == [] and a6w4_fake.proj == []
    assert fused_single_mlp.FusedSingleMlpBuildHook().applies(model, None) is False


# ---- the single blocks (fused_single_mlp): proj_out stays whole ----------------------------------------------------


def test_every_single_block_is_bound_and_proj_out_is_not_split(fresh_options, a6w4_fake, monkeypatch):
    plain = build(flux(seed=4), **A6W4)
    options.reset_for_tests()
    messages = []
    monkeypatch.setattr(fused_single_mlp, "log", messages.append)
    model = build(flux(seed=4), **A6W4, **SINGLE_KEY)

    assert len(singles(model)) == SINGLE and all(fused_single_mlp.is_bound(b) for b in singles(model))
    assert not any(fused_mlp.is_bound(ff) for b in model.transformer_blocks for ff in (b.ff, b.ff_context))
    for b, p in zip(singles(model), singles(plain)):
        assert type(b.proj_out) is turbo.Float6Linear and (
            b.proj_out.in_features,
            b.proj_out.out_features,
        ) == (
            DIM + MLP,
            DIM,
        )
        assert not hasattr(b, "proj_out_attn") and not hasattr(b, "proj_out_mlp")
        assert not split_proj_out.is_split(b)
        assert getattr(b, fused_single_mlp.JOINT_FLAG) is True and getattr(b, fused_ops._FLAG) is True
        assert (
            b.proj_out.config is b.proj_mlp.config
            and b.proj_out.config.fprop_weight_format == a6w4_fake.format
        )
        assert torch.equal(b.proj_out.weight, p.proj_out.weight) and torch.equal(
            b.proj_out.bias, p.proj_out.bias
        )
    # nothing about the model's layout changes: the same parameters in the same order, the same linears and FLOPs
    assert [n for n, _ in model.named_parameters()] == [n for n, _ in plain.named_parameters()]
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), plain.state_dict().values()))
    live = lambda m: sum(1 for x in m.modules() if type(x) is turbo.Float6Linear)  # noqa: E731
    assert live(model) == live(plain)  # no extra linear per single block, as with the split
    latents, _, cond = batch()
    assert model.flops_per_sample(latents, cond) == plain.flops_per_sample(latents, cond)
    assert not hasattr(model, "_primus_split_proj_out")
    assert len(messages) == 1 and "A6W4 forward: proj_out stays whole" in messages[0]
    assert "split into" not in messages[0]


def test_the_op_gets_the_whole_proj_out_weight_in_place_and_no_second_half(fresh_options, a6w4_fake):
    model = build(flux(seed=5), **A6W4, **SINGLE_KEY)
    run(model)
    block = model.single_transformer_blocks[0]
    assert (
        len(a6w4_fake.proj) == fused_single_mlp.call_count() == SINGLE
    )  # one op per single block per forward
    first = a6w4_fake.proj[0]
    assert (
        first["config"] is block.proj_mlp.config and first["config"].fprop_weight_format == a6w4_fake.format
    )
    assert first["x"] == (256, DIM) and first["o"] == (256, DIM)  # 2 x 22 tokens, padded to the tile
    assert (
        first["w_o"] == (DIM, DIM + MLP) and first["w_2"] is None
    )  # the whole weight, the form Turbo's A6W4 branch takes
    assert (
        first["w_o_ptr"] == block.proj_out.weight.data_ptr()
    )  # fp32 here, so no cast: the parameter itself, no copy
    assert first["b1"] == (MLP,) and all(
        call["b_out"] is None for call in a6w4_fake.proj
    )  # proj_out's bias: outside
    assert not any(call["merged_act_pack"] or call["triton_colsum"] for call in a6w4_fake.proj)


def test_the_fused_a6w4_model_equals_the_unfused_a6w4_model_in_output_and_every_gradient(
    fresh_options, a6w4_fake
):
    ref_out, ref_grads = reference(6, a6w4_fake)
    model = build(flux(seed=6), **A6W4, **BOTH_KEYS)
    out, grads = run(model)
    assert len(a6w4_fake.proj) == SINGLE and len(a6w4_fake.mlp) == 2 * DUAL
    assert_same(out, grads, ref_out, ref_grads)
    block = "single_transformer_blocks.0.proj_out"
    assert grads[f"{block}.weight"].shape == (
        DIM,
        DIM + MLP,
    )  # the gradient of the whole weight, in the stock name
    assert f"{block}.bias" in grads and f"{block}.bias" in ref_grads
    assert not any("proj_out_attn" in n or "proj_out_mlp" in n for n in grads)
    # The stride assertion below checks the fake and torch, not Primus: the fake's backward is a ``torch.cat`` backward, which
    # hands the op's ``o`` a column view of the gradient of the concatenation (row stride Ko + F), so it cannot fail because of
    # a change here. What it guards is that the strided view reaches the glue and the attention side and every gradient above
    # (assert_same) still equals the unfused model's with that layout flowing back.
    assert len(a6w4_fake.grad_o) == SINGLE
    assert all(c == ((256, DIM), (DIM + MLP, 1), False) for c in a6w4_fake.grad_o)


def test_a_call_the_op_does_not_take_is_the_stock_expression_on_the_whole_proj_out(
    fresh_options, a6w4_fake, monkeypatch
):
    model = build(flux(seed=7), **A6W4, **SINGLE_KEY)
    block = model.single_transformer_blocks[0]
    ops = sys.modules["primus_turbo.pytorch.ops"]
    x, o, gate = torch.randn(2, 128, DIM), torch.randn(2, 128, DIM), torch.randn(2, DIM)

    def stock():
        with torch.no_grad():  # diffusers' expression on the whole weight
            act = F.gelu(F.linear(x, block.proj_mlp.weight, block.proj_mlp.bias), approximate="tanh")
            return gate.unsqueeze(1) * F.linear(
                torch.cat([o, act], dim=2), block.proj_out.weight, block.proj_out.bias
            )

    monkeypatch.setattr(fused_single_mlp, "taken", lambda hidden_states, dtype: False)  # non-CUDA or non-BF16
    out = fused_single_mlp.single_mlp_out(block, ops, x, o, gate, whole=True)
    assert a6w4_fake.proj == []
    torch.testing.assert_close(out, stock(), rtol=1e-4, atol=1e-5)
    monkeypatch.setattr(fused_single_mlp, "taken", lambda hidden_states, dtype: True)
    fused = fused_single_mlp.single_mlp_out(block, ops, x, o, gate, whole=True)
    assert len(a6w4_fake.proj) == 1
    torch.testing.assert_close(fused, out, rtol=1e-4, atol=1e-5)

    tiny = torch.randn(1, 1, DIM)  # fewer tokens than Float6Linear.min_tokens
    fused_single_mlp.single_mlp_out(block, ops, tiny, tiny, torch.randn(1, DIM), whole=True)
    assert len(a6w4_fake.proj) == 1
    for lin in (block.proj_mlp, block.proj_out):  # eval() with eval_precision: bf16
        lin.eval_bf16 = True
    block.eval()
    eval_out = fused_single_mlp.single_mlp_out(block, ops, x, o, gate, whole=True)
    assert len(a6w4_fake.proj) == 1 and eval_out.shape == out.shape
    block.train()
    fused_single_mlp.single_mlp_out(block, ops, x, o, gate, whole=True)
    assert len(a6w4_fake.proj) == 2  # eval_bf16 only applies in eval mode


def test_the_op_gets_bf16_operands_under_autocast_and_the_whole_weight(fresh_options, a6w4_fake, monkeypatch):
    model = build(flux(seed=8), **A6W4, **SINGLE_KEY)
    block = model.single_transformer_blocks[0]
    assert block.proj_out.weight.dtype == torch.float32  # fp32 masters
    x, o, gate = torch.randn(2, 128, DIM), torch.randn(2, 128, DIM), torch.randn(2, DIM)
    ops = sys.modules["primus_turbo.pytorch.ops"]
    monkeypatch.setattr(fused_single_mlp, "taken", lambda hidden_states, dtype: dtype == torch.bfloat16)
    with monkeypatch.context() as autocast:  # what ``torch.autocast("cuda", dtype=torch.bfloat16)`` reports on a GPU
        autocast.setattr(torch, "is_autocast_enabled", lambda device=None: device == "cuda")
        autocast.setattr(torch, "get_autocast_dtype", lambda device=None: torch.bfloat16)
        out = fused_single_mlp.single_mlp_out(block, ops, x, o, gate, whole=True)
    assert len(a6w4_fake.proj) == 1 and a6w4_fake.proj[0]["dtypes"] == (torch.bfloat16,) * 4  # x, w1, o, w_o
    assert (
        a6w4_fake.proj[0]["w_2"] is None and a6w4_fake.proj[0]["b_out"] is None and out.shape == (2, 128, DIM)
    )


# ---- the keys that ride on the ops ---------------------------------------------------------------------------------


def test_colsum_and_the_act_pack_reach_the_a6w4_ops(fresh_options, a6w4_fake):
    keys = {FLUX: {"fused_mlp": True, "fused_single_mlp": True, "fused_bias_colsum": True}}
    run(build(flux(seed=10), **A6W4, **keys))
    assert a6w4_fake.mlp and {c["triton_colsum"] for c in a6w4_fake.mlp} == {True}
    assert a6w4_fake.proj and {c["triton_colsum"] for c in a6w4_fake.proj} == {True}
    assert not any(c["merged_act_pack"] for c in a6w4_fake.proj)
    options.reset_for_tests()
    a6w4_fake.proj.clear()
    pack = {FLUX: {"fused_single_mlp": True, "fused_single_act_pack": True}}
    model = build(flux(seed=10), **A6W4, **pack)  # no hybrid backend: the A6W4 recipe has none
    run(model)
    assert len(a6w4_fake.proj) == SINGLE and all(c["merged_act_pack"] is True for c in a6w4_fake.proj)
    assert all(c["w_2"] is None for c in a6w4_fake.proj)


def test_every_key_together_equals_the_unfused_a6w4_model(fresh_options, a6w4_fake):
    ref_out, ref_grads = reference(11, a6w4_fake)
    model = build(flux(seed=11), **A6W4, **ALL_KEYS)
    assert joint_single.is_installed(model) and not hasattr(model, "_primus_split_proj_out")
    out, grads = run(model)

    assert len(a6w4_fake.proj) == SINGLE and len(a6w4_fake.mlp) == 2 * DUAL
    assert all(c["merged_act_pack"] and c["triton_colsum"] and c["w_2"] is None for c in a6w4_fake.proj)
    assert all(c["triton_colsum"] for c in a6w4_fake.mlp)
    single_calls = [c for c in a6w4_fake.gbr if c["resid"][1] == 22]  # the joint residual [B, 6 + 16, H]
    assert len(single_calls) == SINGLE
    for call in single_calls:
        # the projection's output without proj_out's bias (the bias of the whole proj_out), no split in the joint stream
        assert call["y"] == call["resid"] == (2, 22, DIM) and call["bias"] == (DIM,) and call["split"] is None
    assert (
        len(a6w4_fake.gbr) == SINGLE
    )  # the double blocks' feed-forwards are folded by fused_adaln_dual's hook, not run here
    assert_same(out, grads, ref_out, ref_grads)


def fp8_forward(monkeypatch):
    """The FP8 forward of a ``Float6Linear`` on CPU: the exact linear. Returns the list of the linears that ran it."""
    ran = []

    def exact(x, linear, add_bias=True):
        ran.append(linear)
        return F.linear(x, linear.weight, linear.bias if add_bias else None)

    monkeypatch.setattr(turbo, "_fp8_switch_linear", exact)
    return ran


def switch(model, value):
    """What the schedule does at ``fprop_switch_step`` (and undoes): the forward override of every ``Float6Linear``."""
    for module in model.modules():
        if isinstance(module, turbo.Float6Linear):
            module.fprop_override = value


def test_the_fused_ops_do_not_take_the_forward_of_the_fp8_switch(fresh_options, a6w4_fake, monkeypatch):
    """From the switch step the A6W4 -> FP8 MLP runs unfused: the ops of every fused key leave the call to the stock expression, whose
    linears run the FP8 forward, and the model equals the unfused model under the same override in output and every gradient. Before
    the step the ops take the calls, and they take them again when the override is cleared."""
    ran = fp8_forward(monkeypatch)
    ref = build(flux(seed=12), **A6W4)
    switch(ref, "fp8")
    ref_out, ref_grads = run(ref)
    n_ref = len(ran)
    options.reset_for_tests()
    ran.clear()
    for name in ("mlp", "proj", "gbr", "gemm", "grad_o"):
        getattr(a6w4_fake, name).clear()
    fused_single_mlp.reset_calls()
    fused_mlp.reset_calls()

    model = build(flux(seed=12), **A6W4, **ALL_KEYS)
    run(model)
    assert (
        len(a6w4_fake.mlp) == 2 * DUAL and len(a6w4_fake.proj) == SINGLE and ran == []
    )  # before the switch: the ops

    model.zero_grad(set_to_none=True)
    for name in ("mlp", "proj", "gemm"):
        getattr(a6w4_fake, name).clear()
    fused_single_mlp.reset_calls()
    fused_mlp.reset_calls()
    switch(model, "fp8")
    out, grads = run(model)
    assert a6w4_fake.mlp == [] and a6w4_fake.proj == [] and a6w4_fake.gemm == []  # after: no op takes a call
    assert fused_mlp.call_count() == 0 and fused_single_mlp.call_count() == 0
    assert len(ran) == n_ref  # every linear of the model ran the FP8 forward once, the MLP linears included
    assert_same(out, grads, ref_out, ref_grads)

    model.zero_grad(set_to_none=True)
    switch(model, None)
    run(model)
    assert (
        len(a6w4_fake.mlp) == 2 * DUAL and len(a6w4_fake.proj) == SINGLE
    )  # cleared (a rollback): the ops again


def test_the_pair_mode_glue_hands_the_op_the_whole_proj_out_bias_and_the_text_length(
    fresh_options, a6w4_fake
):
    keys = {
        FLUX: {
            "fused_adaln_dual": True,
            "fused_mlp": True,
            "fused_single_mlp": True,
            "fused_gated_residual": True,
        }
    }
    ref_out, ref_grads = reference(12, a6w4_fake)
    out, grads = run(build(flux(seed=12), **A6W4, **keys))
    single_calls = list(a6w4_fake.gbr)  # the pair mode: the joint residual [B, 6 + 16, H] and the text length
    assert len(single_calls) == SINGLE
    assert all(
        c["split"] == 6 and c["y"] == c["resid"] == (2, 22, DIM) and c["bias"] == (DIM,) for c in single_calls
    )
    assert_same(out, grads, ref_out, ref_grads)
    # a call the folded op declines is the stock expression on the whole proj_out's bias
    options.reset_for_tests()
    a6w4_fake.error = "declined"
    a6w4_fake.gbr.clear()
    out2, _ = run(build(flux(seed=12), **A6W4, **keys))
    assert a6w4_fake.gbr == []
    torch.testing.assert_close(out2, ref_out, rtol=1e-5, atol=1e-6)


@pytest.fixture
def block_inputs(monkeypatch):
    """The arguments every bound single block is called with: ``(hidden_states shape, contiguous, encoder_hidden_states is None)``."""
    seen = []
    real = fused_single_mlp.single_block_forward

    def spy(*args, **kwargs):
        inner = real(*args, **kwargs)

        def forward(self, hidden_states, encoder_hidden_states, temb, *rest, **more):
            seen.append(
                (tuple(hidden_states.shape), hidden_states.is_contiguous(), encoder_hidden_states is None)
            )
            return inner(self, hidden_states, encoder_hidden_states, temb, *rest, **more)

        return forward

    monkeypatch.setattr(fused_single_mlp, "single_block_forward", spy)
    return seen


def test_the_joint_stream_takes_encoder_hidden_states_none_on_the_whole_proj_out(
    fresh_options, a6w4_fake, block_inputs
):
    keys = {FLUX: {"fused_mlp": True, "fused_single_mlp": True}}
    ref_out, ref_grads = run(build(flux(seed=13), **A6W4, **keys))
    options.reset_for_tests()
    block_inputs.clear()
    model = build(flux(seed=13), **A6W4, **{FLUX: {**keys[FLUX], "joint_single_stream": True}})
    assert joint_single.is_installed(model)
    assert all(
        getattr(b, fused_single_mlp.JOINT_FLAG) and not split_proj_out.is_split(b) for b in singles(model)
    )
    out, grads = run(model)
    # every single block got the joint stream: [B, text 6 + image 16, H], contiguous, no encoder_hidden_states
    assert block_inputs == [((2, 22, DIM), True, True)] * SINGLE
    torch.testing.assert_close(out, ref_out, rtol=0, atol=0)
    assert grads.keys() == ref_grads.keys()
    for name, g in grads.items():
        torch.testing.assert_close(g, ref_grads[name], rtol=0, atol=0, msg=name)
    assert all(c["w_2"] is None and c["x"] == (256, DIM) for c in a6w4_fake.proj)


def test_the_bound_single_block_traces_with_dynamo_in_both_modes(fresh_options, a6w4_fake):
    model = build(flux(seed=14), **A6W4, **{FLUX: {"fused_single_mlp": True, "fused_bias_colsum": True}})
    block = model.single_transformer_blocks[0]
    compiled = torch.compile(block, backend="eager", fullgraph=True)
    temb = torch.randn(2, DIM)
    joint = torch.randn(2, 22, DIM)
    with torch.no_grad():
        eager = block(joint, None, temb)
        traced = compiled(joint, None, temb)
        torch.testing.assert_close(traced, eager, rtol=0, atol=0)
        pair_eager = block(joint[:, 6:], joint[:, :6], temb)
        pair_traced = compiled(joint[:, 6:], joint[:, :6], temb)
        for a, b in zip(pair_traced, pair_eager):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


# ---- the pre-quantized A6W4 weights (mxfp6_prequant_gather) ---------------------------------------------------------

A6W4_GATHER = {PREC: {**A6W4[PREC], "mxfp6_prequant_gather": True}}


class _NoCast(torch.Tensor):
    """The packs of a gather, no bf16 copy: a tensor subclass on which a cast is not defined. Every other op returns a plain tensor, so an
    activation computed from the weight is not one.
    """

    @staticmethod
    def __new__(cls, data):
        return torch.Tensor._make_subclass(cls, data.detach(), False)

    @classmethod
    def __torch_function__(cls, func, types_, args=(), kwargs=None):
        if func is torch.Tensor.to:
            raise NotImplementedError("a pre-quantized weight is only valid in the dtype it was gathered to")
        with torch._C.DisableTorchFunctionSubclass():
            out = func(*args, **(kwargs or {}))
        return out.as_subclass(cls) if func is torch.Tensor.detach else out


class Prequantized(_NoCast):
    """Stands in for Turbo's ``MXFP6A6W4PrequantizedWeight`` (the A6W4 gather's weight)."""


class FP8Prequantized(_NoCast):
    """Stands in for Turbo's ``FP8H16PrequantizedWeight`` (the weight the gather hands over from the switch step on)."""


@pytest.fixture
def prequant_fake(a6w4_fake, monkeypatch):
    """``a6w4_fake`` whose ``mxfp6_prequant`` module has the weight class, and whose two MLP ops record the weight objects they get and
    refuse, as Turbo's do, a pre-quantized weight next to a bf16 one."""
    ops = sys.modules["primus_turbo.pytorch.ops"]
    module = types.ModuleType("primus_turbo.pytorch.ops.mxfp6_prequant")
    module.MXFP6A6W4PrequantizedWeight = Prequantized
    monkeypatch.setattr(ops, "mxfp6_prequant", module, raising=False)
    a6w4_fake.weights = []
    real_mlp, real_proj = ops.mlp_fp6, ops.mlp_proj_fp6

    def refuse_mix(name, *weights):
        a6w4_fake.weights.append((name, *weights))
        if len({isinstance(w, Prequantized) for w in weights if w is not None}) > 1:
            raise NotImplementedError(f"{name}: a pre-quantized weight and a bf16 one in one call")

    @functools.wraps(real_mlp)  # the signature stays visible: fused_bias_colsum looks for triton_colsum in it
    def mlp_fp6(x, w1, b1, w2, *args, **kwargs):
        refuse_mix("mlp_fp6", w1, w2)
        return real_mlp(x, w1, b1, w2, *args, **kwargs)

    @functools.wraps(real_proj)
    def mlp_proj_fp6(x, w1, b1, o, w_o, w_2, *args, **kwargs):
        refuse_mix("mlp_proj_fp6", w1, w_o, w_2)
        return real_proj(x, w1, b1, o, w_o, w_2, *args, **kwargs)

    monkeypatch.setattr(ops, "mlp_fp6", mlp_fp6)
    monkeypatch.setattr(ops, "mlp_proj_fp6", mlp_proj_fp6)
    return a6w4_fake


def prequantize(model, only=None):
    """Make the weight of every ``Float6Linear`` (or of the named ones) a ``Prequantized`` Parameter holding the same values, as the
    gather does; returns the modules."""
    mods = [m for m in model.modules() if type(m) is turbo.Float6Linear]
    for m in mods:
        if only is None or any(m is o for o in only):
            m.weight = torch.nn.Parameter(Prequantized(m.weight.data))
    return mods


def test_the_fused_ops_get_the_prequantized_weight_objects_unchanged(fresh_options, prequant_fake):
    keys = {
        FLUX: {
            "fused_mlp": True,
            "fused_single_mlp": True,
            "fused_single_act_pack": True,
            "fused_bias_colsum": True,
        }
    }
    ref_out, ref_grads = reference(30, prequant_fake)  # the unfused A6W4 model on the same weights
    model = build(flux(seed=30), **A6W4_GATHER, **keys)  # the gather and the fused keys are accepted together
    mods = prequantize(model)
    assert all(m.prequantized_weights == (Prequantized,) for m in mods)
    out, grads = run(model)

    live = {id(m.weight) for m in mods}
    by_op = {
        name: [c[1:] for c in prequant_fake.weights if c[0] == name] for name in ("mlp_fp6", "mlp_proj_fp6")
    }
    assert len(by_op["mlp_fp6"]) == 2 * DUAL and len(by_op["mlp_proj_fp6"]) == SINGLE
    for w1, w2 in by_op["mlp_fp6"]:
        assert (
            type(w1) is Prequantized and type(w2) is Prequantized and {id(w1), id(w2)} <= live
        )  # the module's objects, no cast
    for w1, w_o, w_2 in by_op["mlp_proj_fp6"]:
        assert (
            type(w1) is Prequantized
            and type(w_o) is Prequantized
            and w_2 is None
            and {id(w1), id(w_o)} <= live
        )
    for b in singles(model):  # the single block's operands are its proj_mlp and the WHOLE proj_out weights
        assert any(
            w1 is b.proj_mlp.weight and w_o is b.proj_out.weight for w1, w_o, _ in by_op["mlp_proj_fp6"]
        )
    for b in model.transformer_blocks:
        for ff in (b.ff, b.ff_context):
            assert any(w1 is ff.net[0].proj.weight and w2 is ff.net[2].weight for w1, w2 in by_op["mlp_fp6"])
    assert_same(out, grads, ref_out, ref_grads)


def test_the_fp8_prequantized_weights_of_the_switch_are_never_cast_by_the_fused_blocks_or_the_fp8_forward(
    fresh_options, prequant_fake, monkeypatch
):
    """With the pre-quantized gather the linears hold the FP8 weight object from the switch step on. Both ways into the FP8 forward meet it
    without a cast: the unfused linears (``_compute`` of the FP8 forward) and the fused blocks, which decline a switched call before they read the
    weight and leave it to those linears. A cast is not defined on it, so a ``weight_in`` that does not pass it on raises.
    """
    seen = []

    def fp8_exact(x, linear, add_bias=True):
        x2d, weight, _ = turbo._compute(x, linear)  # the cast-or-pass-through the real FP8 forward makes
        seen.append((linear, weight))
        out = F.linear(x2d, weight, linear.bias if add_bias else None)
        return out.view(*x.shape[:-1], linear.out_features)

    monkeypatch.setattr(turbo, "_fp8_switch_linear", fp8_exact)
    ref = build(flux(seed=14), **A6W4)
    switch(ref, "fp8")
    ref_out, ref_grads = run(ref)
    options.reset_for_tests()
    seen.clear()

    model = build(flux(seed=14), **A6W4_GATHER, **ALL_KEYS)
    mods = prequantize(model)
    for (
        m
    ) in (
        mods
    ):  # the swap with the switch on marks both classes (test_mxfp6_a6w4_fprop); the A6W4 one is the swap's here
        m.prequantized_weights = (Prequantized,)
        m.weight = torch.nn.Parameter(
            FP8Prequantized(m.weight.data)
        )  # what the gather hands over after the flip
    switch(model, "fp8")
    with pytest.raises(
        NotImplementedError, match="only valid in the dtype"
    ):  # a weight_in that did not know the class would cast it
        run(model)
    for m in mods:
        m.prequantized_weights = (Prequantized, FP8Prequantized)
    model.zero_grad(set_to_none=True)
    prequant_fake.mlp.clear()
    prequant_fake.proj.clear()
    seen.clear()
    out, grads = run(model)
    assert prequant_fake.mlp == [] and prequant_fake.proj == []  # no fused op took a call
    assert seen and all(
        w is linear.weight for linear, w in seen if linear in mods
    )  # the module's objects, no cast
    assert_same(out, grads, ref_out, ref_grads)


def test_a_mix_of_prequantized_and_bf16_weights_reaches_the_op_as_it_is(fresh_options, prequant_fake):
    # a weight that kept the bf16 gather (a shape the packs do not split) next to a pre-quantized one: the glue neither casts the
    # pre-quantized one to bf16 nor hides the mix; Turbo's op refuses it, naming itself
    model = build(flux(seed=31), **A6W4_GATHER, **BOTH_KEYS)
    first = model.transformer_blocks[0].ff
    prequantize(model, only=[first.net[0].proj])
    with pytest.raises(NotImplementedError, match="mlp_fp6: a pre-quantized weight and a bf16 one"):
        run(model)


def test_without_the_gather_the_a6w4_ops_get_the_cast_weights_as_before(fresh_options, prequant_fake):
    model = build(flux(seed=32), **A6W4, **BOTH_KEYS)
    assert all(m.prequantized_weights == () for m in model.modules() if type(m) is turbo.Float6Linear)
    run(model)
    live = {id(m.weight) for m in model.modules() if type(m) is turbo.Float6Linear}
    ws = [w for c in prequant_fake.weights for w in c[1:] if w is not None]
    assert (
        ws and not any(isinstance(w, Prequantized) for w in ws) and {id(w) for w in ws} <= live
    )  # float32 compute: ``.to`` is the weight


# ---- build-time refusals and checks --------------------------------------------------------------------------------


def _a6w4_config(lp, **fields):
    return lp.Float6QuantConfig(
        dgrad_format=lp.Format.E2M1_X2,
        wgrad_format=lp.Format.E2M1_X2,
        fprop_weight_format=lp.Format.E2M1_X2,
        **fields,
    )


@pytest.mark.parametrize(
    "key, op, keys",
    [("fused_mlp", "mlp_fp6", {FLUX: {"fused_mlp": True}}), ("fused_single_mlp", "mlp_proj_fp6", SINGLE_KEY)],
)
def test_a_turbo_without_the_a6w4_branch_of_the_op_is_refused_at_build(
    fresh_options, a6w4_fake, key, op, keys
):
    """A Turbo that has ``fprop_weight_format`` but not the A6W4 branch of the fused op would build and fail at the first step: the
    build probes for the op's registered A6W4 custom op and names it."""
    branch, planes = turbo.A6W4_FUSED_OPS[op]
    a6w4_fake.registered.discard(branch)
    with pytest.raises(
        ValueError, match=rf"{key} with the A6W4 forward.*{op} runs the A6W4 recipe.*primus_turbo::{branch}"
    ):
        build(flux(seed=40), **A6W4, **keys)
    a6w4_fake.registered.add(branch)
    build(flux(seed=40), **A6W4, **keys)  # the op is there: accepted, with or without the planes form
    a6w4_fake.registered.discard(planes)
    build(flux(seed=40), **A6W4, **keys)


@pytest.mark.parametrize(
    "key, op, keys",
    [("fused_mlp", "mlp_fp6", {FLUX: {"fused_mlp": True}}), ("fused_single_mlp", "mlp_proj_fp6", SINGLE_KEY)],
)
def test_the_prequantized_gather_needs_the_planes_form_of_the_a6w4_op(
    fresh_options, prequant_fake, key, op, keys
):
    """Under the pre-quantized FSDP2 gather the op reads A6W4 weight planes: a Turbo with the A6W4 branch but without that form is
    refused at build, naming the missing op (a Turbo without the gather's weights is not asked for it)."""
    branch, planes = turbo.A6W4_FUSED_OPS[op]
    prequant_fake.registered.discard(planes)
    with pytest.raises(
        ValueError, match=rf"{key} with the A6W4 forward.*pre-quantized weights.*primus_turbo::{planes}"
    ):
        build(flux(seed=41), **A6W4_GATHER, **keys)
    prequant_fake.registered.add(planes)
    build(flux(seed=41), **A6W4_GATHER, **keys)


def test_the_a6w6_forward_is_not_probed_for_the_a6w4_ops(fresh_options, a6w4_fake):
    """The probe is for the A6W4 recipe only: with no A6W4 op registered an A6W6 build of the same keys is as before."""
    a6w4_fake.registered.clear()
    build(flux(seed=42), **A6W6, **BOTH_KEYS)


def test_check_act_pack_takes_the_a6w4_recipe_without_the_hybrid_backend(fresh_options, a6w4_fake):
    ops = sys.modules["primus_turbo.pytorch.ops"]
    lp = sys.modules["primus_turbo.pytorch.core.low_precision"]
    backend = sys.modules["primus_turbo.pytorch.core.backend"].BackendType
    fused_single_mlp.check_act_pack(ops, _a6w4_config(lp))  # the default backend
    fused_single_mlp.check_act_pack(ops, _a6w4_config(lp, default_backend=backend.FLYDSL))
    # the MXFP4 backward is still required, and the A6W6 recipe still needs the hybrid backend
    broken = SimpleNamespace(
        fprop_weight_format=lp.Format.E2M1_X2, wgrad_format=lp.Format.E2M3, default_backend=None
    )
    with pytest.raises(ValueError, match="needs the MXFP4 backward"):
        fused_single_mlp.check_act_pack(ops, broken)
    a6w6 = lp.Float6QuantConfig(dgrad_format=lp.Format.E2M1_X2, wgrad_format=lp.Format.E2M1_X2)
    with pytest.raises(ValueError, match="mxfp6_backend: flydsl_hybrid"):
        fused_single_mlp.check_act_pack(ops, a6w6)
    fused_single_mlp.check_act_pack(
        ops,
        lp.Float6QuantConfig(
            dgrad_format=lp.Format.E2M1_X2,
            wgrad_format=lp.Format.E2M1_X2,
            default_backend=backend.FLYDSL_HYBRID,
        ),
    )
    # a Turbo whose op has no merged_act_pack is refused for the recipe too
    ops.mlp_proj_fp6 = lambda x, w1, b1, o, w_o, w_2, b_out=None, config=None: None
    with pytest.raises(ValueError, match="has no merged_act_pack"):
        fused_single_mlp.check_act_pack(ops, _a6w4_config(lp))


def test_is_a6w4_reads_the_config_field_only(fresh_options, a6w4_fake):
    lp = sys.modules["primus_turbo.pytorch.core.low_precision"]
    assert turbo.is_a6w4(_a6w4_config(lp)) is True
    assert turbo.is_a6w4(lp.Float6QuantConfig()) is False
    assert turbo.is_a6w4(lp.Float6QuantConfig(dgrad_format=lp.Format.E2M1_X2)) is False
    assert turbo.is_a6w4(SimpleNamespace(name="a config without the field")) is False
    assert turbo.is_a6w4(None) is False


def test_the_a6w4_widths_are_checked_for_each_part_of_the_whole_proj_out(fresh_options, a6w4_fake):
    """Turbo's A6W4 rule for the out-projection: K, F and Ko multiples of 1024 (the A6W6 split needs 256)."""
    block = singles(build(flux(seed=22), **A6W4))[0]  # no key: nothing is bound yet
    fused_single_mlp.check_block("block", block)  # Ko = 1024, F = 4096
    mlp, out = block.proj_mlp, block.proj_out
    # check_block reads the widths only: change them on the linears without touching the weights
    mlp.out_features, out.in_features = MLP + 256, DIM + MLP + 256  # F = 4352: a multiple of 256, not of 1024
    with pytest.raises(
        ValueError,
        match=r"one GEMM over \[attention \| MLP\] in the A6W4 forward, the part over the MLP activation "
        r"\(4352 features\), which must be a multiple of 1024",
    ):
        fused_single_mlp.check_block("block", block)
    mlp.out_features, out.in_features = MLP, DIM + 256 + MLP  # Ko = 1280
    with pytest.raises(
        ValueError,
        match=r"the part over the attention output \(1280 features\), which must be a multiple of 1024",
    ):
        fused_single_mlp.check_block("block", block)


# ---- exports, save_pretrained and the resume record: the stock ones ------------------------------------------------


def stock_and_a6w4(seed):
    plain = flux(seed=seed)
    options.reset_for_tests()
    return plain, build(flux(seed=seed), **A6W4, **SINGLE_KEY)


def test_the_weights_export_under_the_stock_names_bit_for_bit_with_nothing_to_merge(fresh_options, a6w4_fake):
    plain, model = stock_and_a6w4(seed=15)
    assert model.export_merges() is None and model.export_splits() is None
    assert model.has_stock_layout_changes() is False
    got = dict(export_tensors(model))
    want = plain.state_dict()
    assert set(got) == set(want) and all(torch.equal(got[k], want[k]) for k in want)
    # the live state is the stock state: stock_state_dict passes it through
    live = dict(model.state_dict())
    stock = model.stock_state_dict(dict(live))
    assert set(stock) == set(want) and all(torch.equal(stock[k], live[k]) for k in want)
    # after training moves the weights the export is still the live weights
    with torch.no_grad():
        for b in singles(model):
            b.proj_out.weight.add_(1.0)
            b.proj_out.bias.sub_(3.0)
    moved = dict(export_tensors(model))
    for i, b in enumerate(singles(model)):
        assert torch.equal(moved[f"single_transformer_blocks.{i}.proj_out.weight"], b.proj_out.weight)
        assert torch.equal(moved[f"single_transformer_blocks.{i}.proj_out.bias"], b.proj_out.bias)


def test_a_stock_checkpoint_loads_into_the_a6w4_model_and_round_trips(fresh_options, a6w4_fake):
    plain, model = stock_and_a6w4(seed=16)
    again = flux(seed=99)  # other weights
    again.load_state_dict(dict(export_tensors(model)))
    options.reset_for_tests()
    rebuilt = build(again, **A6W4, **SINGLE_KEY)
    for a, b in zip(model.state_dict().items(), rebuilt.state_dict().items()):
        assert a[0] == b[0] and torch.equal(a[1], b[1]), a[0]


def test_save_pretrained_writes_the_stock_names_and_loads_in_stock_diffusers(
    fresh_options, a6w4_fake, tmp_path
):
    plain, model = stock_and_a6w4(seed=17)
    model.save_pretrained(tmp_path)
    stock = FluxTransformer2DModel.from_pretrained(tmp_path)
    want, got = plain.state_dict(), stock.state_dict()
    assert set(got) == set(want) and not any("proj_out_attn" in k or "proj_out_mlp" in k for k in got)
    assert all(torch.equal(got[k], want[k]) for k in want)


def test_the_resume_record_of_the_a6w4_block_is_the_unsplit_one(fresh_options, a6w4_fake):
    plain, model = stock_and_a6w4(seed=18)
    assert (
        model.runtime_state() == plain.runtime_state() == {}
    )  # no split record: stock checkpoints stay byte-identical
    model.check_resume_state(model.runtime_state())
    model.check_resume_state(None)  # a checkpoint that predates the record is an unsplit one
    model.check_resume_state({})
    plain.check_resume_state(
        model.runtime_state()
    )  # the key on and off share the parameter names: compatible


def test_a_checkpoint_of_the_other_layout_is_refused_in_both_directions(fresh_options, a6w4_fake):
    a6w4 = build(flux(seed=19), **A6W4, **SINGLE_KEY)
    options.reset_for_tests()
    split = build(flux(seed=19), **A6W6, **SINGLE_KEY)  # the A6W6 forward splits proj_out
    assert split.runtime_state() == {"flux_split_proj_out": True} and split_proj_out.is_split(
        singles(split)[0]
    )
    with pytest.raises(
        ValueError,
        match="checkpoint holds each single block's proj_out split into proj_out_attn and proj_out_mlp, this run has it whole",
    ) as exc:
        a6w4.check_resume_state(split.runtime_state())
    assert "mxfp6_fprop_weight: mxfp4" in str(exc.value) and "fused_single_mlp" in str(exc.value)
    with pytest.raises(
        ValueError, match="checkpoint holds each single block's proj_out whole, this run has it split"
    ):
        split.check_resume_state(a6w4.runtime_state())
    with pytest.raises(ValueError, match="proj_out whole, this run has it split"):
        split.check_resume_state(None)


def test_engine_save_pretrained_and_resume_with_the_unsplit_block(fresh_options, a6w4_fake, tmp_path):
    """Engine level (as ``fused_single_mlp``'s split test): the files carry the stock names, a checkpoint written with the keys
    on resumes bit for bit, resumes with the keys off too (the same parameter names), and one written by the A6W6 forward's
    split block is refused."""
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )
    from primus.backends.diffusion.diffusers.protocols import ExtensionPoints
    from primus.backends.diffusion.diffusers.trainer import CallableSource, TrainerLoop

    def data(i):
        latents, _, cond = batch(seed=i % 4)
        return {"latents": latents, "conditioning": cond}

    def make(recipe=A6W4, keys=BOTH_KEYS):
        options.reset_for_tests()
        model = build(flux(seed=23), **recipe, **keys)
        eng = DiffusersEngine(model, EngineConfig(lr=3e-3), extension_points=ExtensionPoints())
        eng.initialize()
        return eng

    def loop(eng, steps, out=None, save_steps=0, resume=True):
        runner = TrainerLoop(
            eng, FlowMatchingObjective(), CallableSource(data), steps=steps, save_steps=save_steps,
            output_dir=out, seed=7,
        )  # fmt: skip
        return runner.run(resume=resume)

    eng = make()
    loop(eng, 2)
    eng.save_pretrained(str(tmp_path / "hf"))
    stock = FluxTransformer2DModel.from_pretrained(tmp_path / "hf")
    live = eng.module.stock_state_dict(eng.module.state_dict())
    assert set(stock.state_dict()) == set(live) and all(
        torch.equal(stock.state_dict()[k], v) for k, v in live.items()
    )
    assert not any("proj_out_attn" in k or "proj_out_mlp" in k for k in live)
    out = str(tmp_path / "ckpt")
    full = loop(make(), 4)
    loop(make(), 2, out=out, save_steps=2, resume=False)
    tail = loop(make(), 4, out=out, resume=True)
    assert [m["loss"] for m in tail] == [m["loss"] for m in full[2:]]
    out3 = str(tmp_path / "ckpt_keys_off")
    loop(make(), 2, out=out3, save_steps=2, resume=False)
    assert len(loop(make(keys={}), 4, out=out3, resume=True)) == 2  # the keys off: the same names, no refusal
    out2 = str(tmp_path / "ckpt_split")
    loop(make(recipe=A6W6, keys=SINGLE_KEY), 2, out=out2, save_steps=2, resume=False)
    with pytest.raises(
        ValueError,
        match="checkpoint holds each single block's proj_out split into proj_out_attn and proj_out_mlp, this run has it whole",
    ):
        loop(make(), 4, out=out2, resume=True)


def test_the_a6w6_forward_still_splits_proj_out_and_the_op_gets_the_two_halves(fresh_options, a6w4_fake):
    model = build(flux(seed=20), **A6W6, **SINGLE_KEY)
    assert model._primus_split_proj_out is True and all(split_proj_out.is_split(b) for b in singles(model))
    assert not any(hasattr(b, "proj_out") for b in singles(model))
    run(model)
    assert len(a6w4_fake.proj) == SINGLE
    first = a6w4_fake.proj[0]
    assert first["w_o"] == (DIM, DIM) and first["w_2"] == (DIM, MLP)  # the two halves, as before
    assert first["config"].fprop_weight_format != a6w4_fake.format


def test_deepcopy_keeps_the_whole_proj_out_and_the_bound_forward(fresh_options, a6w4_fake):
    _, model = stock_and_a6w4(seed=21)
    clone = copy.deepcopy(model)
    assert all(fused_single_mlp.is_bound(b) and not split_proj_out.is_split(b) for b in singles(clone))
    latents, t, cond = batch()
    with torch.no_grad():
        torch.testing.assert_close(clone.predict(latents, t, cond), model.predict(latents, t, cond))
    for b, c in zip(singles(model), singles(clone)):
        assert b.proj_out.weight.data_ptr() != c.proj_out.weight.data_ptr() and c.forward.__self__ is c


def test_fused_forwards_digest_is_the_installed_diffusers():
    # the keys replace diffusers' single-block forward: the pinned source is the one these tests ran against
    from diffusers.models.transformers.transformer_flux import (
        FluxSingleTransformerBlock,
    )

    assert fused_forwards.digest(FluxSingleTransformerBlock.forward) == fused_forwards.SINGLE_FORWARD_DIGEST
