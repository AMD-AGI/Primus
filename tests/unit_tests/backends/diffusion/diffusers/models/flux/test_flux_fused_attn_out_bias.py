###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""``primus_diffusion_flux.fused_attn_out_bias``: the double blocks' attention out-projection biases inside Turbo's
``gated_residual_adaln``, CPU, tiny Flux, a fake Primus-Turbo.

The fake ``gated_residual_adaln`` takes ``bias_img`` / ``bias_txt`` and adds them to ``a`` (plain torch), the fake
``dit_qk_norm_rope`` is the reference op of the q/k RoPE tests. What these tests defend is the wiring: the key is declared
default off; a request that cannot be honoured raises at build (never a silently ignored key); with the key on the attention
returns the out-projections' outputs without the bias, the op gets the biases as the stream-dtype parameters, and the output
and every gradient equal the model without the key; with the key off the op gets no bias and the attention is untouched; a call
the op declines, or an attention processor that does not take ``pre_bias``, runs diffusers' forward (which adds the biases).
The real kernels are not run here: Turbo has its own op tests, and the wiring on the real kernels needs a GPU run of the
model with the key on.
"""

import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

import torch.nn.functional as F  # noqa: E402
from diffusers.models.transformers.transformer_flux import (  # noqa: E402
    FluxAttnProcessor,
)

from primus.backends.diffusion.diffusers import models, options  # noqa: E402
from primus.backends.diffusion.diffusers.models.flux import fused_qkv  # noqa: E402
from primus.backends.diffusion.diffusers.models.flux import (  # noqa: E402
    fused_forwards,
    fused_ops,
)
from primus.backends.diffusion.diffusers.models.flux import (  # noqa: E402
    fused_qk_norm_rope as qk,
)
from primus.backends.diffusion.diffusers.models.flux.model import (  # noqa: E402
    PrimusFluxTransformer,
)
from primus.backends.diffusion.diffusers.protocols import extension_points  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)
from tests.unit_tests.backends.diffusion.diffusers.models.flux import (  # noqa: E402
    test_flux_fused_ops as fo,
)
from tests.unit_tests.backends.diffusion.diffusers.models.flux.test_flux_fused_qk_norm_rope import (  # noqa: E402
    RefOp,
    tables,
)

FLUX = "primus_diffusion_flux"
KEY = f"{FLUX}.fused_attn_out_bias"
CFG = {**tm.FLUX_CONFIG, "num_layers": 2, "num_single_layers": 2}
ON = {"fused_qkv": True, "fused_qk_norm_rope": True, "fused_adaln_dual": True, "fused_attn_out_bias": True}


def flux(seed=0):
    torch.manual_seed(seed)
    return PrimusFluxTransformer(**CFG)


def gated_residual_adaln_with_biases(rec):
    """Turbo's ``gated_residual_adaln`` (with the bias arguments) in plain torch; ``rec`` gets one record per call."""

    def gated_residual_adaln(
        x_i, a_i, g_i, s_i, h_i, x_t, a_t, g_t, s_t, h_t, eps, bias_img=None, bias_txt=None
    ):
        rec.append(dict(a_img=a_i, a_txt=a_t, bias_img=bias_img, bias_txt=bias_txt))
        if bias_img is not None:
            a_i, a_t = a_i + bias_img, a_t + bias_txt
        outs = []
        for x, a, g, s, h in ((x_i, a_i, g_i, s_i, h_i), (x_t, a_t, g_t, s_t, h_t)):
            x1 = x + g[:, None] * a
            outs += [x1, F.layer_norm(x1, x1.shape[-1:], eps=eps) * (1 + s[:, None]) + h[:, None]]
        return outs[0], outs[1], outs[2], outs[3]

    return gated_residual_adaln


@pytest.fixture
def turbo(monkeypatch, fresh_options):
    """A fake Primus-Turbo with ``dit_qk_norm_rope``, ``gated_residual_adaln`` (with biases) and the per-call guards of
    the forwards lifted for CPU / FP32; returns the op's call records."""
    fo.fake_turbo(monkeypatch, ops=())
    ops = sys.modules["primus_turbo.pytorch.ops"]
    rec = []
    ops.gated_residual_adaln = gated_residual_adaln_with_biases(rec)
    ops.dit_qk_norm_rope = RefOp()
    monkeypatch.setattr(fused_forwards, "_bf16_cuda", lambda x: True)
    return rec


def build(seed=0, keys=ON, **use):
    options.load({FLUX: keys})
    model = flux(seed)
    if keys.get("fused_qkv"):
        model.fuse_qkv_for_training()
    model.use_fused_ops(
        adaln_dual=keys.get("fused_adaln_dual", False),
        qk_norm_rope=keys.get("fused_qk_norm_rope", False),
        **use,
    )
    return model


def run(model, seed=0):
    latents, t, cond = tm.flux_batch(seed=seed)
    out = model.predict(latents, t, cond)
    out.pow(2).mean().backward()
    return out.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def without_key():
    return {k: v for k, v in ON.items() if k != "fused_attn_out_bias"}


# ---- registration, default off -------------------------------------------------------------------------------


def test_the_key_is_declared_default_off(fresh_options):
    models.load_all(strict=True)
    options.load({})
    assert options.flag(KEY, False) is False and fused_ops.any_requested() is False
    options.load({FLUX: {"fused_attn_out_bias": True}})
    options.validate()  # declared: no "unknown option" failure
    assert fused_ops.any_requested() is True  # the hook applies, and refuses the key without what it needs
    hook = next(h for h in extension_points.model_build_hooks if h.name == "flux_fused_ops")
    assert hook.applies(flux(), None) is True


def test_the_key_alone_is_refused_not_ignored(turbo):
    with pytest.raises(ValueError, match=r"also turn on .*fused_adaln_dual.*fused_qk_norm_rope"):
        build(keys={"fused_attn_out_bias": True})


@pytest.mark.parametrize("missing", ["fused_adaln_dual", "fused_qk_norm_rope"])
def test_the_key_needs_the_op_and_the_processor(turbo, missing):
    with pytest.raises(ValueError, match=f"also turn on {FLUX}.{missing}"):
        build(keys={**ON, missing: False})


def test_turbo_without_the_bias_argument_is_refused(turbo):
    ops = sys.modules["primus_turbo.pytorch.ops"]

    def old_op(x_i, a_i, g_i, s_i, h_i, x_t, a_t, g_t, s_t, h_t, eps):
        raise AssertionError("must not be called")

    ops.gated_residual_adaln = old_op
    with pytest.raises(ValueError, match="has no bias_img argument"):
        build()


def test_dropout_hooks_and_a_wrapped_out_projection_are_refused(turbo):
    options.load({FLUX: ON})
    model = flux()
    model.transformer_blocks[1].attn.to_out[1] = torch.nn.Dropout(0.1)
    model.fuse_qkv_for_training()
    with pytest.raises(ValueError, match=r"transformer_blocks\[1\].attn.to_out.1 is not a Dropout with p=0"):
        model.use_fused_ops(adaln_dual=True, qk_norm_rope=True)
    model = flux()
    model.fuse_qkv_for_training()
    model.transformer_blocks[0].attn.to_add_out.register_forward_hook(lambda m, i, o: o)
    with pytest.raises(ValueError, match=r"transformer_blocks\[0\].attn.to_add_out has a forward hook"):
        model.use_fused_ops(adaln_dual=True, qk_norm_rope=True)
    model = flux()
    model.fuse_qkv_for_training()
    model.transformer_blocks[0].attn.to_out[0].bias = None
    with pytest.raises(ValueError, match=r"attn.to_out.0 is Linear without a bias"):
        model.use_fused_ops(adaln_dual=True, qk_norm_rope=True)


def test_a_refused_build_binds_nothing(turbo):
    options.load({FLUX: ON})
    model = flux()
    model.fuse_qkv_for_training()
    model.transformer_blocks[1].attn.to_out[1] = torch.nn.Dropout(0.1)
    with pytest.raises(ValueError):
        model.use_fused_ops(adaln_dual=True, qk_norm_rope=True)
    assert not any(fused_ops.is_bound(b) for b in model.transformer_blocks)
    assert all(type(a.processor) is FluxAttnProcessor for _, a in fused_qkv.attentions(model))


# ---- what the key does -----------------------------------------------------------------------------------------


def test_the_op_gets_the_biases_and_the_attention_returns_the_outputs_without_them(turbo):
    model = build(seed=1)
    run(model)
    assert len(turbo) == 2  # one op call per double block
    for block, call in zip(model.transformer_blocks, turbo):
        assert torch.equal(call["bias_img"], block.attn.to_out[0].bias)
        assert torch.equal(call["bias_txt"], block.attn.to_add_out.bias)
    # the op's ``a`` is the out-projection's GEMM alone: the unfused model's ``a`` is that plus the bias
    options.reset_for_tests()
    rec = []
    sys.modules["primus_turbo.pytorch.ops"].gated_residual_adaln = gated_residual_adaln_with_biases(rec)
    ref = build(seed=1, keys=without_key())
    run(ref)
    assert all(c["bias_img"] is None and c["bias_txt"] is None for c in rec) and len(rec) == 2
    for block, call, plain in zip(model.transformer_blocks, turbo, rec):
        for a, bias, want in (
            (call["a_img"], block.attn.to_out[0].bias, plain["a_img"]),
            (call["a_txt"], block.attn.to_add_out.bias, plain["a_txt"]),
        ):
            a, bias, want = a.detach(), bias.detach(), want.detach()
            torch.testing.assert_close(a + bias, want, rtol=1e-4, atol=1e-5)
            assert not torch.allclose(a, want)  # the bias really is not in it


def test_outputs_and_every_gradient_equal_the_model_without_the_key(turbo):
    got = run(build(seed=2))
    options.reset_for_tests()
    want = run(build(seed=2, keys=without_key()))
    torch.testing.assert_close(got[0], want[0], rtol=1e-4, atol=1e-6)
    assert got[1].keys() == want[1].keys()
    assert any("to_out.0.bias" in n for n in got[1]) and any("to_add_out.bias" in n for n in got[1])
    for name, grad in want[1].items():
        torch.testing.assert_close(got[1][name], grad, rtol=1e-3, atol=1e-5, msg=name)


@pytest.fixture
def strict_turbo(monkeypatch, fresh_options):
    """The strict CPU stand-in of ``test_flux_fused_ops`` (the real guard and operand rule, CUDA's FP32 ``layer_norm`` policy,
    BF16-only operands) with ``gated_residual_adaln`` taking the two biases (every operand BF16, the biases included) and
    ``dit_qk_norm_rope``; returns the op's call records."""
    fo.strict_turbo_on_cpu(monkeypatch)
    # ``fused_qk_norm_rope``'s operand rule asks CUDA autocast, which a CPU run does not have: it is reported on, and only for
    # "cuda", while CPU autocast (``fo.run_autocast``) runs the rest of the model
    enabled, dtype_of = torch.is_autocast_enabled, torch.get_autocast_dtype
    monkeypatch.setattr(
        torch,
        "is_autocast_enabled",
        lambda device_type=None: (
            True if device_type == "cuda" else enabled() if device_type is None else enabled(device_type)
        ),
    )
    monkeypatch.setattr(
        torch,
        "get_autocast_dtype",
        lambda device_type: torch.bfloat16 if device_type == "cuda" else dtype_of(device_type),
    )
    ops = sys.modules["primus_turbo.pytorch.ops"]
    rec = []
    plain = gated_residual_adaln_with_biases(rec)

    def gated_residual_adaln(
        x_i, a_i, g_i, s_i, h_i, x_t, a_t, g_t, s_t, h_t, eps, bias_img=None, bias_txt=None
    ):
        operands = dict(
            x_i=x_i, a_i=a_i, g_i=g_i, s_i=s_i, h_i=h_i, x_t=x_t, a_t=a_t, g_t=g_t, s_t=s_t, h_t=h_t
        )
        for name, t in {**operands, "bias_img": bias_img, "bias_txt": bias_txt}.items():
            if t is not None and t.dtype != torch.bfloat16:
                raise ValueError(f"gated_residual_adaln: {name} must be BF16, got {t.dtype}")
        return plain(*operands.values(), eps, bias_img, bias_txt)

    ops.gated_residual_adaln = gated_residual_adaln
    ops.dit_qk_norm_rope = RefOp()
    return rec


def test_fp32_masters_under_bf16_autocast_give_the_op_bf16_biases_and_the_gradients_reach_the_masters(
    strict_turbo,
):
    """The trainer's default precision (FP32 master weights under BF16 autocast): the op gets the out-projections' biases as
    BF16 (the strict fake raises on anything else), the cast is differentiable so every bias gradient lands on its FP32 master,
    and outputs and gradients agree with the model without the key to BF16 rounding."""
    want_out, want_grads = fo.run_autocast(build(seed=8, keys=without_key()))
    assert (
        all(c["bias_img"] is None and c["bias_txt"] is None for c in strict_turbo) and len(strict_turbo) == 2
    )
    options.reset_for_tests()
    strict_turbo.clear()
    model = build(seed=8)
    assert all(p.dtype == torch.float32 for p in model.parameters())
    out, grads = fo.run_autocast(model)
    assert len(strict_turbo) == 2  # one op call per double block: no silent fallback
    for block, call in zip(model.transformer_blocks, strict_turbo):
        assert call["bias_img"].dtype == call["bias_txt"].dtype == torch.bfloat16
        torch.testing.assert_close(call["bias_img"].float(), block.attn.to_out[0].bias.bfloat16().float())
        torch.testing.assert_close(call["bias_txt"].float(), block.attn.to_add_out.bias.bfloat16().float())
    assert out.dtype == want_out.dtype == torch.bfloat16 and fo.rel_err(out, want_out) < fo.TOL
    assert grads.keys() == want_grads.keys()
    assert all(g.dtype == torch.float32 for g in grads.values())
    bias_grads = [n for n in grads if "to_out.0.bias" in n or "to_add_out.bias" in n]
    assert len(bias_grads) == 4 and all(grads[n].abs().sum() > 0 for n in bias_grads)
    assert not [n for n in want_grads if fo.rel_err(grads[n], want_grads[n]) >= fo.TOL]


def test_the_key_off_passes_no_bias_and_keeps_the_biased_attention(turbo):
    model = build(seed=3, keys=without_key())
    run(model)
    assert len(turbo) == 2 and all(c["bias_img"] is None and c["bias_txt"] is None for c in turbo)
    assert not fused_forwards.call_counts().get("pre_bias")


def test_the_processor_returns_the_outputs_without_the_bias_only_when_asked(turbo):
    model = build(seed=4)
    attn = model.transformer_blocks[0].attn
    g = torch.Generator().manual_seed(1)
    b, s_txt, s_img = 2, 6, 16
    hidden, enc = torch.randn(b, s_img, 32, generator=g), torch.randn(b, s_txt, 32, generator=g)
    rot = tables(s_txt + s_img)
    with torch.no_grad():
        attn.to_out[0].bias.normal_(), attn.to_add_out.bias.normal_()
        biased = attn(hidden_states=hidden, encoder_hidden_states=enc, image_rotary_emb=rot)
        plain = attn(hidden_states=hidden, encoder_hidden_states=enc, image_rotary_emb=rot, pre_bias=True)
    torch.testing.assert_close(plain[0] + attn.to_out[0].bias, biased[0], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(plain[1] + attn.to_add_out.bias, biased[1], rtol=1e-5, atol=1e-6)
    single = model.single_transformer_blocks[0].attn
    with pytest.raises(ValueError, match="pre_bias is for the two-stream attention"):
        single(hidden_states=hidden, image_rotary_emb=rot, pre_bias=True)


def test_a_linear_that_cannot_give_its_output_without_the_bias_is_refused_at_the_call(turbo):
    model = build(seed=5)

    class Wrapped(torch.nn.Linear):  # neither a plain nn.Linear nor Float6Linear
        pass

    lin = model.transformer_blocks[0].attn.to_out[0]
    wrapped = Wrapped(lin.in_features, lin.out_features)
    wrapped.load_state_dict(lin.state_dict())
    model.transformer_blocks[0].attn.to_out[0] = wrapped
    with pytest.raises(ValueError, match="fused_attn_out_bias: the attention out-projection is Wrapped"):
        run(model)


# ---- declines run diffusers' forward, which adds the biases ----------------------------------------------------------


def test_a_call_the_op_declines_runs_the_stock_forward_with_the_biases(turbo):
    ops = sys.modules["primus_turbo.pytorch.ops"]
    seen = []
    ops.gated_residual_adaln_shape_error = lambda *args: (seen.append(len(args)) or "token count not tiled")
    model = build(seed=6)
    got = run(model)
    assert turbo == [] and seen == [12, 12]  # the predicate got the 10 operands and the two biases
    options.reset_for_tests()
    del ops.gated_residual_adaln_shape_error
    want = run(build(seed=6, keys=without_key()))
    torch.testing.assert_close(got[0], want[0], rtol=1e-4, atol=1e-6)
    for name, grad in want[1].items():
        torch.testing.assert_close(got[1][name], grad, rtol=1e-3, atol=1e-5, msg=name)


def test_a_processor_without_pre_bias_is_declined_not_called_with_the_argument(turbo):
    model = build(seed=7)
    model.transformer_blocks[1].attn.processor = (
        FluxAttnProcessor()
    )  # no ``pre_bias`` (diffusers would drop the argument)
    got = run(model)
    assert len(turbo) == 1 and torch.equal(
        turbo[0]["bias_img"], model.transformer_blocks[0].attn.to_out[0].bias
    )
    options.reset_for_tests()
    want = run(build(seed=7, keys=without_key()))
    torch.testing.assert_close(got[0], want[0], rtol=1e-4, atol=1e-6)
    for name, grad in want[1].items():
        torch.testing.assert_close(got[1][name], grad, rtol=1e-3, atol=1e-5, msg=name)


def test_the_processor_declares_pre_bias():
    assert qk.QKNormRopeAttnProcessor.PRE_BIAS is True
    assert not getattr(FluxAttnProcessor, "PRE_BIAS", False)
    assert "pre_bias" in qk.QKNormRopeAttnProcessor.__call__.__code__.co_varnames
