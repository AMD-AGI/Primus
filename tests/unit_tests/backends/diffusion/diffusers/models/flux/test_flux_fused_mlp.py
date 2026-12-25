###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""``primus_diffusion_flux.fused_mlp``: the double-block feed-forwards as Turbo's ``mlp_fp6``, CPU, tiny 256-aligned
Flux, a fake Primus-Turbo.

The fake ``mlp_fp6`` is the unfused chain on an exact ``gemm_fp6`` (a plain matmul), so what these tests defend is the
wiring: which feed-forwards are bound, that the op gets the right operands (padded tokens, the linears' config, no
``b2``), that the bound model equals the stock MXFP6 model in output and every gradient, what falls back per call, that a
request Primus cannot honour raises at build, and that a run without the key is unchanged. The real kernels are checked
on a GPU (the op-ran gate of the A/B), not here.
"""

import copy
import logging
import sys
import warnings
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

import torch.nn.functional as F  # noqa: E402
from diffusers.models.attention import FeedForward  # noqa: E402

from primus.backends.diffusion.diffusers import (  # noqa: E402
    components,
    models,
    options,
)
from primus.backends.diffusion.diffusers.models.flux import fused_mlp  # noqa: E402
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
HOOKS = ("quantization", "flux_fused_mlp")
#: 256-aligned tiny Flux: width 2 x 128 = 256, MLP 1024, 2 double blocks and 1 single block
CFG = dict(
    in_channels=64,
    num_layers=2,
    num_single_layers=1,
    attention_head_dim=128,
    num_attention_heads=2,
    joint_attention_dim=256,
    pooled_projection_dim=256,
    axes_dims_rope=(16, 56, 56),
    guidance_embeds=False,
)
DUAL = CFG["num_layers"]
MXFP6 = {PREC: {"linear": "mxfp6", "mxfp6_backward": "mxfp4", "mxfp6_backend": "flydsl_hybrid"}}
ON = {FLUX: {"fused_mlp": True}}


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


@pytest.fixture
def turbo_fake(monkeypatch):
    """A fake ``primus_turbo`` with an exact ``gemm_fp6`` and an ``mlp_fp6`` that is the unfused chain on it; the per-call
    CUDA / BF16 guard of the forward is lifted so the fake op runs on CPU in FP32. Returns ``(mlp_calls, gemm_calls)``.
    """
    mx.install_fake_turbo(monkeypatch)
    ops = sys.modules["primus_turbo.pytorch.ops"]
    mlp_calls = []

    def gemm_fp6(a, b, trans_a=False, trans_b=False, out_dtype=None, config=None, **kw):
        mx.calls.append((tuple(a.shape), tuple(b.shape), trans_a, trans_b, out_dtype, config))
        return (a.t() if trans_a else a) @ (b.t() if trans_b else b)

    def mlp_fp6(x, w1, b1, w2, b2=None, config=None):
        mlp_calls.append(
            dict(
                x=tuple(x.shape),
                w1=tuple(w1.shape),
                b1=None if b1 is None else tuple(b1.shape),
                w2=tuple(w2.shape),
                b2=b2,
                config=config,
                dtypes=tuple(t.dtype for t in (x, w1, w2) + (() if b1 is None else (b1,))),
            )
        )
        y1 = gemm_fp6(x, w1, trans_b=True, config=config)
        out = gemm_fp6(
            F.gelu(y1 if b1 is None else y1 + b1, approximate="tanh"), w2, trans_b=True, config=config
        )
        return out if b2 is None else out + b2

    ops.gemm_fp6, ops.mlp_fp6 = gemm_fp6, mlp_fp6
    monkeypatch.setattr(fused_mlp, "taken", lambda hidden_states, dtype: True)
    mx.calls.clear()
    fused_mlp.reset_calls()
    return mlp_calls, mx.calls


def build(model, **sections):
    """The quantization and fused-MLP hooks in order (what the trainer runs)."""
    options.load(sections)
    models.load_all(strict=True)
    components.load_all()
    hooks = sorted((h for h in extension_points.model_build_hooks if h.name in HOOKS), key=lambda h: h.order)
    assert [h.name for h in hooks] == list(HOOKS)
    for h in hooks:
        if h.applies(model, None):
            h.apply(model, None)
    return model


def run(model, seed=0):
    latents, t, cond = batch(seed)
    out = model.predict(latents, t, cond)
    out.pow(2).mean().backward()
    return out.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def streams(model):
    return [getattr(b, name) for b in model.transformer_blocks for name in ("ff", "ff_context")]


# ---- registration, default off ---------------------------------------------------------------------------------


def test_option_is_declared_default_off_and_the_hook_sits_between_quantization_and_lora(fresh_options):
    models.load_all(strict=True)
    components.load_all()
    hooks = {h.name: h.order for h in extension_points.model_build_hooks}
    assert hooks["quantization"] < hooks["flux_fused_mlp"] < 250  # the LoRA slot is 250
    assert fused_mlp.FUSED_MLP_HOOK_ORDER == hooks["flux_fused_mlp"] == 210
    assert sum(1 for h in extension_points.model_build_hooks if h.name == "flux_fused_mlp") == 1
    assert fused_mlp.option() is False
    options.load({FLUX: {"fused_mlp": True}})
    assert fused_mlp.option() is True
    options.validate()  # the key is declared: no "unknown option" failure


def test_without_the_key_nothing_is_bound_and_the_model_is_the_stock_mxfp6_one(fresh_options, turbo_fake):
    mlp_calls, _ = turbo_fake
    model = build(flux(seed=1), **MXFP6)
    assert not any(fused_mlp.is_bound(ff) or "forward" in vars(ff) for ff in streams(model))
    run(model)
    assert mlp_calls == [] and fused_mlp.call_count() == 0
    assert fused_mlp.FusedMlpBuildHook().applies(model, None) is False


# ---- what the key does -----------------------------------------------------------------------------------------


def test_every_double_block_stream_is_bound_and_equals_the_stock_mxfp6_model(fresh_options, turbo_fake):
    mlp_calls, gemm_calls = turbo_fake
    stock = build(flux(seed=3), **MXFP6)
    gemm_calls.clear()  # the build's setup probe GEMM is not the model's
    out_s, grads_s = run(stock)
    stock_gemms = len(gemm_calls)

    options.reset_for_tests()
    fused = build(flux(seed=3), **MXFP6, **ON)
    assert all(fused_mlp.is_bound(ff) for ff in streams(fused)) and len(streams(fused)) == 2 * DUAL
    assert not any(fused_mlp.is_bound(b) for b in fused.single_transformer_blocks)  # proj_mlp is not covered
    assert all(type(ff.net[0].proj) is turbo.Float6Linear for ff in streams(fused))  # still the MXFP6 linears
    gemm_calls.clear()
    out_f, grads_f = run(fused)

    assert len(mlp_calls) == fused_mlp.call_count() == 2 * DUAL  # one op per ff / ff_context per forward
    assert len(gemm_calls) == stock_gemms  # the same GEMMs, two per op instead of two Float6Linear calls
    torch.testing.assert_close(out_f, out_s, rtol=1e-5, atol=1e-6)
    assert grads_f.keys() == grads_s.keys()
    for name, g in grads_f.items():
        torch.testing.assert_close(g, grads_s[name], rtol=1e-4, atol=1e-6, msg=name)
    ff_grads = [n for n in grads_f if ".ff." in n or ".ff_context." in n]
    assert (
        len(ff_grads) == 4 * 2 * DUAL
    )  # fc1 and fc2, weight and bias, both streams: all received a gradient


def test_the_op_gets_padded_tokens_the_linears_config_and_no_b2(fresh_options, turbo_fake):
    mlp_calls, _ = turbo_fake
    model = build(flux(seed=4), **MXFP6, **ON)
    run(model)
    ff = model.transformer_blocks[0].ff
    first = mlp_calls[0]
    assert first["config"] is ff.net[0].proj.config and first["config"] is ff.net[2].config
    assert first["x"][0] % 256 == 0 and first["x"][0] >= 32  # 2 x 16 image tokens, padded to the tile
    assert (
        first["x"][1] == 256
        and first["w1"] == (1024, 256)
        and first["b1"] == (1024,)
        and first["w2"] == (256, 1024)
    )
    assert all(call["b2"] is None for call in mlp_calls)  # fc2's bias is added outside the op
    assert all(call["x"] == (256, 256) for call in mlp_calls)  # the 12 text tokens pad to 256 as well


def test_a_fused_forward_equals_the_unfused_chain_on_an_aligned_batch(fresh_options, turbo_fake):
    """Tokens already a multiple of 256: no padding, no slice; the module output is the chain's, bias included."""
    mlp_calls, _ = turbo_fake
    model = build(flux(seed=5), **MXFP6, **ON)
    ff = model.transformer_blocks[0].ff
    x = torch.randn(2, 128, 256, requires_grad=True)
    out = ff(x)
    fc1, fc2 = ff.net[0].proj, ff.net[2]
    expect = (
        F.gelu(x.reshape(-1, 256) @ fc1.weight.t() + fc1.bias, approximate="tanh") @ fc2.weight.t() + fc2.bias
    )
    torch.testing.assert_close(out.reshape(-1, 256), expect, rtol=1e-5, atol=1e-5)
    assert out.shape == x.shape and mlp_calls[-1]["x"] == (256, 256)
    out.sum().backward()
    assert x.grad is not None and fc1.weight.grad is not None and fc2.bias.grad is not None


# ---- per-call fallbacks ----------------------------------------------------------------------------------------


def test_what_the_op_does_not_take_goes_to_the_stock_forward(fresh_options, turbo_fake, monkeypatch):
    mlp_calls, _ = turbo_fake
    model = build(flux(seed=6), **MXFP6, **ON)
    ff = model.transformer_blocks[0].ff
    x = torch.randn(2, 128, 256)

    monkeypatch.setattr(fused_mlp, "taken", lambda hidden_states, dtype: False)  # a non-CUDA or non-BF16 call
    stock = ff(x)
    assert mlp_calls == []
    monkeypatch.setattr(fused_mlp, "taken", lambda hidden_states, dtype: True)
    assert torch.allclose(ff(x), stock, rtol=1e-5, atol=1e-5) and len(mlp_calls) == 1

    tiny = torch.randn(1, 1, 256)  # fewer tokens than Float6Linear.min_tokens
    ff(tiny)
    assert len(mlp_calls) == 1

    for lin in (ff.net[0].proj, ff.net[2]):  # eval() with eval_precision: bf16
        lin.eval_bf16 = True
    ff.eval()
    ff(x)
    assert len(mlp_calls) == 1
    ff.train()
    ff(x)
    assert len(mlp_calls) == 2  # eval_bf16 only applies in eval mode


def test_a_call_with_extra_arguments_goes_to_the_stock_forward(fresh_options, turbo_fake):
    mlp_calls, _ = turbo_fake
    model = build(flux(seed=7), **MXFP6, **ON)
    ff = model.transformer_blocks[0].ff
    x = torch.randn(2, 128, 256)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # diffusers deprecates the extra argument and ignores it
        out = ff(x, 1.0)
    assert mlp_calls == [] and out.shape == x.shape


def test_fp32_masters_under_bf16_autocast_give_the_op_bf16_operands_and_the_gradient_reaches_the_masters(
    fresh_options, turbo_fake, monkeypatch
):
    """The production configuration: fp32 master weights and activations under bf16 autocast. The linears compute in the
    autocast dtype, so the op must receive bf16 operands (the real op raises on anything else); a non-autocast fp32 call is
    not taken. The casts are differentiable: every gradient lands on its fp32 master."""
    mlp_calls, _ = turbo_fake
    model = build(flux(seed=8), **MXFP6, **ON)
    ff = model.transformer_blocks[0].ff
    fc1, fc2 = ff.net[0].proj, ff.net[2]
    assert fc1.weight.dtype == fc2.weight.dtype == fc1.bias.dtype == torch.float32  # fp32 masters
    x = torch.randn(2, 128, 256, requires_grad=True)

    # the real guard minus ``is_cuda``: only a bf16 compute dtype is taken
    monkeypatch.setattr(fused_mlp, "taken", lambda hidden_states, dtype: dtype == torch.bfloat16)
    fused_mlp.reset_calls()
    ff(x)  # fp32 compute dtype, no autocast
    assert mlp_calls == [] and (fused_mlp.call_count(), fused_mlp.fallback_count()) == (0, 1)

    with monkeypatch.context() as autocast:  # what ``torch.autocast("cuda", dtype=torch.bfloat16)`` reports on a GPU
        autocast.setattr(torch, "is_autocast_enabled", lambda device=None: device == "cuda")
        autocast.setattr(torch, "get_autocast_dtype", lambda device=None: torch.bfloat16)
        out = ff(x)
    assert len(mlp_calls) == 1 and (fused_mlp.call_count(), fused_mlp.fallback_count()) == (1, 1)
    assert mlp_calls[0]["dtypes"] == (torch.bfloat16,) * 4  # x, w1, w2, b1
    assert mlp_calls[0]["b2"] is None and out.dtype == torch.bfloat16 and out.shape == x.shape
    out.float().sum().backward()
    for lin in (fc1, fc2):
        assert lin.weight.grad is not None and lin.weight.grad.dtype == torch.float32
        assert lin.bias.grad is not None and lin.bias.grad.dtype == torch.float32
    assert x.grad is not None and x.grad.dtype == torch.float32


def test_a_bound_feed_forward_traces_under_fullgraph_compile_forward_and_backward(fresh_options, turbo_fake):
    """Per-block ``torch.compile(fullgraph=True)`` over a bound feed-forward (an explicit ``compile.enable: true`` is honoured
    with a quantized linear): the guard, the padding and the casts trace without a graph break, the output and every
    gradient equal the eager ones, and the traced call is not counted (the counters are eager-only)."""
    model = build(flux(seed=10), **MXFP6, **ON)
    eager = copy.deepcopy(model)
    ff, ff_eager = model.transformer_blocks[0].ff, eager.transformer_blocks[0].ff
    x = torch.randn(2, 128, 256, requires_grad=True)
    x_eager = x.detach().clone().requires_grad_(True)

    want = ff_eager(x_eager)
    want.pow(2).sum().backward()
    fused_mlp.reset_calls()
    torch._dynamo.reset()
    got = torch.compile(ff, backend="aot_eager", fullgraph=True)(x)  # a graph break raises
    got.pow(2).sum().backward()
    assert (fused_mlp.call_count(), fused_mlp.fallback_count()) == (0, 0)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(x.grad, x_eager.grad, rtol=1e-4, atol=1e-6)
    grads = {n: p.grad for n, p in ff.named_parameters()}
    assert grads and all(g is not None for g in grads.values())
    for name, p in ff_eager.named_parameters():
        torch.testing.assert_close(grads[name], p.grad, rtol=1e-4, atol=1e-6, msg=name)


# ---- both counters are logged after the first forward ------------------------------------------------------------


def test_the_first_forward_logs_how_many_calls_ran_the_op_and_how_many_fell_back(
    fresh_options, turbo_fake, caplog
):
    mlp_calls, _ = turbo_fake
    model = build(flux(seed=11), **MXFP6, **ON)
    with caplog.at_level(logging.INFO):
        run(model)
    lines = [
        r.getMessage()
        for r in caplog.records
        if "fused Flux MLP, calls in the first forward" in r.getMessage()
    ]
    assert len(lines) == 1, lines
    assert f"{2 * DUAL} ran Turbo's mlp_fp6, 0 took the stock Float6Linear path" in lines[0]
    assert len(mlp_calls) == fused_mlp.call_count() == 2 * DUAL
    caplog.clear()
    with caplog.at_level(logging.INFO):
        run(model)  # once per build, not per forward
    assert not [r for r in caplog.records if "calls in the first forward" in r.getMessage()]


def test_a_run_whose_calls_all_fall_back_says_so_in_the_first_forward_line(
    fresh_options, turbo_fake, monkeypatch, caplog
):
    """The build line only says what was bound; this line is what shows that no call reached the op."""
    mlp_calls, _ = turbo_fake
    monkeypatch.setattr(fused_mlp, "taken", lambda hidden_states, dtype: False)  # a non-CUDA or non-BF16 run
    model = build(flux(seed=12), **MXFP6, **ON)
    with caplog.at_level(logging.INFO):
        run(model)
    lines = [r.getMessage() for r in caplog.records if "calls in the first forward" in r.getMessage()]
    assert (
        len(lines) == 1 and f"0 ran Turbo's mlp_fp6, {2 * DUAL} took the stock Float6Linear path" in lines[0]
    )
    assert mlp_calls == []


# ---- refusals at build -----------------------------------------------------------------------------------------


def test_turbo_without_mlp_fp6_is_refused_naming_the_key_and_the_op(fresh_options, turbo_fake):
    del sys.modules["primus_turbo.pytorch.ops"].mlp_fp6
    model = flux()
    with pytest.raises(ValueError, match=r"primus_diffusion_flux\.fused_mlp.*mlp_fp6"):
        build(model, **MXFP6, **ON)
    assert not any(fused_mlp.is_bound(ff) for ff in streams(model))  # never half-applied


def test_primus_turbo_not_importable_is_refused(fresh_options, turbo_fake, monkeypatch):
    # the quantization hook's setup probe needs the ops, so the key's own check runs apart from the build
    model = build(flux(), **MXFP6)
    monkeypatch.setitem(sys.modules, "primus_turbo.pytorch.ops", None)
    with pytest.raises(ValueError, match=r"fused_mlp: Primus-Turbo is not importable"):
        fused_mlp.enable(model)
    assert not any(fused_mlp.is_bound(ff) for ff in streams(model))


@pytest.mark.parametrize("precision", [{}, {PREC: {"linear": "bf16"}}])
def test_precision_other_than_mxfp6_is_refused(fresh_options, turbo_fake, precision):
    model = flux()
    with pytest.raises(ValueError, match="not an MXFP6 linear.*primus_diffusion_precision.linear: mxfp6"):
        build(model, **precision, **ON)
    assert not any(fused_mlp.is_bound(ff) for ff in streams(model))


def test_a_stream_in_another_mode_is_refused_for_all_streams(fresh_options, turbo_fake):
    """``groups`` that put one stream in another mode: the key is all 38 streams or none, never a silent half."""
    model = build(flux(), **MXFP6)  # the swap, without the key
    model.transformer_blocks[1].ff_context.net[2].__class__ = torch.nn.Linear
    with pytest.raises(
        ValueError, match=r"transformer_blocks\[1\]\.ff_context\.net\.2 is Linear, not an MXFP6"
    ):
        fused_mlp.enable(model)
    assert not any(fused_mlp.is_bound(ff) for ff in streams(model))


def test_a_stream_with_another_config_is_refused_for_all_streams(fresh_options, turbo_fake):
    """A ``groups`` entry that gives ``ff_context`` another ``Float6Linear`` config (another forward format):
    one op takes one config, so the key is all streams in one config or refused, naming the odd stream."""
    model = build(flux(), **MXFP6)  # the swap, without the key
    for lin in (
        model.transformer_blocks[1].ff_context.net[0].proj,
        model.transformer_blocks[1].ff_context.net[2],
    ):
        # both linears of the stream agree, so check_stream passes it
        lin.config = SimpleNamespace(name="other_forward")
    with pytest.raises(
        ValueError,
        match=r"transformer_blocks\[1\]\.ff_context has another MXFP6 config than transformer_blocks\[0\]\.ff.*"
        r"all 4 streams or none",
    ):
        fused_mlp.enable(model)
    assert not any(fused_mlp.is_bound(ff) for ff in streams(model))  # never half-applied


def test_a_linear_with_a_forward_precision_switch_is_refused(fresh_options, turbo_fake):
    """A linear with a forward-precision switch carries ``heal_config`` (the config after ``fprop_override == "mxfp6"``); the fused
    forward reads ``fc1.config`` only, so it would ignore the heal: refused, not silently bound."""
    model = build(flux(), **MXFP6)
    fc1 = model.transformer_blocks[0].ff_context.net[0].proj
    fc1.heal_config = SimpleNamespace(name="healed")
    with pytest.raises(
        ValueError, match=r"transformer_blocks\[0\]\.ff_context\.net\.0\.proj has a forward-precision switch"
    ):
        fused_mlp.enable(model)
    assert not any(fused_mlp.is_bound(ff) for ff in streams(model))

    fc1.heal_config = None
    fc1.fprop_override = "mxfp6"  # what the schedule sets after the switch step
    with pytest.raises(ValueError, match="forward-precision switch"):
        fused_mlp.enable(model)
    fc1.fprop_override = None
    # an MXFP6 linear without the switch is bound
    assert fused_mlp.enable(model) == {"feed_forward": 2 * DUAL}


def test_lora_is_refused_by_the_hook_and_by_trainer_setup(fresh_options, turbo_fake):
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer
    from tests.unit_tests.backends.diffusion.diffusers.fixtures.trainer_args import (
        _trainer_args,
    )

    options.load({**ON, "primus_diffusion_lora": {"rank": 4}})
    with pytest.raises(ValueError, match="fused_mlp is not supported with LoRA"):
        fused_mlp.FusedMlpBuildHook().apply(flux(), None)
    with pytest.raises(ValueError, match="fused_mlp is not supported with LoRA"):
        DiffusersTrainer._validate_run_options(_trainer_args())
    options.load(ON)
    DiffusersTrainer._validate_run_options(_trainer_args())  # without LoRA the setup check passes


@pytest.mark.parametrize("axis", ["tp_size", "pp_size", "sp_size"])
def test_trainer_setup_refuses_the_key_with_tensor_pipeline_and_context_parallelism(fresh_options, axis):
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer
    from tests.unit_tests.backends.diffusion.diffusers.fixtures.trainer_args import (
        _trainer_args,
    )

    options.load(ON)
    with pytest.raises(ValueError, match=r"primus_diffusion_flux\.fused_mlp is not supported with"):
        DiffusersTrainer._validate_run_options(_trainer_args(**{axis: 2}))


def _linear_ff(**overrides):
    """A diffusers ``FeedForward`` as Flux builds it, its linears turned into ``Float6Linear``s sharing one config."""
    ff = FeedForward(256, mult=4, activation_fn="gelu-approximate", **overrides)
    config = SimpleNamespace(name="cfg")
    for lin in (ff.net[0].proj, ff.net[2]):
        lin.__class__, lin.config = turbo.Float6Linear, config
    return ff


def test_check_stream_accepts_what_flux_builds():
    fused_mlp.check_stream("ff", _linear_ff())


def test_check_stream_refusals():
    ff = _linear_ff()
    ff.forward = lambda x: x
    with pytest.raises(ValueError, match="already has an instance forward"):
        fused_mlp.check_stream("ff", ff)

    with pytest.raises(ValueError, match="not Linear -> tanh GELU"):
        fused_mlp.check_stream("ff", FeedForward(256, mult=4, activation_fn="gelu"))  # the exact (erf) GELU
    with pytest.raises(ValueError, match="not Linear -> tanh GELU"):
        fused_mlp.check_stream("ff", _linear_ff(final_dropout=True))  # a fourth module

    ff = _linear_ff()
    ff.net[1].p = 0.1
    with pytest.raises(ValueError, match="dropout p=0.1"):
        fused_mlp.check_stream("ff", ff)

    ff = _linear_ff()
    ff.net[2].weight.requires_grad_(False)
    with pytest.raises(ValueError, match="net.2 is frozen"):
        fused_mlp.check_stream("ff", ff)

    ff = _linear_ff()
    ff.net[0].proj.register_forward_hook(lambda m, i, o: o)
    with pytest.raises(ValueError, match="forward hook"):
        fused_mlp.check_stream("ff", ff)

    ff = _linear_ff()
    ff.net[2].config = SimpleNamespace(name="other")
    with pytest.raises(ValueError, match="different MXFP6 configs"):
        fused_mlp.check_stream("ff", ff)

    ff = _linear_ff()
    ff.net[2].heal_config = SimpleNamespace(name="healed")  # a heal config
    with pytest.raises(ValueError, match=r"ff\.net\.2 has a forward-precision switch"):
        fused_mlp.check_stream("ff", ff)

    ff = _linear_ff()
    ff.net[0].proj.fprop_override = "mxfp6"
    with pytest.raises(ValueError, match=r"ff\.net\.0\.proj has a forward-precision switch"):
        fused_mlp.check_stream("ff", ff)

    ff = _linear_ff()
    weight = ff.net[0].proj.weight
    weight.full_tensor = lambda: weight  # what a DTensor has
    with pytest.raises(ValueError, match="DTensor"):
        fused_mlp.check_stream("ff", ff)


def test_a_model_without_double_blocks_is_refused():
    with pytest.raises(ValueError, match="has no transformer_blocks"):
        fused_mlp.enable(torch.nn.Linear(2, 2))


def test_another_diffusers_forward_is_refused(fresh_options, turbo_fake, monkeypatch):
    monkeypatch.setattr(fused_mlp.fwd, "FEED_FORWARD_DIGEST", "0" * 64)
    with pytest.raises(ValueError, match="FeedForward.forward differ"):
        build(flux(), **MXFP6, **ON)
