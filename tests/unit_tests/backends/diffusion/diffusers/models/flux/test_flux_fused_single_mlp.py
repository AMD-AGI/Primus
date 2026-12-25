###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""``primus_diffusion_flux.fused_single_mlp``: the single blocks' MLP and out-projection as Turbo's ``mlp_proj_fp6``, CPU,
tiny 256-aligned Flux, a fake Primus-Turbo.

The fake ``mlp_proj_fp6`` is the K-split chain (attention half plus activation half) on an exact ``gemm_fp6`` (a plain
matmul), so what these tests defend is the wiring: which single blocks are bound, that the op gets the right operands
(padded tokens, the linears' config, no output bias, the two halves of ``proj_out`` as given, bf16 under autocast), that the
bound model equals the stock MXFP6 model in output and every gradient, what falls back per call, that a request Primus
cannot honour raises at build, that the bound blocks clone their outputs for ``prepare_for_compile``, and that a run without
the key is unchanged. ``proj_out`` is split into two parameters at build: the tests pin that the halves are bitwise copies,
that weight exports and ``save_pretrained`` write the stock ``proj_out`` back bit for bit, that a resume checkpoint of the
other setting is refused, and that nothing about the model's FLOPs or its parameter slots changes but the split. The real
kernels are checked on a GPU (the op-ran gate of the A/B), not here.
"""

import copy
import logging
import sys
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
    fused_mlp,
    fused_ops,
    fused_single_mlp,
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
HOOKS = ("quantization", "flux_fused_mlp", "flux_fused_single_mlp")
#: 256-aligned tiny Flux: width 2 x 128 = 256, MLP 1024, 2 double blocks and 2 single blocks (proj_out is 256 x 1280)
CFG = dict(
    in_channels=64,
    num_layers=2,
    num_single_layers=2,
    attention_head_dim=128,
    num_attention_heads=2,
    joint_attention_dim=256,
    pooled_projection_dim=256,
    axes_dims_rope=(16, 56, 56),
    guidance_embeds=False,
)
SINGLE = CFG["num_single_layers"]
DIM, MLP = 256, 1024
MXFP6 = {PREC: {"linear": "mxfp6", "mxfp6_backward": "mxfp4", "mxfp6_backend": "flydsl_hybrid"}}
ON = {FLUX: {"fused_single_mlp": True}}
ON_PACK = {FLUX: {"fused_single_mlp": True, "fused_single_act_pack": True}}


def flux(seed=0):
    torch.manual_seed(seed)
    return PrimusFluxTransformer(**CFG)


def batch(seed=0, b=2, img=16, txt=6):
    """``img`` image tokens (a square grid) and ``txt`` text tokens per sample: the single blocks see ``b * (img + txt)``
    tokens, padded to 256 for the op (the merged pack needs an even number of at least four 256-row tiles)."""
    g = torch.Generator().manual_seed(seed)
    latents = torch.randn(b, img, 64, generator=g)
    cond = {
        "encoder_hidden_states": torch.randn(b, txt, 256, generator=g),
        "pooled_projections": torch.randn(b, 256, generator=g),
    }
    return latents, torch.rand(b, generator=g), cond


@pytest.fixture
def turbo_fake(monkeypatch):
    return install_fake_ops(monkeypatch)


def install_fake_ops(monkeypatch):
    """A fake ``primus_turbo`` with an exact ``gemm_fp6``, an ``mlp_proj_fp6`` that is the K-split chain on it and an
    ``mlp_fp6`` (for the composition with ``fused_mlp``); the per-call CUDA / BF16 guard of the forward is lifted so the
    fake op runs on CPU in FP32. Returns ``(proj_calls, gemm_calls)``. A plain function so the 2-rank FSDP2 worker
    (``distributed/fused_single_mlp_worker.py``) installs the same fake."""
    mx.install_fake_turbo(monkeypatch)
    ops = sys.modules["primus_turbo.pytorch.ops"]
    proj_calls = []

    # the records are eager-only: a list that grows between two calls of a compiled block is a guard on its length, and every
    # call would recompile
    def gemm_fp6(a, b, trans_a=False, trans_b=False, out_dtype=None, config=None, **kw):
        if not torch.compiler.is_compiling():
            mx.calls.append((tuple(a.shape), tuple(b.shape), trans_a, trans_b, out_dtype, config))
        return (a.t() if trans_a else a) @ (b.t() if trans_b else b)

    def mlp_proj_fp6(x, w1, b1, o, w_o, w_2, b_out=None, config=None, *, merged_act_pack=False):
        if not torch.compiler.is_compiling():
            proj_calls.append(
                dict(
                    merged_act_pack=merged_act_pack,
                    x=tuple(x.shape),
                    w1=tuple(w1.shape),
                    b1=None if b1 is None else tuple(b1.shape),
                    o=tuple(o.shape),
                    w_o=tuple(w_o.shape),
                    w_2=tuple(w_2.shape),
                    w_ptrs=(w_o.data_ptr(), w_2.data_ptr()),
                    b_out=b_out,
                    config=config,
                    dtypes=tuple(t.dtype for t in (x, w1, o, w_o, w_2) + (() if b1 is None else (b1,))),
                )
            )
        y1 = gemm_fp6(x, w1, trans_b=True, config=config)
        act = F.gelu(y1 if b1 is None else y1 + b1, approximate="tanh")
        out = gemm_fp6(o, w_o, trans_b=True, config=config) + gemm_fp6(act, w_2, trans_b=True, config=config)
        return out if b_out is None else out + b_out

    def mlp_fp6(x, w1, b1, w2, b2=None, config=None):
        y1 = gemm_fp6(x, w1, trans_b=True, config=config)
        out = gemm_fp6(
            F.gelu(y1 if b1 is None else y1 + b1, approximate="tanh"), w2, trans_b=True, config=config
        )
        return out if b2 is None else out + b2

    ops.gemm_fp6, ops.mlp_proj_fp6, ops.mlp_fp6 = gemm_fp6, mlp_proj_fp6, mlp_fp6
    monkeypatch.setattr(fused_single_mlp, "taken", lambda hidden_states, dtype: True)
    monkeypatch.setattr(fused_mlp, "taken", lambda hidden_states, dtype: True)
    mx.calls.clear()
    fused_single_mlp.reset_calls()
    fused_mlp.reset_calls()
    return proj_calls, mx.calls


def build(model, **sections):
    """The quantization, double-block and single-block fused-MLP hooks in order (what the trainer runs)."""
    options.load(sections)
    models.load_all(strict=True)
    components.load_all()
    hooks = sorted((h for h in extension_points.model_build_hooks if h.name in HOOKS), key=lambda h: h.order)
    assert [h.name for h in hooks] == list(HOOKS)
    for h in hooks:
        if h.applies(model, None):
            h.apply(model, None)
    return model


def run(model, seed=0, **tokens):
    latents, t, cond = batch(seed, **tokens)
    out = model.predict(latents, t, cond)
    out.pow(2).mean().backward()
    return out.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def singles(model):
    return list(model.single_transformer_blocks)


def stock_named(model, tensors):
    """``tensors`` (gradients or parameters by the model's own names) under the stock diffusers names: the two halves of
    each split ``proj_out`` concatenated along the columns."""
    merges = model.export_merges() or {}
    live = {name: (stock, dim, pieces) for stock, (dim, pieces) in merges.items() for name, _, _ in pieces}
    out, parts = {}, {}
    for name, t in tensors.items():
        if name not in live:
            out[name] = t
            continue
        stock, dim, pieces = live[name]
        parts.setdefault(stock, {})[name] = t
        if len(parts[stock]) == len(pieces):
            out[stock] = torch.cat([parts[stock][n] for n, _, _ in pieces], dim=dim)
    assert not any(len(parts[k]) != len(merges[k][1]) for k in parts)
    return out


# ---- registration, default off ---------------------------------------------------------------------------------


def test_option_is_declared_default_off_and_the_hook_sits_between_the_double_block_key_and_lora(
    fresh_options,
):
    models.load_all(strict=True)
    components.load_all()
    hooks = {h.name: h.order for h in extension_points.model_build_hooks}
    assert (
        hooks["quantization"] < hooks["flux_fused_mlp"] < hooks["flux_fused_single_mlp"] < 250
    )  # LoRA is 250
    assert fused_single_mlp.FUSED_SINGLE_MLP_HOOK_ORDER == hooks["flux_fused_single_mlp"] == 215
    assert sum(1 for h in extension_points.model_build_hooks if h.name == "flux_fused_single_mlp") == 1
    assert list(hooks.values()).count(215) == 1  # no other hook shares the slot
    assert fused_single_mlp.option() is False
    options.load({FLUX: {"fused_single_mlp": True}})
    assert fused_single_mlp.option() is True
    options.validate()  # the key is declared: no "unknown option" failure


def test_without_the_key_nothing_is_bound_and_the_model_is_the_stock_mxfp6_one(fresh_options, turbo_fake):
    proj_calls, _ = turbo_fake
    model = build(flux(seed=1), **MXFP6)
    assert not any(fused_single_mlp.is_bound(b) or "forward" in vars(b) for b in singles(model))
    assert not any(getattr(b, fused_ops._FLAG, False) for b in singles(model))
    run(model)
    assert proj_calls == [] and fused_single_mlp.call_count() == 0
    assert fused_single_mlp.FusedSingleMlpBuildHook().applies(model, None) is False


# ---- what the key does -----------------------------------------------------------------------------------------


def test_every_single_block_is_bound_and_equals_the_stock_mxfp6_model(fresh_options, turbo_fake, monkeypatch):
    proj_calls, gemm_calls = turbo_fake
    stock = build(flux(seed=3), **MXFP6)
    gemm_calls.clear()  # the build's setup probe GEMM is not the model's
    out_s, grads_s = run(stock)
    stock_gemms = len(gemm_calls)

    options.reset_for_tests()
    messages = []
    monkeypatch.setattr(fused_single_mlp, "log", messages.append)
    fused = build(flux(seed=3), **MXFP6, **ON)
    assert all(fused_single_mlp.is_bound(b) for b in singles(fused)) and len(singles(fused)) == SINGLE
    assert not any(
        fused_mlp.is_bound(blk.ff) or fused_mlp.is_bound(blk.ff_context) for blk in fused.transformer_blocks
    )  # the double blocks are fused_mlp's
    assert all(
        type(b.proj_mlp) is turbo.Float6Linear
        and type(b.proj_out_attn) is turbo.Float6Linear
        and type(b.proj_out_mlp) is turbo.Float6Linear
        and not hasattr(b, "proj_out")
        for b in singles(fused)
    )  # still the MXFP6 linears; proj_out is held as two of them
    assert len(messages) == 1 and f"{SINGLE} single blocks run Turbo's mlp_proj_fp6" in messages[0]
    gemm_calls.clear()
    out_f, grads_f = run(fused)

    assert len(proj_calls) == fused_single_mlp.call_count() == SINGLE  # one op per single block per forward
    # the single blocks' proj_mlp and proj_out GEMMs (2 per block) are 3 GEMMs per block in the K-split op
    assert len(gemm_calls) == stock_gemms + SINGLE
    torch.testing.assert_close(out_f, out_s, rtol=1e-5, atol=1e-6)
    live = {n for n in grads_f if "single_transformer_blocks" in n and "proj_out" in n}
    assert live == {
        f"single_transformer_blocks.{i}.proj_out_{half}.{p}"
        for i in range(SINGLE)
        for half, p in (("attn", "weight"), ("attn", "bias"), ("mlp", "weight"))
    }  # every half received a gradient; the bias is the attention half's
    assert grads_f["single_transformer_blocks.0.proj_out_attn.weight"].shape == (DIM, DIM)
    assert grads_f["single_transformer_blocks.0.proj_out_mlp.weight"].shape == (DIM, MLP)
    stock_grads = stock_named(fused, grads_f)  # the stock model's names: the halves side by side
    assert stock_grads.keys() == grads_s.keys()
    for name, g in stock_grads.items():
        torch.testing.assert_close(g, grads_s[name], rtol=1e-4, atol=1e-6, msg=name)
    assert stock_grads["single_transformer_blocks.0.proj_out.weight"].shape == (DIM, DIM + MLP)


def test_the_op_gets_padded_tokens_the_linears_config_the_two_halves_in_place_and_no_output_bias(
    fresh_options, turbo_fake
):
    proj_calls, _ = turbo_fake
    model = build(flux(seed=4), **MXFP6, **ON)
    run(model)
    block = model.single_transformer_blocks[0]
    first = proj_calls[0]
    assert first["config"] is block.proj_mlp.config
    assert first["x"] == (256, DIM) and first["o"] == (256, DIM)  # 2 x 22 tokens, padded to the tile
    assert first["w1"] == (MLP, DIM) and first["b1"] == (MLP,)
    assert first["w_o"] == (DIM, DIM) and first["w_2"] == (DIM, MLP)  # the attention and the activation half
    # the op reads the parameters themselves (fp32 here, so no cast): no copy of a weight half, none to concatenate back
    assert first["w_ptrs"] == (block.proj_out_attn.weight.data_ptr(), block.proj_out_mlp.weight.data_ptr())
    assert all(call["b_out"] is None for call in proj_calls)  # proj_out's bias is added outside the op
    assert all(call["x"] == (256, DIM) for call in proj_calls)


def test_a_fused_forward_equals_the_unfused_chain_on_an_aligned_batch(fresh_options, turbo_fake):
    """Tokens already a multiple of 256: no padding, no slice; the module result is the stock expression's, bias and
    gate included, and every operand receives its gradient."""
    proj_calls, _ = turbo_fake
    model = build(flux(seed=5), **MXFP6, **ON)
    block = model.single_transformer_blocks[0]
    x = torch.randn(2, 128, DIM, requires_grad=True)
    o = torch.randn(2, 128, DIM, requires_grad=True)
    gate = torch.randn(2, DIM, requires_grad=True)
    out = fused_single_mlp.single_mlp_out(block, sys.modules["primus_turbo.pytorch.ops"], x, o, gate)
    with torch.no_grad():  # the stock expression on the stock (joined) weight
        weight = torch.cat([block.proj_out_attn.weight, block.proj_out_mlp.weight], dim=1)
        act = F.gelu(F.linear(x, block.proj_mlp.weight, block.proj_mlp.bias), approximate="tanh")
        expect = gate.unsqueeze(1) * F.linear(torch.cat([o, act], dim=2), weight, block.proj_out_attn.bias)
    torch.testing.assert_close(out, expect, rtol=1e-5, atol=1e-5)
    assert out.shape == (2, 128, DIM) and proj_calls[-1]["x"] == (256, DIM)
    out.sum().backward()
    assert all(t.grad is not None for t in (x, o, gate))
    assert block.proj_out_attn.weight.grad is not None and block.proj_out_mlp.weight.grad is not None
    assert block.proj_out_attn.bias.grad is not None and block.proj_mlp.bias.grad is not None


def test_the_op_gets_bf16_operands_under_autocast(fresh_options, turbo_fake, monkeypatch):
    """fp32 master weights and activations under bf16 autocast (the production configuration): the linears compute in the
    autocast dtype, so the op must receive bf16 operands (it raises on anything else); a non-autocast fp32 call is not
    taken."""
    proj_calls, _ = turbo_fake
    model = build(flux(seed=8), **MXFP6, **ON)
    block = model.single_transformer_blocks[0]
    assert (
        block.proj_out_attn.weight.dtype == block.proj_out_mlp.weight.dtype == torch.float32
    )  # fp32 masters
    x = torch.randn(2, 128, DIM)
    o = torch.randn(2, 128, DIM)
    gate = torch.randn(2, DIM)
    ops = sys.modules["primus_turbo.pytorch.ops"]

    # the real guard minus ``is_cuda``: only a bf16 compute dtype is taken
    monkeypatch.setattr(fused_single_mlp, "taken", lambda hidden_states, dtype: dtype == torch.bfloat16)
    fused_single_mlp.single_mlp_out(block, ops, x, o, gate)  # fp32 compute dtype, no autocast
    assert proj_calls == []

    with monkeypatch.context() as autocast:  # what ``torch.autocast("cuda", dtype=torch.bfloat16)`` reports on a GPU
        autocast.setattr(torch, "is_autocast_enabled", lambda device=None: device == "cuda")
        autocast.setattr(torch, "get_autocast_dtype", lambda device=None: torch.bfloat16)
        out = fused_single_mlp.single_mlp_out(block, ops, x, o, gate)
    assert len(proj_calls) == 1
    assert proj_calls[0]["dtypes"] == (torch.bfloat16,) * 6  # x, w1, o, w_o, w_2, b1
    assert proj_calls[0]["b_out"] is None and out.shape == (2, 128, DIM)


def test_a_bound_single_block_traces_under_fullgraph_compile_forward_and_backward(fresh_options, turbo_fake):
    """Per-block ``torch.compile(fullgraph=True)`` over a bound single block (an explicit ``compile.enable: true`` is honoured
    with a quantized linear): the guard, the padding, the two halves of ``proj_out`` and the casts trace without a graph
    break, the outputs and every gradient equal the eager ones, and the traced call is not counted (the counters are
    eager-only)."""
    model = build(flux(seed=13), **MXFP6, **ON)
    eager = copy.deepcopy(model)
    block, block_eager = model.single_transformer_blocks[0], eager.single_transformer_blocks[0]
    g = torch.Generator().manual_seed(5)
    x, txt, temb = (torch.randn(*shape, generator=g) for shape in ((2, 16, DIM), (2, 6, DIM), (2, DIM)))

    def step(module, x):
        x = x.clone().requires_grad_(True)
        out_txt, out_img = module(x, txt, temb)
        (out_img.pow(2).sum() + out_txt.pow(2).sum()).backward()
        return out_txt.detach(), out_img.detach(), x.grad

    want = step(block_eager, x)
    fused_single_mlp.reset_calls()
    torch._dynamo.reset()
    got = step(torch.compile(block, backend="aot_eager", fullgraph=True), x)  # a graph break raises
    assert (fused_single_mlp.call_count(), fused_single_mlp.fallback_count()) == (0, 0)
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    grads = {n: p.grad for n, p in block.named_parameters()}
    assert any("proj_out_attn" in n for n in grads) and all(g is not None for g in grads.values())
    for name, p in block_eager.named_parameters():
        torch.testing.assert_close(grads[name], p.grad, rtol=1e-4, atol=1e-6, msg=name)


def test_the_first_forward_logs_how_many_calls_ran_the_op_and_how_many_fell_back(
    fresh_options, turbo_fake, caplog
):
    proj_calls, _ = turbo_fake
    model = build(flux(seed=14), **MXFP6, **ON)
    with caplog.at_level(logging.INFO):
        run(model)
    lines = [
        r.getMessage()
        for r in caplog.records
        if "fused Flux single-block MLP, calls in the first forward" in r.getMessage()
    ]
    assert len(lines) == 1, lines
    assert f"{SINGLE} ran Turbo's mlp_proj_fp6, 0 took the stock expression" in lines[0]
    assert len(proj_calls) == fused_single_mlp.call_count() == SINGLE
    caplog.clear()
    with caplog.at_level(logging.INFO):
        run(model)  # once per build, not per forward
    assert not [r for r in caplog.records if "calls in the first forward" in r.getMessage()]


def test_a_run_whose_calls_all_fall_back_says_so_in_the_first_forward_line(
    fresh_options, turbo_fake, monkeypatch, caplog
):
    """The build line only says what was bound; this line is what shows that no call reached the op."""
    proj_calls, _ = turbo_fake
    monkeypatch.setattr(
        fused_single_mlp, "taken", lambda hidden_states, dtype: False
    )  # a non-CUDA or non-BF16 run
    model = build(flux(seed=15), **MXFP6, **ON)
    with caplog.at_level(logging.INFO):
        run(model)
    lines = [r.getMessage() for r in caplog.records if "calls in the first forward" in r.getMessage()]
    assert len(lines) == 1 and f"0 ran Turbo's mlp_proj_fp6, {SINGLE} took the stock expression" in lines[0]
    assert proj_calls == []


def test_a_bound_block_clones_its_outputs_for_prepare_for_compile(fresh_options, turbo_fake):
    """A bound single block is a block with a fused forward for ``prepare_for_compile``: it sets the clone flag instead of
    swapping the class, and the forward returns fresh contiguous tensors."""
    model = build(flux(seed=9), **MXFP6, **ON)
    model.prepare_for_compile()
    for block in singles(model):
        assert (
            getattr(block, fused_ops.CLONE_FLAG) is True
            and type(block).__name__ == "FluxSingleTransformerBlock"
        )
    out, _ = run(model)
    assert out.shape[0] == 2


def test_it_composes_with_the_double_block_key(fresh_options, turbo_fake):
    proj_calls, _ = turbo_fake
    stock = build(flux(seed=10), **MXFP6)
    out_s, grads_s = run(stock)
    options.reset_for_tests()
    both = build(flux(seed=10), **MXFP6, **{FLUX: {"fused_mlp": True, "fused_single_mlp": True}})
    assert all(fused_mlp.is_bound(ff) for b in both.transformer_blocks for ff in (b.ff, b.ff_context))
    assert all(fused_single_mlp.is_bound(b) for b in singles(both))
    out_b, grads_b = run(both)
    assert len(proj_calls) == SINGLE
    torch.testing.assert_close(out_b, out_s, rtol=1e-5, atol=1e-6)
    for name, g in stock_named(both, grads_b).items():
        torch.testing.assert_close(g, grads_s[name], rtol=1e-4, atol=1e-6, msg=name)


# ---- per-call fallbacks ----------------------------------------------------------------------------------------


def test_what_the_op_does_not_take_goes_to_the_stock_expression(fresh_options, turbo_fake, monkeypatch):
    proj_calls, _ = turbo_fake
    model = build(flux(seed=6), **MXFP6, **ON)
    block = model.single_transformer_blocks[0]
    ops = sys.modules["primus_turbo.pytorch.ops"]
    x = torch.randn(2, 128, DIM)
    o = torch.randn(2, 128, DIM)
    gate = torch.randn(2, DIM)

    monkeypatch.setattr(fused_single_mlp, "taken", lambda hidden_states, dtype: False)  # non-CUDA or non-BF16
    stock = fused_single_mlp.single_mlp_out(block, ops, x, o, gate)
    assert proj_calls == []
    monkeypatch.setattr(fused_single_mlp, "taken", lambda hidden_states, dtype: True)
    assert torch.allclose(
        fused_single_mlp.single_mlp_out(block, ops, x, o, gate), stock, rtol=1e-5, atol=1e-5
    )
    assert len(proj_calls) == 1

    tiny = torch.randn(1, 1, DIM)  # fewer tokens than Float6Linear.min_tokens
    fused_single_mlp.single_mlp_out(block, ops, tiny, tiny, torch.randn(1, DIM))
    assert len(proj_calls) == 1

    for lin in (block.proj_mlp, block.proj_out_attn, block.proj_out_mlp):  # eval() with eval_precision: bf16
        lin.eval_bf16 = True
    block.eval()
    fused_single_mlp.single_mlp_out(block, ops, x, o, gate)
    assert len(proj_calls) == 1
    block.train()
    fused_single_mlp.single_mlp_out(block, ops, x, o, gate)
    assert len(proj_calls) == 2  # eval_bf16 only applies in eval mode


# ---- refusals at build -----------------------------------------------------------------------------------------


def test_turbo_without_mlp_proj_fp6_is_refused_naming_the_key_and_the_op(fresh_options, turbo_fake):
    del sys.modules["primus_turbo.pytorch.ops"].mlp_proj_fp6
    model = flux()
    with pytest.raises(ValueError, match=r"primus_diffusion_flux\.fused_single_mlp.*mlp_proj_fp6"):
        build(model, **MXFP6, **ON)
    assert not any(fused_single_mlp.is_bound(b) for b in singles(model))  # never half-applied


def test_primus_turbo_not_importable_is_refused(fresh_options, turbo_fake, monkeypatch):
    # the quantization hook's setup probe needs the ops, so the key's own check runs apart from the build
    model = build(flux(), **MXFP6)
    monkeypatch.setitem(sys.modules, "primus_turbo.pytorch.ops", None)
    with pytest.raises(ValueError, match=r"fused_single_mlp: Primus-Turbo is not importable"):
        fused_single_mlp.enable(model)
    assert not any(fused_single_mlp.is_bound(b) for b in singles(model))


@pytest.mark.parametrize("precision", [{}, {PREC: {"linear": "bf16"}}])
def test_precision_other_than_mxfp6_is_refused(fresh_options, turbo_fake, precision):
    model = flux()
    with pytest.raises(ValueError, match="not an MXFP6 linear.*primus_diffusion_precision.linear: mxfp6"):
        build(model, **precision, **ON)
    assert not any(fused_single_mlp.is_bound(b) for b in singles(model))


def test_a_block_in_another_mode_is_refused_for_all_blocks(fresh_options, turbo_fake):
    """``groups`` that put one block in another mode: the key is all single blocks or none, never a silent half."""
    model = build(flux(), **MXFP6)  # the swap, without the key
    model.single_transformer_blocks[1].proj_out.__class__ = torch.nn.Linear
    with pytest.raises(ValueError, match=r"single_transformer_blocks\[1\]\.proj_out is Linear, not an MXFP6"):
        fused_single_mlp.enable(model)
    assert not any(fused_single_mlp.is_bound(b) for b in singles(model))


def test_blocks_with_different_configs_are_refused_for_all_blocks(fresh_options, turbo_fake):
    model = build(flux(), **MXFP6)
    other = SimpleNamespace(name="other")
    block = model.single_transformer_blocks[1]
    block.proj_mlp.config = block.proj_out.config = (
        other  # consistent inside the block, another config than block 0
    )
    with pytest.raises(ValueError, match=r"single_transformer_blocks\[1\] has another MXFP6 config"):
        fused_single_mlp.enable(model)
    assert not any(fused_single_mlp.is_bound(b) for b in singles(model))


def test_lora_is_refused_by_the_hook_and_by_trainer_setup(fresh_options, turbo_fake):
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer
    from tests.unit_tests.backends.diffusion.diffusers.fixtures.trainer_args import (
        _trainer_args,
    )

    options.load({**ON, "primus_diffusion_lora": {"rank": 4}})
    with pytest.raises(ValueError, match="fused_single_mlp is not supported with LoRA"):
        fused_single_mlp.FusedSingleMlpBuildHook().apply(flux(), None)
    with pytest.raises(ValueError, match="fused_single_mlp is not supported with LoRA"):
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
    with pytest.raises(ValueError, match=r"primus_diffusion_flux\.fused_single_mlp is not supported with"):
        DiffusersTrainer._validate_run_options(_trainer_args(**{axis: 2}))


def _linear_block():
    """A diffusers single block as Flux builds it, its two MLP linears turned into ``Float6Linear``s sharing one config."""
    from diffusers.models.transformers.transformer_flux import (
        FluxSingleTransformerBlock,
    )

    block = FluxSingleTransformerBlock(DIM, 2, 128)
    config = SimpleNamespace(name="cfg")
    for lin in (block.proj_mlp, block.proj_out):
        lin.__class__, lin.config = turbo.Float6Linear, config
    return block


def test_check_block_accepts_what_flux_builds():
    fused_single_mlp.check_block("block", _linear_block())


def test_check_block_refusals():
    block = _linear_block()
    block.forward = lambda *a, **k: None
    with pytest.raises(ValueError, match="already has an instance forward"):
        fused_single_mlp.check_block("block", block)

    block = _linear_block()
    block.act_mlp = torch.nn.GELU()  # the exact (erf) GELU
    with pytest.raises(ValueError, match="act_mlp is not a tanh GELU"):
        fused_single_mlp.check_block("block", block)

    block = _linear_block()
    block.proj_out.weight.requires_grad_(False)
    with pytest.raises(ValueError, match="proj_out is frozen"):
        fused_single_mlp.check_block("block", block)

    block = _linear_block()
    block.proj_mlp.register_forward_hook(lambda m, i, o: o)
    with pytest.raises(ValueError, match="proj_mlp has a forward hook"):
        fused_single_mlp.check_block("block", block)

    block = _linear_block()
    block.act_mlp.register_forward_hook(lambda m, i, o: o)
    with pytest.raises(ValueError, match="act_mlp has a forward hook"):
        fused_single_mlp.check_block("block", block)

    block = _linear_block()
    block.proj_out.config = SimpleNamespace(name="other")
    with pytest.raises(ValueError, match="different MXFP6 configs"):
        fused_single_mlp.check_block("block", block)

    block = _linear_block()
    weight = block.proj_mlp.weight
    weight.full_tensor = lambda: weight  # what a DTensor has
    with pytest.raises(ValueError, match="DTensor"):
        fused_single_mlp.check_block("block", block)

    block = _linear_block()
    block.proj_out = turbo.Float6Linear(DIM, DIM)  # does not contract over [attention | MLP]
    block.proj_out.config = block.proj_mlp.config
    with pytest.raises(ValueError, match="proj_out must contract over"):
        fused_single_mlp.check_block("block", block)


@pytest.mark.parametrize("linear", ["proj_mlp", "proj_out"])
def test_a_forward_override_set_at_build_is_refused(linear):
    """An ``fprop_override`` already set when the block is built is not followed by the fused forward (the A6W4 -> FP8 switch that
    flips later is, per call): refused, on either linear."""
    block = _linear_block()
    getattr(block, linear).fprop_override = "fp8"
    with pytest.raises(ValueError, match=rf"{linear} already holds a forward override"):
        fused_single_mlp.check_block("block", block)


def test_a_model_without_single_blocks_is_refused():
    with pytest.raises(ValueError, match="has no single_transformer_blocks"):
        fused_single_mlp.enable(torch.nn.Linear(2, 2))
    with pytest.raises(ValueError, match="has no single block to fuse"):
        fused_single_mlp.enable(SimpleNamespace(single_transformer_blocks=[]))


def test_another_diffusers_forward_is_refused(fresh_options, turbo_fake, monkeypatch):
    monkeypatch.setattr(fused_single_mlp.fwd, "SINGLE_FORWARD_DIGEST", "0" * 64)
    with pytest.raises(ValueError, match="FluxSingleTransformerBlock.forward; it differs"):
        build(flux(), **MXFP6, **ON)


# ---- proj_out as two parameters (the split) ---------------------------------------------------------------------


def stock_and_split(seed):
    """``(stock, split)``: the plain diffusers-layout model and the built model with the key on, the same initial weights
    (init runs before the hooks)."""
    plain = flux(seed=seed)
    options.reset_for_tests()
    return plain, build(flux(seed=seed), **MXFP6, **ON)


def single_proj_out_names(model):
    return [n for n, _ in model.named_parameters() if "single_transformer_blocks" in n and "proj_out" in n]


def test_proj_out_is_two_float6_linears_that_are_bitwise_copies_of_its_columns(fresh_options, turbo_fake):
    plain, model = stock_and_split(seed=11)
    assert model._primus_split_proj_out is True and not hasattr(plain, "_primus_split_proj_out")
    for b, p in zip(singles(model), singles(plain)):
        attn, mlp = b.proj_out_attn, b.proj_out_mlp
        assert split_proj_out.is_split(b) and not split_proj_out.is_split(p)
        assert (attn.in_features, attn.out_features) == (DIM, DIM)
        assert (mlp.in_features, mlp.out_features) == (MLP, DIM)
        assert torch.equal(attn.weight, p.proj_out.weight[:, :DIM])
        assert torch.equal(mlp.weight, p.proj_out.weight[:, DIM:])
        assert torch.equal(attn.bias, p.proj_out.bias) and mlp.bias is None  # the bias is added once
        assert attn.weight.is_contiguous() and mlp.weight.is_contiguous()  # what the op's packers read
        assert attn.weight.requires_grad and mlp.weight.requires_grad and attn.bias.requires_grad
        assert attn.weight.untyped_storage().data_ptr() != mlp.weight.untyped_storage().data_ptr()
        assert type(attn) is type(mlp) is turbo.Float6Linear
        for half in (attn, mlp):  # what the swap set on proj_out travels to both halves
            assert half.config is b.proj_mlp.config and half.min_tokens == b.proj_mlp.min_tokens
            assert half.training == b.training and half.eval_bf16 == b.proj_mlp.eval_bf16
    # proj_out's slot holds the two (so "same place, one more tensor"); the final layer's proj_out is not a block's
    want = []
    for name, _ in plain.named_parameters():
        if "single_transformer_blocks" in name and ".proj_out." in name:
            prefix, tail = name.split(".proj_out.")
            if tail == "weight":
                want += [
                    f"{prefix}.{half}"
                    for half in ("proj_out_attn.weight", "proj_out_attn.bias", "proj_out_mlp.weight")
                ]
        else:
            want.append(name)
    assert [n for n, _ in model.named_parameters()] == want
    assert "proj_out.weight" in dict(model.named_parameters())
    assert sum(t.numel() for t in model.parameters()) == sum(t.numel() for t in plain.parameters())


def test_the_weights_export_under_the_stock_names_bit_for_bit(fresh_options, turbo_fake):
    plain, model = stock_and_split(seed=12)
    got = dict(export_tensors(model))
    want = plain.state_dict()
    assert set(got) == set(want) and not any("proj_out_attn" in k or "proj_out_mlp" in k for k in got)
    assert all(torch.equal(got[k], want[k]) for k in want)
    for k in single_proj_out_names(plain):
        halves = [
            h
            for h in (
                model.single_transformer_blocks[0].proj_out_attn,
                model.single_transformer_blocks[0].proj_out_mlp,
            )
        ]
        t = got[k]
        assert t.untyped_storage().nbytes() == t.nbytes and t.storage_offset() == 0  # its own storage
        assert all(t.untyped_storage().data_ptr() != h.weight.untyped_storage().data_ptr() for h in halves)
    # after training moves the halves, the export is still the columns side by side (no stale copy)
    with torch.no_grad():
        for b in singles(model):
            b.proj_out_attn.weight.add_(1.0)
            b.proj_out_mlp.weight.mul_(2.0)
            b.proj_out_attn.bias.sub_(3.0)
    moved = dict(export_tensors(model))
    for i, b in enumerate(singles(model)):
        stock = f"single_transformer_blocks.{i}.proj_out"
        assert torch.equal(
            moved[f"{stock}.weight"], torch.cat([b.proj_out_attn.weight, b.proj_out_mlp.weight], dim=1)
        )
        assert torch.equal(moved[f"{stock}.bias"], b.proj_out_attn.bias)


def test_a_stock_checkpoint_loads_and_splits_again_bit_for_bit(fresh_options, turbo_fake):
    """stock -> split -> export -> stock model -> split: the weights come back identical (the round trip is lossless)."""
    plain, model = stock_and_split(seed=13)
    again = flux(seed=99)  # other weights
    again.load_state_dict(dict(export_tensors(model)))
    options.reset_for_tests()
    resplit = build(again, **MXFP6, **ON)
    for a, b in zip(model.state_dict().items(), resplit.state_dict().items()):
        assert a[0] == b[0] and torch.equal(a[1], b[1]), a[0]


def test_export_and_stock_state_dict_see_through_activation_checkpoint_wrappers(fresh_options, turbo_fake):
    """The activation-checkpoint wrapper is applied after the build and forwards unknown attributes to the block: the
    merge table must not be asked of the wrapper."""
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        checkpoint_wrapper,
    )

    plain, model = stock_and_split(seed=14)
    before = model.export_merges()
    for i, b in enumerate(list(model.single_transformer_blocks)):
        model.single_transformer_blocks[i] = checkpoint_wrapper(b)
    assert model.export_merges() == before and len(before) == 2 * SINGLE  # a weight and a bias per block
    got = dict(export_tensors(model))
    want = plain.state_dict()
    assert set(got) == set(want) and all(torch.equal(got[k], want[k]) for k in want)
    stock = model.stock_state_dict(model.state_dict())
    assert set(stock) == set(want) and all(torch.equal(stock[k], want[k]) for k in want)


def test_stock_state_dict_consumes_the_state_and_refuses_a_missing_half(fresh_options, turbo_fake):
    plain, model = stock_and_split(seed=15)
    state = model.state_dict()
    stock = model.stock_state_dict(state)
    assert state == {} and set(stock) == set(plain.state_dict())
    broken = model.state_dict()
    del broken["single_transformer_blocks.1.proj_out_mlp.weight"]
    with pytest.raises(
        ValueError, match=r"cannot write the stock names of .*proj_out\.weight.*a split part is missing"
    ):
        model.stock_state_dict(broken)
    with pytest.raises(ValueError, match="a part of each is not in the model's state"):
        part = model.single_transformer_blocks[1]
        del part.proj_out_mlp.weight  # nothing to gather for one half
        list(export_tensors(model))


def test_save_pretrained_writes_the_stock_names_and_loads_in_stock_diffusers(
    fresh_options, turbo_fake, tmp_path
):
    plain, model = stock_and_split(seed=16)
    model.save_pretrained(tmp_path)
    assert (tmp_path / "primus_flux.json").exists()
    stock = FluxTransformer2DModel.from_pretrained(tmp_path)
    want = plain.state_dict()
    got = stock.state_dict()
    assert set(got) == set(want) and not any("proj_out_attn" in k or "proj_out_mlp" in k for k in got)
    assert all(torch.equal(got[k], want[k]) for k in want)
    assert split_proj_out.is_split(model.single_transformer_blocks[0])  # the model itself stays split


def test_the_resume_guard_refuses_a_checkpoint_of_the_other_setting(fresh_options, turbo_fake):
    plain, model = stock_and_split(seed=17)
    assert "flux_split_proj_out" not in plain.runtime_state()  # unsplit checkpoints stay byte-identical
    assert model.runtime_state() == {"flux_split_proj_out": True}
    model.check_resume_state(model.runtime_state())
    plain.check_resume_state(plain.runtime_state())
    plain.check_resume_state(None)  # a checkpoint that predates the record is an unsplit one
    with pytest.raises(
        ValueError,
        match=r"checkpoint holds each single block's proj_out split into proj_out_attn and proj_out_mlp, this run has it whole",
    ):
        plain.check_resume_state(model.runtime_state())
    with pytest.raises(
        ValueError, match=r"checkpoint holds each single block's proj_out whole, this run has it split"
    ):
        model.check_resume_state({})
    with pytest.raises(
        ValueError, match=r"checkpoint holds each single block's proj_out whole, this run has it split"
    ):
        model.check_resume_state(None)


def test_flops_and_the_precision_census_do_not_change(fresh_options, turbo_fake, monkeypatch):
    plain = build(flux(seed=18), **MXFP6)
    options.reset_for_tests()
    messages = []
    monkeypatch.setattr(fused_single_mlp, "log", messages.append)
    model = build(flux(seed=18), **MXFP6, **ON)
    latents, _, cond = batch()
    assert model.flops_per_sample(latents, cond) == plain.flops_per_sample(latents, cond)
    live = lambda m: sum(1 for x in m.modules() if type(x) is turbo.Float6Linear)  # noqa: E731
    assert live(model) == live(plain) + SINGLE  # one more MXFP6 linear per single block, as the log line says
    assert f"{SINGLE} more MXFP6 linears" in messages[0]


def test_deepcopy_keeps_the_split_and_the_bound_forward(fresh_options, turbo_fake):
    proj_calls, _ = turbo_fake
    _, model = stock_and_split(seed=19)
    clone = copy.deepcopy(model)
    assert clone.export_merges() == model.export_merges()
    assert all(split_proj_out.is_split(b) and fused_single_mlp.is_bound(b) for b in singles(clone))
    latents, t, cond = batch()
    with torch.no_grad():
        torch.testing.assert_close(clone.predict(latents, t, cond), model.predict(latents, t, cond))
    for b, c in zip(
        singles(model), singles(clone)
    ):  # the copy's own parameters, bound to the copy's own blocks
        assert b.proj_out_attn.weight.data_ptr() != c.proj_out_attn.weight.data_ptr()
        assert c.forward.__self__ is c


def test_it_composes_with_fused_qkv_and_the_exports_carry_both_conversions(fresh_options, turbo_fake):
    plain = flux(seed=20)
    options.reset_for_tests()
    model = flux(seed=20)
    model.fuse_qkv_for_training()  # the order of the build: 150 (qkv) before 200 (swap) before 215 (this key)
    options.reset_for_tests()
    build(model, **MXFP6, **ON)
    assert model.export_splits() and model.export_merges()
    got = dict(export_tensors(model))
    want = plain.state_dict()
    assert set(got) == set(want)
    assert all(torch.equal(got[k], want[k]) for k in want)
    stock = model.stock_state_dict(model.state_dict())
    assert set(stock) == set(want) and all(torch.equal(stock[k], want[k]) for k in want)


def test_blocks_whose_widths_are_not_aligned_are_refused_and_nothing_is_split(fresh_options, turbo_fake):
    """A proj_out half whose width is not a multiple of 256 could not be a GEMM of the op: refused at build, and no block
    is left half-split (the checks run for all blocks before the first split)."""
    model = build(flux(seed=21), **MXFP6)
    block = model.single_transformer_blocks[1]
    block.proj_mlp = turbo.Float6Linear(DIM, MLP + 32)
    block.proj_mlp.config = block.proj_out.config
    block.proj_out = turbo.Float6Linear(DIM + MLP + 32, DIM)
    block.proj_out.config = block.proj_mlp.config
    with pytest.raises(
        ValueError,
        match=r"single_transformer_blocks\[1\]\.proj_out is split into one GEMM over the MLP activation",
    ):
        fused_single_mlp.enable(model)
    assert not any(split_proj_out.is_split(b) or fused_single_mlp.is_bound(b) for b in singles(model))
    assert not hasattr(model, "_primus_split_proj_out") and model.export_merges() is None
    assert all(hasattr(b, "proj_out") for b in singles(model))


def test_a_refused_request_leaves_the_stock_layout(fresh_options, turbo_fake):
    model = flux(seed=22)
    with pytest.raises(ValueError, match="not an MXFP6 linear"):
        build(model, **ON)  # precision is bf16
    assert all(hasattr(b, "proj_out") and not split_proj_out.is_split(b) for b in singles(model))
    assert model.export_merges() is None and model.runtime_state() == {}


def test_engine_save_pretrained_and_resume_guard(fresh_options, turbo_fake, tmp_path):
    """Engine level (as ``fused_qkv``'s): the files carry the stock names, a resume of a checkpoint written with the key
    needs the key, and one written without it refuses it."""
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )
    from primus.backends.diffusion.diffusers.protocols import ExtensionPoints
    from primus.backends.diffusion.diffusers.trainer import CallableSource, TrainerLoop

    def data(i):
        latents, _, cond = batch(seed=i % 4)
        return {"latents": latents, "conditioning": cond}

    def make(split):
        options.reset_for_tests()
        model = build(flux(seed=23), **MXFP6, **(ON if split else {}))
        eng = DiffusersEngine(model, EngineConfig(lr=3e-3), extension_points=ExtensionPoints())
        eng.initialize()
        return eng

    def loop(eng, steps, out=None, save_steps=0, resume=True):
        runner = TrainerLoop(
            eng, FlowMatchingObjective(), CallableSource(data), steps=steps, save_steps=save_steps,
            output_dir=out, seed=7,
        )  # fmt: skip
        return runner.run(resume=resume)

    eng = make(True)
    loop(eng, 2)
    eng.save_pretrained(str(tmp_path / "hf"))
    stock = FluxTransformer2DModel.from_pretrained(tmp_path / "hf")
    live = eng.module.stock_state_dict(eng.module.state_dict())
    assert set(stock.state_dict()) == set(live) and not any("proj_out_attn" in k for k in live)
    assert all(torch.equal(stock.state_dict()[k], v) for k, v in live.items())
    out = str(tmp_path / "ckpt")
    full = loop(make(True), 4)
    loop(make(True), 2, out=out, save_steps=2, resume=False)
    tail = loop(make(True), 4, out=out, resume=True)
    assert [m["loss"] for m in tail] == [m["loss"] for m in full[2:]]
    with pytest.raises(
        ValueError,
        match="checkpoint holds each single block's proj_out split into proj_out_attn and proj_out_mlp, this run has it whole",
    ):
        loop(make(False), 4, out=out, resume=True)
    out2 = str(tmp_path / "ckpt_unsplit")
    loop(make(False), 2, out=out2, save_steps=2, resume=False)
    with pytest.raises(
        ValueError, match="checkpoint holds each single block's proj_out whole, this run has it split"
    ):
        loop(make(True), 4, out=out2, resume=True)


# ---- fused_single_act_pack: the attention output is packed with the activation's pack --------------------------


def test_act_pack_option_is_declared_default_off(fresh_options):
    models.load_all(strict=True)
    components.load_all()
    assert fused_single_mlp.pack_option() is False
    options.load({FLUX: {"fused_single_act_pack": True}})
    assert fused_single_mlp.pack_option() is True
    options.validate()  # declared: no "unknown option" failure


#: image tokens (b = 2, 6 text tokens) whose padded token count is 1, 3, 4, 5 and 6 tiles of 256 rows
TILES_1, TILES_3, TILES_4, TILES_5, TILES_6 = 16, 324, 400, 576, 676


def test_the_op_gets_merged_act_pack_only_with_the_key(fresh_options, turbo_fake):
    proj_calls, _ = turbo_fake
    plain = build(flux(seed=5), **MXFP6, **ON)
    out_plain, grads_plain = run(plain, img=TILES_4)
    assert len(proj_calls) == SINGLE and not any(call["merged_act_pack"] for call in proj_calls)

    options.reset_for_tests()
    proj_calls.clear()
    merged = build(flux(seed=5), **MXFP6, **ON_PACK)
    out_merged, grads_merged = run(merged, img=TILES_4)
    assert len(proj_calls) == SINGLE and all(call["merged_act_pack"] is True for call in proj_calls)
    assert all(fused_single_mlp.is_bound(b) for b in singles(merged))
    # the wiring changes nothing else: operands, outputs and gradients are the unmerged run's
    torch.testing.assert_close(out_merged, out_plain, rtol=0, atol=0)
    assert grads_merged.keys() == grads_plain.keys()
    for name, g in grads_merged.items():
        torch.testing.assert_close(g, grads_plain[name], rtol=0, atol=0, msg=name)


@pytest.mark.parametrize(
    "img, tiles, takes",
    [
        (TILES_1, 1, False),  # fewer than four tiles
        (TILES_3, 3, False),
        (TILES_4, 4, True),
        (TILES_5, 5, False),  # an odd number of tiles
        (TILES_6, 6, True),
    ],
)
def test_merged_act_pack_is_passed_only_when_the_padded_token_count_qualifies(
    fresh_options, turbo_fake, img, tiles, takes
):
    """Turbo's merged pack raises unless the padded token count is an even number (at least four) of 256-row tiles; the
    unmerged packs write the same bytes, so any other count keeps them: the argument is not passed, nothing raises, and the
    output and every gradient are the run without the key."""
    proj_calls, _ = turbo_fake
    assert fused_single_mlp.merged_pack_takes(tiles * 256) is takes
    ref_out, ref_grads = run(build(flux(seed=7), **MXFP6, **ON), img=img)
    assert proj_calls[0]["x"][0] == tiles * 256  # the rows the op got: B x (text + image tokens), padded
    options.reset_for_tests()
    proj_calls.clear()
    out, grads = run(build(flux(seed=7), **MXFP6, **ON_PACK), img=img)
    assert len(proj_calls) == SINGLE and all(call["merged_act_pack"] is takes for call in proj_calls)
    torch.testing.assert_close(out, ref_out, rtol=0, atol=0)
    for name, g in grads.items():
        torch.testing.assert_close(g, ref_grads[name], rtol=0, atol=0, msg=name)


@pytest.mark.parametrize(
    "rows, takes", [(0, False), (255, False), (512, False), (1024, True), (1280, False), (1536, True)]
)
def test_merged_pack_takes_is_the_even_tiles_of_at_least_four_rule(rows, takes):
    assert fused_single_mlp.merged_pack_takes(rows) is takes


def test_the_argument_is_not_passed_without_the_key(fresh_options, turbo_fake):
    """A Turbo without ``merged_act_pack`` keeps serving every run that does not ask for it."""
    proj_calls, _ = turbo_fake
    ops = sys.modules["primus_turbo.pytorch.ops"]
    fake = ops.mlp_proj_fp6

    def old_turbo(x, w1, b1, o, w_o, w_2, b_out=None, config=None):
        return fake(x, w1, b1, o, w_o, w_2, b_out, config)

    ops.mlp_proj_fp6 = old_turbo
    run(build(flux(seed=6), **MXFP6, **ON))
    assert len(proj_calls) == SINGLE


def test_the_pack_key_alone_is_refused_not_ignored(fresh_options, turbo_fake):
    model = flux()
    options.load({FLUX: {"fused_single_act_pack": True}, **MXFP6})
    hook = fused_single_mlp.FusedSingleMlpBuildHook()
    assert hook.applies(model, None) is True  # so that apply can say why
    with pytest.raises(
        ValueError, match=r"fused_single_act_pack needs primus_diffusion_flux\.fused_single_mlp"
    ):
        hook.apply(model, None)


def test_a_turbo_without_merged_act_pack_is_refused_for_the_key(fresh_options, turbo_fake):
    ops = sys.modules["primus_turbo.pytorch.ops"]
    fake = ops.mlp_proj_fp6
    ops.mlp_proj_fp6 = lambda x, w1, b1, o, w_o, w_2, b_out=None, config=None: fake(
        x, w1, b1, o, w_o, w_2, b_out, config
    )
    model = flux()
    with pytest.raises(
        ValueError, match=r"fused_single_act_pack: this Primus-Turbo's mlp_proj_fp6 has no merged_act_pack"
    ):
        build(model, **MXFP6, **ON_PACK)
    assert not any(fused_single_mlp.is_bound(b) for b in singles(model))


@pytest.mark.parametrize(
    "precision, match",
    [
        (
            {"linear": "mxfp6", "mxfp6_backward": "mxfp6", "mxfp6_backend": "flydsl_hybrid"},
            "mxfp6_backward: mxfp4",
        ),
        ({"linear": "mxfp6", "mxfp6_backward": "mxfp4"}, "mxfp6_backend: flydsl_hybrid"),
        (
            {"linear": "mxfp6", "mxfp6_backward": "mxfp4", "mxfp6_backend": "flydsl"},
            "mxfp6_backend: flydsl_hybrid",
        ),
    ],
)
def test_the_pack_key_needs_the_layouts_the_merged_kernel_writes(fresh_options, turbo_fake, precision, match):
    model = flux()
    with pytest.raises(ValueError, match=match):
        build(model, **{PREC: precision}, **ON_PACK)
    assert not any(fused_single_mlp.is_bound(b) for b in singles(model))
