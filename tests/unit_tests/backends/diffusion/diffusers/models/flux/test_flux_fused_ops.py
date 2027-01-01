###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Turbo fused FLUX ops on the diffusers-path Flux model (``primus_diffusion_flux.fused_gelu`` / ``fused_adaln`` /
``fused_adaln_dual``), CPU, tiny model, with a fake Primus-Turbo.

The fake ops are plain torch (no kernel), written from the documented semantics of the Turbo ops. What these tests
defend is the wiring: which blocks are switched, that the switched block calls the op with the right operands (the
outputs and every gradient match the stock diffusers block), that what the op does not take falls back to diffusers'
forward, and that a request Primus cannot honour raises at model build. The real ops are not exercised here; on CPU the
per-call device guard (CUDA) is lifted by a test fixture so the fake op runs."""

import collections
import contextlib
import copy
import sys
import types

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("diffusers")

import torch.nn.functional as F  # noqa: E402
from diffusers.models.attention import FeedForward  # noqa: E402
from diffusers.models.transformers.transformer_flux import (  # noqa: E402
    FluxSingleTransformerBlock,
    FluxTransformerBlock,
)

from primus.backends.diffusion.diffusers import models, options  # noqa: E402
from primus.backends.diffusion.diffusers.models.flux import (  # noqa: E402
    fused_forwards,
    fused_ops,
)
from primus.backends.diffusion.diffusers.models.flux.model import (  # noqa: E402
    PrimusFluxTransformer,
    _ContiguousOutputSingleBlock,
)
from primus.backends.diffusion.diffusers.protocols import extension_points  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)

FLUX = "primus_diffusion_flux"
CFG = {**tm.FLUX_CONFIG, "num_layers": 2, "num_single_layers": 2}
ALL = {"fused_gelu": True, "fused_adaln": True, "fused_adaln_dual": True}


def flux(seed=0):
    torch.manual_seed(seed)
    return PrimusFluxTransformer(**CFG)


# ---- a fake Primus-Turbo -----------------------------------------------------------------------


def fake_turbo(
    monkeypatch, ops=("linear_gelu", "adaln_modulate", "gated_residual_adaln"), gfx950=True, strict=False
):
    """``primus_turbo`` stand-ins in ``sys.modules`` with plain-torch ops; returns the call counter. ``strict`` makes
    each op enforce Turbo's operand contract (every tensor BF16, as ``linear_gelu_shape_error`` and the adaLN ops'
    predicates do on Turbo main; the CUDA part cannot be checked on CPU), so an FP32 operand raises as it would there.
    """
    calls = collections.Counter()

    def count(name):  # a Counter update is not traced: the fake ops also run inside compiled blocks
        if not torch.compiler.is_compiling():
            calls[name] += 1

    def need_bf16(op, **tensors):
        if strict:
            for name, t in tensors.items():
                if t.dtype != torch.bfloat16:
                    raise ValueError(
                        f"{op}: unsupported input ({name} must be a BF16 CUDA tensor, got {t.dtype})"
                    )

    names = (
        "primus_turbo",
        "primus_turbo.pytorch",
        "primus_turbo.pytorch.ops",
        "primus_turbo.pytorch.core",
        "primus_turbo.pytorch.core.utils",
    )
    modules = {n: types.ModuleType(n) for n in names}
    for n in [m for m in sys.modules if m == "primus_turbo" or m.startswith("primus_turbo.")]:
        monkeypatch.delitem(sys.modules, n)  # hide a real Turbo another test imported: only the fake is seen
    for n, m in modules.items():
        parent, _, child = n.rpartition(".")
        if parent:
            setattr(modules[parent], child, m)
        monkeypatch.setitem(sys.modules, n, m)

    def linear_gelu(x, w, b, prefix=None):
        need_bf16("linear_gelu", x=x, weight=w, bias=b, **({} if prefix is None else {"prefix": prefix}))
        count("linear_gelu")
        y = F.gelu(F.linear(x, w, b), approximate="tanh")
        return y if prefix is None else torch.cat([prefix, y], dim=-1)

    def adaln_modulate(x_txt, x_img, scale, shift, eps):
        need_bf16("adaln_modulate", x_txt=x_txt, x_img=x_img, scale=scale, shift=shift)
        count("adaln_modulate")
        cat = torch.cat([x_txt, x_img], dim=1)
        y = F.layer_norm(cat, cat.shape[-1:], eps=eps) * (1 + scale[:, None]) + shift[:, None]
        return x_txt.clone(), x_img.clone(), y

    def gated_residual_adaln(x_i, a_i, g_i, s_i, h_i, x_t, a_t, g_t, s_t, h_t, eps):
        need_bf16(
            "gated_residual_adaln",
            **dict(zip(("x_i", "a_i", "g_i", "s_i", "h_i", "x_t", "a_t", "g_t", "s_t", "h_t"),
                       (x_i, a_i, g_i, s_i, h_i, x_t, a_t, g_t, s_t, h_t))),
        )  # fmt: skip
        count("gated_residual_adaln")
        outs = []
        for x, a, g, s, h in ((x_i, a_i, g_i, s_i, h_i), (x_t, a_t, g_t, s_t, h_t)):
            x1 = x + g[:, None] * a
            outs += [x1, F.layer_norm(x1, x1.shape[-1:], eps=eps) * (1 + s[:, None]) + h[:, None]]
        return outs[0], outs[1], outs[2], outs[3]

    table = {
        "linear_gelu": linear_gelu,
        "adaln_modulate": adaln_modulate,
        "gated_residual_adaln": gated_residual_adaln,
    }
    for n in ops:
        setattr(modules["primus_turbo.pytorch.ops"], n, table[n])
    modules["primus_turbo.pytorch.core.utils"].is_gfx950 = lambda: gfx950
    return calls


@pytest.fixture
def cpu_calls(monkeypatch):
    """The device test of the per-call guard (``_is_cuda``) lifted, and the operand rule's BF16 test (``_bf16_cuda``), so
    that the fake op runs on CPU in FP32 without autocast; everything else of the guard stays (the autocast operand rule
    runs for real in the tests below, with ``strict_calls``)."""
    monkeypatch.setattr(fused_forwards, "_is_cuda", lambda x: True)
    monkeypatch.setattr(fused_forwards, "_bf16_cuda", lambda x: True)
    return fake_turbo(monkeypatch)


@pytest.fixture
def load(fresh_options):
    def setter(**sections):
        options.load(sections)

    return setter


def run(model, seed=0):
    latents, t, cond = tm.flux_batch(seed=seed)
    out = model.predict(latents, t, cond)
    out.pow(2).mean().backward()
    return out, {n: p.grad.clone() for n, p in model.named_parameters()}


def assert_matches(got, want, rtol=1e-4, atol=1e-6):
    (out_g, grads_g), (out_w, grads_w) = got, want
    torch.testing.assert_close(out_g, out_w, rtol=rtol, atol=atol)
    assert set(grads_g) == set(grads_w)
    for k in grads_w:
        torch.testing.assert_close(grads_g[k], grads_w[k], rtol=rtol, atol=1e-5, msg=k)


# ---- options, hook, registration -----------------------------------------------------------------


def test_keys_declared_off_by_default_and_hook_registered(fresh_options, load):
    options.load({})
    assert fused_ops.requested() == {"gelu": False, "adaln": False, "adaln_dual": False}
    assert fused_ops.any_requested() is False
    options.load({FLUX: ALL})
    options.validate()
    assert fused_ops.requested() == {"gelu": True, "adaln": True, "adaln_dual": True}
    models.load_all(strict=True)
    hook = next(h for h in extension_points.model_build_hooks if h.name == "flux_fused_ops")
    from primus.backends.diffusion.diffusers.distributed.projection_fusion import (
        PROJECTION_FUSION_HOOK_ORDER,
    )
    from primus.backends.diffusion.diffusers.quantization.hook import (
        QUANTIZATION_HOOK_ORDER,
    )

    assert hook.order == fused_ops.FUSED_OPS_HOOK_ORDER == 160
    assert PROJECTION_FUSION_HOOK_ORDER < hook.order < QUANTIZATION_HOOK_ORDER
    load()
    assert hook.applies(flux(), None) is False


def test_off_leaves_blocks_and_classes_stock(load):
    load()
    model = flux()
    assert not any(fused_ops.is_bound(b) for b in fused_ops_blocks(model))
    assert "forward" not in vars(model.single_transformer_blocks[0])


def fused_ops_blocks(model):
    return list(model.transformer_blocks) + list(model.single_transformer_blocks)


# ---- the module swap, selected with a fake Turbo ---------------------------------------------------


def test_swap_binds_instances_only(cpu_calls):
    stock_ff, stock_single, stock_dual = (
        FeedForward.forward,
        FluxSingleTransformerBlock.forward,
        FluxTransformerBlock.forward,
    )
    model = flux()
    counts = model.use_fused_ops(gelu=True, adaln=True, adaln_dual=True)
    assert counts == {"feed_forward": 4, "single_block": 2, "dual_block": 2}
    assert all(fused_ops.is_bound(b) for b in fused_ops_blocks(model))
    assert all("forward" in vars(b.ff) and "forward" in vars(b.ff_context) for b in model.transformer_blocks)
    # diffusers' classes are untouched, so another model in the process keeps stock code
    assert (FeedForward.forward, FluxSingleTransformerBlock.forward, FluxTransformerBlock.forward) == (
        stock_ff, stock_single, stock_dual,
    )  # fmt: skip
    other = flux()
    assert not any(fused_ops.is_bound(b) for b in fused_ops_blocks(other))


@pytest.mark.parametrize(
    "keys,expect",
    [
        ({"gelu": True}, {"feed_forward": 4, "single_block": 2}),
        ({"gelu": True, "adaln": True}, {"feed_forward": 4, "single_block": 2}),
        ({"adaln_dual": True}, {"dual_block": 2}),
    ],
)
def test_each_key_selects_its_modules(cpu_calls, keys, expect):
    model = flux()
    assert model.use_fused_ops(**keys) == expect
    bound_single = [fused_ops.is_bound(b) for b in model.single_transformer_blocks]
    assert all(bound_single) == ("single_block" in expect)
    assert all("forward" in vars(b) for b in model.transformer_blocks) == ("dual_block" in expect)


@pytest.mark.parametrize(
    "keys,expected_calls",
    [
        ({"gelu": True}, {"linear_gelu": 4 + 2}),  # 2 dual blocks x (ff, ff_context) + 2 single blocks
        ({"gelu": True, "adaln": True}, {"linear_gelu": 6, "adaln_modulate": 2}),
        ({"adaln_dual": True}, {"gated_residual_adaln": 2}),
        (
            {"gelu": True, "adaln": True, "adaln_dual": True},
            {"linear_gelu": 6, "adaln_modulate": 2, "gated_residual_adaln": 2},
        ),
    ],
)
def test_outputs_and_gradients_match_stock_and_ops_ran(cpu_calls, keys, expected_calls):
    want = run(flux(seed=1))
    model = flux(seed=1)
    model.use_fused_ops(**keys)
    cpu_calls.clear()
    got = run(model)
    assert dict(cpu_calls) == expected_calls  # a guard that always declined would pass the numerics below
    assert_matches(got, want)


def test_unmatched_calls_fall_back_to_diffusers_forward(monkeypatch):
    """With the real per-call guard (CUDA only: the dtypes are ``op_operands``' business) on CPU, every call falls back: the
    op never runs, results are stock."""
    calls = fake_turbo(monkeypatch)
    want = run(flux(seed=2))
    model = flux(seed=2)
    model.use_fused_ops(gelu=True, adaln=True, adaln_dual=True)
    calls.clear()
    got = run(model)
    assert calls["linear_gelu"] == 0 and calls["adaln_modulate"] == 0
    assert calls["gated_residual_adaln"] == 0  # the dual path has its own per-call CUDA guard
    assert_matches(got, want)


def test_all_ops_compose_with_fused_qkv(cpu_calls):
    want = run(flux(seed=3))
    model = flux(seed=3)
    model.fuse_qkv_for_training()
    model.use_fused_ops(gelu=True, adaln=True, adaln_dual=True)
    got = run(model)
    want_g = want[1]
    split = model.export_splits()
    got_g = {}
    for name, p in model.named_parameters():
        if name in split:
            from primus.backends.diffusion.diffusers.models.flux import fused_qkv

            got_g.update(dict(fused_qkv.split_rows(p.grad, split[name])))
        else:
            got_g[name] = p.grad.clone()
    assert_matches((got[0], got_g), (want[0], want_g))


def test_deepcopy_rebinds_to_the_copy(cpu_calls):
    model = flux(seed=4)
    model.use_fused_ops(gelu=True, adaln=True, adaln_dual=True)
    clone = copy.deepcopy(model)
    with torch.no_grad():
        clone.single_transformer_blocks[0].proj_mlp.weight.add_(1.0)
    assert clone.single_transformer_blocks[0].forward.__self__ is clone.single_transformer_blocks[0]
    latents, t, cond = tm.flux_batch()
    assert not torch.equal(clone.predict(latents, t, cond), model.predict(latents, t, cond))


def test_prepare_for_compile_keeps_fresh_outputs_on_fused_single_blocks(cpu_calls):
    model = flux(seed=5)
    model.use_fused_ops(gelu=True, adaln=True)
    model.prepare_for_compile()
    for block in model.single_transformer_blocks:
        assert (
            type(block) is FluxSingleTransformerBlock
        )  # not class-swapped: the fused forward replaces the class's
        assert getattr(block, fused_ops.CLONE_FLAG) is True
    # an unfused model still takes the class swap
    plain = flux()
    plain.prepare_for_compile()
    assert all(isinstance(b, _ContiguousOutputSingleBlock) for b in plain.single_transformer_blocks)
    # outputs of the fused single block are fresh contiguous tensors
    block = model.single_transformer_blocks[0]
    txt, img = torch.randn(2, 6, 32), torch.randn(2, 16, 32)
    temb = torch.randn(2, 32)
    with torch.no_grad():
        out_txt, out_img = block(hidden_states=img, encoder_hidden_states=txt, temb=temb)
    assert (
        out_txt.is_contiguous()
        and out_img.is_contiguous()
        and out_txt._base is None
        and out_img._base is None
    )


# ---- refusals --------------------------------------------------------------------------------------


def test_turbo_without_an_op_is_refused(monkeypatch):
    for missing, keys in (
        ("linear_gelu", {"gelu": True}),
        ("adaln_modulate", {"gelu": True, "adaln": True}),
        ("gated_residual_adaln", {"adaln_dual": True}),
    ):
        fake_turbo(
            monkeypatch,
            ops=tuple(o for o in ("linear_gelu", "adaln_modulate", "gated_residual_adaln") if o != missing),
        )
        model = flux()
        with pytest.raises(ValueError, match=f"has no {missing}"):
            model.use_fused_ops(**keys)
        assert not any(fused_ops.is_bound(b) for b in fused_ops_blocks(model))  # never half-applied


def test_turbo_not_importable_is_refused(monkeypatch):
    monkeypatch.setitem(sys.modules, "primus_turbo", None)
    monkeypatch.setitem(sys.modules, "primus_turbo.pytorch", None)
    monkeypatch.setitem(sys.modules, "primus_turbo.pytorch.ops", None)
    with pytest.raises(ValueError, match="Primus-Turbo is not importable"):
        flux().use_fused_ops(gelu=True)


def test_adaln_ops_refuse_a_non_gfx950_gpu_but_gelu_does_not(monkeypatch):
    fake_turbo(monkeypatch, gfx950=False)
    with pytest.raises(ValueError, match="only on gfx950"):
        flux().use_fused_ops(gelu=True, adaln=True)
    with pytest.raises(ValueError, match="only on gfx950"):
        flux().use_fused_ops(adaln_dual=True)
    assert flux().use_fused_ops(gelu=True) == {"feed_forward": 4, "single_block": 2}


def test_adaln_needs_gelu(cpu_calls):
    with pytest.raises(ValueError, match="turn primus_diffusion_flux.fused_gelu on too"):
        flux().use_fused_ops(adaln=True)


def test_other_diffusers_forward_is_refused(cpu_calls, monkeypatch):
    monkeypatch.setattr(fused_forwards, "digest", lambda fn: "not-the-pinned-digest")
    model = flux()
    with pytest.raises(ValueError, match="differ"):
        model.use_fused_ops(gelu=True)
    assert not any(fused_ops.is_bound(b) for b in fused_ops_blocks(model))


def test_quantized_frozen_wrapped_and_dtensor_linears_are_refused(cpu_calls):
    class Wrapped(torch.nn.Linear):
        pass

    model = flux()
    lin = model.single_transformer_blocks[1].proj_mlp
    model.single_transformer_blocks[1].proj_mlp = Wrapped(lin.in_features, lin.out_features)
    with pytest.raises(ValueError, match="not a plain nn.Linear"):
        model.use_fused_ops(gelu=True)
    assert not any(fused_ops.is_bound(b) for b in fused_ops_blocks(model))  # nothing half-applied
    model = flux()
    model.transformer_blocks[0].ff.net[0].proj.weight.requires_grad_(False)
    with pytest.raises(ValueError, match="frozen"):
        model.use_fused_ops(gelu=True)
    model = flux()
    model.transformer_blocks[0].ff.net[0].proj.weight.full_tensor = lambda: None  # looks like a DTensor
    with pytest.raises(ValueError, match="DTensor"):
        model.use_fused_ops(gelu=True)


def test_an_existing_instance_forward_is_not_replaced(cpu_calls):
    model = flux()
    model.transformer_blocks[0].forward = lambda *a, **k: None  # e.g. a diffusers context-parallel hook
    with pytest.raises(ValueError, match="already has an instance forward"):
        model.use_fused_ops(gelu=True)
    for stream in ("ff", "ff_context"):  # a feed-forward the model already wrapped is not replaced either
        model = flux()
        getattr(model.transformer_blocks[1], stream).forward = lambda x, *a, **k: x
        with pytest.raises(
            ValueError, match=f"transformer_blocks\\[1\\].{stream} already has an instance forward"
        ):
            model.use_fused_ops(gelu=True)
        assert not any(fused_ops.is_bound(b) for b in fused_ops_blocks(model))  # nothing half-applied


def test_a_plain_linear_has_no_instance_forward():
    lin = torch.nn.Linear(4, 4)
    assert fused_forwards.is_plain_linear(lin)
    lin.forward = lambda x: x  # a wrapped call path the fused op would bypass
    assert not fused_forwards.is_plain_linear(lin)


def test_only_the_forwards_a_key_reimplements_are_checked_against_the_pin(cpu_calls, monkeypatch):
    from diffusers.models.normalization import AdaLayerNormZeroSingle

    real = fused_forwards.digest
    monkeypatch.setattr(
        fused_forwards, "digest", lambda fn: "other" if fn is AdaLayerNormZeroSingle.forward else real(fn)
    )
    assert flux().use_fused_ops(gelu=True) == {"feed_forward": 4, "single_block": 2}  # adaLN forward not used
    assert flux().use_fused_ops(adaln_dual=True) == {"dual_block": 2}
    with pytest.raises(ValueError, match="AdaLayerNormZeroSingle.forward differ"):
        flux().use_fused_ops(gelu=True, adaln=True)
    monkeypatch.setattr(
        fused_forwards, "digest", lambda fn: "other" if fn is FluxTransformerBlock.forward else real(fn)
    )
    assert flux().use_fused_ops(gelu=True, adaln=True) == {"feed_forward": 4, "single_block": 2}
    with pytest.raises(ValueError, match="FluxTransformerBlock.forward differ"):
        flux().use_fused_ops(adaln_dual=True)


def test_build_hook_refuses_lora_and_quantization(cpu_calls, load):
    hook = next(h for h in extension_points.model_build_hooks if h.name == "flux_fused_ops")
    load(**{FLUX: {"fused_gelu": True}, "primus_diffusion_lora": {"rank": 4}})
    with pytest.raises(ValueError, match="not supported with LoRA"):
        hook.apply(flux(), None)
    load(**{FLUX: {"fused_gelu": True}, "primus_diffusion_precision": {"linear": "fp8"}})
    with pytest.raises(ValueError, match="quantized precision"):
        hook.apply(flux(), None)
    load(**{FLUX: {"fused_gelu": True}})
    model = hook.apply(flux(), None)
    assert all(fused_ops.is_bound(b) for b in model.single_transformer_blocks)
    load(**{FLUX: {"fused_gelu": True}})
    with pytest.raises(ValueError, match="has no use_fused_ops"):
        hook.apply(torch.nn.Linear(2, 2), None)


def test_turbo_shape_predicate_is_used_only_when_exported_publicly(cpu_calls, monkeypatch):
    """No private ``kernels`` import: a shape predicate on the public ops sends the call back to diffusers' forward; Turbo
    without it hands every shape to the op. The modules another test left in ``sys.modules`` do not matter: only what this
    test adds is looked at."""
    turbo_modules = {m for m in sys.modules if m.startswith("primus_turbo")}
    import primus_turbo.pytorch.ops as ops

    model = flux(seed=6)
    model.use_fused_ops(gelu=True, adaln=True, adaln_dual=True)
    run(model)
    assert cpu_calls["adaln_modulate"] == 2 and cpu_calls["gated_residual_adaln"] == 2
    cpu_calls.clear()
    monkeypatch.setattr(ops, "adaln_modulate_shape_error", lambda *a: "token count not tiled", raising=False)
    monkeypatch.setattr(
        ops, "gated_residual_adaln_shape_error", lambda *a: "token count not tiled", raising=False
    )
    run(model)
    assert cpu_calls["adaln_modulate"] == 0 and cpu_calls["gated_residual_adaln"] == 0
    assert cpu_calls["linear_gelu"] == 6  # the single block still takes linear_gelu on its fallback
    added = {m for m in sys.modules if m.startswith("primus_turbo")} - turbo_modules
    assert not any("kernels" in m for m in added), added


def test_tile_limits_of_the_adaln_ops_raise_naming_the_key():
    """Without Turbo's public shape predicates the limits are checked here: sequence lengths and hidden size that the
    op cannot tile raise with the key, the numbers and the way out; Flux's own shapes pass."""
    fused_forwards.check_tiles("adaln_modulate", 3072, 256, 4096)
    fused_forwards.check_tiles("adaln_modulate", 3072, 512, 1024)
    fused_forwards.check_tiles("gated_residual_adaln", 3072, 256, 4096)
    with pytest.raises(
        ValueError, match=r"fused_adaln: .*multiples of 128 .*multiple of 512, got 96, 4096 tokens"
    ):
        fused_forwards.check_tiles("adaln_modulate", 3072, 96, 4096)
    with pytest.raises(ValueError, match=r"fused_adaln: .*hidden size 3080"):
        fused_forwards.check_tiles("adaln_modulate", 3080, 256, 4096)
    with pytest.raises(
        ValueError, match=r"fused_adaln_dual: .*multiples of 32 .*multiple of 1536, got 256, 4100 tokens"
    ):
        fused_forwards.check_tiles("gated_residual_adaln", 3072, 256, 4100)
    with pytest.raises(ValueError, match=r"fused_adaln_dual: .*hidden size 1024"):
        fused_forwards.check_tiles("gated_residual_adaln", 1024, 256, 4096)


def test_only_a_cuda_call_is_checked_against_the_tile_limits():
    """A CPU call (a test with a fake op and tiny shapes) is not checked; a CUDA stream is, on the same numbers."""
    cpu = torch.zeros(1, 6, 32)
    fused_forwards.require_tiles("adaln_modulate", cpu, cpu)  # 6 tokens, hidden 32: no refusal on CPU
    cuda = types.SimpleNamespace(is_cuda=True, shape=(1, 96, 3072))
    with pytest.raises(ValueError, match="fused_adaln: "):
        fused_forwards.require_tiles("adaln_modulate", cuda, cuda)
    fused_forwards.require_tiles("gated_residual_adaln", cuda, cuda)  # 96 is a multiple of 32


def test_no_automodel_import():
    import inspect

    from primus.backends.diffusion.diffusers.models.flux import fused_qkv, model

    for module in (fused_ops, fused_forwards, fused_qkv, model):
        assert "backends.automodel" not in inspect.getsource(module), module.__name__
        assert "primus_turbo.pytorch.kernels" not in inspect.getsource(module), module.__name__


def test_dual_guard_checks_both_streams_and_the_call_counts_are_reported(cpu_calls, monkeypatch):
    model = flux(seed=8)
    model.use_fused_ops(gelu=True, adaln_dual=True)
    # one stream that is not on CUDA sends the whole block back to diffusers' forward
    seen = []
    monkeypatch.setattr(
        fused_forwards, "_on_cuda", lambda x: (seen.append(x.shape[1]) or x.shape[1] != 6)  # 3-D streams only
    )
    cpu_calls.clear()
    run(model)
    assert cpu_calls["gated_residual_adaln"] == 0 and seen  # text stream (6 tokens) refused
    assert fused_forwards.call_counts().get("gated_residual_adaln", 0) == 0
    monkeypatch.setattr(fused_forwards, "_on_cuda", lambda x: True)
    model = flux(seed=8)
    model.use_fused_ops(gelu=True, adaln_dual=True)
    run(model)
    counts = fused_forwards.call_counts()
    assert counts == {"linear_gelu": 6, "gated_residual_adaln": 2}, counts
    assert model._primus_report_fused_calls is False  # logged once after the first forward


# ---- autocast and parameter dtype ------------------------------------------------------------------
#
# The Turbo ops take BF16 operands only and are not autocast-aware. Under the trainer's default (``param_dtype: float32``:
# FP32 master weights, BF16 autocast) the forwards cast the FP32 parameters and activations at the op boundary with a
# differentiable cast; BF16 parameters (``bf16_all_gather``, ``zero1_flat``, ``param_dtype: bfloat16``) go through as they
# are; anything else raises. The fake Turbo of ``strict_calls`` enforces the all-BF16 contract, so what these tests run is
# what a GPU run sees.

OP_KEY_SETS = [
    pytest.param({"fused_gelu": True}, id="gelu"),
    pytest.param({"fused_gelu": True, "fused_adaln": True}, id="gelu+adaln"),
    pytest.param({"fused_adaln_dual": True}, id="adaln_dual"),
    pytest.param(ALL, id="all"),
]
EXPECTED_CALLS = {
    "fused_gelu": {"linear_gelu": 6},  # 2 dual blocks x (ff, ff_context) + 2 single blocks
    "fused_adaln": {"adaln_modulate": 2},
    "fused_adaln_dual": {"gated_residual_adaln": 2},
}


def expected_calls(keys):
    return {n: c for k in keys for n, c in EXPECTED_CALLS[k].items()}


def fused_model(keys, seed=0, bf16=False):
    model = flux(seed=seed)
    if bf16:
        model = model.to(torch.bfloat16)
    model.use_fused_ops(**{k.removeprefix("fused_"): v for k, v in keys.items()})
    return model


def strict_turbo_on_cpu(monkeypatch):
    """The real per-call guard and operand rule, with two stand-ins for what CPU is not: the device test (``_is_cuda``),
    so that CPU tensors count as CUDA, and CUDA autocast's FP32 policy for ``layer_norm`` (``nn.LayerNorm`` returns FP32
    under autocast, as on a GPU; CPU autocast keeps a BF16 input BF16). Everything else (plain linear, tanh GELU, the operand
    dtypes, the autocast state) is the production code, and the fake ops enforce Turbo's all-BF16 operand contract. Returns
    the call counter. (A function, not only a fixture: the spawned FSDP2 worker uses it too.)
    """
    monkeypatch.setattr(fused_forwards, "_is_cuda", lambda x: True)
    layer_norm_forward = torch.nn.LayerNorm.forward

    def cuda_like_layer_norm(self, x):
        y = layer_norm_forward(self, x)
        return y.float() if torch.is_autocast_enabled("cpu") else y

    monkeypatch.setattr(torch.nn.LayerNorm, "forward", cuda_like_layer_norm)
    return fake_turbo(monkeypatch, strict=True)


@pytest.fixture
def strict_calls(monkeypatch):
    return strict_turbo_on_cpu(monkeypatch)


def autocast():
    return torch.autocast("cpu", dtype=torch.bfloat16)


def run_autocast(model, seed=0, inputs_dtype=None):
    latents, t, cond = tm.flux_batch(seed=seed, dtype=inputs_dtype or torch.float32)
    with autocast():
        out = model.predict(latents, t, cond)
    out.float().pow(2).mean().backward()
    return out, {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def rel_err(got, want):
    return ((got.float() - want.float()).norm() / (want.float().norm() + 1e-12)).item()


# BF16 rounding: the fused ops and the unfused model round at different places (the unfused LayerNorm runs in FP32 under
# autocast, the op in BF16 operands), so the two agree to a few BF16 ulps, not bitwise
TOL = 0.05


def test_op_operands_pass_bf16_through_untouched(strict_calls):
    ref = torch.zeros(2, 3, dtype=torch.bfloat16)
    ops = tuple(torch.randn(2, 3).bfloat16() for _ in range(3))
    got = fused_forwards.op_operands("primus_diffusion_flux.fused_gelu", ref, a=ops[0], b=ops[1], c=ops[2])
    assert all(g is o for g, o in zip(got, ops))  # no cast, so nothing in a traced graph either
    with autocast():
        got = fused_forwards.op_operands(
            "primus_diffusion_flux.fused_gelu", ref, a=ops[0], b=ops[1], c=ops[2]
        )
    assert all(g is o for g, o in zip(got, ops))


def test_op_operands_cast_under_bf16_autocast_and_the_gradient_reaches_the_fp32_master(strict_calls):
    weight = torch.nn.Parameter(torch.randn(3, 4))
    x = torch.randn(2, 4, requires_grad=True)
    with autocast():
        xb, wb = fused_forwards.op_operands("primus_diffusion_flux.fused_gelu", x, x=x, weight=weight)
    assert xb.dtype == wb.dtype == torch.bfloat16
    (xb @ wb.t()).float().sum().backward()
    assert weight.grad is not None and weight.grad.dtype == torch.float32 and weight.grad.abs().sum() > 0
    assert x.grad is not None and x.grad.dtype == torch.float32


def test_op_operands_refuse_what_autocast_would_not_cast(strict_calls):
    key = "primus_diffusion_flux.fused_adaln_dual"
    fp32, bf16 = torch.randn(2, 3), torch.randn(2, 3).bfloat16()
    with pytest.raises(ValueError, match=f"{key} is on, but its operand weight is torch.float32") as err:
        fused_forwards.op_operands(key, bf16, x=bf16, weight=fp32)  # no autocast: never a silent fallback
    assert "BF16 autocast is not active" in str(err.value)
    with autocast(), pytest.raises(ValueError, match="operand index is torch.int64"):
        fused_forwards.op_operands(key, bf16, x=bf16, index=torch.zeros(2, dtype=torch.int64))
    for operand in (fp32, bf16):  # FP16 autocast: the ops would not be the numerics of the unfused model
        with torch.autocast("cpu", dtype=torch.float16):
            with pytest.raises(ValueError, match="autocast runs in torch.float16"):
                fused_forwards.op_operands(key, bf16, x=operand)


@pytest.mark.parametrize("keys", OP_KEY_SETS)
def test_fp32_master_weights_under_bf16_autocast_run_every_op_and_match_the_unfused_model(strict_calls, keys):
    """The trainer's default precision: FP32 parameters under BF16 autocast. Every op runs (a guard that declined would
    leave the counts at zero), and outputs and the gradients of the FP32 masters match the unfused model under the same
    autocast."""
    want_out, want_grads = run_autocast(flux(seed=1))
    model = fused_model(keys, seed=1)
    strict_calls.clear()
    out, grads = run_autocast(model)
    assert dict(strict_calls) == expected_calls(keys)
    assert out.dtype == want_out.dtype == torch.bfloat16
    assert rel_err(out, want_out) < TOL
    assert set(grads) == set(want_grads) == {n for n, _ in model.named_parameters()}
    assert all(p.dtype == torch.float32 for p in model.parameters())  # the masters stay FP32
    assert all(g.dtype == torch.float32 for g in grads.values())
    bad = [n for n in want_grads if rel_err(grads[n], want_grads[n]) >= TOL]
    assert not bad, bad
    for block in (model.transformer_blocks[0], model.single_transformer_blocks[0]):
        w = (block.ff.net[0].proj if hasattr(block, "ff") else block.proj_mlp).weight
        assert w.grad.abs().sum() > 0  # the fused MLP up-projection's weight gradient arrives, non-zero


@pytest.mark.parametrize("keys", OP_KEY_SETS)
def test_bf16_parameters_under_autocast_run_every_op_and_match_the_unfused_model(strict_calls, keys):
    """``bf16_all_gather`` / ``zero1_flat``: BF16 parameters at compute, autocast still on. The ops take the parameters
    as they are."""
    want_out, want_grads = run_autocast(flux(seed=2).to(torch.bfloat16), inputs_dtype=torch.bfloat16)
    model = fused_model(keys, seed=2, bf16=True)
    strict_calls.clear()
    out, grads = run_autocast(model, inputs_dtype=torch.bfloat16)
    assert dict(strict_calls) == expected_calls(keys)
    assert rel_err(out, want_out) < TOL
    assert not [n for n in want_grads if rel_err(grads[n], want_grads[n]) >= TOL]


@pytest.mark.parametrize("keys", OP_KEY_SETS)
def test_bf16_parameters_without_autocast_run_every_op_under_the_strict_contract(strict_calls, keys):
    """BF16 parameters and activations, no autocast: the ops take every operand as it is."""
    model = fused_model(keys, bf16=True)
    latents, t, cond = tm.flux_batch(dtype=torch.bfloat16)
    out = model.predict(latents, t, cond)
    out.float().pow(2).mean().backward()
    assert dict(strict_calls) == expected_calls(keys)


@pytest.mark.parametrize("keys", OP_KEY_SETS)
def test_fp32_without_autocast_raises_with_the_key_named(strict_calls, keys):
    """No autocast and FP32 operands: the call stops at the first fused op, naming the key, and nothing runs unfused."""
    model = fused_model(keys)
    latents, t, cond = tm.flux_batch()
    first = (
        "fused_adaln_dual" if "fused_adaln_dual" in keys else "fused_gelu"
    )  # the first block is a double block
    with pytest.raises(ValueError, match=f"{FLUX}.{first} is on, but its operand") as err:
        model.predict(latents, t, cond)
    assert "BF16 autocast is not active" in str(err.value)
    assert sum(strict_calls.values()) == 0


@pytest.mark.parametrize("params", ["fp32", "bf16"])
def test_fp16_autocast_raises(strict_calls, params):
    model = fused_model(ALL, bf16=params == "bf16")
    latents, t, cond = tm.flux_batch(dtype=torch.bfloat16 if params == "bf16" else torch.float32)
    with torch.autocast("cpu", dtype=torch.float16):
        with pytest.raises(
            ValueError, match=f"{FLUX}.fused_adaln_dual is on, but autocast runs in torch.float16"
        ):
            model.predict(latents, t, cond)
    assert sum(strict_calls.values()) == 0


def test_every_fused_forward_applies_the_operand_rule_to_its_own_call(strict_calls):
    """Not only the model's ``predict``: a feed-forward, a single block and a dual block called on their own, with BF16
    parameters and streams under BF16 autocast (the LayerNorm outputs are FP32 here, as on a GPU: they are cast and the
    block matches the unfused one). An FP32 operand raises with its key without autocast, and an FP32 residual stream raises
    under autocast too (autocast would not cast it; the fused block would change its dtype)."""
    model = fused_model(ALL, seed=3, bf16=True)
    plain = flux(seed=3).to(torch.bfloat16)
    x, txt, temb = (torch.randn(*s).bfloat16() for s in ((2, 16, 32), (2, 6, 32), (2, 32)))
    calls = {  # key: the block call, the operand it takes an FP32 version of
        "fused_gelu": (lambda m, x: m.transformer_blocks[0].ff(x), "x"),
        "fused_adaln": (lambda m, x: m.single_transformer_blocks[0](x, txt, temb)[1], "img"),
        "fused_adaln_dual": (lambda m, x: m.transformer_blocks[0](x, txt, temb)[1], "x_img"),
    }
    for key, (call, operand) in calls.items():
        strict_calls.clear()
        with autocast():
            got, want = call(model, x), call(plain, x)
        assert strict_calls, f"{key}: no op ran"
        assert got.dtype == want.dtype == torch.bfloat16 and rel_err(got, want) < TOL, key
        with pytest.raises(
            ValueError, match=f"{FLUX}.{key} is on, but its operand {operand} is torch.float32"
        ):
            call(model, x.float())
        if key != "fused_gelu":  # an FP32 activation of a feed-forward is cast, a stream is not
            with autocast(), pytest.raises(
                ValueError, match=f"operand {operand} is torch.float32 \\(a residual stream"
            ):
                call(model, x.float())
        else:
            with autocast():
                got = call(model, x.float())
            assert got.dtype == torch.bfloat16


def test_the_operand_rule_traces_under_fullgraph_compile_without_a_graph_break(strict_calls):
    """The forwards run under per-block ``torch.compile(fullgraph=True)``: the autocast state, the dtype tests and the
    casts must trace without a break, in each precision mode. The compiled blocks equal the eager ones, forward and
    gradients; a call that has to raise still raises from inside the compiled block."""
    blocks = (  # (the block, its call arguments)
        (lambda m: m.transformer_blocks[0].ff, lambda x, txt, temb: (x,)),
        (lambda m: m.single_transformer_blocks[0], lambda x, txt, temb: (x, txt, temb)),
        (lambda m: m.transformer_blocks[0], lambda x, txt, temb: (x, txt, temb)),
    )
    for bf16, context in (
        (
            False,
            autocast,
        ),  # FP32 masters under BF16 autocast: the parameters and the LayerNorm outputs are cast
        (True, autocast),  # BF16 parameters under autocast: the LayerNorm outputs are cast
        (True, contextlib.nullcontext),  # BF16 parameters, no autocast
    ):
        model = fused_model(ALL, seed=4, bf16=bf16)
        eager = copy.deepcopy(model)
        x, txt, temb = (torch.randn(*shape).bfloat16() for shape in ((2, 16, 32), (2, 6, 32), (2, 32)))
        for pick, args in blocks:
            compiled = torch.compile(pick(model), backend="aot_eager", fullgraph=True)
            with context():
                got, want = compiled(*args(x, txt, temb)), pick(eager)(*args(x, txt, temb))
            got, want = (t[1] if isinstance(t, tuple) else t for t in (got, want))
            assert rel_err(got, want) < 1e-6, (bf16, context)
            got.float().pow(2).sum().backward()
            want.float().pow(2).sum().backward()
        for (name, a), (_, b) in zip(model.named_parameters(), eager.named_parameters()):
            ga = (
                torch.zeros_like(a) if a.grad is None else a.grad
            )  # an unused output's parameter: None eager, 0 compiled
            gb = torch.zeros_like(b) if b.grad is None else b.grad
            assert rel_err(ga, gb) < 1e-5, name
    # FP32 without autocast raises from inside the compiled block too
    model = fused_model(ALL, seed=4)
    x, txt, temb = (torch.randn(*shape) for shape in ((2, 16, 32), (2, 6, 32), (2, 32)))
    with pytest.raises(Exception, match="is on, but its operand"):
        torch.compile(model.transformer_blocks[0], backend="aot_eager", fullgraph=True)(x, txt, temb)
