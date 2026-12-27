###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""``primus_diffusion_flux.fused_ln_modulate_bwd`` (Turbo's ``adaln_modulate_bsh_rows_alias``) on the diffusers-path Flux model: CPU, tiny
model, a fake Primus-Turbo.

The fake is the op's documented semantics (the forward formulas and a hand-written single-pass backward with the residual
gradient of the returned alias, NOT autograd of the forward). What this file defends: which sites the key binds and how many op
calls one forward makes, that the op gets ``1 + scale`` formed in the dtype of ``scale`` as diffusers forms it (so the forward is
the stock block's arithmetic, with y rounded to BF16), the per-call fallbacks and refusals, that it composes with
``fused_adaln_dual`` and ``fused_single_mlp``, and that the compiled blocks trace the op without a graph break. The real Triton
kernel is tested in Primus-Turbo (``tests/pytorch/ops/test_adaln_ln_modulate_bwd_bsh_rows.py``), not here.
"""

import sys
from collections import Counter

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

from diffusers.models.transformers.transformer_flux import (  # noqa: E402
    FluxSingleTransformerBlock,
    FluxTransformerBlock,
)
from torch._dynamo.backends.common import aot_autograd  # noqa: E402

from primus.backends.diffusion.diffusers import (  # noqa: E402
    components,
    models,
    options,
)
from primus.backends.diffusion.diffusers.compile import hook as chook  # noqa: E402
from primus.backends.diffusion.diffusers.compile.config import (  # noqa: E402
    CompileConfig,
)
from primus.backends.diffusion.diffusers.models.flux import (  # noqa: E402
    fused_forwards,
    fused_ops,
    fused_single_mlp,
)
from primus.backends.diffusion.diffusers.protocols import extension_points  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.fixtures.fake_ln_modulate import (  # noqa: E402,F401  (a fixture)
    CALLS_ALONE,
    CALLS_WITH_DUAL,
    DUAL_BLOCKS,
    SINGLE_BLOCKS,
    _as_b1h,
    _FakeAdaLNModulate,
    assert_close_all,
    declines,
    load,
    run,
)
from tests.unit_tests.backends.diffusion.diffusers.models.flux import (  # noqa: E402
    test_flux_fused_ops as fo,
)
from tests.unit_tests.backends.diffusion.diffusers.models.flux.test_flux_fused_glue import (  # noqa: E402,F401  (a fixture)
    glue_fake,
)
from tests.unit_tests.backends.diffusion.diffusers.models.flux.test_flux_fused_single_mlp import (  # noqa: E402,F401  (a fixture)
    FLUX as SM_FLUX,
)
from tests.unit_tests.backends.diffusion.diffusers.models.flux.test_flux_fused_single_mlp import (  # noqa: E402,F401  (a fixture)
    MXFP6,
    flux,
)
from tests.unit_tests.backends.diffusion.diffusers.models.flux.test_flux_fused_single_mlp import (  # noqa: E402
    run as sm_run,
)
from tests.unit_tests.backends.diffusion.diffusers.models.flux.test_flux_fused_single_mlp import (  # noqa: E402,F401  (a fixture)
    singles,
    stock_named,
    turbo_fake,
)

FLUX = fo.FLUX
OP = "adaln_modulate_bsh_rows_alias"
SPLIT_OP = "adaln_modulate_bsh_rows_split"


# ---- the fake op ---------------------------------------------------------------------------------


def install_rows_ops(monkeypatch, calls, seen=None, x_dtype=None):
    """``adaln_modulate_bsh_rows_alias`` on the fake ``primus_turbo.pytorch.ops`` that ``fo.fake_turbo`` installed. ``seen`` collects
    ``(x.shape, x.stride(), x.dtype, scale_p1 (a copy), shift dtype, scale_p1 shape, eps)`` per call; ``x_dtype`` makes the fake refuse
    an ``x`` of another dtype (the real op takes BF16 only; the FP32 CPU tests leave it off)."""
    ops = sys.modules["primus_turbo.pytorch.ops"]

    def checked_alias(x, scale_p1, shift, eps, name):
        if x.dim() != 3 or not x.is_contiguous():
            raise ValueError(
                f"{name}: x must be a contiguous [B, S, H] tensor, got {tuple(x.shape)} {x.stride()}"
            )
        if x_dtype is not None and x.dtype != x_dtype:
            raise ValueError(f"{name}: x must be {x_dtype}, got {x.dtype}")
        for what, t in (("scale_p1", scale_p1), ("shift", shift)):
            t3 = _as_b1h(t, x)
            if t3.dtype != torch.float32 or t3.shape != (x.shape[0], 1, x.shape[2]):
                raise ValueError(f"{name}.{what}: expected fp32 [B, 1, H], got {tuple(t.shape)} {t.dtype}")
        if seen is not None:
            seen.append((tuple(x.shape), x.stride(), x.dtype, scale_p1.detach().clone(), shift.dtype, eps))
        return _FakeAdaLNModulate.apply(x, _as_b1h(scale_p1, x), _as_b1h(shift, x), eps, True)

    def alias_op(x, scale_p1, shift, eps=1e-6, rows=None, res_rows=None):
        # a Counter update is not traced: dynamo guards on the value, so the trace's own update would recompile each block
        if not torch.compiler.is_compiling():
            calls[OP] += 1
        y, xa = checked_alias(x, scale_p1, shift, eps, OP)
        if res_rows:  # (y, x[:, :T], x[:, T:])
            return y, xa[:, :res_rows], xa[:, res_rows:]
        return y, xa

    def split_op(x, scale_p1, shift, eps=1e-6, rows=None, res_rows=None):
        """(y_a, y_b, x): ``y_b`` an alias of ``y_a``; autograd sums the two consumers' gradients before the fake's backward.
        With ``res_rows=T``: (y_a, y_b, x[:, :T], x[:, T:])."""
        if not torch.compiler.is_compiling():
            calls[SPLIT_OP] += 1
            if res_rows is not None:
                calls[SPLIT_OP + "_res_rows"] = res_rows
        y, xa = checked_alias(x, scale_p1, shift, eps, SPLIT_OP)
        if res_rows:
            return y, y.view_as(y), xa[:, :res_rows], xa[:, res_rows:]
        return y, y.view_as(y), xa

    monkeypatch.setattr(ops, OP, alias_op, raising=False)
    monkeypatch.setattr(ops, SPLIT_OP, split_op, raising=False)


@pytest.fixture(autouse=True)
def _reset_alias_log():
    _FakeAdaLNModulate.alias_grad_seen.clear()


@pytest.fixture
def cpu_calls(monkeypatch):
    """Per-call guards lifted (CUDA + BF16 become true) so the fake ops run on CPU; returns the op-call counter."""
    monkeypatch.setattr(
        fused_forwards,
        "fusable",
        lambda x, linear, act_is_tanh_gelu: act_is_tanh_gelu and fused_forwards.is_plain_linear(linear),
    )
    monkeypatch.setattr(fused_forwards, "_bf16_cuda", lambda x: True)
    calls = fo.fake_turbo(monkeypatch)
    install_rows_ops(monkeypatch, calls)
    return calls


# ---- the key and the binding ---------------------------------------------------------------------------


def test_key_declared_off_by_default(fresh_options, load):  # noqa: F811
    options.load({})
    assert fused_ops.LN_MODULATE_BWD_KEY == f"{FLUX}.fused_ln_modulate_bwd"
    assert fused_ops.ln_modulate_bwd_option() is False and fused_ops.any_requested() is False
    load(**{FLUX: {"fused_ln_modulate_bwd": True}})
    options.validate()
    # the four block keys are as they were: the key is read apart from ``requested`` (as ``fused_qk_norm_rope`` is)
    assert fused_ops.requested() == {"gelu": False, "adaln": False, "adaln_dual": False}
    assert fused_ops.ln_modulate_bwd_option() is True and fused_ops.any_requested() is True
    hook = next(h for h in extension_points.model_build_hooks if h.name == "flux_fused_ops")
    assert hook.applies(fo.flux(), None) is True


def test_off_leaves_blocks_stock(load, cpu_calls):  # noqa: F811
    load()
    model = fo.flux()
    assert not any(fused_ops.is_bound(b) for b in fo.fused_ops_blocks(model))
    run(model)
    assert cpu_calls[OP] == 0
    model = fo.flux()
    model.use_fused_ops(gelu=True, adaln=True, adaln_dual=True)
    cpu_calls.clear()
    run(model)
    assert cpu_calls[OP] == 0 and fused_forwards.call_counts().get(OP, 0) == 0


@pytest.mark.parametrize("dual", [False, True])
def test_binds_instances_only(cpu_calls, dual):
    stock = (FluxSingleTransformerBlock.forward, FluxTransformerBlock.forward)
    model = fo.flux()
    assert model.use_fused_ops(ln_modulate_bwd=True, adaln_dual=dual) == {
        "single_block": SINGLE_BLOCKS,
        "dual_block": DUAL_BLOCKS,
    }
    assert all(fused_ops.is_bound(b) for b in fo.fused_ops_blocks(model))
    assert (FluxSingleTransformerBlock.forward, FluxTransformerBlock.forward) == stock
    assert not any(fused_ops.is_bound(b) for b in fo.fused_ops_blocks(fo.flux()))
    assert all("forward" not in vars(b.ff) for b in model.transformer_blocks)


def test_the_log_line_names_the_key_and_is_unchanged_without_it(cpu_calls, monkeypatch):
    lines = []
    monkeypatch.setattr(fused_ops, "log", lines.append)
    fo.flux().use_fused_ops(adaln_dual=True)
    assert lines[-1] == f"fused Flux ops: {DUAL_BLOCKS} dual_block (gelu=False, adaln=False, adaln_dual=True)"
    fo.flux().use_fused_ops(adaln_dual=True, ln_modulate_bwd=True)
    assert lines[-1] == (
        f"fused Flux ops: {SINGLE_BLOCKS} single_block, {DUAL_BLOCKS} dual_block "
        "(gelu=False, adaln=False, adaln_dual=True, ln_modulate_bwd=True)"
    )


def test_the_build_hook_passes_the_key_to_the_model(cpu_calls, load):  # noqa: F811
    hook = next(h for h in extension_points.model_build_hooks if h.name == "flux_fused_ops")
    load(**{FLUX: {"fused_ln_modulate_bwd": True}})
    model = hook.apply(fo.flux(), None)
    assert all(fused_ops.is_bound(b) for b in fo.fused_ops_blocks(model))
    assert cpu_calls[OP] == 0  # nothing ran yet
    run(model)
    assert cpu_calls[OP] == CALLS_ALONE


# ---- math equivalence with diffusers' unfused LayerNorm + modulate (FP32, CPU) ------------------------


@pytest.mark.parametrize(
    "keys,expected",
    [
        ({"ln_modulate_bwd": True}, {OP: CALLS_ALONE}),
        (
            {"ln_modulate_bwd": True, "adaln_dual": True},
            {OP: CALLS_WITH_DUAL, "gated_residual_adaln": DUAL_BLOCKS},
        ),
    ],
)
def test_outputs_inputs_and_gradients_match_diffusers_and_the_op_ran(cpu_calls, keys, expected):
    want = run(fo.flux(seed=1))
    model = fo.flux(seed=1)
    model.use_fused_ops(**keys)
    cpu_calls.clear()
    got = run(model)
    assert dict(cpu_calls) == expected  # a guard that always declined would pass the numerics below
    assert_close_all(got, want)
    # every call's alias output carried the residual path: its gradient reached the op's backward (so the kernel adds it)
    assert len(_FakeAdaLNModulate.alias_grad_seen) == expected[OP] and all(_FakeAdaLNModulate.alias_grad_seen)


def test_fused_qkv_composes(cpu_calls):
    from primus.backends.diffusion.diffusers.models.flux import fused_qkv

    want = run(fo.flux(seed=3))
    model = fo.flux(seed=3)
    model.fuse_qkv_for_training()
    model.use_fused_ops(ln_modulate_bwd=True, adaln_dual=True)
    out, grads, lat = run(model)
    split = model.export_splits()
    got_g = {}
    for name, p in model.named_parameters():
        if name in split:
            got_g.update(dict(fused_qkv.split_rows(p.grad, split[name])))
        else:
            got_g[name] = p.grad.clone()
    assert_close_all((out, got_g, lat), want)
    assert cpu_calls[OP] == CALLS_WITH_DUAL


def test_the_residual_gradient_joins_the_layer_norm_gradient_through_the_alias(cpu_calls):
    """The single block alone, with the residual made large so that a missing term cannot hide in the tolerance."""
    torch.manual_seed(0)
    model = fo.flux(seed=4)
    block = model.single_transformer_blocks[0]
    stock = FluxSingleTransformerBlock.forward
    h = torch.randn(2, 16, 32, requires_grad=True)
    e = torch.randn(2, 6, 32, requires_grad=True)
    temb = torch.randn(2, 32, requires_grad=True)
    want_e, want_h = stock(block, h, e, temb)
    (want_h.square().sum() + want_e.square().sum()).backward()
    want = (h.grad.clone(), e.grad.clone(), temb.grad.clone())
    h.grad = e.grad = temb.grad = None
    model.use_fused_ops(ln_modulate_bwd=True)
    got_e, got_h = block(h, e, temb)
    (got_h.square().sum() + got_e.square().sum()).backward()
    torch.testing.assert_close(got_h, want_h, rtol=1e-4, atol=1e-5)
    for g, w in zip((h.grad, e.grad, temb.grad), want):
        torch.testing.assert_close(g, w, rtol=1e-4, atol=1e-4)


# ---- layout and dtype of every op call ------------------------------------------------------------------------


def test_every_call_hands_the_op_the_documented_operands(monkeypatch, cpu_calls):
    seen = []
    install_rows_ops(monkeypatch, cpu_calls, seen)
    model = fo.flux(seed=5)
    model.use_fused_ops(ln_modulate_bwd=True)
    run(model)
    batch, txt, img, dim = 2, 6, 16, model.config.num_attention_heads * model.config.attention_head_dim
    assert len(seen) == CALLS_ALONE
    streams = Counter(s[0] for s in seen)
    assert streams == {
        (batch, img, dim): 2 * DUAL_BLOCKS,
        (batch, txt, dim): 2 * DUAL_BLOCKS,
        (batch, txt + img, dim): SINGLE_BLOCKS,
    }
    for shape, stride, dtype, scale_p1, shift_dtype, eps in seen:
        assert stride == (shape[1] * dim, dim, 1)  # contiguous [B, S, H]
        assert scale_p1.dtype == shift_dtype == torch.float32
        assert tuple(scale_p1.shape) == (batch, dim) and scale_p1.stride(-1) == 1
        assert eps == 1e-6


def test_one_plus_scale_is_formed_in_the_dtype_of_scale_as_diffusers_forms_it(monkeypatch, cpu_calls):
    """diffusers computes ``norm(x) * (1 + scale[:, None])``: ``1 + scale`` is a BF16 tensor when ``scale`` is. The op gets it
    widened, so every operand is a BF16 value (FP32 ``scale + 1`` would not be, in general), and the forward is the stock block's.
    """
    seen = []
    install_rows_ops(monkeypatch, cpu_calls, seen)
    model = fo.flux(seed=6).to(torch.bfloat16)
    model.use_fused_ops(ln_modulate_bwd=True)
    latents, t, cond = fo.tm.flux_batch(seed=0, dtype=torch.bfloat16)
    cond = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in cond.items()}
    with torch.no_grad():
        model.predict(latents, t.to(torch.bfloat16), cond)
    assert len(seen) == CALLS_ALONE
    for _, _, _, scale_p1, _, _ in seen:
        assert torch.equal(scale_p1, scale_p1.bfloat16().float())


# ---- per-call fallbacks ------------------------------------------------------------------------------------------


def test_the_real_guard_falls_back_on_cpu(monkeypatch):
    """Without the lifted guard (CUDA + BF16) every call goes to diffusers' forward: the op never runs, results are stock."""
    calls = fo.fake_turbo(monkeypatch)
    install_rows_ops(monkeypatch, calls)
    want = run(fo.flux(seed=2))
    model = fo.flux(seed=2)
    model.use_fused_ops(ln_modulate_bwd=True, adaln_dual=True)
    calls.clear()
    got = run(model)
    assert calls[OP] == 0 and calls["gated_residual_adaln"] == 0
    assert_close_all(got, want)


def test_a_declined_call_says_why_once_in_eager_mode(monkeypatch, declines):  # noqa: F811
    calls = fo.fake_turbo(monkeypatch)
    install_rows_ops(monkeypatch, calls)
    model = fo.flux(seed=2)
    model.use_fused_ops(ln_modulate_bwd=True)
    run(model)
    run(model)
    assert calls[OP] == 0
    assert len(declines) == 2
    assert sum("dual block, ln_modulate" in m for m in declines) == 1
    assert sum("single block, ln_modulate" in m for m in declines) == 1
    assert all("fused_ln_modulate_bwd" in m and "not a BF16 CUDA tensor" in m for m in declines)


# ---- refusals -----------------------------------------------------------------------------------------------------


def test_turbo_without_the_op_is_refused(monkeypatch):
    fo.fake_turbo(monkeypatch)  # no ``adaln_modulate_bsh_rows_alias``
    model = fo.flux()
    with pytest.raises(ValueError, match=f"has no {OP}"):
        model.use_fused_ops(ln_modulate_bwd=True)
    assert not any(fused_ops.is_bound(b) for b in fo.fused_ops_blocks(model))  # never half-applied
    for name in ("primus_turbo", "primus_turbo.pytorch", "primus_turbo.pytorch.ops"):
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(ValueError, match="Primus-Turbo is not importable"):
        fo.flux().use_fused_ops(ln_modulate_bwd=True)


def test_not_gfx950_is_not_a_refusal(monkeypatch):
    calls = fo.fake_turbo(monkeypatch, gfx950=False)
    install_rows_ops(monkeypatch, calls)
    assert fo.flux().use_fused_ops(ln_modulate_bwd=True) == {
        "single_block": SINGLE_BLOCKS,
        "dual_block": DUAL_BLOCKS,
    }


@pytest.mark.parametrize("other", [{"gelu": True}, {"gelu": True, "adaln": True}])
def test_it_is_refused_together_with_gelu_and_adaln(cpu_calls, other):
    model = fo.flux()
    with pytest.raises(ValueError, match="fused_ln_modulate_bwd is not supported together"):
        model.use_fused_ops(ln_modulate_bwd=True, **other)
    assert not any(fused_ops.is_bound(b) for b in fo.fused_ops_blocks(model))


def test_foreign_norms_are_refused_naming_this_key(cpu_calls, monkeypatch):
    model = fo.flux()
    with monkeypatch.context() as m:
        m.setattr(fused_forwards, "digest", lambda fn: "not-the-pinned-digest")
        with pytest.raises(ValueError, match="fused_ln_modulate_bwd re-implements"):
            model.use_fused_ops(ln_modulate_bwd=True)
    model = fo.flux()
    model.transformer_blocks[1].norm1_context.emb = (
        torch.nn.Identity()
    )  # a timestep embedder: not the Flux norm
    with pytest.raises(ValueError, match="fused_ln_modulate_bwd: .*not a stock AdaLayerNormZero"):
        model.use_fused_ops(ln_modulate_bwd=True)
    assert not any(fused_ops.is_bound(b) for b in fo.fused_ops_blocks(model))


def test_build_hook_refuses_lora_and_other_quantized_precisions(cpu_calls, load):  # noqa: F811
    hook = next(h for h in extension_points.model_build_hooks if h.name == "flux_fused_ops")
    load(**{FLUX: {"fused_ln_modulate_bwd": True}, "primus_diffusion_lora": {"rank": 4}})
    with pytest.raises(ValueError, match="fused_ln_modulate_bwd is not supported with LoRA"):
        hook.apply(fo.flux(), None)
    for linear in ("fp8", "mxfp8", "mxfp4"):
        load(**{FLUX: {"fused_ln_modulate_bwd": True}, "primus_diffusion_precision": {"linear": linear}})
        with pytest.raises(ValueError, match="quantized precision"):
            hook.apply(fo.flux(), None)


# ---- the trainer's setup refusals --------------------------------------------------------------------------------


def test_trainer_refusal_table_names_the_key():
    """The setup refusals of the Flux fused keys are the Flux rows of ``trainer.wan_key_refusals()``: the key is a row, with the
    axes and LoRA of the sibling ``fused_adaln_dual``."""
    from primus.backends.diffusion.diffusers.trainer import trainer

    rows = {row.key: row for row in trainer.wan_key_refusals()}
    key, sibling = "primus_diffusion_flux.fused_ln_modulate_bwd", "primus_diffusion_flux.fused_adaln_dual"
    assert key in rows and sibling in rows
    assert (
        (rows[key].axes, rows[key].lora)
        == (rows[sibling].axes, rows[sibling].lora)
        == (
            ("sp_size", "tp_size", "pp_size"),
            True,
        )
    )


# ---- compile ------------------------------------------------------------------------------------------------------


def test_fullgraph_per_block_compile_traces_the_op_without_a_graph_break(cpu_calls):
    """One graph for the dual blocks and one for the single blocks, none again on the second step, values and gradients equal eager."""
    torch._dynamo.reset()
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(1)
        return aot_autograd(fw_compiler=lambda g, _: g.forward)(gm, example_inputs)

    eager = fo.flux(seed=9)
    eager.use_fused_ops(ln_modulate_bwd=True, adaln_dual=True)
    want = run(eager)
    model = fo.flux(seed=9)
    model.use_fused_ops(ln_modulate_bwd=True, adaln_dual=True)
    model.prepare_for_compile()
    chook.apply_compile(model, CompileConfig(enable=True, backend=backend, fullgraph=True, dynamic=False))
    model.train()
    got = run(model)
    assert len(graphs) == 2  # the dual blocks, the single blocks
    assert_close_all(got, want, rtol=1e-4, atol=1e-5)
    run(model)
    assert len(graphs) == 2  # nothing compiles again


def test_fullgraph_compile_of_declined_calls_logs_nothing_and_does_not_break(
    monkeypatch, declines
):  # noqa: F811
    calls = fo.fake_turbo(monkeypatch)
    install_rows_ops(monkeypatch, calls)
    torch._dynamo.reset()
    graphs = []

    # The call counters of the fake ops are not counted while tracing (a counter in the graph would end it), so a compiled run cannot
    # read "the op was not called" from ``calls``. Make a call raise instead: a declined call never reaches the op, and a call that
    # does reach it fails the compile at trace time.
    ops = sys.modules["primus_turbo.pytorch.ops"]

    def reached(*args, **kwargs):
        raise AssertionError("a declined call reached the op")

    monkeypatch.setattr(ops, OP, reached, raising=False)
    monkeypatch.setattr(ops, SPLIT_OP, reached, raising=False)

    def backend(gm, example_inputs):
        graphs.append(1)
        return aot_autograd(fw_compiler=lambda g, _: g.forward)(gm, example_inputs)

    model = fo.flux(seed=13)
    model.use_fused_ops(ln_modulate_bwd=True, adaln_dual=True)
    model.prepare_for_compile()
    chook.apply_compile(model, CompileConfig(enable=True, backend=backend, fullgraph=True, dynamic=False))
    model.train()
    run(model)
    assert len(graphs) == 2 and declines == []


# ---- with fused_single_mlp (CPU, tiny 256-aligned Flux, exact fakes of the MXFP6 ops) ------------------------

HOOKS = ("flux_fused_ops", "quantization", "flux_fused_mlp", "flux_fused_single_mlp")
HOOKS_NO_DUAL_OPS = tuple(h for h in HOOKS if h != "flux_fused_ops")
SM_BOTH = {SM_FLUX: {"fused_ln_modulate_bwd": True, "fused_single_mlp": True}}


@pytest.fixture
def stack(monkeypatch, turbo_fake):  # noqa: F811
    """``turbo_fake`` (exact ``gemm_fp6``, ``mlp_proj_fp6``) plus the fake ``adaln_modulate_bsh_rows_alias`` and the lifted CUDA / BF16 guard of
    the fused forwards; returns ``(proj_calls, gemm_calls, modulate_calls)``."""
    proj_calls, gemm_calls = turbo_fake
    calls = Counter()
    install_rows_ops(monkeypatch, calls)
    monkeypatch.setattr(fused_forwards, "_bf16_cuda", lambda x: True)
    return proj_calls, gemm_calls, calls


def build(model, hook_names=HOOKS, **sections):
    options.load(sections)
    models.load_all(strict=True)
    components.load_all()
    hooks = sorted(
        (h for h in extension_points.model_build_hooks if h.name in hook_names), key=lambda h: h.order
    )
    assert [h.name for h in hooks] == [n for n in HOOKS if n in hook_names]
    for h in hooks:
        if h.applies(model, None):
            h.apply(model, None)
    return model


def test_with_single_mlp_that_key_owns_the_single_blocks_forward_and_takes_this_op(fresh_options, stack):
    model = build(flux(seed=2), **MXFP6, **SM_BOTH)
    assert all(fused_single_mlp.is_bound(b) for b in singles(model)) and len(singles(model)) == SINGLE_BLOCKS
    assert all(fused_ops.is_bound(blk) for blk in model.transformer_blocks)
    options.reset_for_tests()
    only_mod = build(flux(seed=2), **MXFP6, **{SM_FLUX: {"fused_ln_modulate_bwd": True}})
    assert all(fused_ops.is_bound(b) and not fused_single_mlp.is_bound(b) for b in singles(only_mod))


def test_with_single_mlp_the_model_equals_the_stock_mxfp6_model_and_counts_the_ops(fresh_options, stack):
    proj_calls, gemm_calls, calls = stack
    stock = build(flux(seed=3), **MXFP6)
    gemm_calls.clear()
    out_s, grads_s = sm_run(stock)
    assert calls[OP] == 0 and proj_calls == []

    options.reset_for_tests()
    model = build(flux(seed=3), **MXFP6, **SM_BOTH)
    out_f, grads_f = sm_run(model)
    # norm1 + norm1_context of a dual block (the dual key is off: norm2 / norm2_context too); the single norm hands its stream to
    # its two consumers as two aliases
    assert calls[OP] == 4 * DUAL_BLOCKS and calls[SPLIT_OP] == SINGLE_BLOCKS
    assert len(proj_calls) == fused_single_mlp.call_count() == SINGLE_BLOCKS
    torch.testing.assert_close(out_f, out_s, rtol=1e-4, atol=1e-6)
    stock_grads = stock_named(model, grads_f)
    assert stock_grads.keys() == grads_s.keys()
    for name, g in stock_grads.items():
        torch.testing.assert_close(g, grads_s[name], rtol=1e-3, atol=1e-5, msg=name)


def test_with_single_mlp_the_residual_halves_equal_the_stock_model(fresh_options, stack, monkeypatch):
    """``LN_RESIDUAL_HALVES`` (the default): the op hands the residual over as the text rows and the image rows (``res_rows`` =
    the text length), the block's two outputs are each ``residual part + projection part``; outputs and gradients equal the stock
    model's.
    """
    _, _, calls = stack
    stock = build(flux(seed=3), **MXFP6)
    out_s, grads_s = sm_run(stock)
    options.reset_for_tests()
    model = build(flux(seed=3), **MXFP6, **SM_BOTH)
    out_f, grads_f = sm_run(model)
    assert calls[OP] == 4 * DUAL_BLOCKS and calls[SPLIT_OP] == SINGLE_BLOCKS
    assert calls[SPLIT_OP + "_res_rows"] > 0
    torch.testing.assert_close(out_f, out_s, rtol=1e-4, atol=1e-6)
    for name, g in stock_named(model, grads_f).items():
        torch.testing.assert_close(g, grads_s[name], rtol=1e-3, atol=1e-5, msg=name)


GLUE_BOTH = {
    SM_FLUX: {
        "fused_ln_modulate_bwd": True,
        "fused_single_mlp": True,
        "fused_adaln_dual": True,
        "fused_mlp": True,
        "fused_gated_residual": True,
    }
}


@pytest.mark.parametrize("halves", [False, True])
def test_with_the_gated_residual_the_residual_halves_reach_the_op_as_two_parts(
    fresh_options, stack, glue_fake, monkeypatch, halves
):
    """``fused_gated_residual`` + ``fused_ln_modulate_bwd``: with ``LN_RESIDUAL_HALVES`` the single block's ``gated_bias_residual``
    takes the LayerNorm op's two ``res_rows`` views (``resid`` = the text rows, ``resid2`` = the image rows); without it one
    whole residual. Outputs and gradients equal the stock model's either way."""
    _, _, calls = stack
    monkeypatch.setattr(fused_single_mlp, "LN_RESIDUAL_HALVES", halves)
    stock = build(flux(seed=3), **MXFP6)
    out_s, grads_s = sm_run(stock)
    options.reset_for_tests()
    glue_fake["gbr"].clear()
    # the single block's forward (fused_single_mlp) takes the LayerNorm op and the gated residual; ``fused_adaln_dual`` is on only
    # for the key check of ``fused_gated_residual``, and its op is not faked here (as in test_flux_fused_glue.py), so the
    # double-block hook stays out
    model = build(flux(seed=3), HOOKS_NO_DUAL_OPS, **MXFP6, **GLUE_BOTH)
    out_f, grads_f = sm_run(model)
    singles_calls = [
        c for c in glue_fake["gbr"] if c["split"] is not None
    ]  # the double blocks' feed-forwards pass no split
    assert len(singles_calls) == SINGLE_BLOCKS
    for c in singles_calls:
        assert ("resid2" in c) == halves and c["split"] == 6
        if halves:
            assert c["resid"][1] == c["split"] and c["resid2"][1] == c["y"][1] - c["split"]
    torch.testing.assert_close(out_f, out_s, rtol=1e-4, atol=1e-6)
    for name, g in stock_named(model, grads_f).items():
        torch.testing.assert_close(g, grads_s[name], rtol=1e-3, atol=1e-5, msg=name)


def test_with_single_mlp_the_residual_halves_are_on_by_default():
    assert fused_single_mlp.LN_RESIDUAL_HALVES is True


def test_with_single_mlp_one_stream_for_both_consumers_when_the_split_is_off(
    fresh_options, stack, monkeypatch
):
    _, _, calls = stack
    monkeypatch.setattr(fused_single_mlp, "LN_SPLIT_CONSUMERS", False)
    stock = build(flux(seed=3), **MXFP6)
    out_s, grads_s = sm_run(stock)
    options.reset_for_tests()
    model = build(flux(seed=3), **MXFP6, **SM_BOTH)
    out_f, grads_f = sm_run(model)
    assert calls[OP] == 4 * DUAL_BLOCKS + SINGLE_BLOCKS and calls[SPLIT_OP] == 0
    torch.testing.assert_close(out_f, out_s, rtol=1e-4, atol=1e-6)
    for name, g in stock_named(model, grads_f).items():
        torch.testing.assert_close(g, grads_s[name], rtol=1e-3, atol=1e-5, msg=name)


def test_with_single_mlp_a_stream_the_op_does_not_take_keeps_the_stock_norm(
    fresh_options, stack, monkeypatch, declines  # noqa: F811
):
    proj_calls, _, calls = stack
    model = build(flux(seed=4), **MXFP6, **SM_BOTH)
    monkeypatch.setattr(fused_forwards, "_bf16_cuda", lambda x: False)
    fused_forwards.reset_counts()
    sm_run(model)
    sm_run(model)
    assert calls[OP] == 0
    assert len(proj_calls) == 2 * SINGLE_BLOCKS
    # the decline of the single block is said once, as it is without fused_single_mlp
    single = [m for m in declines if "single block, ln_modulate" in m]
    assert len(single) == 1
    assert "fused_ln_modulate_bwd" in single[0] and "a stream is not a BF16 CUDA tensor" in single[0]


def test_with_single_mlp_a_norm_the_op_does_not_take_says_why_once(
    fresh_options, stack, declines  # noqa: F811
):
    proj_calls, _, calls = stack
    model = build(flux(seed=4), **MXFP6, **SM_BOTH)
    model.single_transformer_blocks[0].norm.register_forward_hook(lambda module, args, output: None)
    fused_forwards.reset_counts()
    sm_run(model)
    sm_run(model)
    assert len(proj_calls) == 2 * SINGLE_BLOCKS
    assert calls[SPLIT_OP] == 2 * (SINGLE_BLOCKS - 1)  # the other single blocks still take the op
    single = [m for m in declines if "single block, ln_modulate" in m]
    assert len(single) == 1
    assert "norm is not a stock AdaLayerNormZeroSingle" in single[0]
