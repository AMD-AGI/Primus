###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_flux.fused_ln_modulate`` (Turbo's ``adaln_modulate_bsh_alias``, Primus-Turbo #745) on the
diffusers-path Flux model: CPU, tiny model, a fake Primus-Turbo.

The fake op is the op's documented semantics in plain torch: the forward formulas of ``adaln_bsh.AdaLNModulate`` and a
hand-written single-pass backward (``dx``, ``dscale``, ``dshift`` from the gradient, ``x``, the saved row statistics and
``1 + scale``, plus the residual gradient of the returned alias), NOT autograd of the forward. It enforces the op's input
contract (3-D contiguous ``x``; FP32 ``[B, H]`` / ``[B, 1, H]`` modulation). So a test passes only when the wiring hands the op
the right operands and its gradients flow back through the alias, the modulation and the adaLN linear exactly as in the stock
block. The real Triton kernel is tested in Primus-Turbo (``tests/pytorch/ops/test_adaln_ln_modulate_bwd_bsh.py``), not here.

Defended: which blocks are switched and how many op calls one forward makes (with and without ``fused_adaln_dual``, which
takes the second norm of each dual block when it is on); output, input and parameter gradients equal the stock block in FP32;
the operand layout and dtype of every call; the BF16 contract; per-call fallbacks to diffusers' forward; the refusals;
that the model compiles per block without a graph break."""

import collections
import sys

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("diffusers")

from diffusers.models.transformers.transformer_flux import (  # noqa: E402
    FluxSingleTransformerBlock,
    FluxTransformerBlock,
)
from torch._dynamo.backends.common import aot_autograd  # noqa: E402

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.compile import hook as chook  # noqa: E402
from primus.backends.diffusion.diffusers.compile.config import (  # noqa: E402
    CompileConfig,
)
from primus.backends.diffusion.diffusers.models.flux import (  # noqa: E402
    fused_forwards,
    fused_ops,
)
from primus.backends.diffusion.diffusers.protocols import extension_points  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)
from tests.unit_tests.backends.diffusion.diffusers.models.flux import (  # noqa: E402
    test_flux_fused_ops as fo,
)

FLUX = fo.FLUX
OP = "adaln_modulate_bsh_alias"
DUAL_BLOCKS, SINGLE_BLOCKS = fo.CFG["num_layers"], fo.CFG["num_single_layers"]
#: op calls of one forward: norm1 + norm1_context (+ norm2 + norm2_context unless fused_adaln_dual takes them) per dual block,
#: norm per single block
CALLS_ALONE = 4 * DUAL_BLOCKS + SINGLE_BLOCKS
CALLS_WITH_DUAL = 2 * DUAL_BLOCKS + SINGLE_BLOCKS


# ---- the fake op ---------------------------------------------------------------------------------


class _FakeAdaLNModulate(torch.autograd.Function):
    """Forward as ``primus_turbo.pytorch.ops.adaln_bsh.AdaLNModulate``; backward as the single-pass operator does it."""

    @staticmethod
    def forward(ctx, x, scale_p1, shift, eps, alias):
        H = x.shape[2]
        out, mean, rstd = torch.native_layer_norm(x.float(), (H,), None, None, eps)
        y = (out * scale_p1 + shift).to(x.dtype)
        ctx.save_for_backward(x, mean, rstd, scale_p1)
        ctx.alias = alias
        return (y, x.view_as(x)) if alias else y

    #: per backward call: whether the alias output received a (non-zero) gradient, i.e. the block's residual path read it
    alias_grad_seen = []

    @staticmethod
    def backward(ctx, gy, galias=None):
        x, mean, rstd, scale_p1 = ctx.saved_tensors
        if ctx.alias and not torch.compiler.is_compiling():  # a log of the eager runs only
            _FakeAdaLNModulate.alias_grad_seen.append(galias is not None and bool((galias != 0).any()))
        g = gy.float()
        xhat = (x.float() - mean) * rstd
        gs = g * scale_p1
        dx = rstd * (gs - gs.mean(-1, keepdim=True) - xhat * (gs * xhat).mean(-1, keepdim=True))
        if (
            ctx.alias and galias is not None
        ):  # the residual path's gradient, added to dx in registers by the kernel
            dx = dx + galias.float()
        dscale = (g * xhat).sum(1, keepdim=True)  # [B, 1, H]
        dshift = g.sum(1, keepdim=True)
        return dx.to(x.dtype), dscale, dshift, None, None


def _as_b1h(t, x):  # as the real op: a [B, H] modulation tensor becomes a [B, 1, H] view
    return (
        t.unsqueeze(1)
        if isinstance(t, torch.Tensor) and x.dim() == 3 and t.shape == (x.shape[0], x.shape[2])
        else t
    )


def install_bsh_ops(monkeypatch, calls, seen=None, x_dtype=None):
    """``adaln_modulate_bsh_alias`` / ``adaln_modulate_bsh`` on the fake ``primus_turbo.pytorch.ops`` that
    ``fo.fake_turbo`` installed. ``seen`` collects ``(x.shape, x.stride(), x.dtype, modulation dtypes and shapes, eps)`` per call.
    ``x_dtype`` makes the fake refuse an ``x`` of another dtype (the real op takes BF16 only; the FP32 CPU tests leave it off).
    """
    ops = sys.modules["primus_turbo.pytorch.ops"]

    def checked(name, x, scale_p1, shift):
        if x.dim() != 3 or not x.is_contiguous():
            raise ValueError(
                f"{name}: x must be a contiguous [B, S, H] tensor, got {tuple(x.shape)} {x.stride()}"
            )
        if x_dtype is not None and x.dtype != x_dtype:
            raise ValueError(f"{name}: x must be {x_dtype}, got {x.dtype}")
        for what, t in (("scale", scale_p1), ("shift", shift)):
            t = _as_b1h(t, x)
            if t.dtype != torch.float32 or t.shape != (x.shape[0], 1, x.shape[2]):
                raise ValueError(f"{name}.{what}: expected fp32 [B, 1, H], got {tuple(t.shape)} {t.dtype}")

    def alias_op(x, scale_p1, shift, eps=1e-6, ns=None):
        calls[OP] += 1
        checked(OP, x, scale_p1, shift)
        if seen is not None:
            seen.append(
                (
                    tuple(x.shape),
                    x.stride(),
                    x.dtype,
                    scale_p1.dtype,
                    shift.dtype,
                    tuple(scale_p1.shape),
                    eps,
                    scale_p1.stride(-1),
                )
            )
        return _FakeAdaLNModulate.apply(x, _as_b1h(scale_p1, x), _as_b1h(shift, x), eps, True)

    def plain_op(x, scale_p1, shift, eps=1e-6, ns=None):
        calls["adaln_modulate_bsh"] += 1
        checked("adaln_modulate_bsh", x, scale_p1, shift)
        return _FakeAdaLNModulate.apply(x, _as_b1h(scale_p1, x), _as_b1h(shift, x), eps, False)

    monkeypatch.setattr(ops, "adaln_modulate_bsh_alias", alias_op, raising=False)
    monkeypatch.setattr(ops, "adaln_modulate_bsh", plain_op, raising=False)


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
    install_bsh_ops(monkeypatch, calls)
    return calls


@pytest.fixture
def load(fresh_options):
    def setter(**sections):
        options.load(sections)

    return setter


@pytest.fixture
def declines(monkeypatch):
    """The messages of the once-only decline report (``primus.core.utils.module_utils.warning_rank_0`` collected in a list)."""
    from primus.core.utils import module_utils

    messages = []
    monkeypatch.setattr(module_utils, "warning_rank_0", messages.append)
    return messages


def run(model, seed=0, latents_grad=True):
    """One forward + backward; returns ``(output, parameter grads, grad of the latents)``."""
    latents, t, cond = tm.flux_batch(seed=seed)
    latents.requires_grad_(latents_grad)
    out = model.predict(latents, t, cond)
    out.pow(2).mean().backward()
    return out, {n: p.grad.clone() for n, p in model.named_parameters()}, latents.grad


def assert_close_all(got, want, rtol=1e-4, atol=1e-5):
    (out_g, grads_g, lat_g), (out_w, grads_w, lat_w) = got, want
    torch.testing.assert_close(out_g, out_w, rtol=rtol, atol=1e-6)
    torch.testing.assert_close(lat_g, lat_w, rtol=rtol, atol=atol, msg="latents grad")
    assert set(grads_g) == set(grads_w)
    for k in grads_w:
        torch.testing.assert_close(grads_g[k], grads_w[k], rtol=rtol, atol=atol, msg=k)


# ---- the key and the binding ---------------------------------------------------------------------------


def test_key_declared_off_by_default(fresh_options, load):
    options.load({})
    assert fused_ops.LN_MODULATE_KEY == f"{FLUX}.fused_ln_modulate"
    assert fused_ops.requested()["ln_modulate"] is False and fused_ops.any_requested() is False
    load(**{FLUX: {"fused_ln_modulate": True}})
    options.validate()
    assert fused_ops.requested() == {
        "gelu": False,
        "adaln": False,
        "adaln_dual": False,
        "ln_modulate": True,
    }
    hook = next(h for h in extension_points.model_build_hooks if h.name == "flux_fused_ops")
    assert hook.applies(fo.flux(), None) is True


def test_off_leaves_blocks_stock(load, cpu_calls):
    load()
    model = fo.flux()
    assert not any(fused_ops.is_bound(b) for b in fo.fused_ops_blocks(model))
    run(model)
    assert cpu_calls[OP] == 0
    # keys that do not include it leave the norms stock too
    model = fo.flux()
    model.use_fused_ops(gelu=True, adaln=True, adaln_dual=True)
    cpu_calls.clear()
    run(model)
    assert cpu_calls[OP] == 0 and fused_forwards.call_counts().get(OP, 0) == 0


@pytest.mark.parametrize(
    "keys,expect",
    [
        ({"ln_modulate": True}, {"single_block": SINGLE_BLOCKS, "dual_block": DUAL_BLOCKS}),
        (
            {"ln_modulate": True, "adaln_dual": True},
            {"single_block": SINGLE_BLOCKS, "dual_block": DUAL_BLOCKS},
        ),
    ],
)
def test_binds_instances_only(cpu_calls, keys, expect):
    stock = (FluxSingleTransformerBlock.forward, FluxTransformerBlock.forward)
    model = fo.flux()
    assert model.use_fused_ops(**keys) == expect
    assert all(fused_ops.is_bound(b) for b in fo.fused_ops_blocks(model))
    assert (
        FluxSingleTransformerBlock.forward,
        FluxTransformerBlock.forward,
    ) == stock  # diffusers' classes untouched
    assert not any(
        fused_ops.is_bound(b) for b in fo.fused_ops_blocks(fo.flux())
    )  # another model keeps stock code
    # the MLPs are not touched: FeedForward keeps its forward, proj_mlp / act_mlp stay modules
    assert all("forward" not in vars(b.ff) for b in model.transformer_blocks)


def test_the_log_line_is_unchanged_with_the_key_off_and_names_the_key_when_on(cpu_calls, monkeypatch):
    """Anything that parses the ``fused Flux ops`` line keeps its pattern with the key off (the line is as before)."""
    lines = []
    monkeypatch.setattr(fused_ops, "log", lines.append)
    fo.flux().use_fused_ops(adaln_dual=True)
    assert lines[-1] == f"fused Flux ops: {DUAL_BLOCKS} dual_block (gelu=False, adaln=False, adaln_dual=True)"
    fo.flux().use_fused_ops(adaln_dual=True, ln_modulate=True)
    assert lines[-1] == (
        f"fused Flux ops: {SINGLE_BLOCKS} single_block, {DUAL_BLOCKS} dual_block "
        "(gelu=False, adaln=False, adaln_dual=True, ln_modulate=True)"
    )


# ---- math equivalence with diffusers' unfused LayerNorm + modulate (FP32, CPU) ----------------------------------


@pytest.mark.parametrize(
    "keys,expected",
    [
        ({"ln_modulate": True}, {OP: CALLS_ALONE}),
        (
            {"ln_modulate": True, "adaln_dual": True},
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
    model.use_fused_ops(ln_modulate=True, adaln_dual=True)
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
    """The alias output carries the residual path: if a block used the raw input for its residual, the op's backward would
    not see that gradient and ``dx`` would miss it (the check above would fail); here the single block alone, with the residual
    made large so that a missing term cannot hide in the tolerance."""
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
    model.use_fused_ops(ln_modulate=True)
    got_e, got_h = block(h, e, temb)
    (got_h.square().sum() + got_e.square().sum()).backward()
    torch.testing.assert_close(got_h, want_h, rtol=1e-4, atol=1e-5)
    for g, w in zip((h.grad, e.grad, temb.grad), want):
        torch.testing.assert_close(g, w, rtol=1e-4, atol=1e-4)


# ---- layout and dtype of every op call ------------------------------------------------------------------------


def test_every_call_hands_the_op_the_documented_operands(monkeypatch, cpu_calls):
    seen = []
    install_bsh_ops(monkeypatch, cpu_calls, seen)
    model = fo.flux(seed=5)
    model.use_fused_ops(ln_modulate=True)
    run(model)
    batch, txt, img, dim = 2, 6, 16, model.config.num_attention_heads * model.config.attention_head_dim
    assert len(seen) == CALLS_ALONE
    streams = collections.Counter(s[0] for s in seen)
    # per dual block: image stream 2 (norm1, norm2), text stream 2; per single block: the joint stream
    assert streams == {
        (batch, img, dim): 2 * DUAL_BLOCKS,
        (batch, txt, dim): 2 * DUAL_BLOCKS,
        (batch, txt + img, dim): SINGLE_BLOCKS,
    }
    for shape, stride, dtype, scale_dtype, shift_dtype, scale_shape, eps, scale_last_stride in seen:
        assert stride == (shape[1] * dim, dim, 1)  # contiguous [B, S, H]
        assert scale_dtype == shift_dtype == torch.float32
        assert scale_shape == (batch, dim) and scale_last_stride == 1  # [B, H], unit stride along H
        assert eps == 1e-6


def test_wrong_modulation_dtype_would_be_caught_by_the_contract(monkeypatch, cpu_calls):
    """The fake enforces the op's FP32-modulation contract: the BF16 chunks of the adaLN output must be converted by the wiring."""
    x = torch.randn(2, 4, 8, dtype=torch.bfloat16)
    bf16 = torch.randn(2, 8, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="fp32"):
        sys.modules["primus_turbo.pytorch.ops"].adaln_modulate_bsh_alias(x, bf16, bf16)
    with pytest.raises(ValueError, match="contiguous"):
        sys.modules["primus_turbo.pytorch.ops"].adaln_modulate_bsh_alias(
            x.transpose(0, 1), bf16.float(), bf16.float()
        )


def test_bf16_model_runs_with_fp32_modulation_and_is_not_less_accurate_than_the_stock_block(cpu_calls):
    """BF16 on CPU with the fake op: the op's FP32-modulation contract is met by the wiring, and the fused arithmetic (one rounding
    at the output) lands at least as close to an FP32 run of the same weights as diffusers' BF16 LayerNorm + modulate does.
    """
    truth = run(fo.flux(seed=6))

    def bf16_model(keys):
        model = fo.flux(seed=6).to(torch.bfloat16)
        if keys:
            model.use_fused_ops(**keys)
        latents, t, cond = tm.flux_batch(seed=0, dtype=torch.bfloat16)
        latents.requires_grad_(True)
        cond = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in cond.items()}
        out = model.predict(latents, t.to(torch.bfloat16), cond)
        out.float().pow(2).mean().backward()
        return out.float(), latents.grad.float()

    def rel(a, b):
        return ((a - b).norm() / b.norm()).item()

    stock_out, stock_lat = bf16_model(None)
    cpu_calls.clear()
    fused_out, fused_lat = bf16_model({"ln_modulate": True})
    assert cpu_calls[OP] == CALLS_ALONE
    assert rel(fused_out, truth[0]) <= 1.5 * rel(stock_out, truth[0]) + 1e-3
    assert rel(fused_lat, truth[2]) <= 1.5 * rel(stock_lat, truth[2]) + 1e-2


# ---- per-call fallbacks ------------------------------------------------------------------------------------------


def test_the_real_guard_falls_back_on_cpu(monkeypatch):
    """Without the lifted guard (CUDA + BF16) every call goes to diffusers' forward: the op never runs, results are stock."""
    calls = fo.fake_turbo(monkeypatch)
    install_bsh_ops(monkeypatch, calls)
    want = run(fo.flux(seed=2))
    model = fo.flux(seed=2)
    model.use_fused_ops(ln_modulate=True, adaln_dual=True)
    calls.clear()
    got = run(model)
    assert calls[OP] == 0 and calls["gated_residual_adaln"] == 0
    assert_close_all(got, want)


def test_a_non_contiguous_stream_or_joint_attention_kwargs_fall_back(cpu_calls):
    model = fo.flux(seed=7)
    model.use_fused_ops(ln_modulate=True)
    block = model.transformer_blocks[0]
    img = (
        torch.randn(2, 16, 32).transpose(0, 1).contiguous().transpose(0, 1)
    )  # [B, S, H] with S stride B * H: not contiguous
    assert not img.is_contiguous()
    txt, temb = torch.randn(2, 6, 32), torch.randn(2, 32)
    with torch.no_grad():
        cpu_calls.clear()
        block(img, txt, temb)
        assert cpu_calls[OP] == 0  # fallback
        block(img.contiguous(), txt, temb)
        assert cpu_calls[OP] == 4
        cpu_calls.clear()
        block(
            img.contiguous(), txt, temb, joint_attention_kwargs={"unused": 1}
        )  # diffusers' forward serves it
        assert cpu_calls[OP] == 0


def test_a_block_with_a_hook_or_another_norm_falls_back(cpu_calls):
    model = fo.flux(seed=8)
    model.use_fused_ops(ln_modulate=True)
    single = model.single_transformer_blocks[0]
    handle = single.norm.register_forward_hook(lambda m, i, o: None)  # a hooked norm cannot be bypassed
    h, e, temb = torch.randn(2, 16, 32), torch.randn(2, 6, 32), torch.randn(2, 32)
    with torch.no_grad():
        cpu_calls.clear()
        single(h, e, temb)
        assert cpu_calls[OP] == 0
        handle.remove()
        single(h, e, temb)
        assert cpu_calls[OP] == 1


def test_a_declined_call_says_why_once_in_eager_mode(monkeypatch, declines):
    """Real guard on CPU, so every call declines: each site reports its reason once, a repeated call and a key that is off are
    silent, and a new build reports again."""
    calls = fo.fake_turbo(monkeypatch)
    install_bsh_ops(monkeypatch, calls)
    model = fo.flux(seed=2)
    model.use_fused_ops(ln_modulate=True)
    run(model)
    run(model)
    assert calls[OP] == 0
    assert len(declines) == 2
    assert sum("dual block, ln_modulate" in m for m in declines) == 1
    assert sum("single block, ln_modulate" in m for m in declines) == 1
    assert all("fused_ln_modulate" in m and "not a BF16 CUDA tensor" in m for m in declines)
    declines.clear()
    again = fo.flux(seed=2)
    again.use_fused_ops(ln_modulate=True)  # a new build reports again
    run(again)
    assert len(declines) == 2
    declines.clear()
    off = fo.flux(seed=2)
    off.use_fused_ops(adaln_dual=True)  # the key is off: the dual forward declines as before, without a word
    run(off)
    assert declines == []


def test_a_declined_dual_op_does_not_drop_this_keys_norms(cpu_calls, declines):
    """With both keys, a call the dual op does not take (block 0: its two second norms differ in eps) is served by the forward
    that takes all four norms with this key's op; the other block keeps the dual op."""

    def model_with_eps():
        model = fo.flux(seed=10)
        model.transformer_blocks[0].norm2.eps = 1e-4  # norm2_context keeps 1e-6
        return model

    want = run(model_with_eps())
    model = model_with_eps()
    model.use_fused_ops(ln_modulate=True, adaln_dual=True)
    cpu_calls.clear()
    got = run(model)
    assert dict(cpu_calls) == {
        OP: 4 + 2 * (DUAL_BLOCKS - 1) + SINGLE_BLOCKS,
        "gated_residual_adaln": DUAL_BLOCKS - 1,
    }
    assert_close_all(got, want)
    assert sum("norm2 and norm2_context differ in eps" in m for m in declines) == 1


def test_a_late_shape_decline_of_the_dual_op_costs_no_op_call(monkeypatch, cpu_calls, declines):
    """Turbo's own predicate (exported by a later Turbo) refuses the dual op after the chunks of the first norms are known and
    before any op call: the forward that takes all four norms then serves every dual block, so the op ran exactly as often as
    without the dual key."""
    ops = sys.modules["primus_turbo.pytorch.ops"]
    monkeypatch.setattr(
        ops, "gated_residual_adaln_shape_error", lambda *a: "token count not tiled", raising=False
    )
    want = run(fo.flux(seed=11))
    model = fo.flux(seed=11)
    model.use_fused_ops(ln_modulate=True, adaln_dual=True)
    cpu_calls.clear()
    got = run(model)
    assert dict(cpu_calls) == {OP: CALLS_ALONE}  # no norm1 call wasted, no gated_residual_adaln
    assert_close_all(got, want)
    assert sum("token count not tiled" in m for m in declines) == 1


def test_a_stream_this_keys_op_does_not_take_keeps_the_dual_op(cpu_calls, declines):
    model = fo.flux(seed=12)
    model.use_fused_ops(ln_modulate=True, adaln_dual=True)
    block = model.transformer_blocks[0]
    img = torch.randn(2, 16, 32).transpose(0, 1).contiguous().transpose(0, 1)  # [B, S, H] with S stride B * H
    txt, temb = torch.randn(2, 6, 32), torch.randn(2, 32)
    assert not img.is_contiguous()
    with torch.no_grad():
        cpu_calls.clear()
        got = block(img, txt, temb)
        assert dict(cpu_calls) == {"gated_residual_adaln": 1}  # the dual op took it, this key's op did not
        want = FluxTransformerBlock.forward(block, img, txt, temb)
    for g, w in zip(got, want):
        torch.testing.assert_close(g, w, rtol=1e-4, atol=1e-5)
    assert sum("not a contiguous [B, S, H] tensor" in m for m in declines) == 1


def test_bf16_autocast_runs_the_op_with_the_contract(monkeypatch, cpu_calls, declines):
    """An FP32 model under ``torch.autocast`` (BF16): the embedders' linears make the streams BF16, so the op runs on every
    norm, with a BF16 ``x`` and FP32 modulation (the fake refuses anything else), the residual gradient reaches it through the
    alias, and nothing is declined (a decline would be logged). Only the CUDA half of the guard is lifted; the BF16 half is
    the real one."""
    monkeypatch.setattr(fused_forwards, "_bf16_cuda", lambda x: x.dtype == torch.bfloat16)
    seen = []
    install_bsh_ops(monkeypatch, cpu_calls, seen, x_dtype=torch.bfloat16)

    def autocast_run(model):
        latents, t, cond = tm.flux_batch(seed=0)
        latents.requires_grad_(True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = model.predict(latents, t, cond)
        out = out.float()
        out.pow(2).mean().backward()  # the backward runs outside autocast, as a training step does
        return out.detach(), latents.grad

    truth_out, _, truth_lat = run(fo.flux(seed=14))
    stock_out, stock_lat = autocast_run(fo.flux(seed=14))
    model = fo.flux(seed=14)
    model.use_fused_ops(ln_modulate=True)
    cpu_calls.clear()
    seen.clear()
    fused_out, fused_lat = autocast_run(model)
    assert cpu_calls[OP] == CALLS_ALONE and len(seen) == CALLS_ALONE  # no call was silently dropped
    assert all(
        x_dtype == torch.bfloat16 and scale == shift == torch.float32
        for _, _, x_dtype, scale, shift, *_ in seen
    )
    assert len(_FakeAdaLNModulate.alias_grad_seen) == CALLS_ALONE and all(_FakeAdaLNModulate.alias_grad_seen)
    assert declines == []

    def rel(a, b):
        return ((a - b).norm() / b.norm()).item()

    assert rel(fused_out, truth_out) <= 2.0 * rel(stock_out, truth_out) + 0.05
    assert rel(fused_lat, truth_lat) <= 2.0 * rel(stock_lat, truth_lat) + 0.1


# ---- refusals -----------------------------------------------------------------------------------------------------


def test_turbo_without_the_op_or_without_turbo_is_refused(monkeypatch):
    fo.fake_turbo(monkeypatch)  # no bsh ops
    model = fo.flux()
    with pytest.raises(ValueError, match=f"has no {OP}"):
        model.use_fused_ops(ln_modulate=True)
    assert not any(fused_ops.is_bound(b) for b in fo.fused_ops_blocks(model))  # never half-applied
    for name in ("primus_turbo", "primus_turbo.pytorch", "primus_turbo.pytorch.ops"):
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(ValueError, match="Primus-Turbo is not importable"):
        fo.flux().use_fused_ops(ln_modulate=True)


def test_not_gfx950_is_not_a_refusal(monkeypatch):
    """The op is Triton, not a gfx950 kernel: the key is not gated on the architecture (``fused_adaln`` / ``dual`` are)."""
    calls = fo.fake_turbo(monkeypatch, gfx950=False)
    install_bsh_ops(monkeypatch, calls)
    assert fo.flux().use_fused_ops(ln_modulate=True) == {
        "single_block": SINGLE_BLOCKS,
        "dual_block": DUAL_BLOCKS,
    }
    with pytest.raises(ValueError, match="only on gfx950"):
        fo.flux().use_fused_ops(ln_modulate=True, adaln_dual=True)


@pytest.mark.parametrize("other", [{"gelu": True}, {"gelu": True, "adaln": True}])
def test_it_is_refused_together_with_gelu_and_adaln(cpu_calls, other):
    """``fused_gelu`` / ``fused_adaln`` bind the single block's whole forward (``linear_gelu``): no test covers both."""
    model = fo.flux()
    with pytest.raises(ValueError, match="not supported together"):
        model.use_fused_ops(ln_modulate=True, **other)
    assert not any(fused_ops.is_bound(b) for b in fo.fused_ops_blocks(model))


def test_other_diffusers_forward_instance_forward_and_foreign_norms_are_refused(cpu_calls, monkeypatch):
    model = fo.flux()
    with monkeypatch.context() as m:
        m.setattr(fused_forwards, "digest", lambda fn: "not-the-pinned-digest")
        with pytest.raises(ValueError, match="AdaLayerNormZero.forward"):
            model.use_fused_ops(ln_modulate=True)
    assert not any(fused_ops.is_bound(b) for b in fo.fused_ops_blocks(model))
    model.transformer_blocks[0].forward = lambda *a, **k: None  # e.g. a diffusers context-parallel hook
    with pytest.raises(ValueError, match="already has an instance forward"):
        model.use_fused_ops(ln_modulate=True)

    class Other(type(fo.flux().single_transformer_blocks[0].norm)):
        pass

    model = fo.flux()
    model.single_transformer_blocks[1].norm.__class__ = Other
    with pytest.raises(ValueError, match="not a stock AdaLayerNormZeroSingle"):
        model.use_fused_ops(ln_modulate=True)
    model = fo.flux()
    model.transformer_blocks[1].norm1_context.emb = (
        torch.nn.Identity()
    )  # a timestep embedder: not the Flux norm
    with pytest.raises(ValueError, match="not a stock AdaLayerNormZero"):
        model.use_fused_ops(ln_modulate=True)
    model = fo.flux()
    model.transformer_blocks[0].norm2 = torch.nn.LayerNorm(32, elementwise_affine=True)
    with pytest.raises(ValueError, match="affine-free"):
        model.use_fused_ops(ln_modulate=True)
    assert not any(fused_ops.is_bound(b) for b in fo.fused_ops_blocks(model))


def test_build_hook_refuses_lora_and_other_quantized_precisions(cpu_calls, load):
    """Whatever a tree allows for ``linear: mxfp6``, an FP8 / MXFP8 / MXFP4 precision and LoRA are refused."""
    hook = next(h for h in extension_points.model_build_hooks if h.name == "flux_fused_ops")
    load(**{FLUX: {"fused_ln_modulate": True}, "primus_diffusion_lora": {"rank": 4}})
    with pytest.raises(ValueError, match="not supported with LoRA"):
        hook.apply(fo.flux(), None)
    for linear in ("fp8", "mxfp8", "mxfp4"):
        load(**{FLUX: {"fused_ln_modulate": True}, "primus_diffusion_precision": {"linear": linear}})
        with pytest.raises(ValueError, match="quantized precision"):
            hook.apply(fo.flux(), None)
    load(**{FLUX: {"fused_ln_modulate": True}})
    model = hook.apply(fo.flux(), None)
    assert all(fused_ops.is_bound(b) for b in fo.fused_ops_blocks(model))


def test_gelu_and_adaln_keep_their_refusals_with_any_quantized_precision(cpu_calls, load):
    """The bf16-only paths (``linear_gelu`` needs the stock BF16 nn.Linear) stay refused, alone and with the new key."""
    hook = next(h for h in extension_points.model_build_hooks if h.name == "flux_fused_ops")
    for linear in ("fp8", "mxfp6"):
        for keys in (
            {"fused_gelu": True},
            {"fused_gelu": True, "fused_adaln": True},
            {"fused_gelu": True, "fused_ln_modulate": True},
        ):
            load(**{FLUX: keys, "primus_diffusion_precision": {"linear": linear}})
            with pytest.raises(ValueError, match="quantized precision"):
                hook.apply(fo.flux(), None)


# ---- the trainer's setup refusals --------------------------------------------------------------------------------


def test_trainer_refusal_lists_name_the_key():
    import inspect

    from primus.backends.diffusion.diffusers.trainer import trainer

    source = inspect.getsource(trainer)
    # every place that names the dual key (the tensor / pipeline refusal, the LoRA / context refusal) names this one too
    assert (
        source.count('"primus_diffusion_flux.fused_ln_modulate"')
        == source.count('"primus_diffusion_flux.fused_adaln_dual"')
        > 0
    )


# ---- compile ------------------------------------------------------------------------------------------------------


def test_fullgraph_per_block_compile_traces_the_op_without_a_graph_break(cpu_calls):
    """Dynamo + AOT autograd trace both forwards through the op's autograd Function (aot_eager, ``fullgraph=True``): one graph for
    the dual blocks and one for the single blocks, none again on the second step, values and gradients equal eager.
    """
    torch._dynamo.reset()
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(1)
        return aot_autograd(fw_compiler=lambda g, _: g.forward)(gm, example_inputs)

    eager = fo.flux(seed=9)
    eager.use_fused_ops(ln_modulate=True, adaln_dual=True)
    want = run(eager)
    model = fo.flux(seed=9)
    model.use_fused_ops(ln_modulate=True, adaln_dual=True)
    model.prepare_for_compile()
    chook.apply_compile(model, CompileConfig(enable=True, backend=backend, fullgraph=True, dynamic=False))
    model.train()
    got = run(model)
    assert len(graphs) == 2  # the dual blocks, the single blocks
    assert_close_all(got, want, rtol=1e-4, atol=1e-5)
    run(model)
    assert len(graphs) == 2  # nothing compiles again


def test_fullgraph_compile_of_declined_calls_logs_nothing_and_does_not_break(monkeypatch, declines):
    """Real guard on CPU, so every call declines: the decline path (the reason, the once-only report) must trace under
    ``fullgraph=True`` without a graph break, and a compiled run logs nothing (the report is for eager calls).
    """
    calls = fo.fake_turbo(monkeypatch)
    install_bsh_ops(monkeypatch, calls)
    torch._dynamo.reset()
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(1)
        return aot_autograd(fw_compiler=lambda g, _: g.forward)(gm, example_inputs)

    model = fo.flux(seed=13)
    model.use_fused_ops(ln_modulate=True, adaln_dual=True)
    model.prepare_for_compile()
    chook.apply_compile(model, CompileConfig(enable=True, backend=backend, fullgraph=True, dynamic=False))
    model.train()
    run(model)
    assert len(graphs) == 2 and calls[OP] == 0 and declines == []
