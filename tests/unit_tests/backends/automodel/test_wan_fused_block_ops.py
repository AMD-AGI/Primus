###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
CPU tests for the Wan fused-block options (primus_perf.wan_fused_qk_norm_rope, fused_adaln_ln_bwd, fused_gelu_bwd_bias)
and the kept linear's detached-bias path they rely on.

WHAT THESE ARE DEFENDING:
  - every patch declines unless its flag is set, declines for another configured transformer, and applies when the
    config names Wan or names no class at all;
  - the fused QK-norm path takes only self-attention calls on packed QKV with the shapes its op supports;
  - a kept linear given a detached bias produces no bias gradient (the fused op's backward provides it), and an
    ordinary bias still gets the column sums of the output gradient;
  - on a Primus-Turbo without the ops each switch declines with a warning and leaves diffusers' code in place, and
    with the ops each installs over the diffusers code it re-implements;
  - with the fused QK-norm wrapper installed, a CPU attention call runs diffusers' processor, not the GPU-only op;
  - the fused QK-norm / RoPE processor matches diffusers' processor (GPU only: the Turbo op).
"""

import sys
import types
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from primus.core.patches import PatchContext  # noqa: E402

PATCHES = [
    ("wan_fused_qk_norm_rope_patches", "primus_perf.wan_fused_qk_norm_rope"),
    ("wan_fused_adaln_ln_bwd_patches", "primus_perf.wan_fused_adaln_ln_bwd"),
    ("wan_fused_gelu_bwd_bias_patches", "primus_perf.wan_fused_gelu_bwd_bias"),
]


def _ctx(transformer_cls):
    spec = SimpleNamespace(transformer_cls=transformer_cls) if transformer_cls else None
    params = SimpleNamespace(model=SimpleNamespace(pipeline_spec=spec))
    return PatchContext(
        backend="automodel",
        phase="before_train",
        extra={"module_config": SimpleNamespace(params=params)},
    )


def _condition(module_name):
    import importlib

    return importlib.import_module(f"primus.backends.automodel.patches.{module_name}")._enabled


class TestPatchConditions:
    @pytest.mark.parametrize("module_name,flag", PATCHES)
    def test_off_by_default(self, module_name, flag):
        assert _condition(module_name)(_ctx("WanTransformer3DModel")) is False

    @pytest.mark.parametrize("module_name,flag", PATCHES)
    def test_applies_to_wan(self, module_name, flag, set_option):
        set_option(flag, True)
        assert _condition(module_name)(_ctx("WanTransformer3DModel")) is True

    @pytest.mark.parametrize("module_name,flag", PATCHES)
    def test_declines_another_transformer(self, module_name, flag, set_option):
        set_option(flag, True)
        assert _condition(module_name)(_ctx("FluxTransformer2DModel")) is False

    @pytest.mark.parametrize("module_name,flag", PATCHES)
    def test_applies_when_no_class_is_named(self, module_name, flag, set_option):
        set_option(flag, True)
        assert _condition(module_name)(_ctx(None)) is True


def _attn(heads=40, channels=5120, fused=True, cross=False):
    return SimpleNamespace(
        fused_projections=fused,
        is_cross_attention=cross,
        add_k_proj=None,
        heads=heads,
        norm_q=torch.nn.RMSNorm(channels, eps=1e-6),
        norm_k=torch.nn.RMSNorm(channels, eps=1e-6),
    )


class TestQkNormRopeEligibility:
    def test_a_cpu_input_keeps_the_stock_path(self):
        """The Turbo op takes GPU tensors only, so a CPU call (bf16 included) keeps the stock processor."""
        from primus.backends.automodel.models.wan import fused_qk_norm_rope as f

        hidden, rope = self._args()
        assert f._eligible(_attn(), hidden, None, rope)  # the GPU stand-in qualifies
        cpu = torch.zeros(tuple(hidden.shape), dtype=hidden.dtype)
        assert not f._eligible(_attn(), cpu, None, rope)

    def test_an_identity_norm_is_declined_not_raised(self):
        from primus.backends.automodel.models.wan import fused_qk_norm_rope as f

        hidden, rope = self._args()
        attn = _attn()
        attn.norm_q = torch.nn.Identity()
        assert not f._eligible(attn, hidden, None, rope)

    def _args(self, seq=6, dtype=torch.bfloat16, channels=5120, head_dim=128):
        """A stand-in for GPU hidden states (the check reads only their dtype, ``is_cuda``, rank and shape) and a RoPE
        pair."""
        hidden = SimpleNamespace(
            dtype=dtype, is_cuda=True, shape=torch.Size((2, seq, channels)), dim=lambda: 3
        )
        rope = (torch.zeros(1, seq, 1, head_dim), torch.zeros(1, seq, 1, head_dim))
        return hidden, rope

    @pytest.mark.parametrize(
        "heads, head_dim",
        [(40, 128), (12, 128), (24, 64), (128, 128)],
        ids=["40x128", "12x128", "24x64", "128x128"],
    )
    def test_any_head_layout_the_op_supports_qualifies(self, heads, head_dim):
        from primus.backends.automodel.models.wan import fused_qk_norm_rope as f

        channels = heads * head_dim
        hidden, rope = self._args(channels=channels, head_dim=head_dim)
        assert f._eligible(_attn(heads=heads, channels=channels), hidden, None, rope)

    @pytest.mark.parametrize(
        "heads, head_dim", [(40, 127), (136, 128)], ids=["odd_head_dim", "above_the_channel_limit"]
    )
    def test_a_head_layout_the_op_does_not_support_keeps_the_stock_path(self, heads, head_dim):
        from primus.backends.automodel.models.wan import fused_qk_norm_rope as f

        channels = heads * head_dim
        hidden, rope = self._args(channels=channels, head_dim=head_dim)
        assert not f._eligible(_attn(heads=heads, channels=channels), hidden, None, rope)

    def test_self_attention_on_packed_qkv(self):
        from primus.backends.automodel.models.wan import fused_qk_norm_rope as f

        hidden, rope = self._args()
        assert f._eligible(_attn(), hidden, None, rope)

    @pytest.mark.parametrize(
        "change",
        ["cross", "unfused", "fp32", "heads", "no_rope", "encoder_states"],
    )
    def test_other_calls_keep_the_stock_path(self, change):
        from primus.backends.automodel.models.wan import fused_qk_norm_rope as f

        hidden, rope = self._args(dtype=torch.float32 if change == "fp32" else torch.bfloat16)
        attn = _attn(
            heads=12 if change == "heads" else 40,
            fused=change != "unfused",
            cross=change == "cross",
        )
        encoder = torch.zeros(2, 4, 5120) if change == "encoder_states" else None
        assert not f._eligible(attn, hidden, encoder, None if change == "no_rope" else rope)

    @pytest.mark.parametrize("norm", ["norm_q", "norm_k"])
    @pytest.mark.parametrize("other", ["layer_norm", "subclass", "no_weight", "no_eps"])
    def test_a_norm_that_is_not_the_rms_norm_the_op_computes_keeps_the_stock_path(self, norm, other):
        from primus.backends.automodel.models.wan import fused_qk_norm_rope as f

        class _RMSNorm(torch.nn.RMSNorm):
            pass

        hidden, rope = self._args()
        attn = _attn()
        replacement = {
            "layer_norm": lambda: torch.nn.LayerNorm(5120, eps=1e-6),
            "subclass": lambda: _RMSNorm(5120, eps=1e-6),
            "no_weight": lambda: torch.nn.RMSNorm(5120, eps=1e-6, elementwise_affine=False),
            "no_eps": lambda: torch.nn.RMSNorm(5120),
        }[other]()
        setattr(attn, norm, replacement)
        if other == "no_eps":  # both norms without an explicit eps: equal, but the op needs a number
            attn.norm_q = attn.norm_k = replacement
        assert not f._eligible(attn, hidden, None, rope)

    @pytest.mark.parametrize("norm", ["norm_q", "norm_k"])
    @pytest.mark.parametrize("how", ["forward_hook", "pre_hook", "instance_forward"])
    def test_a_modified_norm_keeps_the_stock_path(self, norm, how):
        """The op reads the norms' weights without calling them, so a hook or an instance forward would be skipped."""
        from primus.backends.automodel.models.wan import fused_qk_norm_rope as f

        hidden, rope = self._args()
        attn = _attn()
        assert f._eligible(attn, hidden, None, rope)
        module = getattr(attn, norm)
        if how == "forward_hook":
            module.register_forward_hook(lambda *a: None)
        elif how == "pre_hook":
            module.register_forward_pre_hook(lambda *a: None)
        else:
            module.forward = module.forward
        assert not f._eligible(attn, hidden, None, rope)


class TestKeptLinearBias:
    def test_a_detached_bias_gets_no_gradient_and_the_weight_gradient_is_unchanged(self):
        from primus.backends.automodel.models.wan import (  # noqa: F401  (registers the op)
            kept_linear,
        )

        torch.manual_seed(0)
        lin = torch.nn.Linear(16, 48)
        ref = torch.nn.Linear(16, 48)
        ref.load_state_dict(lin.state_dict())
        x = torch.randn(2, 5, 16)
        out = torch.ops.primus_automodel.kept_linear(x, lin.weight, lin.bias.detach())
        want = ref(x)
        torch.testing.assert_close(out, want)
        g = torch.randn_like(out)
        out.backward(g)
        want.backward(g)
        assert lin.bias.grad is None
        torch.testing.assert_close(lin.weight.grad, ref.weight.grad)

    def test_a_bias_that_requires_grad_still_gets_the_column_sums(self):
        from primus.backends.automodel.models.wan import kept_linear

        torch.manual_seed(1)
        lin = torch.nn.Linear(8, 12)
        assert kept_linear.route(lin)
        out = lin(torch.randn(3, 4, 8))
        g = torch.randn_like(out)
        out.backward(g)
        torch.testing.assert_close(lin.bias.grad, g.reshape(-1, 12).sum(0))


# --- Primus-Turbo without (or with) the ops -------------------------------------------------------

WAN_TURBO_OPS = (
    "qk_rmsnorm_rope_across_heads",
    "adaln_modulate_bsh",
    "adaln_modulate_bsh_alias",
    "ln_gated_residual_bsh",
    "gelu_tanh_backward_bias",
    "ffn_down_gated_residual",
)


def _fake_turbo(monkeypatch, *names):
    """Stand-ins for ``primus_turbo.pytorch.ops`` with only the ops ``names`` (Primus-Turbo needs a GPU to import)."""
    modules = {
        name: types.ModuleType(name)
        for name in ("primus_turbo", "primus_turbo.pytorch", "primus_turbo.pytorch.ops")
    }
    for name, module in modules.items():
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(modules[parent], child, module)
        monkeypatch.setitem(sys.modules, name, module)
    ops = modules["primus_turbo.pytorch.ops"]
    for name in names:
        setattr(ops, name, lambda *a, **k: None)
    return ops


@pytest.fixture
def wan_classes(monkeypatch):
    """The diffusers attributes the Wan switches replace, restored afterwards, and the FFN-down decision reset."""
    pytest.importorskip("diffusers")
    from diffusers.models import activations
    from diffusers.models.transformers import transformer_wan as tw

    from primus.backends.automodel.models.wan import ffn_down_fused, fused_gelu_bwd_bias

    monkeypatch.setattr(fused_gelu_bwd_bias, "_gelu_bwd_bias", fused_gelu_bwd_bias._gelu_bwd_bias)
    monkeypatch.setattr(tw.WanAttnProcessor, "__call__", tw.WanAttnProcessor.__call__)
    monkeypatch.setattr(tw.WanTransformerBlock, "forward", tw.WanTransformerBlock.forward)
    monkeypatch.setattr(activations.GELU, "forward", activations.GELU.forward)
    monkeypatch.setattr(ffn_down_fused, "_state", {"in_use": False, "op": None})
    return SimpleNamespace(
        processor=tw.WanAttnProcessor, block=tw.WanTransformerBlock, gelu=activations.GELU, ffn=ffn_down_fused
    )


def _switches():
    from primus.backends.automodel.models.wan import (
        ffn_down_fused,
        fused_adaln_ln_bwd,
        fused_gelu_bwd_bias,
        fused_qk_norm_rope,
    )

    return {
        "fused_qk_norm_rope": fused_qk_norm_rope.install,
        "fused_adaln_ln_bwd": fused_adaln_ln_bwd.install,
        "fused_gelu_bwd_bias": fused_gelu_bwd_bias.install,
        "ac_keep_ffn_down_fused": ffn_down_fused.ensure,
    }


def _replaced(classes):
    return (classes.processor.__call__, classes.block.forward, classes.gelu.forward)


def _diffusers_matches_the_pins():
    try:
        from diffusers.models import activations
        from diffusers.models.transformers import transformer_wan as tw
    except ImportError:
        return False
    from primus.backends.automodel.models.flux import pinned_source
    from primus.backends.automodel.models.wan import (
        ffn_down_fused,
        fused_gelu_bwd_bias,
        fused_qk_norm_rope,
    )

    return (
        pinned_source.digest(tw.WanTransformerBlock.forward) == ffn_down_fused.BLOCK_FORWARD_DIGEST
        and pinned_source.digest(tw.WanAttnProcessor.__call__) == fused_qk_norm_rope.PROCESSOR_CALL_DIGEST
        and pinned_source.digest(activations.GELU.forward) == fused_gelu_bwd_bias.GELU_FORWARD_DIGEST
    )


class TestTurboOps:
    @pytest.mark.parametrize(
        "switch",
        ["fused_qk_norm_rope", "fused_adaln_ln_bwd", "fused_gelu_bwd_bias", "ac_keep_ffn_down_fused"],
    )
    def test_a_turbo_without_the_ops_declines_with_a_warning(self, switch, wan_classes, monkeypatch, caplog):
        _fake_turbo(monkeypatch)
        before = _replaced(wan_classes)
        with caplog.at_level("WARNING"):
            assert _switches()[switch]() is False
        assert _replaced(wan_classes) == before
        assert not wan_classes.ffn.in_use()
        assert "not applied" in caplog.text

    def test_a_turbo_that_is_not_importable_declines(self, wan_classes, monkeypatch, caplog):
        monkeypatch.setitem(sys.modules, "primus_turbo", None)
        before = _replaced(wan_classes)
        with caplog.at_level("WARNING"):
            results = [install() for install in _switches().values()]
        assert results == [False] * len(results)
        assert _replaced(wan_classes) == before

    @pytest.mark.skipif(
        not _diffusers_matches_the_pins(), reason="diffusers is not the code the switches pin"
    )
    def test_with_the_ops_every_switch_installs_once(self, wan_classes, monkeypatch):
        _fake_turbo(monkeypatch, *WAN_TURBO_OPS)
        switches = _switches()
        for name in ("fused_qk_norm_rope", "fused_adaln_ln_bwd", "fused_gelu_bwd_bias"):
            assert switches[name]() is True, name
            assert switches[name]() is False, name
        # the fused-LN forward already calls the FFN-down op: ensure() keeps it and decides to use the op
        forward = wan_classes.block.forward
        assert switches["ac_keep_ffn_down_fused"]() is True
        assert wan_classes.block.forward is forward and wan_classes.ffn.in_use()

    @pytest.mark.skipif(
        not _diffusers_matches_the_pins(), reason="diffusers is not the code the switches pin"
    )
    def test_a_cpu_attention_call_keeps_the_stock_processor(self, wan_classes, monkeypatch, set_option):
        """With the wrapper installed and the option on, a bf16 Wan self-attention call on CPU tensors runs
        diffusers' processor: the Turbo op takes GPU tensors only, and this stand-in raises if it is called.
        """
        from diffusers.models.transformers import transformer_wan as tw

        from primus.backends.automodel.models.wan import fused_qk_norm_rope

        ops = _fake_turbo(monkeypatch, "qk_rmsnorm_rope_across_heads")

        def gpu_only(*args, **kwargs):
            raise RuntimeError("qk_rmsnorm_rope_across_heads takes GPU tensors only")

        ops.qk_rmsnorm_rope_across_heads = gpu_only
        torch.manual_seed(0)
        attn = tw.WanAttention(dim=256, heads=2, dim_head=128, eps=1e-6, processor=tw.WanAttnProcessor())
        attn.fuse_projections()
        attn = attn.to(torch.bfloat16)
        seq = 8
        hidden = torch.randn(2, seq, 256, dtype=torch.bfloat16)
        angles = torch.randn(seq, 64)
        rope = tuple(
            t.repeat_interleave(2, dim=-1).view(1, seq, 1, 128) for t in (angles.cos(), angles.sin())
        )
        with torch.no_grad():
            stock = attn(hidden, None, None, rope)
            set_option("primus_perf.wan_fused_qk_norm_rope", True)
            assert fused_qk_norm_rope.install() is True
            out = attn(hidden, None, None, rope)
        assert torch.equal(out, stock)


def _rope(seq, head_dim=128):
    angles = torch.randn(seq, head_dim // 2)
    cos = angles.cos().repeat_interleave(2, dim=-1).view(1, seq, 1, head_dim)
    sin = angles.sin().repeat_interleave(2, dim=-1).view(1, seq, 1, head_dim)
    return cos.cuda(), sin.cuda()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (the Turbo op)")
@pytest.mark.parametrize("dim, heads", [(5120, 40), (1536, 12)], ids=["40x128", "12x128"])
def test_fused_qk_norm_rope_matches_the_stock_processor(monkeypatch, set_option, dim, heads):
    """The replaced processor against diffusers' on Wan's head layouts, output and gradients; with the option turned
    off for a later job, the stock processor again."""
    pytest.importorskip("diffusers")
    try:
        import primus_turbo.pytorch.ops as ops
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"primus_turbo unavailable: {exc}")
    if not hasattr(ops, "qk_rmsnorm_rope_across_heads"):
        pytest.skip("primus_turbo without qk_rmsnorm_rope_across_heads")
    from diffusers.models.transformers import transformer_wan as tw

    from primus.backends.automodel.models.wan import fused_qk_norm_rope

    monkeypatch.setattr(tw.WanAttnProcessor, "__call__", tw.WanAttnProcessor.__call__)
    torch.manual_seed(0)
    attn = tw.WanAttention(dim=dim, heads=heads, dim_head=128, eps=1e-6, processor=tw.WanAttnProcessor())
    attn.fuse_projections()
    attn = attn.to("cuda", torch.bfloat16)
    with torch.no_grad():  # non-trivial norm weights
        attn.norm_q.weight.uniform_(0.5, 1.5)
        attn.norm_k.weight.uniform_(0.5, 1.5)
    seq = 64
    hidden = torch.randn(2, seq, dim, dtype=torch.bfloat16, device="cuda")
    rope = _rope(seq)

    def run():
        for p in attn.parameters():
            p.grad = None
        x = hidden.clone().requires_grad_()
        out = attn(x, None, None, rope)
        torch.manual_seed(1)
        out.backward(torch.randn_like(out))
        return out.detach(), x.grad, {n: p.grad for n, p in attn.named_parameters() if p.grad is not None}

    calls = []
    op = ops.qk_rmsnorm_rope_across_heads

    def counted(*args, **kwargs):
        calls.append(True)
        return op(*args, **kwargs)

    monkeypatch.setattr(ops, "qk_rmsnorm_rope_across_heads", counted)
    set_option("primus_perf.wan_fused_qk_norm_rope", True)
    out_ref, dx_ref, grads_ref = run()
    assert fused_qk_norm_rope.install() is True
    out_new, dx_new, grads_new = run()
    assert calls
    tol = dict(rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(out_new, out_ref, **tol)
    torch.testing.assert_close(dx_new, dx_ref, **tol)
    assert grads_new.keys() == grads_ref.keys()
    for name, ref in grads_ref.items():
        denom = ref.float().norm().clamp_min(1e-6)
        assert (grads_new[name].float() - ref.float()).norm() / denom < 3e-2, name

    set_option("primus_perf.wan_fused_qk_norm_rope", False)
    calls.clear()
    out_off, _, _ = run()
    assert not calls
    assert torch.equal(out_off, out_ref)
