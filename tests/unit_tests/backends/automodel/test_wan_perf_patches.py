###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Unit tests for the Wan performance patches (primus_wan.skip_zero_dropout, primus_wan.compact_cross_kv).

WHAT THESE ARE DEFENDING:
  Every ``*_patches.py`` module is imported for every run, so each condition must decline unless
  its flag is set, decline for another configured transformer, and apply when the config names Wan
  or names no class at all. The zero-dropout skip must return the input only for ``p == 0`` and
  leave every other dropout alone. The cross-attention compaction must remove ``to_k`` / ``to_v``
  only from fused modules that have ``to_kv`` and no ``to_qkv`` (cross-attention), after
  AutoModel's own pass, and count what it removed.
"""

import sys
from types import ModuleType, SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from primus.core.patches import PatchContext  # noqa: E402

WAN_PATCHES = [
    ("wan_zero_dropout_patches", "primus_wan.skip_zero_dropout"),
    ("wan_compact_cross_kv_patches", "primus_wan.compact_cross_kv"),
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


class TestWanPatchConditions:
    @pytest.mark.parametrize("module_name,flag", WAN_PATCHES)
    def test_off_by_default(self, module_name, flag):
        assert _condition(module_name)(_ctx("WanTransformer3DModel")) is False

    @pytest.mark.parametrize("module_name,flag", WAN_PATCHES)
    def test_applies_to_wan(self, module_name, flag, set_option):
        set_option(flag, True)
        assert _condition(module_name)(_ctx("WanTransformer3DModel")) is True

    @pytest.mark.parametrize("module_name,flag", WAN_PATCHES)
    def test_declines_another_transformer(self, module_name, flag, set_option):
        set_option(flag, True)
        assert _condition(module_name)(_ctx("FluxTransformer2DModel")) is False

    @pytest.mark.parametrize("module_name,flag", WAN_PATCHES)
    def test_applies_when_no_class_is_named(self, module_name, flag, set_option):
        set_option(flag, True)
        assert _condition(module_name)(_ctx(None)) is True


@pytest.fixture
def stock_dropout(monkeypatch, set_option):
    """nn.Dropout.forward restored after the test; the option on."""
    monkeypatch.setattr(torch.nn.Dropout, "forward", torch.nn.Dropout.forward)
    set_option("primus_wan.skip_zero_dropout", True)


class TestZeroDropout:
    def test_zero_dropout_returns_its_input(self, stock_dropout):
        from primus.backends.automodel.models.wan import zero_dropout

        assert zero_dropout.install() is True
        x = torch.randn(4, 8)
        assert torch.nn.Dropout(p=0.0).train()(x) is x

    def test_other_dropouts_unchanged(self, stock_dropout):
        from primus.backends.automodel.models.wan import zero_dropout

        zero_dropout.install()
        torch.manual_seed(0)
        out = torch.nn.Dropout(p=0.5).train()(torch.ones(1000))
        assert 0 < int((out == 0).sum()) < 1000
        x = torch.randn(4, 8)
        torch.testing.assert_close(torch.nn.Dropout(p=0.5).eval()(x), x)

    def test_install_is_idempotent(self, stock_dropout):
        from primus.backends.automodel.models.wan import zero_dropout

        assert zero_dropout.install() is True
        assert zero_dropout.install() is False


def _fake_pipeline_module():
    """A stand-in for AutoModel's auto_diffusion_pipeline: its compaction removes to_q / to_k / to_v
    from modules with to_qkv (self-attention), as AutoModel does."""
    adp = ModuleType("nemo_automodel._diffusers.auto_diffusion_pipeline")

    def _remove_child_module(module, name):
        child = getattr(module, name, None)
        if child is None:
            return 0
        delattr(module, name)
        return sum(p.numel() for p in child.parameters())

    def _compact_fused_qkv_projection_modules(module, module_name):
        modules = parameters = 0
        for child in list(module.modules()):
            if getattr(child, "fused_projections", False) and hasattr(child, "to_qkv"):
                for name in ("to_q", "to_k", "to_v"):
                    n = _remove_child_module(child, name)
                    if n:
                        modules += 1
                        parameters += n
        return modules, parameters

    adp._remove_child_module = _remove_child_module
    adp._compact_fused_qkv_projection_modules = _compact_fused_qkv_projection_modules
    return adp


class WanAttention(torch.nn.Module):
    """Named like diffusers' Wan attention, which is all the compaction touches."""


def _attention(fused, cross, dim=4, cls=None):
    m = (cls or WanAttention)()
    m.fused_projections = fused
    for name in ("to_q", "to_k", "to_v"):
        setattr(m, name, torch.nn.Linear(dim, dim))
    if cross:
        m.to_kv = torch.nn.Linear(dim, 2 * dim)
    else:
        m.to_qkv = torch.nn.Linear(dim, 3 * dim)
    return m


@pytest.fixture
def fake_pipeline(monkeypatch, set_option):
    set_option("primus_wan.compact_cross_kv", True)
    adp = _fake_pipeline_module()
    for name in ("nemo_automodel", "nemo_automodel._diffusers"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or ModuleType(name))
    monkeypatch.setitem(sys.modules, adp.__name__, adp)
    monkeypatch.setattr(
        sys.modules["nemo_automodel._diffusers"], "auto_diffusion_pipeline", adp, raising=False
    )
    return adp


def test_a_later_job_with_zero_dropout_off_gets_the_stock_forward(stock_dropout, set_option, monkeypatch):
    from primus.backends.automodel.models.wan import zero_dropout

    stock, calls = torch.nn.Dropout.forward, []

    def spy(self, input):
        calls.append(self.p)
        return stock(self, input)

    monkeypatch.setattr(torch.nn.Dropout, "forward", spy)
    assert zero_dropout.install() is True
    x = torch.randn(4, 8)
    assert torch.nn.Dropout(p=0.0).train()(x) is x
    assert calls == [], "skipped while the option is on"
    set_option("primus_wan.skip_zero_dropout", False)
    torch.testing.assert_close(torch.nn.Dropout(p=0.0).train()(x), x)
    assert calls == [0.0], "the stock forward runs once the option is off"


class TestCompactCrossKV:
    def test_removes_cross_attention_to_k_to_v(self, fake_pipeline):
        from primus.backends.automodel.models.wan import compact_cross_kv

        assert compact_cross_kv.install() is True
        block = torch.nn.Module()
        block.attn1 = _attention(fused=True, cross=False)
        block.attn2 = _attention(fused=True, cross=True)
        modules, parameters = fake_pipeline._compact_fused_qkv_projection_modules(block, "block")
        # Self-attention: AutoModel's pass removes to_q / to_k / to_v; cross-attention: this patch
        # removes to_k / to_v and keeps to_q and to_kv.
        assert not any(hasattr(block.attn1, n) for n in ("to_q", "to_k", "to_v"))
        assert hasattr(block.attn2, "to_q") and hasattr(block.attn2, "to_kv")
        assert not hasattr(block.attn2, "to_k") and not hasattr(block.attn2, "to_v")
        assert modules == 5
        assert parameters == 5 * (4 * 4 + 4)

    def test_leaves_unfused_modules(self, fake_pipeline):
        from primus.backends.automodel.models.wan import compact_cross_kv

        compact_cross_kv.install()
        attn = _attention(fused=False, cross=True)
        assert fake_pipeline._compact_fused_qkv_projection_modules(attn, "attn") == (0, 0)
        assert hasattr(attn, "to_k") and hasattr(attn, "to_v")

    def test_install_is_idempotent(self, fake_pipeline):
        from primus.backends.automodel.models.wan import compact_cross_kv

        assert compact_cross_kv.install() is True
        assert compact_cross_kv.install() is False


def test_a_later_job_with_compaction_off_keeps_cross_attention_k_v(fake_pipeline, set_option):
    from primus.backends.automodel.models.wan import compact_cross_kv

    assert compact_cross_kv.install() is True
    set_option("primus_wan.compact_cross_kv", False)
    attn = _attention(fused=True, cross=True)
    assert fake_pipeline._compact_fused_qkv_projection_modules(attn, "attn") == (0, 0)
    assert hasattr(attn, "to_k") and hasattr(attn, "to_v")


def test_compaction_leaves_other_models_attention_alone(fake_pipeline):
    from primus.backends.automodel.models.wan import compact_cross_kv

    assert compact_cross_kv.install() is True
    attn = _attention(fused=True, cross=True, cls=torch.nn.Module)
    assert fake_pipeline._compact_fused_qkv_projection_modules(attn, "attn") == (0, 0)
    assert hasattr(attn, "to_k") and hasattr(attn, "to_v")


def test_compact_cross_kv_against_the_real_automodel_module(monkeypatch, set_option):
    """The patch wraps two private AutoModel functions; this catches an upstream rename or signature change."""
    import inspect

    adp = pytest.importorskip("nemo_automodel._diffusers.auto_diffusion_pipeline")
    from primus.backends.automodel.models.wan import compact_cross_kv

    set_option("primus_wan.compact_cross_kv", True)

    for name in ("_compact_fused_qkv_projection_modules", "_remove_child_module"):
        assert callable(getattr(adp, name, None)), f"AutoModel no longer has {name}"
        assert len(inspect.signature(getattr(adp, name)).parameters) == 2, f"{name} changed its signature"
    # Restored after the test.
    monkeypatch.setattr(
        adp, "_compact_fused_qkv_projection_modules", adp._compact_fused_qkv_projection_modules
    )
    assert compact_cross_kv.install() is True
    attn = _attention(fused=True, cross=True)
    modules, parameters = adp._compact_fused_qkv_projection_modules(attn, "attn")
    assert not hasattr(attn, "to_k") and not hasattr(attn, "to_v")
    assert hasattr(attn, "to_q") and hasattr(attn, "to_kv")
    assert modules >= 2 and parameters >= 2 * (4 * 4 + 4)
