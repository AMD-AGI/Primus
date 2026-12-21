# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""megatron.mistral_large4.turbo_frozen_weights: frozen weights skip Primus-Turbo's wgrad bridge (CPU)."""

import sys
from types import SimpleNamespace

import pytest
import torch

# isort: split
# the modules under test import Megatron-LM: skip (not error) where it is not installed
pytest.importorskip("megatron.core")
# isort: split

import primus.backends.megatron.patches.mistral_large4_turbo_frozen_patches as frozen_patches
from primus.backends.megatron.patches.mistral_large4_turbo_frozen_patches import (
    _wants_turbo_frozen_weights_patch,
    patch_mistral_large4_turbo_frozen_weights,
    skip_frozen_bridge,
    skip_frozen_fuse_pattern,
    wrap_turbo_targets,
)
from primus.core.patches import PatchContext


def _bridge(x, weight, buf, fuse_wgrad_accum=False):
    return ("bridged", x, buf, fuse_wgrad_accum)


def test_frozen_weight_is_not_bridged():
    wrapped = skip_frozen_bridge(_bridge)
    frozen = torch.nn.Parameter(torch.zeros(2, 2), requires_grad=False)
    x, buf = object(), object()
    assert wrapped(x, frozen, buf, fuse_wgrad_accum=True) == (x, buf)


def test_trainable_weight_is_bridged():
    wrapped = skip_frozen_bridge(_bridge)
    weight = torch.nn.Parameter(torch.zeros(2, 2))
    x, buf = object(), object()
    assert wrapped(x, weight, buf, fuse_wgrad_accum=True) == ("bridged", x, buf, True)


def test_fuse_pattern_off_for_frozen_weight():
    wrapped = skip_frozen_fuse_pattern(lambda config, weight, grouped=False: "megatron")
    cfg = SimpleNamespace(gradient_accumulation_fusion=True)
    assert wrapped(cfg, torch.nn.Parameter(torch.zeros(2), requires_grad=False), grouped=True) is None
    assert wrapped(cfg, torch.nn.Parameter(torch.zeros(2)), grouped=True) == "megatron"


def test_wrapping_is_idempotent():
    once = skip_frozen_bridge(_bridge)
    assert skip_frozen_bridge(once) is once
    f = skip_frozen_fuse_pattern(lambda c, w: None)
    assert skip_frozen_fuse_pattern(f) is f


TURBO = "primus.backends.megatron.core.extensions.primus_turbo"


def _ctx(model_type, fp8="e4m3", fp4=None):
    return PatchContext(
        backend="megatron",
        phase="before_train",
        extra={
            "module_config": SimpleNamespace(
                params=SimpleNamespace(model_type=model_type, enable_primus_turbo=True, fp8=fp8, fp4=fp4)
            )
        },
    )


def test_condition_is_this_model_only(monkeypatch):
    """This model's FP8 / FP4 run with Primus-Turbo only (pub-18b1e0cb0c): BF16, Turbo off or
    another model is untouched."""
    import primus.backends.megatron.patches.mistral_large4_turbo_frozen_patches as m

    monkeypatch.setattr(m, "turbo_enabled", lambda args: True)
    assert _wants_turbo_frozen_weights_patch(_ctx("mistral_large4"))
    assert _wants_turbo_frozen_weights_patch(_ctx("mistral_large4", fp8=None, fp4="nvfp4"))
    assert not _wants_turbo_frozen_weights_patch(_ctx("mistral_large4", fp8=None))
    assert not _wants_turbo_frozen_weights_patch(_ctx("gpt"))
    monkeypatch.setattr(m, "turbo_enabled", lambda args: False)
    assert not _wants_turbo_frozen_weights_patch(_ctx("mistral_large4"))


def test_registered_patch_wraps_both_turbo_targets(monkeypatch):
    """The registered patch body on a stand-in Turbo module: both private targets are wrapped."""
    fake = SimpleNamespace(
        __name__=TURBO,
        _bridge_weight_grad=_bridge,
        _fuse_wgrad_accum_pattern=lambda config, weight, grouped=False: "megatron",
    )
    monkeypatch.setitem(sys.modules, TURBO, fake)
    import primus.backends.megatron.core.extensions as ext

    monkeypatch.setattr(ext, "primus_turbo", fake, raising=False)
    wrapped = patch_mistral_large4_turbo_frozen_weights(_ctx("mistral_large4"))
    assert wrapped == ["_bridge_weight_grad", "_fuse_wgrad_accum_pattern"]
    frozen = torch.nn.Parameter(torch.zeros(2), requires_grad=False)
    x, buf = object(), object()
    assert fake._bridge_weight_grad(x, frozen, buf) == (x, buf)
    assert fake._fuse_wgrad_accum_pattern(SimpleNamespace(), frozen) is None


def test_missing_target_is_warned_not_reported(monkeypatch):
    warnings, infos = [], []
    monkeypatch.setattr(frozen_patches, "warning_rank_0", lambda m, *a, **k: warnings.append(m))
    monkeypatch.setattr(frozen_patches, "log_rank_0", lambda m, *a, **k: infos.append(m))
    fake = SimpleNamespace(__name__=TURBO, _bridge_weight_grad=_bridge)
    assert wrap_turbo_targets(fake) == ["_bridge_weight_grad"]
    assert len(warnings) == 1 and "_fuse_wgrad_accum_pattern" in warnings[0]
    assert len(infos) == 1 and "_bridge_weight_grad" in infos[0] and "_fuse_wgrad" not in infos[0]
    warnings.clear(), infos.clear()
    assert wrap_turbo_targets(SimpleNamespace(__name__=TURBO)) == []
    assert len(warnings) == 1 and not infos


def test_missing_target_raises_when_experts_are_frozen(monkeypatch):
    """pub-fd133fcfc1: a run that freezes the routed experts fails fast on a missing target, and
    nothing is wrapped (no partial wrap)."""
    fake = SimpleNamespace(__name__=TURBO, _bridge_weight_grad=_bridge)
    with pytest.raises(RuntimeError, match="_fuse_wgrad_accum_pattern"):
        wrap_turbo_targets(fake, required=True)
    assert fake._bridge_weight_grad is _bridge


def test_turbo_extension_still_defines_the_targets():
    """Drift check without Primus-Turbo installed: the extension's source defines both private targets at
    module level, so a rename there fails here instead of leaving the patch without effect."""
    import ast
    from pathlib import Path

    import primus

    src = Path(primus.__file__).parent / "backends/megatron/core/extensions/primus_turbo.py"
    defined = {n.name for n in ast.parse(src.read_text()).body if isinstance(n, ast.FunctionDef)}
    for name, _ in frozen_patches._TARGETS:
        assert name in defined, name


def test_a_broken_turbo_extension_raises_with_its_cause(monkeypatch):
    """pub-bddb4d1c2e: the condition found primus_turbo, so an ImportError of the extension is a
    broken install: raised with its message, not swallowed."""
    monkeypatch.setitem(sys.modules, TURBO, None)  # import of the extension raises ImportError
    with pytest.raises(ImportError, match="fails to import"):
        patch_mistral_large4_turbo_frozen_weights(_ctx("mistral_large4"))


@pytest.mark.parametrize(
    "fp8,want",
    [("e4m3", True), ("hybrid", True), ("false", False), ("none", False), ("", False), (None, False)],
)
def test_fp8_text_is_read_as_a_format(monkeypatch, fp8, want):
    """pub-8b80a0010d: an env-substituted 'false' / 'none' is not an FP8 run."""
    monkeypatch.setattr(frozen_patches, "turbo_enabled", lambda args: True)
    assert _wants_turbo_frozen_weights_patch(_ctx("mistral_large4", fp8=fp8)) is want
