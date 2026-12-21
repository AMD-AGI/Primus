###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Unit tests for the ROCm-safe attention_backend patch.

These verify the patched ``LanguageModule._set_attention_backend`` (Megatron's
language models) and ``DiffusionModule._set_attention_backend`` (Primus's Flux
base class, which keeps its own copy of the check) reconcile the selected
backend with the image's baked ``NVTE_*_ATTN`` env vars the way ROCm needs
(override/respect rather than assert-crash), without needing a GPU.
"""

import os
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("megatron")

import megatron.core.transformer.utils as transformer_utils
from megatron.core.models.common.language_module.language_module import LanguageModule
from megatron.core.transformer.enums import AttnBackend

import primus.backends.megatron.patches.attention_backend_patches as patch_mod
from primus.backends.megatron.core.models.common.diffusion_module.diffusion_module import (
    DiffusionModule,
)

_NVTE = ("NVTE_FLASH_ATTN", "NVTE_FUSED_ATTN", "NVTE_UNFUSED_ATTN")
_FLAG = "_primus_attention_backend_patched"


def _method_applier(cls):
    return lambda config: cls._set_attention_backend(SimpleNamespace(config=config))


@pytest.fixture(params=["language", "diffusion"])
def patched_set_attention_backend(request, monkeypatch):
    """Apply the patch and yield ``apply(config)`` for one model family; restore upstream afterwards.

    Older Megatron selects the backend in ``LanguageModule._set_attention_backend``;
    Megatron-LM main moved it to the free function ``transformer.utils.set_attention_backend``,
    imported by name into the model modules. ``DiffusionModule`` has the method on every version.
    """
    monkeypatch.setattr(patch_mod, "log_rank_0", lambda *a, **k: None)

    classes = [DiffusionModule]
    if hasattr(LanguageModule, "_set_attention_backend"):
        classes.append(LanguageModule)
    saved_methods = {cls: cls.__dict__.get("_set_attention_backend") for cls in classes}
    for cls in classes:
        monkeypatch.delattr(cls, _FLAG, raising=False)

    original_fn = getattr(transformer_utils, "set_attention_backend", None)
    holders = [
        module
        for module in list(sys.modules.values())
        if original_fn is not None
        and getattr(module, "__dict__", {}).get("set_attention_backend") is original_fn
    ]

    patch_mod.patch_attention_backend(None)
    try:
        if request.param == "diffusion":
            yield _method_applier(DiffusionModule)
        elif hasattr(LanguageModule, "_set_attention_backend"):
            yield _method_applier(LanguageModule)
        else:
            yield transformer_utils.set_attention_backend
    finally:
        for cls, method in saved_methods.items():
            if method is not None:
                cls._set_attention_backend = method
            if _FLAG in cls.__dict__:
                delattr(cls, _FLAG)
        for module in holders:
            module.set_attention_backend = original_fn


def _run(apply, monkeypatch, backend, baked):
    # Simulate the ROCm image's baked NVTE_*_ATTN before model construction.
    for name in _NVTE:
        monkeypatch.delenv(name, raising=False)
    for name, value in baked.items():
        monkeypatch.setenv(name, value)

    # batch_invariant_mode / flash_attention_version are read by Megatron-LM main.
    apply(
        SimpleNamespace(attention_backend=backend, batch_invariant_mode=False, flash_attention_version=None)
    )

    return tuple(os.environ.get(name) for name in _NVTE)


# The Primus ROCm images bake NVTE_FLASH_ATTN=0 / NVTE_FUSED_ATTN=1.
_BAKED = {"NVTE_FLASH_ATTN": "0", "NVTE_FUSED_ATTN": "1"}


def test_auto_respects_baked_flash_off(patched_set_attention_backend, monkeypatch):
    # "auto" must NOT force NVTE_FLASH_ATTN=1 (that is what crashes stock
    # megatron); it fills only the unset var, leaving the baked FLASH=0.
    assert _run(patched_set_attention_backend, monkeypatch, AttnBackend.auto, _BAKED) == ("0", "1", "1")


def test_unfused_overrides_baked_fused(patched_set_attention_backend, monkeypatch):
    # An explicit backend wins over the baked defaults (FUSED 1 -> 0), where
    # stock megatron would assert-crash.
    assert _run(patched_set_attention_backend, monkeypatch, AttnBackend.unfused, _BAKED) == ("0", "0", "1")


def test_fused_sets_expected_combination(patched_set_attention_backend, monkeypatch):
    assert _run(patched_set_attention_backend, monkeypatch, AttnBackend.fused, _BAKED) == ("0", "1", "0")


def test_local_disables_all(patched_set_attention_backend, monkeypatch):
    assert _run(patched_set_attention_backend, monkeypatch, AttnBackend.local, _BAKED) == ("0", "0", "0")


def test_auto_fills_unset_vars_with_clean_env(patched_set_attention_backend, monkeypatch):
    # Without baked values, auto behaves like upstream: everything enabled.
    assert _run(patched_set_attention_backend, monkeypatch, AttnBackend.auto, {}) == ("1", "1", "1")


def test_patch_is_idempotent(patched_set_attention_backend, monkeypatch):
    # The runner may apply before_train patches more than once; the second call
    # must not wrap the wrapper (or touch the upstream method it saved).
    patched_method = DiffusionModule.__dict__["_set_attention_backend"]
    patch_mod.patch_attention_backend(None)
    assert DiffusionModule.__dict__["_set_attention_backend"] is patched_method
    assert _run(patched_set_attention_backend, monkeypatch, AttnBackend.fused, _BAKED) == ("0", "1", "0")


@pytest.mark.parametrize("backend", [AttnBackend.auto, AttnBackend.local])
def test_unpatched_diffusion_module_rejects_baked_env(monkeypatch, backend):
    # The failure this patch fixes: the stock DiffusionModule check raises on the
    # image's baked values (auto: FLASH=0; local: FUSED=1) before the model is built.
    for name in _NVTE:
        monkeypatch.delenv(name, raising=False)
    for name, value in _BAKED.items():
        monkeypatch.setenv(name, value)
    if DiffusionModule.__dict__.get(_FLAG, False):
        pytest.skip("rocm_safe patch already applied in this process")
    with pytest.raises(ValueError, match="NVTE_"):
        _method_applier(DiffusionModule)(SimpleNamespace(attention_backend=backend))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
