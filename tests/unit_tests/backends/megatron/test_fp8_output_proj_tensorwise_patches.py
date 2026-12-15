###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""fp8_output_proj_tensorwise: the registered patch and its condition, the refusals at start, the
LM-head predicate, its rebinding, and the class GPTModel builds. The first two groups need neither
Megatron nor TE; the rest skip without them."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from primus.backends.megatron.patches import (
    fp8_output_proj_tensorwise_patches as patch_mod,
)
from primus.backends.megatron.patches.fp8_output_proj_tensorwise_patches import (
    check_args,
    make_predicate,
    patch_fp8_output_proj_tensorwise,
)
from primus.core.patches import PatchContext, PatchRegistry


def _cfg(fp8="hybrid", fp8_recipe="tensorwise", fp8_output_proj=False):
    return SimpleNamespace(fp8=fp8, fp8_recipe=fp8_recipe, fp8_output_proj=fp8_output_proj)


def _args(**overrides):
    values = dict(
        first_last_layers_bf16=False,
        fp8_output_proj_tensorwise=True,
        fp8="hybrid",
        fp8_recipe="tensorwise",
        model_type="gpt",
        untie_embeddings_and_output_weights=True,
        defer_embedding_wgrad_compute=False,
        mtp_detach_heads=False,
        enable_fused_linear_ce=False,
    )
    values.update(overrides)
    return values


def _ctx(**overrides):
    return PatchContext(
        backend="megatron",
        phase="before_train",
        extra={"module_config": SimpleNamespace(params=SimpleNamespace(**_args(**overrides)))},
    )


# ─── Registration and start-time refusals (no Megatron needed) ─────────────────


def test_patch_is_registered_for_before_train():
    patch = PatchRegistry.get(patch_mod._PATCH_KEY)
    assert patch is not None
    assert (patch.backend, patch.phase) == ("megatron", "before_train")


@pytest.mark.parametrize(
    "value, enabled",
    [
        (True, True),
        ("true", True),
        ("1", True),
        (False, False),
        ("false", False),
        ("0", False),
        (None, False),
    ],
)
def test_condition_reads_the_flag(value, enabled):
    assert (
        bool(PatchRegistry.get(patch_mod._PATCH_KEY).condition(_ctx(fp8_output_proj_tensorwise=value)))
        is enabled
    )


def test_check_args_accepts_the_supported_config(monkeypatch):
    monkeypatch.delenv("FUSED_LINEAR_CE", raising=False)
    check_args(SimpleNamespace(**_args()))
    check_args(SimpleNamespace(**_args(fp8_recipe="Fp8Recipe.tensorwise", model_type=None)))


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"fp8": None}, "needs fp8"),
        ({"fp8_recipe": "delayed"}, "fp8_recipe: tensorwise"),
        ({"fp8_recipe": "mxfp8"}, "fp8_recipe: tensorwise"),
        ({"fp8_recipe": "blockwise"}, "fp8_recipe: tensorwise"),
        ({"model_type": "deepseek_v4"}, "model_type 'deepseek_v4'"),
        ({"model_type": "mamba"}, "model_type 'mamba'"),
        ({"untie_embeddings_and_output_weights": False}, "untie_embeddings_and_output_weights"),
        ({"defer_embedding_wgrad_compute": True}, "defer_embedding_wgrad_compute"),
        ({"mtp_detach_heads": True}, "mtp_detach_heads"),
        ({"enable_fused_linear_ce": True}, "chunked linear cross-entropy"),
        ({"first_last_layers_bf16": True}, "first_last_layers_bf16"),
    ],
)
def test_check_args_refuses_what_would_not_run_fp8(monkeypatch, overrides, message):
    monkeypatch.delenv("FUSED_LINEAR_CE", raising=False)
    with pytest.raises(ValueError, match=message):
        check_args(SimpleNamespace(**_args(**overrides)))


def test_check_args_refuses_the_fused_linear_ce_env(monkeypatch):
    monkeypatch.setenv("FUSED_LINEAR_CE", "1")
    with pytest.raises(ValueError, match="chunked linear cross-entropy"):
        check_args(SimpleNamespace(**_args()))


@pytest.mark.parametrize("fp8, recipe", [(None, "tensorwise"), ("hybrid", "delayed"), ("hybrid", "mxfp8")])
def test_patch_stops_the_run_on_a_refusal(fp8, recipe):
    """run_patches swallows an Exception from a patch; the refusal must be a SystemExit."""
    with pytest.raises(SystemExit, match="fp8_output_proj_tensorwise needs") as raised:
        patch_fp8_output_proj_tensorwise(_ctx(fp8=fp8, fp8_recipe=recipe))
    assert isinstance(raised.value.__cause__, ValueError)


# ─── Megatron's predicate, its rebinding and the TE head ─────────────────────────


@pytest.fixture
def fp8_utils():
    pytest.importorskip("megatron.core")
    from megatron.core import fp8_utils

    if not hasattr(fp8_utils, "is_mxfp8_output_proj_active"):
        pytest.skip("this Megatron has no is_mxfp8_output_proj_active")
    return fp8_utils


def test_predicate(fp8_utils):
    from megatron.core.extensions.transformer_engine import HAVE_TE

    pred = make_predicate(fp8_utils.is_mxfp8_output_proj_active)
    assert not pred(_cfg(fp8=None))
    assert not pred(_cfg(fp8_recipe="delayed"))
    assert not pred(_cfg(fp8_recipe="blockwise"))
    assert pred(_cfg()) is HAVE_TE
    assert pred(_cfg(fp8_recipe=SimpleNamespace(value="tensorwise"))) is HAVE_TE
    assert pred(_cfg(fp8="e4m3")) is HAVE_TE


def test_patch_refuses_a_megatron_without_the_predicate(monkeypatch, fp8_utils):
    monkeypatch.delattr(fp8_utils, "is_mxfp8_output_proj_active")
    with pytest.raises(RuntimeError, match="is_mxfp8_output_proj_active"):
        patch_mod.check_environment()
    with pytest.raises(SystemExit, match="is_mxfp8_output_proj_active"):
        patch_fp8_output_proj_tensorwise(_ctx())


def test_patch_rebinds_gpt_model_import(monkeypatch, fp8_utils):
    pytest.importorskip("transformer_engine")
    import megatron.core.models.gpt.gpt_model as gpt_model

    monkeypatch.setattr(patch_mod, "check_environment", lambda: None)
    original = fp8_utils.is_mxfp8_output_proj_active
    # The patch rebinds every module that holds the predicate; restore all of them afterwards.
    for module in list(sys.modules.values()):
        if isinstance(module, ModuleType) and vars(module).get("is_mxfp8_output_proj_active") is original:
            monkeypatch.setattr(module, "is_mxfp8_output_proj_active", original)
    monkeypatch.setattr(gpt_model, "is_mxfp8_output_proj_active", original)
    importer = ModuleType("_primus_fp8_head_importer")
    importer.is_mxfp8_output_proj_active = original
    monkeypatch.setitem(sys.modules, importer.__name__, importer)

    patch_fp8_output_proj_tensorwise(_ctx())

    patched = fp8_utils.is_mxfp8_output_proj_active
    assert patched is not original
    assert gpt_model.is_mxfp8_output_proj_active is patched
    assert importer.is_mxfp8_output_proj_active is patched
    assert patched(_cfg())
    # a second run keeps the same predicate (no double wrapping)
    patch_fp8_output_proj_tensorwise(_ctx())
    assert fp8_utils.is_mxfp8_output_proj_active is patched


def test_te_lm_head_accepts_tensorwise_after_patch(monkeypatch, fp8_utils):
    """The class checks the module predicate in its constructor; its refusals still apply."""
    pytest.importorskip("transformer_engine")
    from megatron.core.extensions.transformer_engine import TELMHeadColumnParallelLinear

    original = fp8_utils.is_mxfp8_output_proj_active
    monkeypatch.setattr(fp8_utils, "is_mxfp8_output_proj_active", original)
    kwargs = dict(input_size=8, output_size=16, config=_cfg(), init_method=lambda w: None)
    with pytest.raises(RuntimeError, match="only valid"):
        TELMHeadColumnParallelLinear(**kwargs)
    monkeypatch.setattr(fp8_utils, "is_mxfp8_output_proj_active", make_predicate(original))
    with pytest.raises(ValueError, match="skip_weight_param_allocation"):
        TELMHeadColumnParallelLinear(**kwargs, skip_weight_param_allocation=True)
