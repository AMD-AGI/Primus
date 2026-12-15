###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""fp8_output_proj_tensorwise: the LM-head predicate, its rebinding, and the class GPTModel builds."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

pytest.importorskip("megatron")
pytest.importorskip("transformer_engine")

from megatron.core import fp8_utils
from megatron.core.extensions.transformer_engine import TELMHeadColumnParallelLinear

from primus.backends.megatron.patches.fp8_output_proj_tensorwise_patches import (
    make_predicate,
    patch_fp8_output_proj_tensorwise,
)
from primus.core.patches import PatchContext


def _cfg(fp8="hybrid", fp8_recipe="tensorwise", fp8_output_proj=False):
    return SimpleNamespace(fp8=fp8, fp8_recipe=fp8_recipe, fp8_output_proj=fp8_output_proj)


def _ctx(**params):
    params.setdefault("fp8_output_proj_tensorwise", True)
    return PatchContext(
        backend="megatron",
        phase="before_train",
        extra={"module_config": SimpleNamespace(params=SimpleNamespace(**params))},
    )


def test_predicate():
    pred = make_predicate(fp8_utils.is_mxfp8_output_proj_active)
    assert pred(_cfg())
    assert pred(_cfg(fp8_recipe=SimpleNamespace(value="tensorwise")))
    assert pred(_cfg(fp8="e4m3"))
    assert pred(_cfg(fp8_recipe="mxfp8", fp8_output_proj=True))  # Megatron's own case stays
    assert not pred(_cfg(fp8=None))
    assert not pred(_cfg(fp8_recipe="delayed"))
    assert not pred(_cfg(fp8_recipe="blockwise"))


def test_patch_rebinds_gpt_model_import(monkeypatch):
    import megatron.core.models.gpt.gpt_model as gpt_model

    original = fp8_utils.is_mxfp8_output_proj_active
    monkeypatch.setattr(fp8_utils, "is_mxfp8_output_proj_active", original)
    monkeypatch.setattr(gpt_model, "is_mxfp8_output_proj_active", original)
    importer = ModuleType("_primus_fp8_head_importer")
    importer.is_mxfp8_output_proj_active = original
    monkeypatch.setitem(sys.modules, importer.__name__, importer)

    patch_fp8_output_proj_tensorwise(_ctx(fp8="hybrid", fp8_recipe="tensorwise"))

    patched = fp8_utils.is_mxfp8_output_proj_active
    assert patched is not original
    assert gpt_model.is_mxfp8_output_proj_active is patched
    assert importer.is_mxfp8_output_proj_active is patched
    assert patched(_cfg())
    # a second run keeps the same predicate (no double wrapping)
    patch_fp8_output_proj_tensorwise(_ctx(fp8="hybrid", fp8_recipe="tensorwise"))
    assert fp8_utils.is_mxfp8_output_proj_active is patched


@pytest.mark.parametrize("fp8, recipe", [(None, "tensorwise"), ("hybrid", "delayed"), ("hybrid", "mxfp8")])
def test_patch_refuses_other_recipes(fp8, recipe):
    with pytest.raises(ValueError, match="fp8_output_proj_tensorwise needs"):
        patch_fp8_output_proj_tensorwise(_ctx(fp8=fp8, fp8_recipe=recipe))


def test_te_lm_head_accepts_tensorwise_after_patch(monkeypatch):
    """The class checks the module predicate in its constructor; its refusals still apply."""
    original = fp8_utils.is_mxfp8_output_proj_active
    monkeypatch.setattr(fp8_utils, "is_mxfp8_output_proj_active", original)
    kwargs = dict(input_size=8, output_size=16, config=_cfg(), init_method=lambda w: None)
    with pytest.raises(RuntimeError, match="only valid"):
        TELMHeadColumnParallelLinear(**kwargs)
    monkeypatch.setattr(fp8_utils, "is_mxfp8_output_proj_active", make_predicate(original))
    with pytest.raises(ValueError, match="skip_weight_param_allocation"):
        TELMHeadColumnParallelLinear(**kwargs, skip_weight_param_allocation=True)
