###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""examples/megatron/configs/MI355X/muse_Spark_Open_816B_A42B-BF16-sft.yaml resolves (Primus's own YAML loader) to
the settings it was measured with, and they stay consistent: grad ownership only with the fused expert wgrad,
the FlyDSL expert wgrad within its 64 local experts, the validated one-node TP 1 layout."""

from pathlib import Path

import pytest

RECIPE = (
    Path(__file__).resolve().parents[3]
    / "examples"
    / "megatron"
    / "configs"
    / "MI355X"
    / "muse_Spark_Open_816B_A42B-BF16-sft.yaml"
)
ENV_KEYS = ("PRIMUS_TP", "PRIMUS_PP", "PRIMUS_EP", "PRIMUS_ENABLE_TURBO", "PRIMUS_USE_TURBO_DEEPEP")


@pytest.fixture
def recipe(monkeypatch):
    from primus.core.config.yaml_loader import parse_yaml

    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    return parse_yaml(str(RECIPE))


def test_the_turbo_settings(recipe):
    o = recipe["modules"]["post_trainer"]["overrides"]
    assert o["enable_primus_turbo"] is True and o["use_turbo_grouped_gemm"] is True
    assert o["turbo_grouped_gemm_backend"] == "bf16:flydsl"
    assert o["turbo_grouped_gemm_wgrad_accum_fusion"] is True
    assert o["use_turbo_attention"] is True and o.get("turbo_attention_backend", "default") == "default"
    assert o["use_turbo_deepep"] is False
    for flag in (
        "muse_spark_compile_norms",
        "muse_spark_norm_wgrad_accum",
        "muse_spark_fused_qk_norm_rope",
        "muse_spark_triton_softcap",
        "grad_accum_batch_small",
    ):
        assert o[flag] is True, flag


def test_grad_ownership_goes_with_the_fused_expert_wgrad(recipe):
    env = recipe["env"]
    o = recipe["modules"]["post_trainer"]["overrides"]
    ownership = env.get("PRIMUS_TURBO_GRAD_OWNERSHIP") == "1"
    assert ownership == (env.get("PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT") == "1")
    assert ownership and o["turbo_grouped_gemm_wgrad_accum_fusion"] is True
    assert env["PRIMUS_FUSED_ADAM_CLIP"] == "1" and env["PRIMUS_FUSED_ADAM_BF16_WRITEBACK"] == "1"


def test_the_default_layout_is_the_validated_one(recipe):
    o = recipe["modules"]["post_trainer"]["overrides"]
    assert o["tensor_model_parallel_size"] == 1 and o["pipeline_model_parallel_size"] == 1
    assert o["expert_model_parallel_size"] == 8 and o["expert_tensor_parallel_size"] == 1
    # 256 experts: EP >= 4 keeps the gfx950 FlyDSL expert wgrad within its 64 local experts
    assert 256 // o["expert_model_parallel_size"] <= 64
