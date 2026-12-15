###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

from types import SimpleNamespace

import pytest

from primus.backends.megatron.patches.args import rocm_arg_validation
from primus.backends.megatron.patches.args.rocm_arg_validation import (
    ALLOC_CONF_ENVS,
    validate_cross_entropy_exclusivity,
    validate_turbo_attention_backend,
    validate_turbo_deepep_fp8_dispatch,
    validate_turbo_deepep_fp8_dispatch_followups,
    validate_turbo_fp8_permute,
    validate_turbo_grouped_gemm_with_muon,
    validate_turbo_grouped_gemm_without_padding,
    warn_turbo_grouped_gemm_without_expandable_segments,
)


def _no_padding_args(**overrides):
    values = {
        "turbo_grouped_gemm_without_padding": True,
        "enable_primus_turbo": True,
        "use_turbo_grouped_gemm": True,
        "fp8": "e4m3",
        "fp8_recipe": "tensorwise",
        "fp4": False,
        "moe_router_padding_for_quantization": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_cross_entropy_exclusivity_rejects_turbo_with_deferred():
    with pytest.raises(ValueError, match="mutually exclusive"):
        validate_cross_entropy_exclusivity(
            SimpleNamespace(deferred_cross_entropy=True, use_turbo_cross_entropy=True)
        )


@pytest.mark.parametrize(("deferred", "turbo"), [(True, False), (False, True), (False, False)])
def test_cross_entropy_exclusivity_allows_one(deferred, turbo):
    validate_cross_entropy_exclusivity(
        SimpleNamespace(deferred_cross_entropy=deferred, use_turbo_cross_entropy=turbo)
    )


def test_turbo_grouped_gemm_without_padding_accepts_tensorwise_fp8():
    validate_turbo_grouped_gemm_without_padding(_no_padding_args())


@pytest.mark.parametrize(
    "overrides",
    [
        {"fp8_recipe": "blockwise"},
        {"fp8_recipe": "mxfp8"},
        {"fp8": None, "fp8_recipe": None, "fp4": "e2m1", "fp4_recipe": "mxfp4"},
        {"fp8": None, "fp8_recipe": None, "fp4": False},
    ],
)
def test_turbo_grouped_gemm_without_padding_accepts_all_supported_precision_modes(overrides):
    validate_turbo_grouped_gemm_without_padding(_no_padding_args(**overrides))


def test_turbo_grouped_gemm_without_padding_disabled_is_noop():
    validate_turbo_grouped_gemm_without_padding(SimpleNamespace())


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"enable_primus_turbo": False}, "requires enable_primus_turbo"),
        ({"use_turbo_grouped_gemm": False}, "requires enable_primus_turbo"),
        (
            {"moe_router_padding_for_quantization": True},
            "requires moe_router_padding_for_quantization=False",
        ),
    ],
)
def test_turbo_grouped_gemm_without_padding_rejects_unsupported_config(overrides, message):
    with pytest.raises(ValueError, match=message):
        validate_turbo_grouped_gemm_without_padding(_no_padding_args(**overrides))


def _muon_args(**overrides):
    values = dict(
        optimizer="muon",
        enable_primus_turbo=True,
        use_turbo_grouped_gemm=True,
        moe_grouped_gemm=True,
        num_experts=8,
        turbo_sync_free_moe_stage=0,
    )
    return SimpleNamespace(**{**values, **overrides})


@pytest.fixture
def turbo_installed(monkeypatch):
    monkeypatch.setattr(rocm_arg_validation, "_primus_turbo_installed", lambda: True)


@pytest.mark.parametrize("optimizer", ["muon", "dist_muon", "adaptive_muon"])
def test_turbo_grouped_gemm_rejects_muon(turbo_installed, optimizer):
    with pytest.raises(ValueError, match="use_turbo_grouped_gemm=false.$"):
        validate_turbo_grouped_gemm_with_muon(_muon_args(optimizer=optimizer))


@pytest.mark.parametrize("freq", [1, 2, [0, 1, 0, 0]])
def test_turbo_grouped_gemm_with_muon_rejects_any_moe_layer(turbo_installed, freq):
    with pytest.raises(ValueError, match="use_turbo_grouped_gemm=false.$"):
        validate_turbo_grouped_gemm_with_muon(_muon_args(moe_layer_freq=freq))


@pytest.mark.parametrize("stage", [2, 3])
def test_turbo_grouped_gemm_with_muon_advises_sync_free_stage(turbo_installed, stage):
    with pytest.raises(ValueError, match="turbo_sync_free_moe_stage below 2"):
        validate_turbo_grouped_gemm_with_muon(_muon_args(turbo_sync_free_moe_stage=stage))


@pytest.mark.parametrize(
    "overrides",
    [
        {"optimizer": "adam"},
        {"use_turbo_grouped_gemm": False},
        {"enable_primus_turbo": False},
        {"num_experts": None},
        {"moe_grouped_gemm": False},
        {"moe_layer_freq": [0, 0, 0, 0]},
    ],
)
def test_turbo_grouped_gemm_with_muon_allows_other_configs(turbo_installed, overrides):
    validate_turbo_grouped_gemm_with_muon(_muon_args(**overrides))


def test_turbo_grouped_gemm_with_muon_allows_missing_turbo(monkeypatch):
    """Without primus_turbo the experts fall back to TE, which Muon trains."""
    monkeypatch.setattr(rocm_arg_validation, "_primus_turbo_installed", lambda: False)
    validate_turbo_grouped_gemm_with_muon(_muon_args())


def _fp8_permute_args(**overrides):
    values = {
        "turbo_fp8_permute": True,
        "enable_primus_turbo": True,
        "use_turbo_deepep": True,
        "turbo_fused_grouped_gemm": True,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"recompute_granularity": "full", "recompute_modules": ["moe_act"]},
        {"recompute_granularity": "selective", "recompute_modules": ["core_attn"]},
        {"recompute_granularity": "selective", "recompute_modules": None},
    ],
)
def test_turbo_fp8_permute_accepts_supported_config(overrides):
    validate_turbo_fp8_permute(_fp8_permute_args(**overrides))


def test_turbo_fp8_permute_disabled_is_noop():
    validate_turbo_fp8_permute(SimpleNamespace())
    validate_turbo_fp8_permute(SimpleNamespace(turbo_fp8_permute=False, use_turbo_deepep=False))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"enable_primus_turbo": False}, "requires enable_primus_turbo=True"),
        ({"use_turbo_deepep": False}, "requires use_turbo_deepep=True"),
        ({"turbo_fused_grouped_gemm": False}, "requires turbo_fused_grouped_gemm=True"),
        (
            {"recompute_granularity": "selective", "recompute_modules": ["core_attn", "moe_act"]},
            "does not support recompute of moe_act",
        ),
    ],
)
def test_turbo_fp8_permute_rejects_unsupported_config(overrides, message):
    with pytest.raises(ValueError, match=message):
        validate_turbo_fp8_permute(_fp8_permute_args(**overrides))


def test_xattention_backend_needs_turbo_attention():
    turbo = dict(enable_primus_turbo=True, use_turbo_attention=True)
    validate_turbo_attention_backend(SimpleNamespace())
    validate_turbo_attention_backend(SimpleNamespace(turbo_attention_backend="default"))
    # Primus-Turbo's own backends are only read by its attention, like turbo_gemm_backend by its GEMMs
    validate_turbo_attention_backend(SimpleNamespace(turbo_attention_backend="fp8:triton,other:flydsl"))
    validate_turbo_attention_backend(SimpleNamespace(turbo_attention_backend="xattention", **turbo))
    validate_turbo_attention_backend(SimpleNamespace(turbo_attention_backend=" XAttention ", **turbo))
    with pytest.raises(ValueError, match="requires enable_primus_turbo=True"):
        validate_turbo_attention_backend(
            SimpleNamespace(turbo_attention_backend="xattention", use_turbo_attention=True)
        )
    with pytest.raises(ValueError, match="requires use_turbo_attention=True"):
        validate_turbo_attention_backend(
            SimpleNamespace(turbo_attention_backend="xattention", enable_primus_turbo=True)
        )
    # the keys this backend had in review select nothing now, so they are refused rather than ignored
    for removed in (dict(use_xattention=True), dict(use_xattention=False), dict(xattention_precision="fp8")):
        with pytest.raises(ValueError, match="has been removed; set turbo_attention_backend=xattention"):
            validate_turbo_attention_backend(SimpleNamespace(**removed, **turbo))
    # one backend for the run: its precision is enable_turbo_attention_float8's
    with pytest.raises(ValueError, match="cannot be combined with other backends"):
        validate_turbo_attention_backend(
            SimpleNamespace(turbo_attention_backend="fp8:xattention,other:flydsl", **turbo)
        )


@pytest.fixture
def captured_warnings(monkeypatch):
    for env in ALLOC_CONF_ENVS:
        monkeypatch.delenv(env, raising=False)
    messages = []
    monkeypatch.setattr(rocm_arg_validation, "warning_rank_0", messages.append)
    return messages


def test_turbo_grouped_gemm_without_expandable_segments_warns(captured_warnings):
    warn_turbo_grouped_gemm_without_expandable_segments(SimpleNamespace(use_turbo_grouped_gemm=True))
    assert len(captured_warnings) == 1
    assert "PYTORCH_HIP_ALLOC_CONF=expandable_segments:True" in captured_warnings[0]


@pytest.mark.parametrize("env", ALLOC_CONF_ENVS)
@pytest.mark.parametrize(
    "conf", ["expandable_segments:True", "max_split_size_mb:512, expandable_segments:True"]
)
def test_turbo_grouped_gemm_with_expandable_segments_is_silent(captured_warnings, monkeypatch, env, conf):
    monkeypatch.setenv(env, conf)
    warn_turbo_grouped_gemm_without_expandable_segments(SimpleNamespace(use_turbo_grouped_gemm=True))
    assert captured_warnings == []


def test_expandable_segments_false_still_warns(captured_warnings, monkeypatch):
    monkeypatch.setenv("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:False")
    warn_turbo_grouped_gemm_without_expandable_segments(SimpleNamespace(use_turbo_grouped_gemm=True))
    assert len(captured_warnings) == 1


@pytest.mark.parametrize("args", [SimpleNamespace(), SimpleNamespace(use_turbo_grouped_gemm=False)])
def test_no_turbo_grouped_gemm_does_not_warn(captured_warnings, args):
    warn_turbo_grouped_gemm_without_expandable_segments(args)
    assert captured_warnings == []


def _fp8_dispatch_args(**overrides):
    values = dict(
        turbo_deepep_fp8_dispatch=True,
        enable_primus_turbo=True,
        use_turbo_deepep=True,
        use_turbo_grouped_gemm=True,
        turbo_grouped_gemm_without_padding=True,
        turbo_fused_grouped_gemm=False,
        turbo_fp8_permute=False,
        fp8="hybrid",
        fp8_recipe="tensorwise",
    )
    return SimpleNamespace(**{**values, **overrides})


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"turbo_grouped_gemm_without_padding": False, "turbo_fused_grouped_gemm": True},
        {"fine_grained_activation_offloading": True, "offload_modules": ["moe_act"]},
        {"recompute_granularity": "selective", "recompute_modules": ["mlp"]},
    ],
)
def test_turbo_deepep_fp8_dispatch_accepts_unpadded_or_fused_experts(overrides):
    validate_turbo_deepep_fp8_dispatch(_fp8_dispatch_args(**overrides))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"use_turbo_deepep": False}, "requires use_turbo_deepep"),
        ({"use_turbo_grouped_gemm": False}, "requires use_turbo_grouped_gemm"),
        ({"turbo_grouped_gemm_without_padding": False}, "Fp8Padding"),
        ({"turbo_fp8_permute": True}, "turbo_fp8_permute=False"),
        ({"fp8": None}, "requires fp8"),
        ({"fp8_recipe": "blockwise"}, "fp8_recipe=tensorwise"),
        ({"fp8_recipe": "mxfp8"}, "fp8_recipe=tensorwise"),
        ({"fp8_recipe": "delayed"}, "fp8_recipe=tensorwise"),
        ({"enable_primus_turbo": False}, "requires enable_primus_turbo"),
        ({"recompute_granularity": "selective", "recompute_modules": ["moe_act"]}, "recompute of moe_act"),
        ({"moe_router_padding_for_quantization": True}, "moe_router_padding_for_quantization"),
        ({"moe_apply_probs_on_input": True}, "moe_apply_probs_on_input"),
        (
            {"fine_grained_activation_offloading": True, "offload_modules": ["expert_fc1"]},
            "offload of expert_fc1",
        ),
    ],
)
def test_turbo_deepep_fp8_dispatch_rejects_unsupported_config(overrides, message):
    with pytest.raises(ValueError, match=message):
        validate_turbo_deepep_fp8_dispatch(_fp8_dispatch_args(**overrides))


@pytest.mark.parametrize("option", ["turbo_deepep_fp8_dispatch_bwd", "turbo_deepep_fp8_early_amax"])
def test_turbo_deepep_fp8_dispatch_followups_require_fp8_dispatch(option):
    validate_turbo_deepep_fp8_dispatch_followups(
        SimpleNamespace(turbo_deepep_fp8_dispatch=True, **{option: True})
    )
    with pytest.raises(ValueError, match="requires turbo_deepep_fp8_dispatch"):
        validate_turbo_deepep_fp8_dispatch_followups(
            SimpleNamespace(turbo_deepep_fp8_dispatch=False, **{option: True})
        )
