###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Unit tests for primus.backends.deepspeed.argument_builder (CPU only, no deepspeed import)."""

import math
from types import SimpleNamespace

import pytest

from primus.backends.deepspeed.argument_builder import (
    build_deepspeed_args,
    lr_at_step,
)

QWEN_TINY = {"model_type": "qwen3_moe", "hidden_size": 64}


def _params(**kw):
    p = dict(
        train_iters=50,
        micro_batch_size=2,
        global_batch_size=256,
        seq_length=4096,
        lr=1e-5,
        min_lr=0.0,
        lr_warmup_iters=2,
        lr_decay_iters=None,
        lr_decay_style="cosine",
        weight_decay=0.1,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_eps=1e-8,
        clip_grad=1.0,
        hf_config=dict(QWEN_TINY),
        zero_stage=2,
        mock_data=True,
    )
    p.update(kw)
    return p


def test_batch_math_and_core_ds_config():
    args = build_deepspeed_args(_params(), world_size=8)
    assert args.data_parallel_size == 8
    assert args.gradient_accumulation_steps == 16  # 256 / (2 * 8)
    ds = args.ds_config
    assert ds["train_batch_size"] == 256
    assert ds["train_micro_batch_size_per_gpu"] == 2
    assert ds["gradient_accumulation_steps"] == 16
    assert ds["gradient_clipping"] == 1.0
    assert ds["bf16"] == {"enabled": True}
    assert ds["fp16"] == {"enabled": False}
    assert ds["zero_optimization"]["stage"] == 2
    assert ds["zero_optimization"]["overlap_comm"] is True
    assert ds["optimizer"]["type"] == "AdamW"
    assert ds["optimizer"]["params"]["betas"] == [0.9, 0.95]
    assert ds["optimizer"]["params"]["weight_decay"] == 0.1
    assert args.lr_decay_iters == 50  # null -> train_iters


def test_accepts_namespace_params_with_nested_hf_config():
    ns = SimpleNamespace(**_params(hf_config=SimpleNamespace(**QWEN_TINY)))
    args = build_deepspeed_args(ns, world_size=8)
    assert args.hf_config == QWEN_TINY


def test_world_size_from_env(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "4")
    args = build_deepspeed_args(_params(), world_size=None)
    assert args.data_parallel_size == 4 and args.gradient_accumulation_steps == 32


def test_indivisible_batch_rejected():
    with pytest.raises(ValueError, match="divisible"):
        build_deepspeed_args(_params(global_batch_size=100), world_size=8)


@pytest.mark.parametrize("stage", [0, 1, 2, 3])
def test_zero_stage_sections(stage):
    zero = build_deepspeed_args(_params(zero_stage=stage), world_size=8).ds_config["zero_optimization"]
    assert zero["stage"] == stage
    assert ("overlap_comm" in zero) == (stage > 0)
    assert ("stage3_prefetch_bucket_size" in zero) == (stage == 3)


def test_zero_stage_string_from_env_substitution_is_cast():
    assert build_deepspeed_args(_params(zero_stage="3"), world_size=8).zero_stage == 3


def test_invalid_zero_stage():
    with pytest.raises(ValueError, match="zero_stage"):
        build_deepspeed_args(_params(zero_stage=4), world_size=8)


def test_offload_sections():
    args = build_deepspeed_args(
        _params(zero_stage=3, zero_offload_optimizer="cpu", zero_offload_param="cpu"), world_size=8
    )
    zero = args.ds_config["zero_optimization"]
    assert zero["offload_optimizer"] == {"device": "cpu", "pin_memory": True}
    assert zero["offload_param"] == {"device": "cpu", "pin_memory": True}


def test_param_offload_requires_stage3():
    with pytest.raises(ValueError, match="stage 3"):
        build_deepspeed_args(_params(zero_stage=2, zero_offload_param="cpu"), world_size=8)


def test_torch_optimizer_impl_has_no_ds_optimizer_section():
    ds = build_deepspeed_args(_params(optimizer_impl="torch"), world_size=8).ds_config
    assert "optimizer" not in ds
    assert ds["zero_allow_untested_optimizer"] is True


def test_user_deepspeed_config_deep_merged_last():
    args = build_deepspeed_args(
        _params(
            deepspeed_config={
                "zero_optimization": {"reduce_bucket_size": 123, "round_robin_gradients": True},
                "communication_data_type": "bf16",
            }
        ),
        world_size=8,
    )
    zero = args.ds_config["zero_optimization"]
    assert zero["reduce_bucket_size"] == 123  # overridden
    assert zero["round_robin_gradients"] is True  # added
    assert zero["stage"] == 2  # untouched
    assert args.ds_config["communication_data_type"] == "bf16"


@pytest.mark.parametrize(
    "bad, match",
    [
        ({"hf_config": None}, "hf_config"),
        ({"hf_config": {"hidden_size": 8}}, "model_type"),
        ({"train_iters": None}, "train_iters"),
        ({"optimizer_impl": "sgd"}, "optimizer_impl"),
        ({"lr_decay_style": "wsd"}, "lr_decay_style"),
        ({"bf16": True, "fp16": True}, "mutually exclusive"),
    ],
)
def test_validation_errors(bad, match):
    with pytest.raises(ValueError, match=match):
        build_deepspeed_args(_params(**bad), world_size=8)


def test_hf_model_name_without_model_type_ok():
    args = build_deepspeed_args(_params(hf_config=None, hf_model_name_or_path="Qwen/Qwen3-30B-A3B"), world_size=8)
    assert args.hf_model_name_or_path == "Qwen/Qwen3-30B-A3B"


def test_real_data_not_supported_yet():
    with pytest.raises(NotImplementedError):
        build_deepspeed_args(_params(mock_data=False), world_size=8)


# --------------------------------------------------------------------------- #
# LR schedule (Megatron OptimizerParamScheduler semantics)
# --------------------------------------------------------------------------- #


def _sched(**kw):
    base = dict(lr=1.0, min_lr=0.1, lr_warmup_iters=10, lr_decay_iters=110, lr_decay_style="cosine")
    base.update(kw)
    return SimpleNamespace(**base)


def test_lr_warmup_is_linear_from_zero():
    a = _sched()
    assert lr_at_step(0, a) == 0.0
    assert lr_at_step(5, a) == pytest.approx(0.5)
    assert lr_at_step(10, a) == pytest.approx(1.0)


def test_lr_cosine_midpoint_end_and_after():
    a = _sched()
    assert lr_at_step(60, a) == pytest.approx(0.1 + 0.5 * (1 + math.cos(math.pi * 0.5)) * 0.9)
    assert lr_at_step(110, a) == pytest.approx(0.1)
    assert lr_at_step(500, a) == pytest.approx(0.1)


def test_lr_linear_and_constant():
    assert lr_at_step(60, _sched(lr_decay_style="linear")) == pytest.approx(0.1 + 0.5 * 0.9)
    assert lr_at_step(60, _sched(lr_decay_style="constant")) == 1.0


def test_lr_recipe_reaches_min_at_last_iteration():
    # Same schedule as the Qwen3-30B recipe: Megatron logs lr 0.0 at iteration 50.
    args = build_deepspeed_args(_params(), world_size=8)
    assert lr_at_step(50, args) == pytest.approx(0.0)
    assert lr_at_step(2, args) == pytest.approx(1e-5)


def test_trainer_plain_normalizes_namespace_trees():
    # The runtime can hand nested backend args back as SimpleNamespace.
    from primus.backends.deepspeed.deepspeed_pretrain_trainer import _plain

    ns = SimpleNamespace(a=SimpleNamespace(b=[SimpleNamespace(c=1)], d={"e": SimpleNamespace(f=2)}))
    assert _plain(ns) == {"a": {"b": [{"c": 1}], "d": {"e": {"f": 2}}}}
    assert _plain({"x": 1}) == {"x": 1}


# --------------------------------------------------------------------------- #
# DeepSpeed AutoEP (expert parallelism)
# --------------------------------------------------------------------------- #

QWEN_128E = {"model_type": "qwen3_moe", "num_experts": 128}


def test_autoep_off_by_default_has_no_expert_parallel_section():
    args = build_deepspeed_args(_params(), world_size=8)
    assert args.autoep_enabled is False and args.expert_parallel_size == 1
    assert "expert_parallel" not in args.ds_config


def test_autoep_section_generated():
    args = build_deepspeed_args(
        _params(hf_config=QWEN_128E, autoep_enabled=True, expert_parallel_size=8), world_size=8
    )
    assert args.ds_config["expert_parallel"] == {"enabled": True, "autoep_size": 8}
    assert "compile" not in args.ds_config


def test_autoep_preset_and_compile_and_passthrough_options():
    args = build_deepspeed_args(
        _params(
            hf_config=QWEN_128E,
            autoep_enabled=True,
            expert_parallel_size=4,
            autoep_preset="qwen3_moe",
            autoep_compile_non_moe=True,
            deepspeed_config={"expert_parallel": {"gate_up_impl": "fused"}},
        ),
        world_size=8,
    )
    assert args.ds_config["expert_parallel"] == {
        "enabled": True, "autoep_size": 4, "preset_model": "qwen3_moe", "gate_up_impl": "fused",
    }
    assert args.ds_config["compile"] == {"autoep_non_moe": True}


@pytest.mark.parametrize("raw, expected", [("true", True), ("false", False), ("1", True), (0, False), (None, False)])
def test_autoep_enabled_accepts_env_substituted_strings(raw, expected):
    args = build_deepspeed_args(_params(hf_config=QWEN_128E, autoep_enabled=raw), world_size=8)
    assert args.autoep_enabled is expected
    assert ("expert_parallel" in args.ds_config) is expected


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"expert_parallel_size": 8}, "requires autoep_enabled"),
        ({"autoep_enabled": True, "expert_parallel_size": 3}, "data_parallel_size"),
        ({"autoep_enabled": True, "expert_parallel_size": 8, "hf_config": {"model_type": "mixtral", "num_local_experts": 4}}, "number of experts"),
        ({"autoep_enabled": True, "expert_parallel_size": 0}, ">= 1"),
        ({"autoep_compile_non_moe": True}, "requires autoep_enabled"),
        ({"autoep_enabled": True, "autoep_compile_non_moe": True, "zero_stage": 3}, "stages 0-2"),
        ({"autoep_enabled": "maybe"}, "boolean"),
        ({"autoep_turbo_deepep": True}, "requires autoep_enabled"),
        ({"autoep_enabled": True, "expert_parallel_size": 1, "autoep_turbo_deepep": True}, "expert_parallel_size > 1"),
        ({"autoep_enabled": True, "expert_parallel_size": 8, "autoep_turbo_grouped_gemm": True}, "requires autoep_turbo_deepep"),
        ({"profile": True, "profile_step_start": 5, "profile_step_end": 5}, "profile_step_start < profile_step_end"),
        ({"autoep_grouped_gemm_impl": "cutlass"}, "'turbo' or 'gmm'"),
        ({"hf_config": None, "hf_load_pretrained_weights": True}, "model config needs"),
        ({"hf_load_pretrained_weights": True}, "needs hf_model_name_or_path"),
        ({"hf_model_name_or_path": "Qwen/x", "hf_load_pretrained_weights": True, "zero_stage": 3}, "not supported with zero_stage 3"),
    ],
)
def test_autoep_validation(kw, match):
    base = {"hf_config": QWEN_128E}
    base.update(kw)
    with pytest.raises(ValueError, match=match):
        build_deepspeed_args(_params(**base), world_size=8)


def test_turbo_moe_and_profile_options_parsed():
    args = build_deepspeed_args(
        _params(
            hf_config=QWEN_128E,
            autoep_enabled=True,
            expert_parallel_size=8,
            autoep_turbo_deepep="true",
            autoep_turbo_grouped_gemm="1",
            turbo_deepep_num_cu="64",
            autoep_grouped_gemm_impl=" GMM ",
            profile="true",
        ),
        world_size=8,
    )
    assert args.autoep_turbo_deepep is True and args.autoep_turbo_grouped_gemm is True
    assert args.autoep_grouped_gemm_impl == "gmm"
    assert args.turbo_deepep_num_cu == 64
    assert args.profile is True and (args.profile_step_start, args.profile_step_end) == (10, 12)
    # Turbo routing is applied after deepspeed.initialize; the DeepSpeed AutoEP config is untouched.
    assert args.ds_config["expert_parallel"] == {"enabled": True, "autoep_size": 8}


def test_turbo_moe_off_by_default():
    args = build_deepspeed_args(_params(), world_size=8)
    assert args.autoep_turbo_deepep is False and args.autoep_turbo_grouped_gemm is False
    assert args.autoep_grouped_gemm_impl == "turbo"
    assert args.profile is False
