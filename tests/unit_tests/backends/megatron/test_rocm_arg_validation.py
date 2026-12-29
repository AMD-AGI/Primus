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
    validate_eval_micro_batch_size,
    validate_moe_replica,
    validate_turbo_attention_backend,
    validate_turbo_deepep_worst_case_recv,
    validate_turbo_fp8_permute,
    validate_turbo_grouped_gemm_with_muon,
    validate_turbo_grouped_gemm_without_padding,
    validate_turbo_mega_moe_balance,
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


def _worst_case_recv_args(**overrides):
    values = {
        "turbo_deepep_worst_case_recv": True,
        "enable_primus_turbo": True,
        "use_turbo_deepep": True,
        "use_turbo_grouped_gemm": True,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _balance_args(**overrides):
    values = dict(
        turbo_mega_moe_balance=True,
        use_turbo_mega_moe=True,
        turbo_mega_moe_precision="bf16",
        turbo_mega_moe_balance_slots=4,
        turbo_mega_moe_balance_max_lend=8,
        add_bias_linear=False,
        enable_primus_turbo=True,
        bf16=True,
        expert_model_parallel_size=4,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_turbo_deepep_worst_case_recv_accepts_supported_config():
    validate_turbo_deepep_worst_case_recv(_worst_case_recv_args())


def test_turbo_deepep_worst_case_recv_disabled_is_noop():
    validate_turbo_deepep_worst_case_recv(SimpleNamespace())
    validate_turbo_deepep_worst_case_recv(SimpleNamespace(turbo_deepep_worst_case_recv=False))


@pytest.mark.parametrize("missing", ["enable_primus_turbo", "use_turbo_deepep", "use_turbo_grouped_gemm"])
def test_turbo_deepep_worst_case_recv_rejects_missing_turbo_path(missing):
    with pytest.raises(ValueError, match=f"requires {missing}=True"):
        validate_turbo_deepep_worst_case_recv(_worst_case_recv_args(**{missing: False}))


def test_turbo_deepep_worst_case_recv_rejects_other_eval_micro_batch_size():
    args = SimpleNamespace(micro_batch_size=1, eval_micro_batch_size=2, turbo_deepep_worst_case_recv=True)
    with pytest.raises(ValueError, match="turbo_deepep_worst_case_recv=True"):
        validate_eval_micro_batch_size(args)
    validate_eval_micro_batch_size(
        SimpleNamespace(micro_batch_size=1, eval_micro_batch_size=1, turbo_deepep_worst_case_recv=True)
    )


def test_turbo_mega_moe_balance_off_is_noop():
    validate_turbo_mega_moe_balance(SimpleNamespace())
    validate_turbo_mega_moe_balance(SimpleNamespace(turbo_mega_moe_balance=False, use_turbo_mega_moe=False))


def test_turbo_mega_moe_balance_accepts_bf16_mega_moe(monkeypatch):
    monkeypatch.setattr("primus.core.utils.gpu_arch.is_gfx1250", lambda: True)
    validate_turbo_mega_moe_balance(_balance_args())
    validate_turbo_mega_moe_balance(_balance_args(turbo_mega_moe_balance_max_lend=0))


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"use_turbo_mega_moe": False}, "requires use_turbo_mega_moe"),
        ({"turbo_mega_moe_precision": "mxfp8"}, "turbo_mega_moe_precision=bf16"),
        ({"add_bias_linear": True}, "add_bias_linear"),
        ({"enable_primus_turbo": False}, "enable_primus_turbo"),
        ({"bf16": False}, "bf16=True"),
        ({"expert_model_parallel_size": 1}, "expert_model_parallel_size"),
        ({"expert_model_parallel_size": 16}, "expert_model_parallel_size"),
        ({"model_type": "deepseek_v4"}, "deepseek_v4"),
        ({"tensor_model_parallel_size": 2}, "tensor_model_parallel_size"),
        ({"cuda_graph_impl": "local"}, "CUDA graphs"),
        ({"enable_cuda_graph": True}, "CUDA graphs"),
        ({"delay_wgrad_compute": True}, "delay_wgrad_compute"),
        ({"patch_zero_bubble": True}, "patch_zero_bubble"),
        ({"patch_primus_pipeline": True}, "patch_primus_pipeline"),
        ({"enable_odc_lb_mini": True}, "enable_odc_lb_mini"),
        ({"turbo_mega_moe_balance_slots": 0}, "turbo_mega_moe_balance_slots"),
        ({"turbo_mega_moe_balance_max_lend": -1}, "turbo_mega_moe_balance_max_lend"),
        ({"gfx1250": False}, "needs a gfx1250"),
    ],
)
def test_turbo_mega_moe_balance_rejects_unsupported(monkeypatch, overrides, match):
    overrides = dict(overrides)
    gfx1250 = overrides.pop("gfx1250", True)
    monkeypatch.setattr("primus.core.utils.gpu_arch.is_gfx1250", lambda: gfx1250)
    with pytest.raises(ValueError, match=match):
        validate_turbo_mega_moe_balance(_balance_args(**overrides))


@pytest.mark.parametrize(
    ("backend", "ok"),
    [
        ("default", True),
        ("triton", True),
        ("TRITON", True),
        ("bf16:triton,fp8:ck", True),
        ("other:triton", True),
        ("fp8:ck", True),  # BF16 left to the default choice
        ("ck", False),
        ("bf16:hipblaslt,fp8:triton", False),
        ("fp8:triton,other:ck", False),
    ],
)
def test_moe_replica_bf16_backend(backend, ok):
    args = _replica_args(turbo_grouped_gemm_backend=backend)
    if ok:
        validate_moe_replica(args)
    else:
        with pytest.raises(ValueError, match="BF16 backend"):
            validate_moe_replica(args)


def _dsv3_replica_args(**overrides):
    # DeepSeek-V3: 3 dense layers and 58 MoE layers, hidden 7168, expert FFN 2048 with SwiGLU, BF16 main_grad
    values = dict(
        hidden_size=7168,
        moe_ffn_hidden_size=2048,
        swiglu=True,
        num_layers=61,
        moe_layer_freq=[0] * 3 + [1] * 58,
        params_dtype="torch.bfloat16",
        accumulate_allreduce_grads_in_fp32=False,
    )
    values.update(overrides)
    return _replica_args(**values)


def test_moe_replica_slot_memory():
    expert = 2 * 2048 * 7168 + 2048 * 7168  # fc1 + fc2
    per_slot_layer = expert * (2 + 2)  # BF16 weights and gradients
    assert rocm_arg_validation.moe_replica_slot_bytes(_dsv3_replica_args()) == 58 * 4 * per_slot_layer
    assert rocm_arg_validation.moe_replica_slot_bytes(_dsv3_replica_args(moe_replica_slots=32)) == (
        58 * 32 * per_slot_layer
    )
    # gradients in fp32, as the owners' main_grad
    fp32_grads = _dsv3_replica_args(accumulate_allreduce_grads_in_fp32=True)
    assert rocm_arg_validation.moe_replica_slot_bytes(fp32_grads) == 58 * 4 * expert * (2 + 4)


@pytest.mark.parametrize(
    "freq,mtp,want",
    [(1, 0, 4), ([0, 1, 1, 1], 1, 4), ([1, 1, 1, 0], 1, 3), ("([0]*1+[1]*3)", 0, 3), (None, 0, 4)],
)
def test_moe_replica_slot_memory_counts_moe_layers(freq, mtp, want):
    args = SimpleNamespace(num_layers=4, moe_layer_freq=freq, mtp_num_layers=mtp)
    assert rocm_arg_validation._num_moe_layers(args) == want


@pytest.mark.parametrize("freq", [[1, 1, 1], 0, [1, 2, 1, 1]])
def test_moe_replica_slot_memory_rejects_bad_layer_patterns(freq):
    # the shared moe_layer_pattern rules: a list of num_layers 0/1 entries or an int >= 1
    with pytest.raises(ValueError, match="moe_layer_freq"):
        rocm_arg_validation._num_moe_layers(SimpleNamespace(num_layers=4, moe_layer_freq=freq))


def test_moe_replica_memory_is_logged_without_touching_cuda(monkeypatch):
    def no_cuda(*args, **kwargs):
        raise AssertionError("validation runs before Megatron sets the device")

    for name in ("is_available", "current_device", "get_device_properties"):
        monkeypatch.setattr(rocm_arg_validation.torch.cuda, name, no_cuda)
    logged = []
    monkeypatch.setattr(rocm_arg_validation, "log_rank_0", logged.append)
    validate_moe_replica(_dsv3_replica_args(moe_replica_planner="moonep", moe_replica_slots=32))
    assert len(logged) == 1 and "304.5 GiB per GPU" in logged[0], logged
    validate_moe_replica(
        _dsv3_replica_args(moe_replica_planner="moonep", moe_replica_slots=32, pipeline_model_parallel_size=4)
    )
    assert "304.5 GiB summed over the pipeline stages" in logged[1], logged


def _replica_args(**overrides):
    values = {
        "moe_replica_planner": "ultraep",
        "moe_replica_placement": "per_step",
        "moe_replica_slots": 4,
        "moe_replica_min_rows": 1024,
        "moe_replica_min_gain": 0.1,
        "moe_replica_cost": 0,
        "moe_replica_block": 1,
        "moe_replica_replan_above": 0.0,
        "moe_replica_log_interval": 0,
        "enable_primus_turbo": True,
        "use_turbo_deepep": True,
        "use_turbo_grouped_gemm": True,
        "moe_grouped_gemm": True,
        "expert_model_parallel_size": 8,
        "num_experts": 256,
        "turbo_grouped_gemm_backend": "default",
        "tensor_model_parallel_size": 1,
        "expert_tensor_parallel_size": None,
        "pipeline_model_parallel_size": 1,
        "moe_expert_capacity_factor": None,
        "overlap_grad_reduce": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_moe_replica_off_is_noop():
    validate_moe_replica(SimpleNamespace())
    validate_moe_replica(SimpleNamespace(moe_replica_planner=None))


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"moe_replica_planner": "moonep", "moe_replica_slots": 32},
        {"moe_replica_placement": "per_microbatch", "moe_replica_replan_above": 1.08},
        {"turbo_grouped_gemm_backend": "triton"},
        # the megatron.moe.replica_ddp patch defers the owners' grad-ready marking and waits for their all-gather
        {"overlap_grad_reduce": True, "overlap_param_gather": True, "use_distributed_optimizer": True},
        # each forward takes its micro-batch along for the backward
        {"pipeline_model_parallel_size": 2, "moe_replica_placement": "per_microbatch"},
        {"pipeline_model_parallel_size": 2, "num_layers_per_virtual_pipeline_stage": 1},
        {"pipeline_model_parallel_size": 2, "patch_primus_pipeline": True, "pp_algorithm": "zero-bubble"},
        # the end of the step and the slot restores sit on the split path of the EP communication overlap
        {"overlap_moe_expert_parallel_comm": True},
        # Megatron's alltoall dispatcher, built for the physical experts (megatron.moe.replica_alltoall)
        {"use_turbo_deepep": False, "moe_token_dispatcher_type": "alltoall"},
        # Primus-Turbo's ZeroEP dispatcher, built for the physical experts like DeepEP
        {"use_turbo_deepep": False, "use_turbo_zero_ep": True},
        # the ZeroEP patch sets the dispatcher type to flex, so a model yaml's alltoall gets no alltoall checks
        {
            "use_turbo_deepep": False,
            "use_turbo_zero_ep": True,
            "moe_token_dispatcher_type": "alltoall",
            "moe_shared_expert_overlap": True,
        },
        # EP 8 x (256 / 8 + 96) = 1024 physical experts, ZeroEP's most
        {"use_turbo_deepep": False, "use_turbo_zero_ep": True, "moe_replica_slots": 96},
    ],
)
def test_moe_replica_accepts_supported(overrides):
    validate_moe_replica(_replica_args(**overrides))


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"moe_replica_planner": "fixed"}, "ultraep or moonep"),
        ({"moe_replica_placement": "per_layer"}, "per_step or per_microbatch"),
        ({"moe_replica_slots": 0}, "moe_replica_slots must be >= 1"),
        ({"moe_replica_min_gain": 1.0}, "moe_replica_min_gain must be in"),
        ({"moe_replica_block": 0}, "moe_replica_block must be >= 1"),
        ({"moe_replica_placement": "per_microbatch", "moe_replica_replan_above": 0.5}, "0 or >= 1"),
        ({"moe_replica_replan_above": 1.08}, "requires moe_replica_placement=per_microbatch"),
        (
            {"use_turbo_deepep": False},
            "requires use_turbo_deepep=True, use_turbo_zero_ep=True or moe_token_dispatcher_type=alltoall",
        ),
        (
            {"use_turbo_deepep": False, "moe_token_dispatcher_type": "allgather"},
            "requires use_turbo_deepep=True, use_turbo_zero_ep=True or moe_token_dispatcher_type=alltoall",
        ),
        ({"use_turbo_zero_ep": True}, "use_turbo_deepep and use_turbo_zero_ep are exclusive"),
        (
            {"use_turbo_deepep": False, "use_turbo_zero_ep": True, "moe_replica_slots": 97},
            "= 1032 physical experts, ZeroEP takes at most 1024",
        ),
        (
            {
                "use_turbo_deepep": False,
                "moe_token_dispatcher_type": "alltoall",
                "overlap_moe_expert_parallel_comm": True,
            },
            "alltoall does not support overlap_moe_expert_parallel_comm",
        ),
        (
            {
                "use_turbo_deepep": False,
                "moe_token_dispatcher_type": "alltoall",
                "moe_router_padding_for_quantization": True,
            },
            "alltoall does not support moe_router_padding_for_quantization",
        ),
        (
            {
                "use_turbo_deepep": False,
                "moe_token_dispatcher_type": "alltoall",
                "moe_shared_expert_overlap": True,
            },
            "alltoall does not support moe_shared_expert_overlap",
        ),
        # the alltoall checks follow the dispatcher type, like the megatron.moe.replica_alltoall patch
        (
            {"moe_token_dispatcher_type": "alltoall", "overlap_moe_expert_parallel_comm": True},
            "alltoall does not support overlap_moe_expert_parallel_comm",
        ),
        ({"expert_model_parallel_size": 1}, "expert_model_parallel_size > 1"),
        ({"moe_replica_planner": "moonep"}, "moe_replica_slots >= num_experts"),
        ({"turbo_grouped_gemm_backend": "ck"}, "turbo_grouped_gemm_backend=ck"),
        ({"tensor_model_parallel_size": 2}, "tensor_model_parallel_size=1"),
        ({"expert_tensor_parallel_size": 2}, "expert_tensor_parallel_size=1"),
        ({"use_turbo_mega_moe": True}, "use_turbo_mega_moe"),
        ({"muse_spark_mega_moe": True}, "muse_spark_mega_moe"),
        ({"fp8": "e4m3"}, "does not support fp8"),
        ({"turbo_fused_grouped_gemm": True}, "turbo_fused_grouped_gemm"),
        ({"delay_wgrad_compute": True}, "delay_wgrad_compute"),
        ({"use_torch_fsdp2": True}, "use_torch_fsdp2"),
        ({"moe_router_grad_merge": True}, "moe_router_grad_merge"),
        ({"moe_token_dedup": True}, "moe_token_dedup"),
        ({"moe_expert_placement": "placement.json"}, "moe_expert_placement"),
        ({"patch_zero_bubble": True}, "patch_zero_bubble"),
        ({"patch_primus_pipeline": True, "pp_algorithm": "v-half"}, "pp_algorithm=v-half"),
        (
            {"patch_primus_pipeline": True, "pp_algorithm": "1f1b", "overlap_moe_expert_parallel_comm": True},
            "patch_primus_pipeline schedules and overlap_moe_expert_parallel_comm",
        ),
        ({"mlp_chunks_for_training": 2}, "mlp_chunks_for_training > 1"),
        ({"num_microbatches_with_partial_activation_checkpoints": 2}, "partial_activation_checkpoints"),
        ({"moe_expert_capacity_factor": 1.0}, "token dropping"),
        (
            {"moe_router_force_load_balancing": True, "moe_router_force_load_balancing_type": "even"},
            "force_load_balancing_type=even",
        ),
        ({"enable_cuda_graph": True}, "CUDA graphs"),
        ({"gtp_weight_remat_size": 2}, "tensor_parallel_num_weight_shards > 1"),
        ({"num_distributed_optimizer_instances": 2}, "num_distributed_optimizer_instances > 1"),
        (
            {"overlap_grad_reduce": True, "overlap_param_gather": True, "use_distributed_optimizer": False},
            "overlap_param_gather only with the distributed optimizer",
        ),
    ],
)
def test_moe_replica_rejects_unsupported(overrides, match):
    with pytest.raises(ValueError, match=match):
        validate_moe_replica(_replica_args(**overrides))


@pytest.mark.parametrize(
    "overrides",
    [
        {"moe_replica_scope": "node"},
        {"moe_replica_cross_node_cost": 4096},
        {"moe_replica_scope": "node", "moe_replica_cross_node_cost": 0},
        # equal to moe_replica_cost: the node-unaware plan
        {"moe_replica_planner": "moonep", "moe_replica_slots": 32, "moe_replica_cross_node_cost": 0},
        {"moe_replica_planner": "moonep", "moe_replica_slots": 32, "moe_replica_scope": "node"},
    ],
)
def test_moe_replica_accepts_node_arguments(overrides):
    validate_moe_replica(_replica_args(**overrides))


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"moe_replica_scope": "rack"}, "moe_replica_scope must be ep or node"),
        ({"moe_replica_cross_node_cost": -1}, "moe_replica_cross_node_cost must be >= 0 or null"),
        ({"moe_replica_cost": -1}, "moe_replica_cost must be >= 0"),
        (
            {"moe_replica_planner": "moonep", "moe_replica_slots": 32, "moe_replica_cross_node_cost": 100},
            "moonep places replicas without costs",
        ),
        (
            {
                "moe_replica_planner": "moonep",
                "moe_replica_slots": 32,
                "moe_replica_scope": "node",
                "moe_replica_cross_node_cost": 100,
            },
            "moonep places replicas without costs",
        ),
    ],
)
def test_moe_replica_rejects_node_arguments(overrides, match):
    with pytest.raises(ValueError, match=match):
        validate_moe_replica(_replica_args(**overrides))
