###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import pytest

from primus.core.projection import param_counts
from primus.core.projection.training_config import (
    ModelConfig,
    ModelParallelConfig,
    RuntimeConfig,
    TrainingConfig,
)

H, FFN, VOCAB, LAYERS, EXPERTS = 256, 512, 1000, 4, 8


def _config(**mp):
    model = ModelConfig(
        num_layers=LAYERS,
        hidden_size=H,
        ffn_hidden_size=FFN,
        moe_ffn_hidden_size=FFN,
        padded_vocab_size=VOCAB,
        num_attention_heads=8,
        kv_channels=32,
        num_query_groups=8,
        swiglu=True,
        num_experts=EXPERTS,
        moe_router_topk=2,
        moe_pattern=[1] * LAYERS,
    )
    return TrainingConfig(
        model_config=model,
        runtime_config=RuntimeConfig(global_batch_size=8, micro_batch_size=1, sequence_length=128),
        model_parallel_config=ModelParallelConfig(**mp),
    )


def test_expert_dp_is_one_when_ep_spans_dp():
    assert param_counts.expert_dp_size(_config(expert_model_parallel_size=8), 8) == 1
    assert param_counts.expert_dp_size(_config(expert_model_parallel_size=4), 8) == 2


def test_local_params_shard_experts_by_ep_and_count_both_vocab_matrices():
    tc = _config(expert_model_parallel_size=4)
    local = param_counts.local_params(tc)
    attn = 2 * H * 8 * 32 + 2 * H * 8 * 32
    assert local.dense == LAYERS * (attn + H * EXPERTS) + 2 * VOCAB * H
    assert local.expert == LAYERS * (EXPERTS // 4) * 3 * H * FFN


def test_distributed_optimizer_shards_experts_only_by_expert_dp():
    tc = _config(expert_model_parallel_size=8, use_distributed_optimizer=True)
    local = param_counts.local_params(tc)
    assert param_counts.optimizer_params(tc, 8) == local.dense // 8 + local.expert


def test_grads_are_bf16_unless_accumulated_in_fp32():
    assert param_counts.grad_bytes_per_param(_config()) == 2
    assert param_counts.grad_bytes_per_param(_config(accumulate_allreduce_grads_in_fp32=True)) == 4


def _lora_config(grouped_gemm, **mp):
    tc = _config(**mp)
    tc.model_config.lora_dim = 16
    tc.model_config.lora_target_modules = list(param_counts.LORA_TARGET_MODULES)
    tc.model_config.moe_grouped_gemm = grouped_gemm
    return tc


def test_lora_params_count_one_adapter_per_targeted_linear():
    attn = 16 * (H + (8 + 2 * 8) * 32) + 16 * (8 * 32 + H)
    expert = 16 * (H + 2 * FFN) + 16 * (FFN + H)
    # Grouped GEMM: one adapter shared by a layer's local experts; sequential MLP: one per expert.
    assert param_counts.lora_params(_lora_config(True, expert_model_parallel_size=4)) == LAYERS * (
        attn + expert
    )
    assert param_counts.lora_params(_lora_config(False, expert_model_parallel_size=4)) == LAYERS * (
        attn + (EXPERTS // 4) * expert
    )


def test_lora_params_is_none_without_lora():
    assert param_counts.lora_params(_config()) is None


def _lora_parallel_config(tp, pp, ep, etp, pattern, grouped_gemm, shared=160):
    model = ModelConfig(
        num_layers=len(pattern),
        hidden_size=128,
        ffn_hidden_size=384,
        moe_ffn_hidden_size=96,
        moe_shared_expert_intermediate_size=shared,
        padded_vocab_size=512,
        num_attention_heads=8,
        kv_channels=16,
        num_query_groups=4,
        swiglu=True,
        num_experts=8,
        moe_pattern=[int(c) for c in pattern],
        moe_grouped_gemm=grouped_gemm,
        lora_dim=16,
        lora_target_modules=list(param_counts.LORA_TARGET_MODULES),
    )
    return TrainingConfig(
        model_config=model,
        runtime_config=RuntimeConfig(global_batch_size=8, micro_batch_size=1, sequence_length=128),
        model_parallel_config=ModelParallelConfig(
            tensor_model_parallel_size=tp,
            pipeline_model_parallel_size=pp,
            expert_model_parallel_size=ep,
            expert_tensor_parallel_size=etp,
        ),
    )


# Adapter parameters on the most loaded rank. Sequential-MLP values were counted on
# Megatron-LM 4b4acac9a models (local spec, shared experts) wrapped by
# primus.backends.megatron.peft.LoRA, built on CPU with gloo, one process per rank.
# Grouped-GEMM experts need TE's grouped linear, which does not build on CPU; those
# values are hand-derived from peft's construction, dim * (in + out) per wrapped linear:
#   attention   qkv 16*(128+256) + proj 16*(128+128)      = 10240, / TP
#   dense MLP   fc1 16*(128+768) + fc2 16*(384+128)       = 22528, / TP
#   expert MLP  fc1 16*(128+192) + fc2 16*(96+128)        =  8704, / ETP, once per layer
#   shared MLP  fc1 16*(128+320) + fc2 16*(160+128)       = 11776, / TP (not an expert)
_LORA_CASES = [
    # tp, pp, ep, etp, pattern, grouped, shared, expected
    pytest.param(2, 1, 2, 1, "1111", False, 160, 183296, id="seq-tp2-ep2-etp1"),
    pytest.param(2, 1, 1, 2, "1111", False, 160, 183296, id="seq-tp2-etp2"),
    pytest.param(1, 1, 4, 1, "1111", False, 160, 157696, id="seq-ep4"),
    pytest.param(1, 1, 2, 2, "1010", False, 160, 144384, id="seq-etp2-over-tp1-mixed"),
    pytest.param(2, 2, 1, 2, "0111", False, 160, 91648, id="seq-tp2-pp2-mixed"),
    pytest.param(1, 2, 2, 1, "01111111", False, 160, 227328, id="seq-pp2-first-dense"),
    pytest.param(2, 2, 1, 1, "0000", False, 160, 32768, id="dense-tp2-pp2"),
    pytest.param(1, 4, 1, 1, "01110111", False, 160, 183296, id="seq-pp4"),
    pytest.param(2, 1, 2, 1, "1111", False, 0, 159744, id="seq-no-shared"),
    # Dense and MoE layers on different stages: the heavier stage counts.
    pytest.param(1, 2, 1, 1, "0011", False, 160, 183296, id="seq-pp2-dense-stage-first"),
    pytest.param(1, 2, 1, 1, "1100", False, 160, 183296, id="seq-pp2-dense-stage-last"),
    pytest.param(1, 2, 1, 1, "0011", False, 0, 159744, id="seq-pp2-dense-stage-no-shared"),
    # max(2 * (10240 + 22528), 2 * (10240 + 8704 + 11776)): the dense stage is heavier
    pytest.param(1, 2, 1, 1, "0011", True, 160, 65536, id="grouped-pp2-dense-stage"),
    # 4 * (10240/2 + 8704/1 + 11776/2)
    pytest.param(2, 1, 2, 1, "1111", True, 160, 78848, id="grouped-tp2-etp1"),
    # 4 * (10240 + 8704 + 11776)
    pytest.param(1, 1, 4, 1, "1111", True, 160, 122880, id="grouped-ep4"),
    # 4 * (10240 + 8704/2)
    pytest.param(1, 1, 2, 2, "1111", True, 0, 58368, id="grouped-etp2-no-shared"),
]


@pytest.mark.parametrize("tp, pp, ep, etp, pattern, grouped, shared, expected", _LORA_CASES)
def test_lora_params_match_the_adapters_peft_builds(tp, pp, ep, etp, pattern, grouped, shared, expected):
    tc = _lora_parallel_config(tp, pp, ep, etp, pattern, grouped, shared)
    assert param_counts.lora_params(tc) == expected
