###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""FLOPs / parameter accounting for the DeepSpeed backend (pure python, CPU only)."""

from types import SimpleNamespace

import pytest

from primus.backends.deepspeed.model_builder import (
    _moe_layer_pattern,
    count_parameters,
    num_floating_point_operations,
)


def _qwen3_30b_a3b():
    return SimpleNamespace(
        model_type="qwen3_moe",
        vocab_size=151936,
        hidden_size=2048,
        intermediate_size=6144,
        moe_intermediate_size=768,
        num_hidden_layers=48,
        num_attention_heads=32,
        num_key_value_heads=4,
        head_dim=128,
        num_experts=128,
        num_experts_per_tok=8,
        decoder_sparse_step=1,
        mlp_only_layers=[],
        hidden_act="silu",
        tie_word_embeddings=False,
    )


def test_qwen3_30b_flops_match_megatron_formula():
    # Megatron-LM num_floating_point_operations for qwen3_30B_A3B at seq 4096:
    #   MLP 10,871,635,968 + attn proj 5,435,817,984 + logit 1,866,989,568
    #   + core attn 4,831,838,208 = 23,006,281,728 FLOPs / token
    # (cross-checked against the Megatron run: 446.3 TFLOP/s / 19,394.6 tok/s ~= 23.01 GFLOP/token)
    flops = num_floating_point_operations(_qwen3_30b_a3b(), batch_size=256, seq_length=4096)
    assert flops == 23_006_281_728 * 256 * 4096


def test_dense_llama_flops_close_to_6N_plus_attention():
    cfg = SimpleNamespace(
        vocab_size=128256, hidden_size=4096, intermediate_size=14336, num_hidden_layers=32,
        num_attention_heads=32, num_key_value_heads=8, hidden_act="silu", tie_word_embeddings=False,
    )
    seq = 8192
    per_token = num_floating_point_operations(cfg, batch_size=1, seq_length=seq) / seq
    n_matmul = count_parameters(cfg)["total_b"] * 1e9 - cfg.vocab_size * cfg.hidden_size  # input emb is a lookup
    attn_core = 6 * 4096 * seq * 32  # 6 * q_size * seq per layer (causal)
    assert per_token == pytest.approx(6 * n_matmul + attn_core, rel=1e-6)


def test_moe_layer_patterns():
    cfg = _qwen3_30b_a3b()
    assert _moe_layer_pattern(cfg, 4) == [1, 1, 1, 1]
    cfg.decoder_sparse_step = 2
    assert _moe_layer_pattern(cfg, 4) == [0, 1, 0, 1]
    cfg.decoder_sparse_step, cfg.mlp_only_layers = 1, [0]
    assert _moe_layer_pattern(cfg, 3) == [0, 1, 1]
    ds = SimpleNamespace(n_routed_experts=64, first_k_dense_replace=1)
    assert _moe_layer_pattern(ds, 3) == [0, 1, 1]
    assert _moe_layer_pattern(SimpleNamespace(), 2) == [0, 0]


def test_qwen3_30b_param_counts():
    c = count_parameters(_qwen3_30b_a3b())
    assert c["total_b"] == pytest.approx(30.5, abs=0.1)  # "30B"
    assert c["active_b"] == pytest.approx(3.3, abs=0.1)  # "A3B"


def test_weight_decay_groups_are_named_and_skip_bias_and_norms():
    torch = pytest.importorskip("torch")
    from primus.backends.deepspeed.model_builder import weight_decay_param_groups

    m = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.LayerNorm(4))
    groups = weight_decay_param_groups(m, 0.1)
    by_name = {g["name"]: g for g in groups}  # DeepSpeed MoE split requires 'name'
    assert set(by_name) == {"decay", "no_decay"}
    assert [p.shape for p in by_name["decay"]["params"]] == [torch.Size([4, 4])]
    assert len(by_name["no_decay"]["params"]) == 3  # linear bias, norm weight, norm bias
    assert by_name["no_decay"]["weight_decay"] == 0.0
