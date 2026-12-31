###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import json
from argparse import Namespace
from pathlib import Path

import pytest
import torch

from primus.backends.megatron.checkpoint.hybrid_upcycle import (
    UpcycleLayout,
    assemble_ild_state_dict,
    attention_ratio_from_args,
    build_upcycle_checkpoint,
    count_decoder_layers,
    hybrid_pattern_from_ratio,
    hylo_reinit_kv,
    hylo_reinit_q,
    layout_from_args,
    load_checkpoint,
    main,
    resolve_checkpoint_file,
    split_fused_qkv,
    upcycle_state_dict,
    validate_upcycle_pattern,
)


def _dense_layer(index, hidden=4, ffn=8, attn_out=4):
    prefix = f"decoder.layers.{index}"
    return {
        f"{prefix}.input_layernorm.weight": torch.full((hidden,), float(index + 1)),
        f"{prefix}.self_attention.linear_qkv.weight": torch.full((attn_out, hidden), float(index + 1)),
        f"{prefix}.self_attention.linear_proj.weight": torch.full((hidden, hidden), 10.0 + index),
        f"{prefix}.pre_mlp_layernorm.weight": torch.full((hidden,), 20.0 + index),
        f"{prefix}.mlp.linear_fc1.weight": torch.full((ffn, hidden), 30.0 + index),
        f"{prefix}.mlp.linear_fc2.weight": torch.full((hidden, ffn), 40.0 + index),
    }


def _dense_state(num_layers=2, hidden=4, ffn=8, attn_out=4):
    state = {
        "embedding.word_embeddings.weight": torch.arange(6, dtype=torch.float32).reshape(3, 2),
        "output_layer.weight": torch.arange(6, dtype=torch.float32).reshape(3, 2) + 1,
        "decoder.final_layernorm.weight": torch.ones(hidden),
    }
    for index in range(num_layers):
        state.update(_dense_layer(index, hidden, ffn, attn_out))
    return state


def _hybrid_state(pattern, hidden=4, ffn=8, attn_out=4):
    state = {
        "embedding.word_embeddings.weight": torch.zeros(3, 2),
        "output_layer.weight": torch.zeros(3, 2),
        "decoder.final_norm.weight": torch.zeros(hidden),
    }
    for index, symbol in enumerate(pattern):
        prefix = f"decoder.layers.{index}"
        if symbol == "-":
            state[f"{prefix}.pre_mlp_layernorm.weight"] = torch.zeros(hidden)
            state[f"{prefix}.mlp.linear_fc1.weight"] = torch.zeros(ffn, hidden)
            state[f"{prefix}.mlp.linear_fc2.weight"] = torch.zeros(hidden, ffn)
        elif symbol == "*":
            state[f"{prefix}.input_layernorm.weight"] = torch.zeros(hidden)
            state[f"{prefix}.self_attention.linear_qkv.weight"] = torch.zeros(attn_out, hidden)
            state[f"{prefix}.self_attention.linear_proj.weight"] = torch.zeros(hidden, hidden)
        else:
            state[f"{prefix}.mixer.in_proj.weight"] = torch.full((3, hidden), -1.0)
            state[f"{prefix}.mixer.A_log"] = torch.full((2,), -2.0)
    return state


def test_pattern_from_ratio_matches_hybrid_stack_allocation():
    assert hybrid_pattern_from_ratio(8, 0.0) == "M-M-M-M-"
    assert hybrid_pattern_from_ratio(8, 0.25) == "*-M-M-M-"
    assert hybrid_pattern_from_ratio(8, 0.5) == "*-M-*-M-"
    assert hybrid_pattern_from_ratio(8, 1.0) == "*-*-*-*-"
    assert hybrid_pattern_from_ratio(32, 0.25) == "*-M-M-M-" * 4


def test_validate_pattern_rejects_moe_and_unpaired_layouts():
    try:
        validate_upcycle_pattern("E-", 1)
        raise AssertionError("expected MoE pattern to fail")
    except ValueError as exc:
        assert "E" in str(exc)
    try:
        validate_upcycle_pattern("M*", 1)
        raise AssertionError("expected unpaired pattern to fail")
    except ValueError as exc:
        assert "pattern[1]" in str(exc)


def test_upcycle_copies_mlp_and_leaves_mixer_init():
    pattern = "*-M-"
    dense = _dense_state()
    hybrid = _hybrid_state(pattern)
    upcycled, report = upcycle_state_dict(dense, hybrid, pattern)

    assert torch.equal(
        upcycled["embedding.word_embeddings.weight"], dense["embedding.word_embeddings.weight"]
    )
    assert torch.equal(upcycled["decoder.final_norm.weight"], dense["decoder.final_layernorm.weight"])
    assert torch.equal(
        upcycled["decoder.layers.1.mlp.linear_fc1.weight"],
        dense["decoder.layers.0.mlp.linear_fc1.weight"],
    )
    assert torch.equal(
        upcycled["decoder.layers.3.mlp.linear_fc2.weight"],
        dense["decoder.layers.1.mlp.linear_fc2.weight"],
    )
    assert torch.equal(
        upcycled["decoder.layers.0.self_attention.linear_qkv.weight"],
        dense["decoder.layers.0.self_attention.linear_qkv.weight"],
    )
    assert torch.equal(
        upcycled["decoder.layers.2.mixer.in_proj.weight"],
        hybrid["decoder.layers.2.mixer.in_proj.weight"],
    )
    assert "decoder.layers.0.self_attention.linear_qkv.weight" not in report.attention_shape_mismatch
    assert report.mixer_layers_left_initialized == [2]
    assert not any("mixer" in key for key in report.copied)


def test_attention_shape_mismatch_stays_at_hybrid_init():
    pattern = "*-"
    dense = _dense_state(num_layers=1, attn_out=4)
    hybrid = _hybrid_state(pattern, attn_out=7)
    hybrid["decoder.layers.0.self_attention.linear_q_down_proj.weight"] = torch.zeros(2, 4)
    upcycled, report = upcycle_state_dict(dense, hybrid, pattern)

    assert torch.equal(
        upcycled["decoder.layers.0.self_attention.linear_qkv.weight"],
        hybrid["decoder.layers.0.self_attention.linear_qkv.weight"],
    )
    assert "decoder.layers.0.self_attention.linear_qkv.weight" in report.attention_shape_mismatch
    assert "decoder.layers.0.self_attention.linear_q_down_proj.weight" in report.attention_left_initialized
    assert torch.equal(
        upcycled["decoder.layers.0.self_attention.linear_proj.weight"],
        dense["decoder.layers.0.self_attention.linear_proj.weight"],
    )


def test_fused_mlp_norm_maps_onto_separate_pre_mlp_norm():
    pattern = "M-"
    dense = _dense_state(num_layers=1)
    fused_norm = dense.pop("decoder.layers.0.pre_mlp_layernorm.weight")
    dense["decoder.layers.0.mlp.linear_fc1.layer_norm_weight"] = fused_norm
    hybrid = _hybrid_state(pattern)
    upcycled, report = upcycle_state_dict(dense, hybrid, pattern)
    assert torch.equal(upcycled["decoder.layers.1.pre_mlp_layernorm.weight"], fused_norm)
    assert "decoder.layers.1.pre_mlp_layernorm.weight" in report.copied


def test_checkpoint_round_trip_resets_iteration_and_drops_optimizer(tmp_path):
    pattern = "M-"
    dense = _dense_state(num_layers=1)
    hybrid = _hybrid_state(pattern)
    hybrid_ckpt = {
        "iteration": 7,
        "checkpoint_version": 3.0,
        "model": hybrid,
        "optimizer": {"step": 7},
        "args": Namespace(iteration=7, hybrid_override_pattern=pattern, hybrid_attention_ratio=0.0),
    }
    dense_dir = tmp_path / "dense"
    hybrid_dir = tmp_path / "hybrid"
    for directory, payload in ((dense_dir, {"iteration": 4, "model": dense}), (hybrid_dir, hybrid_ckpt)):
        rank = directory / "iter_0000004" / "mp_rank_00"
        rank.mkdir(parents=True)
        torch.save(payload, rank / "model_optim_rng.pt")
        (directory / "latest_checkpointed_iteration.txt").write_text("4\n")

    output = tmp_path / "upcycled"
    report = main(
        [
            "--dense-checkpoint",
            str(dense_dir),
            "--hybrid-init-checkpoint",
            str(hybrid_dir),
            "--output-dir",
            str(output),
        ]
    )
    assert report.pattern == pattern
    assert report.mixer_layers_left_initialized == [0]
    loaded_state, loaded = load_checkpoint(output)
    assert loaded["iteration"] == 0
    assert "optimizer" not in loaded
    assert (output / "latest_checkpointed_iteration.txt").read_text() == "0\n"
    assert torch.equal(
        loaded_state["decoder.layers.1.mlp.linear_fc1.weight"],
        dense["decoder.layers.0.mlp.linear_fc1.weight"],
    )
    assert resolve_checkpoint_file(output).name == "model_optim_rng.pt"
    assert count_decoder_layers(loaded_state) == 2
    assert attention_ratio_from_args(loaded["args"]) == 0.0

    envelope = build_upcycle_checkpoint(hybrid_ckpt, loaded_state)
    assert envelope["iteration"] == 0
    assert "rng_state" not in envelope


def _fuse_qkv(q, k, v, num_heads, num_kv_heads, head_dim):
    heads_per_group = num_heads // num_kv_heads
    hidden = q.shape[1]
    q = q.view(num_kv_heads, heads_per_group * head_dim, hidden)
    k = k.view(num_kv_heads, head_dim, hidden)
    v = v.view(num_kv_heads, head_dim, hidden)
    return torch.cat((q, k, v), dim=1).reshape(-1, hidden)


def test_gdn_mixer_copies_hylo_qkv_slices():
    hidden, heads, kv_heads, head_dim = 4, 2, 2, 2
    key_dim, value_dim, value_heads = 4, 4, 2
    q = torch.arange(heads * head_dim * hidden, dtype=torch.float32).reshape(heads * head_dim, hidden)
    k = (
        torch.arange(kv_heads * head_dim * hidden, dtype=torch.float32).reshape(kv_heads * head_dim, hidden)
        + 3
    )
    v = (
        torch.arange(kv_heads * head_dim * hidden, dtype=torch.float32).reshape(kv_heads * head_dim, hidden)
        + 5
    )
    dense = _dense_state(num_layers=1, hidden=hidden, ffn=8, attn_out=1)
    dense["decoder.layers.0.self_attention.linear_qkv.weight"] = _fuse_qkv(q, k, v, heads, kv_heads, head_dim)
    dense["decoder.layers.0.self_attention.linear_proj.weight"] = torch.arange(
        16, dtype=torch.float32
    ).reshape(4, 4)
    _fuse_input_norm(dense, 0)

    in_rows = key_dim * 2 + value_dim * 2 + value_heads * 2
    hybrid = _hybrid_state("M-", hidden=hidden, ffn=8)
    hybrid["decoder.layers.0.mixer.in_proj.weight"] = torch.full((in_rows, hidden), -1.0)
    hybrid["decoder.layers.0.mixer.in_proj.layer_norm_weight"] = torch.ones(hidden)
    hybrid["decoder.layers.0.mixer.out_proj.weight"] = torch.zeros(hidden, value_dim)
    hybrid["decoder.layers.0.mixer.A_log"] = torch.full((2,), -2.0)
    layout = UpcycleLayout(
        num_attention_heads=heads,
        num_query_groups=kv_heads,
        head_dim=head_dim,
        linear_type="gdn",
        gdn_num_key_heads=2,
        gdn_key_head_dim=2,
        gdn_num_value_heads=value_heads,
        gdn_value_head_dim=2,
    )
    upcycled, report = upcycle_state_dict(dense, hybrid, "M-", layout)
    copied = upcycled["decoder.layers.0.mixer.in_proj.weight"]
    split_q, split_k, split_v = split_fused_qkv(
        dense["decoder.layers.0.self_attention.linear_qkv.weight"], heads, kv_heads, head_dim
    )
    assert torch.equal(copied[:key_dim], split_q[:key_dim])
    assert torch.equal(copied[key_dim : key_dim * 2], split_k[:key_dim])
    assert torch.equal(copied[key_dim * 2 : key_dim * 2 + value_dim], split_v[:value_dim])
    assert torch.equal(
        copied[key_dim * 2 + value_dim :],
        hybrid["decoder.layers.0.mixer.in_proj.weight"][key_dim * 2 + value_dim :],
    )
    assert torch.equal(upcycled["decoder.layers.0.mixer.A_log"], hybrid["decoder.layers.0.mixer.A_log"])
    assert torch.equal(
        upcycled["decoder.layers.0.mixer.out_proj.weight"],
        dense["decoder.layers.0.self_attention.linear_proj.weight"],
    )
    assert torch.equal(
        upcycled["decoder.layers.0.mixer.in_proj.layer_norm_weight"],
        dense["decoder.layers.0.self_attention.linear_qkv.layer_norm_weight"],
    )
    assert report.mixer_layers_left_initialized == []


def _fuse_input_norm(dense, index):
    """Store the input norm the way a TE Llama checkpoint does, inside linear_qkv."""
    prefix = f"decoder.layers.{index}"
    norm = dense.pop(f"{prefix}.input_layernorm.weight")
    dense[f"{prefix}.self_attention.linear_qkv.layer_norm_weight"] = norm + torch.arange(norm.numel()) + 2.0


def test_mamba2_mixer_copies_hylo_kqvo_rows():
    hidden, heads, kv_heads, head_dim = 4, 2, 1, 2
    d_inner, d_xb, nheads = heads * head_dim, kv_heads * head_dim, heads
    q = torch.arange(d_inner * hidden, dtype=torch.float32).reshape(d_inner, hidden)
    k = torch.arange(d_xb * hidden, dtype=torch.float32).reshape(d_xb, hidden) + 100
    v = torch.arange(d_xb * hidden, dtype=torch.float32).reshape(d_xb, hidden) + 200
    dense = _dense_state(num_layers=1, hidden=hidden, ffn=8, attn_out=1)
    dense["decoder.layers.0.self_attention.linear_qkv.weight"] = _fuse_qkv(q, k, v, heads, kv_heads, head_dim)
    dense["decoder.layers.0.self_attention.linear_proj.weight"] = torch.arange(
        16, dtype=torch.float32
    ).reshape(4, 4)
    _fuse_input_norm(dense, 0)

    in_rows = 2 * d_inner + 2 * d_xb + nheads
    hybrid = _hybrid_state("M-", hidden=hidden, ffn=8)
    hybrid["decoder.layers.0.mixer.in_proj.weight"] = torch.full((in_rows, hidden), -1.0)
    hybrid["decoder.layers.0.mixer.in_proj.layer_norm_weight"] = torch.ones(hidden)
    hybrid["decoder.layers.0.mixer.out_proj.weight"] = torch.zeros(hidden, d_inner)
    # Megatron gives every checkpoint non-null GDN head counts, so only
    # hybrid_linear_type tells the two layouts apart.
    layout = layout_from_args(
        Namespace(
            num_attention_heads=heads, num_query_groups=kv_heads, hidden_size=hidden, kv_channels=head_dim
        ),
        Namespace(
            hybrid_linear_type="mamba",
            linear_num_key_heads=16,
            mamba_expand=1,
            mamba_d_xb=d_xb,
            mamba_head_dim=head_dim,
        ),
    )
    assert (layout.linear_type, layout.mamba_d_inner, layout.mamba_d_xb, layout.mamba_nheads) == (
        "mamba",
        d_inner,
        d_xb,
        nheads,
    )

    upcycled, report = upcycle_state_dict(dense, hybrid, "M-", layout)
    rows = upcycled["decoder.layers.0.mixer.in_proj.weight"]
    init = hybrid["decoder.layers.0.mixer.in_proj.weight"]
    assert torch.equal(rows[:d_inner], init[:d_inner])
    assert torch.equal(rows[d_inner : d_inner + d_xb], v)
    assert torch.equal(rows[d_inner + d_xb : d_inner + 2 * d_xb], k)
    assert torch.equal(rows[d_inner + 2 * d_xb : 2 * d_inner + 2 * d_xb], q)
    assert torch.equal(rows[2 * d_inner + 2 * d_xb :], init[2 * d_inner + 2 * d_xb :])
    assert torch.equal(
        upcycled["decoder.layers.0.mixer.in_proj.layer_norm_weight"],
        dense["decoder.layers.0.self_attention.linear_qkv.layer_norm_weight"],
    )
    assert torch.equal(
        upcycled["decoder.layers.0.mixer.out_proj.weight"],
        dense["decoder.layers.0.self_attention.linear_proj.weight"],
    )
    assert torch.equal(upcycled["decoder.layers.0.mixer.A_log"], hybrid["decoder.layers.0.mixer.A_log"])
    assert report.mixer_layers_left_initialized == []


def test_mla_slot_matches_hylo_svd_including_rope_rows():
    hidden, heads, kv_heads, head_dim = 4, 2, 2, 2
    nope, rope, v_head, q_rank, kv_rank = 1, 1, 1, 2, 2
    q = torch.arange(heads * head_dim * hidden, dtype=torch.float32).reshape(heads * head_dim, hidden) + 1
    k = (
        torch.arange(kv_heads * head_dim * hidden, dtype=torch.float32).reshape(kv_heads * head_dim, hidden)
        + 2
    )
    v = (
        torch.arange(kv_heads * head_dim * hidden, dtype=torch.float32).reshape(kv_heads * head_dim, hidden)
        + 3
    )
    dense = _dense_state(num_layers=1, hidden=hidden, ffn=8)
    dense["decoder.layers.0.self_attention.linear_qkv.weight"] = _fuse_qkv(q, k, v, heads, kv_heads, head_dim)
    dense["decoder.layers.0.self_attention.linear_proj.weight"] = torch.arange(
        16, dtype=torch.float32
    ).reshape(hidden, hidden)

    hybrid = {
        "embedding.word_embeddings.weight": torch.zeros(3, 2),
        "decoder.final_norm.weight": torch.zeros(hidden),
        "decoder.layers.0.input_layernorm.weight": torch.zeros(hidden),
        "decoder.layers.0.self_attention.linear_q_down_proj.weight": torch.zeros(q_rank, hidden),
        "decoder.layers.0.self_attention.linear_q_up_proj.weight": torch.zeros(heads * (nope + rope), q_rank),
        "decoder.layers.0.self_attention.linear_kv_down_proj.weight": torch.zeros(kv_rank + rope, hidden),
        "decoder.layers.0.self_attention.linear_kv_up_proj.weight": torch.zeros(
            heads * (nope + v_head), kv_rank
        ),
        "decoder.layers.0.self_attention.linear_proj.weight": torch.zeros(hidden, heads * v_head),
        "decoder.layers.1.pre_mlp_layernorm.weight": torch.zeros(hidden),
        "decoder.layers.1.mlp.linear_fc1.weight": torch.zeros(8, hidden),
        "decoder.layers.1.mlp.linear_fc2.weight": torch.zeros(hidden, 8),
    }
    layout = UpcycleLayout(
        num_attention_heads=heads,
        num_query_groups=kv_heads,
        head_dim=head_dim,
        q_lora_rank=q_rank,
        kv_lora_rank=kv_rank,
        qk_nope_head_dim=nope,
        qk_rope_head_dim=rope,
        v_head_dim=v_head,
    )
    upcycled, report = upcycle_state_dict(dense, hybrid, "*-", layout)
    split_q, split_k, split_v = split_fused_qkv(
        dense["decoder.layers.0.self_attention.linear_qkv.weight"], heads, kv_heads, head_dim
    )
    q_down, q_up = hylo_reinit_q(split_q, q_rank, heads, head_dim, nope, rope)
    kv_down, kv_up = hylo_reinit_kv(
        split_k, split_v, kv_heads, head_dim, kv_heads, kv_rank, nope, rope, v_head
    )
    assert torch.equal(upcycled["decoder.layers.0.self_attention.linear_q_down_proj.weight"], q_down)
    assert torch.equal(upcycled["decoder.layers.0.self_attention.linear_q_up_proj.weight"], q_up)
    assert torch.equal(upcycled["decoder.layers.0.self_attention.linear_kv_down_proj.weight"], kv_down)
    assert torch.equal(upcycled["decoder.layers.0.self_attention.linear_kv_up_proj.weight"], kv_up)
    assert "decoder.layers.0.self_attention.linear_q_up_proj.weight" not in report.hylo_partial
    assert "decoder.layers.0.self_attention.linear_kv_down_proj.weight" not in report.hylo_partial
    assert torch.equal(
        upcycled["decoder.layers.0.self_attention.linear_proj.weight"],
        dense["decoder.layers.0.self_attention.linear_proj.weight"][:, : heads * v_head],
    )


def test_assemble_ild_state_dict_selects_complete_layer_pairs():
    pattern = "*-M-"
    base = _hybrid_state(pattern)
    gdn = {key: value.clone() for key, value in base.items()}
    mla = {key: value.clone() for key, value in base.items()}
    for key in gdn:
        if key.startswith("decoder.layers."):
            gdn[key].fill_(3.0)
            mla[key].fill_(7.0)
    assembled = assemble_ild_state_dict(base, gdn, mla, pattern)
    for key, value in assembled.items():
        if key.startswith(("decoder.layers.0.", "decoder.layers.1.")):
            assert torch.all(value == 7.0)
        elif key.startswith(("decoder.layers.2.", "decoder.layers.3.")):
            assert torch.all(value == 3.0)
        elif not key.startswith("decoder.layers."):
            assert torch.equal(value, base[key])


def test_assemble_ild_rejects_count_and_shape_mismatches():
    pattern = "*-M-"
    base = _hybrid_state(pattern)
    gdn = {key: value.clone() for key, value in base.items()}
    mla = {key: value.clone() for key, value in base.items()}
    short = {key: value for key, value in gdn.items() if not key.startswith("decoder.layers.3.")}
    with pytest.raises(ValueError, match="GDN ILD checkpoint"):
        assemble_ild_state_dict(base, short, mla, pattern)

    bad_shape = {key: value.clone() for key, value in gdn.items()}
    bad_shape["decoder.layers.2.mixer.in_proj.weight"] = torch.zeros(1, 1)
    with pytest.raises(ValueError, match="ILD tensor"):
        assemble_ild_state_dict(base, bad_shape, mla, pattern)


def test_assemble_ild_takes_extra_states_from_the_source_layer():
    pattern = "*-M-"
    base = _hybrid_state(pattern)
    base["decoder.layers.2.mixer.out_norm._extra_state"] = torch.zeros(3, dtype=torch.uint8)
    base["decoder.layers.2.mixer.in_proj._extra_state"] = torch.zeros(3, dtype=torch.uint8)
    gdn = {key: value.clone() for key, value in base.items() if not key.endswith("out_norm._extra_state")}
    gdn["decoder.layers.2.mixer.in_proj._extra_state"] = torch.ones(5, dtype=torch.uint8)
    mla = {key: value.clone() for key, value in base.items()}
    assembled = assemble_ild_state_dict(base, gdn, mla, pattern)
    assert "decoder.layers.2.mixer.out_norm._extra_state" not in assembled
    assert torch.equal(
        assembled["decoder.layers.2.mixer.in_proj._extra_state"], torch.ones(5, dtype=torch.uint8)
    )

    missing_weight = {
        key: value for key, value in gdn.items() if key != "decoder.layers.2.mixer.in_proj.weight"
    }
    with pytest.raises(ValueError, match="layout mismatch"):
        assemble_ild_state_dict(base, missing_weight, mla, pattern)


def test_mla_svd_matches_checked_in_hylo_reference():
    # Products of HyLo's own re_init_q / re_init_kv factors at small widths:
    # singular-vector signs vary between LAPACK builds, the products do not.
    ref = json.loads((Path(__file__).parent / "fixtures" / "hylo_mla_svd_reference.json").read_text())
    w = ref["widths"]
    gen = torch.Generator().manual_seed(w["seed"])
    q = torch.randn(w["heads"] * w["head_dim"], w["hidden"], generator=gen)
    k = torch.randn(w["kv_heads"] * w["head_dim"], w["hidden"], generator=gen)
    v = torch.randn(w["kv_heads"] * w["head_dim"], w["hidden"], generator=gen)
    q_down, q_up = hylo_reinit_q(q, w["q_rank"], w["heads"], w["head_dim"], w["nope"], w["rope"])
    kv_down, kv_up = hylo_reinit_kv(
        k, v, w["kv_heads"], w["head_dim"], w["kv_heads"], w["kv_rank"], w["nope"], w["rope"], w["v_head"]
    )
    rank = w["kv_rank"]
    expected = {
        key: torch.tensor(ref[key], dtype=torch.float64) for key in ref if key not in ("source", "widths")
    }
    torch.testing.assert_close(q_up.double() @ q_down.double(), expected["q_b_at_q_a"], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        kv_up.double() @ kv_down[:rank].double(), expected["kv_b_at_kv_a"], rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(kv_down[rank:].double(), expected["kv_a_rope_rows"], rtol=0, atol=1e-7)


def test_report_lists_every_tensor_left_at_hybrid_init():
    hidden = 4
    dense = _dense_state(num_layers=3, hidden=hidden, ffn=8, attn_out=1)
    del dense["output_layer.weight"]
    for index in (1, 2):
        dense[f"decoder.layers.{index}.self_attention.linear_qkv.weight"] = torch.ones(12, hidden)
    del dense["decoder.layers.1.self_attention.linear_proj.weight"]
    dense["decoder.layers.2.self_attention.linear_proj.weight"] = torch.ones(hidden, hidden)
    hybrid = _hybrid_state("*-M-M-", hidden=hidden, ffn=8)
    hybrid["decoder.layers.0.self_attention.linear_q_down_proj.weight"] = torch.zeros(2, hidden)
    gdn_rows = 2 * 4 + 2 * 4 + 2 * 2
    hybrid["decoder.layers.2.mixer.in_proj.weight"] = torch.zeros(gdn_rows, hidden)
    hybrid["decoder.layers.2.mixer.out_proj.weight"] = torch.zeros(hidden, 4)
    hybrid["decoder.layers.4.mixer.in_proj.weight"] = torch.zeros(2 * 8 + 2 * 8 + 4, hidden)
    hybrid["decoder.layers.4.mixer.out_proj.weight"] = torch.zeros(hidden, 8)
    hybrid["decoder.layers.4.mixer.D"] = torch.ones(4)
    gdn = dict(gdn_num_key_heads=2, gdn_key_head_dim=2, gdn_num_value_heads=2, gdn_value_head_dim=2)
    layout = UpcycleLayout(
        num_attention_heads=2,
        num_query_groups=2,
        head_dim=2,
        linear_type="gdn",
        mamba_d_inner=8,
        mamba_d_xb=8,
        mamba_nheads=4,
        **gdn,
    )
    upcycled, report = upcycle_state_dict(dense, hybrid, "*-M-M-", layout)

    # Tied dense embeddings leave an untied hybrid head at its init.
    assert report.global_left_initialized == ["output_layer.weight"]
    assert torch.equal(upcycled["output_layer.weight"], hybrid["output_layer.weight"])
    # MLA without ranks keeps its output projection too.
    assert "decoder.layers.0.self_attention.linear_proj.weight" in report.attention_left_initialized
    # GDN without a dense linear_proj, and Mamba-2 whose d_inner != hidden.
    assert "decoder.layers.2.mixer.out_proj.weight" in report.attention_left_initialized
    assert report.attention_shape_mismatch == ["decoder.layers.4.mixer.out_proj.weight"]
    assert torch.equal(
        upcycled["decoder.layers.4.mixer.out_proj.weight"], hybrid["decoder.layers.4.mixer.out_proj.weight"]
    )
    assert report.mixer_layers_left_initialized == []


def test_kda_mixer_is_told_from_its_tensors_and_stays_at_hybrid_init():
    hidden = 4
    dense = _dense_state(num_layers=1, hidden=hidden, ffn=8, attn_out=1)
    hybrid = _hybrid_state("M-", hidden=hidden, ffn=8)
    hybrid["decoder.layers.0.mixer.f_b_proj.weight"] = torch.zeros(4, 2)
    # KDA configs set the GDN head counts as well.
    layout = layout_from_args(
        Namespace(num_attention_heads=2, num_query_groups=2, hidden_size=hidden, kv_channels=2),
        Namespace(
            linear_num_key_heads=2, linear_key_head_dim=2, linear_num_value_heads=2, linear_value_head_dim=2
        ),
    )
    assert layout.linear_type == "gdn"
    upcycled, report = upcycle_state_dict(dense, hybrid, "M-", layout)
    assert report.mixer_layers_left_initialized == [0]
    assert torch.equal(
        upcycled["decoder.layers.0.mixer.in_proj.weight"], hybrid["decoder.layers.0.mixer.in_proj.weight"]
    )


def test_layout_reads_query_groups_only_under_group_query_attention():
    dense = dict(num_attention_heads=8, num_query_groups=2, hidden_size=32, kv_channels=4)
    gqa = layout_from_args(Namespace(**dense, group_query_attention=True), None)
    mha = layout_from_args(Namespace(**dense, group_query_attention=False), None)
    unrecorded = layout_from_args(Namespace(**dense), None)
    assert (gqa.num_query_groups, mha.num_query_groups, unrecorded.num_query_groups) == (2, 8, 2)
