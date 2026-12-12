###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Ergo on the CPU: the converter's mapping and the Megatron ErgoModel against transformers'
ErgoForCausalLM on a tiny random checkpoint in the released layout, plus the pieces alone
(residual gate formula, per-expert norm, fp32 parameters through the bf16 cast, config checks,
the native-converter registration)."""

import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
import _tiny  # noqa: E402

from primus.backends.megatron.checkpoint import native_loader_ergo as conv  # noqa: E402
from primus.backends.megatron.checkpoint import native_registry  # noqa: E402

RELEASED = {
    "architectures": ["ErgoForCausalLM"],
    "first_dense_intermediate_size": 32768,
    "global_attention_every_n_layers": 4,
    "global_attention_scale": None,
    "head_dim": 128,
    "hidden_size": 8192,
    "intermediate_size": 4096,
    "local_attention_window": 512,
    "max_position_embeddings": 1048576,
    "model_type": "ergo",
    "moe_expert_output_rms_norm": True,
    "moe_intermediate_size": 4096,
    "moe_latent_size": 0,
    "moe_routed_scaling_factor": 2.8284271247461903,
    "moe_routing_method": "sigmoid_topk",
    "num_attention_heads": 64,
    "num_dense_blocks": 1,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 64,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-12,
    "rope_theta": 1000000.0,
    "shared_intermediate_size": 8192,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "vocab_size": 262144,
}


# ---------------------------------------------------------------- registration
def test_registration_selects_ergo_and_passes_options():
    fam = native_registry.family_for_config(RELEASED)
    assert fam is not None and fam.name == "ergo"
    assert fam.model_type == "ergo"
    assert fam.converter == "primus.backends.megatron.checkpoint.native_loader_ergo"
    assert native_registry.family_for_config({"model_type": "ergo"}).name == "ergo"
    opts = native_registry.read_options(fam, {"native_ckpt_ergo_grouped_gemm": False}.get)
    assert opts == {"moe_grouped_gemm": False}
    assert native_registry.read_options(fam, lambda k: None) == {}
    import inspect

    assert "moe_grouped_gemm" in inspect.signature(conv.convert).parameters


# ---------------------------------------------------------------- fields
def test_derive_fields_of_the_released_config():
    f = conv.derive_megatron_fields(RELEASED)
    assert f["num_layers"] == 64 and f["hidden_size"] == 8192
    assert f["num_attention_heads"] == 64 and f["num_query_groups"] == 8 and f["kv_channels"] == 128
    assert f["norm_epsilon"] == 1e-12 and f["rotary_base"] == 1e6
    assert f["num_experts"] == 256 and f["moe_router_topk"] == 8
    assert f["moe_ffn_hidden_size"] == 4096 and f["moe_shared_expert_intermediate_size"] == 8192
    assert math.isclose(f["moe_router_topk_scaling_factor"], math.sqrt(8))
    assert f["ergo_dense_ffn_hidden_size"] == 32768 and f["ergo_first_k_dense_layers"] == 1
    assert f["ergo_sliding_window"] == 512 and f["ergo_global_attention_every_n_layers"] == 4
    assert f["untie_embeddings_and_output_weights"] is True


@pytest.mark.parametrize(
    "key,value",
    [("global_attention_scale", 2.0), ("moe_latent_size", 1024), ("moe_routing_method", "softmax_topk")],
)
def test_unsupported_settings_raise(key, value):
    with pytest.raises(ValueError):
        conv.derive_megatron_fields({**RELEASED, key: value})


def test_layer_patterns():
    from primus.backends.megatron.core.models.ergo.ergo_transformer_config import (
        ergo_layer_patterns,
    )

    window, nope, moe = ergo_layer_patterns(8, 4, 1)
    assert window == [1, 1, 1, 0, 1, 1, 1, 0]
    assert nope == [0, 0, 0, 1, 0, 0, 0, 1]
    assert moe == [0, 1, 1, 1, 1, 1, 1, 1]


# ---------------------------------------------------------------- pieces
def test_residual_gate_matches_hf_formula_over_a_wide_range():
    from primus.backends.megatron.core.transformer.ergo.norms import (
        residual_gate_coeffs,
    )

    w = torch.linspace(-20, 20, 401)
    alpha, beta = residual_gate_coeffs(w)
    want_beta = torch.sigmoid(w)
    want_alpha = torch.sqrt(1.0 + want_beta) * torch.exp(-0.5 * torch.nn.functional.softplus(w))
    torch.testing.assert_close(beta, want_beta)
    torch.testing.assert_close(alpha, want_alpha)
    # no clamp: alpha keeps shrinking for large w
    assert float(alpha[-1]) < 1e-3


def test_expert_norm_uses_each_experts_row():
    from types import SimpleNamespace

    from primus.backends.megatron.core.transformer.ergo.norms import ErgoExpertNorm

    cfg = SimpleNamespace(layernorm_epsilon=1e-12, hidden_size=8, params_dtype=torch.float32)
    norm = ErgoExpertNorm(cfg, 3)
    with torch.no_grad():
        norm.weight.copy_(torch.arange(1, 4).float().unsqueeze(1) * torch.ones(3, 8))
    x = torch.randn(5, 8)
    ids = torch.tensor([0, 0, 1, 2, 2])
    out = norm(x, ids)
    base = torch.nn.functional.rms_norm(x, (8,), eps=1e-12)
    torch.testing.assert_close(out, base * (ids + 1).float().unsqueeze(1))


def test_fp32_parameters_survive_the_bf16_cast():
    from types import SimpleNamespace

    from primus.backends.megatron.core.transformer.ergo.norms import (
        ErgoGatedResidual,
        ErgoRMSNorm,
    )

    cfg = SimpleNamespace(
        hidden_size=8,
        layernorm_epsilon=1e-12,
        params_dtype=torch.bfloat16,
        ergo_residual_gate_init=0.0,
        ergo_keep_fp32_params=True,
    )
    mod = torch.nn.ModuleDict({"n": ErgoRMSNorm(cfg, 8), "g": ErgoGatedResidual(cfg)})
    with torch.no_grad():
        mod["n"].weight.fill_(1.0 + 2**-12)  # not representable in bf16
    mod.bfloat16()
    assert mod["n"].weight.dtype == torch.float32 and float(mod["n"].weight.detach()[0]) == 1.0 + 2**-12
    assert mod["g"].weight.dtype == torch.float32
    assert mod["g"].post_norm.weight.dtype == torch.float32


# ---------------------------------------------------------------- model vs transformers
def _megatron_training_importable():
    """The model builds below need ``megatron.training``; in an image whose optional kernels
    (fla / mamba_ssm) query a GPU at import, it does not import on a CPU-only node."""
    try:
        import megatron.training.arguments  # noqa: F401
    except Exception:  # noqa: BLE001 - e.g. RuntimeError: No CUDA GPUs are available
        return False
    return True


needs_megatron_training = pytest.mark.skipif(
    not _megatron_training_importable(),
    reason="megatron.training does not import here (no GPU for its kernels)",
)


@pytest.fixture(autouse=True)
def _no_nvte_attention_env(monkeypatch):
    # Megatron's attention-backend check rejects the image's baked NVTE_FLASH_ATTN=0
    for name in ("NVTE_FLASH_ATTN", "NVTE_FUSED_ATTN", "NVTE_UNFUSED_ATTN"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("ergo_tiny"))
    _tiny.write_checkpoint(d)
    return d


@needs_megatron_training
def test_mapping_is_exact(tiny_dir, monkeypatch):
    model, margs, fields, store, consumed, missing, unexpected = _tiny.build_cpu_model(tiny_dir, monkeypatch)
    assert missing == [] and list(unexpected) == []
    assert sorted(store.all_keys() - consumed) == []
    # wqkv [q; k; v] blocks -> Megatron's per-group layout
    sd = model.state_dict()
    wqkv = store.get("layers.0.attention.wqkv.weight", torch.float32)
    nh, ng, hd = 4, 2, 16
    q, k, v = wqkv.split([nh * hd, ng * hd, ng * hd])
    group1 = sd["decoder.layers.0.self_attention.linear_qkv.weight"].view(ng, -1, 64)[1]
    torch.testing.assert_close(group1[: 2 * hd], q[2 * hd : 4 * hd])
    torch.testing.assert_close(group1[2 * hd : 3 * hd], k[hd:])
    torch.testing.assert_close(group1[3 * hd :], v[hd:])
    # the router and shared expert are stored (in, out) and transposed
    torch.testing.assert_close(
        sd["decoder.layers.1.mlp.router.weight"],
        store.get("layers.1.feed_forward.gate_kernel", torch.float32).t(),
    )
    assert sd["decoder.layers.1.mlp.router.weight"].dtype == torch.float32


@needs_megatron_training
def test_logprobs_match_transformers(tiny_dir, monkeypatch):
    ref = _tiny.hf_reference(tiny_dir)
    if ref is None:
        pytest.skip("this transformers has no Ergo model")
    model, *_ = _tiny.build_cpu_model(tiny_dir, monkeypatch)
    model.eval()
    torch.manual_seed(0)
    T = 40  # five times the tiny window (8): the sliding window acts
    ids = torch.randint(0, 256, (1, T))
    with torch.no_grad():
        want = torch.log_softmax(ref(ids).logits[0].float(), -1)
        out = model(ids, torch.arange(T).unsqueeze(0), attention_mask=None)
    out = out[0] if out.dim() == 3 and out.shape[0] == 1 else out[:, 0]
    got = torch.log_softmax(out.float()[:, :256], -1)
    assert float((want - got).abs().max()) < 1e-4


# ---------------------------------------------------------------- optimizer-checkpoint patch
def test_optimizer_patch_selects_only_ergo_params():
    from types import SimpleNamespace

    from primus.backends.megatron.core.transformer.ergo.norms import (
        ErgoGatedResidual,
        mark_fp32_params,
    )

    try:
        from primus.backends.megatron.patches import (
            ergo_optimizer_ckpt_patches as patch,
        )
    except Exception as e:  # noqa: BLE001 - the patch package imports Megatron training code
        pytest.skip(f"patch module does not import here: {e}")
    cfg = SimpleNamespace(
        hidden_size=4,
        layernorm_epsilon=1e-12,
        params_dtype=torch.bfloat16,
        ergo_residual_gate_init=0.0,
        ergo_keep_fp32_params=True,
    )
    mod = ErgoGatedResidual(cfg)
    assert mark_fp32_params(mod) == 2
    ergo_opt = SimpleNamespace(float16_groups=[[mod.weight]])
    other_opt = SimpleNamespace(float16_groups=[[torch.nn.Parameter(torch.zeros(2))]])
    from primus.backends.megatron.core.transformer.ergo import norms

    assert patch.ERGO_FP32_PARAM_ATTR == norms.ERGO_FP32_PARAM_ATTR
    assert patch.holds_ergo_params(ergo_opt)
    assert not patch.holds_ergo_params(other_opt)
    ctx = SimpleNamespace(extra={"backend_args": SimpleNamespace(model_type="ergo")})
    assert patch.is_ergo_model_type(ctx)
    ctx.extra["backend_args"].model_type = "gpt"
    assert not patch.is_ergo_model_type(ctx)


def test_main_param_groups_roundtrip_through_a_dict():
    try:
        from primus.backends.megatron.patches import (
            ergo_optimizer_ckpt_patches as patch,
        )
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"patch module does not import here: {e}")
    groups = [["a", "b"], [], ["c"]]
    keyed = patch.groups_by_index(groups)
    assert keyed == {"0": ["a", "b"], "2": ["c"]}
    assert patch.groups_as_list(keyed, 3) == groups
    # a load whose optimizer has a group the save layout left empty (and dropped)
    assert patch.groups_as_list({"0": ["a"]}, 2) == [["a"], []]
