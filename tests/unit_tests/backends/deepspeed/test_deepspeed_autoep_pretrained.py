###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""hf_load_pretrained_weights + AutoEP: every EP rank's expert shard and router carry the
checkpoint's weights, and the shards together cover every expert exactly once.

GPU only: importing DeepSpeed pulls in aiter, which needs a visible GPU."""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="importing DeepSpeed (aiter) needs a GPU"
)
F = torch.nn.functional

from primus.backends.deepspeed.model_builder import build_hf_config, build_hf_model  # noqa: E402

VOCAB, HIDDEN, EXPERTS, LAYERS = 300, 64, 8, 2


@pytest.fixture(scope="module")
def tiny_moe_ckpt(tmp_path_factory):
    cfg = transformers.Qwen3MoeConfig(
        vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=128, moe_intermediate_size=32,
        num_hidden_layers=LAYERS, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        num_experts=EXPERTS, num_experts_per_tok=2, tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(cfg)
    path = tmp_path_factory.mktemp("tiny_qwen3_moe_autoep")
    model.save_pretrained(path)
    return str(path), {k: v.detach().clone() for k, v in model.state_dict().items()}


def _args(path, vocab=256):
    from types import SimpleNamespace

    return SimpleNamespace(
        hf_model_name_or_path=path, hf_config={"vocab_size": vocab}, hf_load_pretrained_weights=True,
        bf16=False, fp16=False, attn_implementation="sdpa", experts_implementation=None,
        zero_stage=1, recompute_activations=False, init_method_std=None,
    )


def _autoep(model, ep_size, ep_rank):
    from deepspeed.module_inject.auto_ep import AutoEP
    from deepspeed.module_inject.auto_ep_config import parse_autoep_config

    auto_ep = AutoEP(
        model,
        parse_autoep_config(
            {"enabled": True, "autoep_size": ep_size, "preset_model": "qwen3_moe", "use_grouped_mm": False}
        ),
    )
    specs = auto_ep.ep_parser()
    assert len(specs) == LAYERS
    auto_ep.replace_moe_layers(specs, ep_size=ep_size, ep_rank=ep_rank)
    layers = {n: m for n, m in model.named_modules() if type(m).__name__ == "AutoEPMoELayer"}
    assert len(layers) == LAYERS
    return layers


def _hf_expert(ref, layer, e, x):
    """Reference: the HF Qwen3MoeExperts computation for expert e (fused gate_up_proj, down_proj)."""
    prefix = f"model.layers.{layer}.mlp.experts"
    gate, up = F.linear(x, ref[f"{prefix}.gate_up_proj"][e]).chunk(2, -1)
    return F.linear(F.silu(gate) * up, ref[f"{prefix}.down_proj"][e])


@pytest.mark.parametrize("ep_size", [1, 2, 4])
def test_autoep_shards_carry_pretrained_experts(tiny_moe_ckpt, ep_size):
    from deepspeed.checkpoint.autoep_affine import autoep_experts_for_rank

    path, ref = tiny_moe_ckpt
    args = _args(path)
    x = torch.randn(5, HIDDEN, generator=torch.Generator().manual_seed(1))
    covered = {i: [] for i in range(LAYERS)}
    for rank in range(ep_size):
        model = build_hf_model(build_hf_config(args), args, "cpu", {})
        for name, layer in _autoep(model, ep_size, rank).items():
            i = int(name.split(".")[2])  # model.layers.<i>.mlp
            torch.testing.assert_close(
                layer.router.gate.weight.detach(), ref[f"model.layers.{i}.mlp.gate.weight"], rtol=0, atol=0
            )
            experts = list(autoep_experts_for_rank(layer.expert_placement_descriptor, rank))
            assert len(experts) == EXPERTS // ep_size == layer.experts.w1.shape[0]
            covered[i] += experts
            w1, w2, w3 = (p.detach() for p in (layer.experts.w1, layer.experts.w2, layer.experts.w3))
            for j, e in enumerate(experts):
                got = F.linear(F.silu(F.linear(x, w1[j])) * F.linear(x, w3[j]), w2[j])
                torch.testing.assert_close(
                    got, _hf_expert(ref, i, e, x), msg=f"rank {rank} layer {i} expert {e}"
                )
    for i in range(LAYERS):
        assert sorted(covered[i]) == list(range(EXPERTS)), f"layer {i}: experts {sorted(covered[i])}"


def test_autoep_model_matches_hf_model_end_to_end(tiny_moe_ckpt):
    """ep_size=1: the AutoEP-replaced pretrained model computes the same logits as the HF model."""
    path, _ = tiny_moe_ckpt
    args = _args(path)
    ref_model = build_hf_model(build_hf_config(args), args, "cuda", {}).eval()
    ep_model = build_hf_model(build_hf_config(args), args, "cpu", {})
    _autoep(ep_model, 1, 0)
    ep_model = ep_model.to("cuda").eval()
    ids = torch.randint(0, 256, (2, 16), generator=torch.Generator().manual_seed(2)).cuda()
    with torch.no_grad():
        torch.testing.assert_close(
            ep_model(input_ids=ids).logits, ref_model(input_ids=ids).logits, rtol=1e-4, atol=1e-4
        )
