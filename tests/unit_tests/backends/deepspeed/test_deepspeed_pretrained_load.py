###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""hf_load_pretrained_weights: weights are loaded exactly and the vocabulary is trimmed/padded
like Primus' HF->Megatron converter (native_convert_common.pad_vocab). CPU only, tiny model."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from primus.backends.deepspeed.model_builder import (  # noqa: E402
    build_hf_config,
    build_hf_model,
    resize_vocab_like_megatron,
)

VOCAB = 300


@pytest.fixture(scope="module")
def tiny_ckpt(tmp_path_factory):
    cfg = transformers.Qwen3MoeConfig(
        vocab_size=VOCAB, hidden_size=64, intermediate_size=128, moe_intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        num_experts=4, num_experts_per_tok=2, tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(cfg)
    path = tmp_path_factory.mktemp("tiny_qwen3_moe")
    model.save_pretrained(path)
    return str(path), {k: v.detach().clone() for k, v in model.state_dict().items()}


def _args(path, vocab):
    return SimpleNamespace(
        hf_model_name_or_path=path, hf_config={"vocab_size": vocab}, hf_load_pretrained_weights=True,
        bf16=False, fp16=False, attn_implementation="sdpa", experts_implementation=None,
        zero_stage=1, recompute_activations=False, init_method_std=None,
    )


@pytest.mark.parametrize("vocab", [VOCAB, 256, 320])
def test_pretrained_weights_and_vocab(tiny_ckpt, vocab):
    path, ref = tiny_ckpt
    args = _args(path, vocab)
    cfg = build_hf_config(args)
    model = build_hf_model(cfg, args, "cpu", {})
    sd = model.state_dict()

    assert model.config.vocab_size == vocab
    for name in ("model.embed_tokens.weight", "lm_head.weight"):
        assert sd[name].shape[0] == vocab
        torch.testing.assert_close(sd[name], resize_vocab_like_megatron(ref[name], vocab), rtol=0, atol=0)
        n = min(vocab, VOCAB)
        torch.testing.assert_close(sd[name][:n], ref[name][:n], rtol=0, atol=0)  # real rows kept as-is
        if vocab > VOCAB:
            assert torch.equal(sd[name][VOCAB:], ref[name][-1:].expand(vocab - VOCAB, -1))  # pad = last row
    # every other weight is the checkpoint's, untouched
    for k, v in ref.items():
        if k not in ("model.embed_tokens.weight", "lm_head.weight"):
            torch.testing.assert_close(sd[k], v, rtol=0, atol=0, msg=k)
    # and the model runs
    out = model(input_ids=torch.randint(0, min(vocab, VOCAB), (1, 8))).logits
    assert out.shape == (1, 8, vocab)


def test_resize_vocab_like_megatron_matches_converter_rule():
    t = torch.arange(12.0).reshape(6, 2)
    assert torch.equal(resize_vocab_like_megatron(t, 4), t[:4])
    assert torch.equal(resize_vocab_like_megatron(t, 6), t)
    assert torch.equal(resize_vocab_like_megatron(t, 8)[6:], t[-1:].expand(2, -1))
