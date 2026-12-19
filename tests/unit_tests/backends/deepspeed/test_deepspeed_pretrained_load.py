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


def _save_tiny(tmp_path_factory, tie, num_experts=4):
    cfg = transformers.Qwen3MoeConfig(
        vocab_size=VOCAB, hidden_size=64, intermediate_size=128, moe_intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        num_experts=num_experts, num_experts_per_tok=2, tie_word_embeddings=tie,
    )
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(cfg)
    path = tmp_path_factory.mktemp(f"tiny_qwen3_moe_tie{int(tie)}_e{num_experts}")
    model.save_pretrained(path)
    return str(path), {k: v.detach().clone() for k, v in model.state_dict().items()}


@pytest.fixture(scope="module")
def tiny_ckpt(tmp_path_factory):
    return _save_tiny(tmp_path_factory, tie=False)


@pytest.fixture(scope="module")
def tiny_ckpt_tied(tmp_path_factory):
    return _save_tiny(tmp_path_factory, tie=True)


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


@pytest.mark.parametrize("vocab", [VOCAB, 256, 320])
def test_pretrained_tied_embeddings_stay_tied(tiny_ckpt_tied, vocab):
    path, ref = tiny_ckpt_tied
    args = _args(path, vocab)
    model = build_hf_model(build_hf_config(args), args, "cpu", {})

    emb, head = model.get_input_embeddings(), model.get_output_embeddings()
    assert head.weight is emb.weight  # one tensor: the head trains with the embedding
    assert emb.weight.shape[0] == vocab
    torch.testing.assert_close(
        emb.weight.detach(), resize_vocab_like_megatron(ref["model.embed_tokens.weight"], vocab), rtol=0, atol=0
    )
    ids = torch.randint(0, min(vocab, VOCAB), (1, 8))
    out = model(input_ids=ids).logits
    assert out.shape == (1, 8, vocab)
    # logits really are hidden @ embedding^T over the resized vocabulary
    hidden = model.model(input_ids=ids).last_hidden_state
    torch.testing.assert_close(out, hidden @ emb.weight.T)


def _save_tokenizer(path, n_tokens):
    from tokenizers import Tokenizer, models, pre_tokenizers

    tok = Tokenizer(models.WordLevel({f"t{i}": i for i in range(n_tokens)}, unk_token="t0"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    transformers.PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="t0").save_pretrained(path)


@pytest.fixture(scope="module")
def tiny_ckpt_with_tokenizer(tiny_ckpt, tmp_path_factory):
    import shutil

    src, ref = tiny_ckpt
    path = tmp_path_factory.mktemp("tiny_with_tok")
    shutil.copytree(src, path, dirs_exist_ok=True)
    _save_tokenizer(path, 280)  # tokenizer smaller than the checkpoint vocab, like Qwen3 (151,669 < 151,936)
    return str(path), ref


def test_trim_below_tokenizer_length_rejected(tiny_ckpt_with_tokenizer):
    path, _ = tiny_ckpt_with_tokenizer
    args = _args(path, 256)
    with pytest.raises(ValueError, match="smaller than the tokenizer"):
        build_hf_model(build_hf_config(args), args, "cpu", {})


@pytest.mark.parametrize("vocab", [280, 290])
def test_trim_down_to_tokenizer_length_allowed(tiny_ckpt_with_tokenizer, vocab):
    path, _ = tiny_ckpt_with_tokenizer
    args = _args(path, vocab)
    assert build_hf_model(build_hf_config(args), args, "cpu", {}).config.vocab_size == vocab


def test_missing_tokenizer_warns(tiny_ckpt):
    from primus.backends.deepspeed.model_builder import check_vocab_covers_tokenizer

    with pytest.warns(UserWarning, match="cannot load the tokenizer"):
        check_vocab_covers_tokenizer(tiny_ckpt[0], 256)


def test_hf_checkpoint_revision(tmp_path):
    from primus.backends.deepspeed.model_builder import hf_checkpoint_revision

    snap = tmp_path / "models--Qwen--X" / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    assert hf_checkpoint_revision(str(snap)) == "abc123"

    local = tmp_path / "local_dir"
    (local / ".cache" / "huggingface" / "download").mkdir(parents=True)
    (local / ".cache" / "huggingface" / "download" / "config.json.metadata").write_text("ad44e7\nsha\n1.0\n")
    assert hf_checkpoint_revision(str(local)) == "ad44e7"

    assert hf_checkpoint_revision(str(tmp_path)) is None  # saved locally: unknown


def test_resize_vocab_like_megatron_matches_converter_rule():
    t = torch.arange(12.0).reshape(6, 2)
    assert torch.equal(resize_vocab_like_megatron(t, 4), t[:4])
    assert torch.equal(resize_vocab_like_megatron(t, 6), t)
    assert torch.equal(resize_vocab_like_megatron(t, 8)[6:], t[-1:].expand(2, -1))
