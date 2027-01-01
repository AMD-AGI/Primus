###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

# requires-diffusers
"""``load_stock_pipeline`` on a tiny pipeline directory (CPU, no download): a sharded VAE whose shard lacks a tensor of
its index is refused by name, not with "Cannot copy out of meta tensor"; a text encoder whose checkpoint lacks a key (one
file, or a shard of a sharded one) is refused by name, not loaded with that weight at its random initialisation."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from diffusers import (  # noqa: E402
    AutoencoderKL,
    AutoencoderKLWan,
    FlowMatchEulerDiscreteScheduler,
)
from safetensors.torch import load_file, save_file  # noqa: E402

from primus.backends.diffusion.diffusers.generate import core  # noqa: E402

_VAE_CLASS = {"flux": "AutoencoderKL", "wan": "AutoencoderKLWan"}
_PIPELINE_CLASS = {"flux": "FluxPipeline", "wan": "WanPipeline"}
_TEXT_ENCODERS = {
    "flux": {"text_encoder": "CLIPTextModel", "text_encoder_2": "T5EncoderModel"},
    "wan": {"text_encoder": "UMT5EncoderModel"},
}
_TOKENIZERS = {
    "flux": ("tokenizer", "tokenizer_2"),
    "wan": ("tokenizer",),
}  # the pipeline wants them, VAE-only or not


def _tokenizer(path):
    from transformers import PreTrainedTokenizerFast

    vocab = {"<pad>": 0, "</s>": 1, "<unk>": 2, "w": 3}
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token="<pad>", eos_token="</s>", unk_token="<unk>", model_max_length=8
    ).save_pretrained(path)


def _vae(family):
    if family == "wan":
        return AutoencoderKLWan(
            base_dim=8, z_dim=16, dim_mult=[1, 2], num_res_blocks=1, temperal_downsample=[False]
        )
    return AutoencoderKL(
        in_channels=3, out_channels=3, down_block_types=("DownEncoderBlock2D",) * 2,
        up_block_types=("UpDecoderBlock2D",) * 2, block_out_channels=(8, 8), layers_per_block=1,
        latent_channels=4, norm_num_groups=4,
    )  # fmt: skip


def _drop_tensor(folder, shard):
    """Remove one tensor from a checkpoint folder's weights (its index keeps listing it): from the last shard of a sharded
    checkpoint with ``shard``, else from the single file. Never an embedding (``embed_tokens``, or the ``shared`` weight that
    T5 and UMT5 tie to it), so the test drops an ordinary weight and not the tie. Returns its name.
    """
    if shard:
        (weight_index,) = folder.glob("*.index.json")
        shards = sorted(set(json.loads(weight_index.read_text())["weight_map"].values()))
        assert len(shards) >= 2
        file = folder / shards[-1]
    else:
        (file,) = folder.glob("*.safetensors")
    tensors = load_file(str(file))
    key = sorted(name for name in tensors if "embed" not in name and not name.startswith("shared."))[-1]
    del tensors[key]
    save_file(tensors, str(file), metadata={"format": "pt"})
    return key


def _text_encoders(root, family, gap):
    """Tiny text encoders of the pipeline (CLIP and T5 for flux, UMT5 for wan). The first one (``text_encoder``) is the one
    with the ``gap``: ``"missing"`` (one file that lacks a weight) or ``"shard"`` (sharded, its last shard lacks a tensor
    that the index still lists). Returns that weight's name (None without ``gap``)."""
    from transformers import (
        CLIPTextConfig,
        CLIPTextModel,
        T5Config,
        T5EncoderModel,
        UMT5Config,
        UMT5EncoderModel,
    )

    t5 = dict(vocab_size=32, d_model=16, d_kv=4, d_ff=32, num_layers=1, num_heads=2)
    if family == "flux":
        first = CLIPTextModel(
            CLIPTextConfig(
                vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2,
                max_position_embeddings=16, projection_dim=8, bos_token_id=0, eos_token_id=1,
            )
        )  # fmt: skip
        T5EncoderModel(T5Config(**t5)).save_pretrained(root / "text_encoder_2")
    else:
        first = UMT5EncoderModel(UMT5Config(**t5))
    first.save_pretrained(root / "text_encoder", **({"max_shard_size": "3KB"} if gap == "shard" else {}))
    return _drop_tensor(root / "text_encoder", gap == "shard") if gap else None


def _pipeline(root, family, gap=False, text_gap=None, text=False):
    """A pipeline directory with a sharded VAE, a scheduler and the tokenizers (the transformer is what
    ``load_stock_pipeline`` leaves out; the text encoders are written with ``text`` or ``text_gap``); with ``gap`` the last
    VAE shard lacks one tensor that the index still lists, with ``text_gap`` (see :func:`_text_encoders`) a text encoder
    lacks one. Returns the name of the tensor left out (None without a gap)."""
    _vae(family).save_pretrained(root / "vae", max_shard_size="3KB")
    FlowMatchEulerDiscreteScheduler().save_pretrained(root / "scheduler")
    for name in _TOKENIZERS[family]:
        _tokenizer(str(root / name))
    index = {
        "_class_name": _PIPELINE_CLASS[family],
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
        "vae": ["diffusers", _VAE_CLASS[family]],
        **{name: ["transformers", "PreTrainedTokenizerFast"] for name in _TOKENIZERS[family]},
    }
    key = None
    if text or text_gap:
        key = _text_encoders(root, family, text_gap)
        index.update({name: ["transformers", cls] for name, cls in _TEXT_ENCODERS[family].items()})
    (root / "model_index.json").write_text(json.dumps(index))
    return _drop_tensor(root / "vae", shard=True) if gap else key


@pytest.mark.parametrize("family", ["flux", "wan"])
def test_a_vae_shard_that_lacks_a_tensor_of_its_index_is_refused_by_name(tmp_path, family):
    key = _pipeline(tmp_path, family, gap=True)
    with pytest.raises(ValueError, match="left on the meta device") as err:
        core.load_stock_pipeline(family, str(tmp_path), "float32", "cpu", vae_only=True)
    assert f"vae.{key}" in str(err.value) and str(tmp_path) in str(err.value)


@pytest.mark.parametrize("family", ["flux", "wan"])
def test_a_complete_sharded_vae_loads(tmp_path, family):
    _pipeline(tmp_path, family, gap=False)
    pipe = core.load_stock_pipeline(family, str(tmp_path), "float32", "cpu", vae_only=True)
    assert type(pipe.vae).__name__ == _VAE_CLASS[family]
    assert not any(tensor.is_meta for tensor in pipe.vae.state_dict().values())


@pytest.mark.parametrize("gap", ["missing", "shard"])
@pytest.mark.parametrize("family", ["flux", "wan"])
def test_a_text_encoder_that_lacks_a_key_is_refused_by_name(tmp_path, family, gap):
    key = _pipeline(tmp_path, family, text_gap=gap)
    with pytest.raises(ValueError, match="does not match") as err:
        core.load_stock_pipeline(family, str(tmp_path), "float32", "cpu")
    message = str(err.value)
    assert f"'{key}'" in message and "'text_encoder'" in message and str(tmp_path) in message
    assert _TEXT_ENCODERS[family]["text_encoder"] in message
    # the remedy names the option that the text encoder comes from, not the transformer's (load_pretrained_strict's own)
    assert "primus_diffusion_generate.pipeline_path" in message
    assert "load_from_pretrained_path" not in message and "transformer checkpoint" not in message


@pytest.mark.parametrize("family", ["flux", "wan"])
def test_complete_text_encoders_load_and_vae_only_skips_them(tmp_path, family):
    _pipeline(tmp_path, family, text=True)
    pipe = core.load_stock_pipeline(family, str(tmp_path), "float32", "cpu")
    for name, cls in _TEXT_ENCODERS[family].items():
        assert type(getattr(pipe, name)).__name__ == cls
    assert not any(
        t.is_meta
        for c in pipe.components.values()
        if hasattr(c, "state_dict")
        for t in c.state_dict().values()
    )
    decode_only = core.load_stock_pipeline(family, str(tmp_path), "float32", "cpu", vae_only=True)
    assert all(getattr(decode_only, name) is None for name in _TEXT_ENCODERS[family])
