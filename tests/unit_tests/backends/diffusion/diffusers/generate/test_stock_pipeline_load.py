###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

# requires-diffusers
"""``load_stock_pipeline`` on a tiny pipeline directory whose VAE is a sharded checkpoint (CPU, no download): a shard
that lacks a tensor of its index is refused by name, not with "Cannot copy out of meta tensor"."""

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


def _pipeline(root, family, gap):
    """A pipeline directory with a sharded VAE, a scheduler and the tokenizers (the text encoders and the transformer are
    what ``load_stock_pipeline`` leaves out); with ``gap`` the last shard lacks one tensor that the index still lists.
    Returns that tensor's name (None without ``gap``)."""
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
    (root / "model_index.json").write_text(json.dumps(index))
    if not gap:
        return None
    (weight_index,) = (root / "vae").glob("*.index.json")
    shards = sorted(set(json.loads(weight_index.read_text())["weight_map"].values()))
    assert len(shards) >= 2
    tensors = load_file(str(root / "vae" / shards[-1]))
    key = sorted(tensors)[-1]
    del tensors[key]
    save_file(tensors, str(root / "vae" / shards[-1]), metadata={"format": "pt"})
    return key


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
