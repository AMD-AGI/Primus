###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``load_pretrained_strict``: stock ``from_pretrained`` plus a refusal of any key mismatch (CPU, tiny Wan)."""

import os

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from diffusers import WanTransformer3DModel  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

from primus.backends.diffusion.diffusers.interface import (  # noqa: E402
    PrimusDiffusionModel,
)
from primus.backends.diffusion.diffusers.models import _loading  # noqa: E402
from primus.backends.diffusion.diffusers.models._loading import (  # noqa: E402
    load_pretrained_strict,
)
from tests.unit_tests.backends.diffusion.diffusers.models import (  # noqa: E402
    checkpoint_edit as ckpt,
)

CFG = dict(
    patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=16, in_channels=4, out_channels=4, text_dim=16,
    freq_dim=16, ffn_dim=32, num_layers=2,
)  # fmt: skip


def test_a_clean_checkpoint_loads_and_the_counts_are_logged(tmp_path, monkeypatch):
    lines = []
    monkeypatch.setattr(_loading, "log_rank_0", lines.append)
    model = WanTransformer3DModel(**CFG)
    ckpt.save_stock(model, tmp_path, "single")
    loaded = load_pretrained_strict(WanTransformer3DModel, str(tmp_path), torch_dtype=torch.bfloat16)
    assert isinstance(loaded, WanTransformer3DModel) and loaded.dtype == torch.bfloat16
    assert len(lines) == 1
    assert f"loaded {len(model.state_dict())} tensors" in lines[0] and "0 missing, 0 unexpected" in lines[0]


def test_a_refusal_names_the_checkpoint_and_the_subfolder(tmp_path):
    ckpt.save_stock(WanTransformer3DModel(**CFG), tmp_path / "transformer", "single")
    ckpt.drop_key(tmp_path / "transformer")
    with pytest.raises(
        ValueError, match=r"checkpoint at .* \(subfolder 'transformer'\) does not match Wan"
    ) as e:
        load_pretrained_strict(WanTransformer3DModel, str(tmp_path), subfolder="transformer")
    # the generate CLI reaches the same loader through its own key; the message must not speak of training only
    assert "model_path" in str(e.value) and "Training would start" not in str(e.value)


def test_a_shard_that_lacks_a_tensor_its_index_lists_is_refused(tmp_path):
    """diffusers builds the key lists of a sharded checkpoint from its index and skips a tensor its shard does not
    hold, so the lists are empty and the parameter stays on the meta device: the loader names it."""
    ckpt.save_stock(WanTransformer3DModel(**CFG), tmp_path, "sharded")
    victim = ckpt.drop_key_from_shard(tmp_path)
    with pytest.raises(ValueError, match=r"does not match Wan.*1 tensor\(s\) left on the meta device") as e:
        load_pretrained_strict(WanTransformer3DModel, str(tmp_path))
    assert f"'{victim}'" in str(e.value) and "index lists a tensor that its shard lacks" in str(e.value)


def test_a_clean_sharded_checkpoint_has_nothing_on_the_meta_device(tmp_path):
    model = WanTransformer3DModel(**CFG)
    ckpt.save_stock(model, tmp_path, "sharded")
    loaded = load_pretrained_strict(WanTransformer3DModel, str(tmp_path))
    assert not any(t.is_meta for t in loaded.state_dict().values())


def test_tolerated_keys_are_not_an_error_and_every_other_key_still_is(tmp_path, monkeypatch):
    """``tolerate_missing`` / ``tolerate_unexpected`` excuse only the keys their predicate accepts: the caller restores
    those another way. The log says how many were left to the caller."""
    lines = []
    monkeypatch.setattr(_loading, "log_rank_0", lines.append)
    ckpt.save_stock(WanTransformer3DModel(**CFG), tmp_path, "single")
    path = os.path.join(tmp_path, "diffusion_pytorch_model.safetensors")
    tensors = load_file(path)
    tensors["extra.bias"] = torch.zeros(2)
    save_file(tensors, path, metadata={"format": "pt"})
    with pytest.raises(ValueError, match=r"the checkpoint has and the model lacks: 'extra\.bias'"):
        load_pretrained_strict(WanTransformer3DModel, str(tmp_path))
    load_pretrained_strict(
        WanTransformer3DModel, str(tmp_path), tolerate_unexpected=lambda key: key.endswith(".bias")
    )
    assert "0 missing, 0 unexpected (0 missing and 1 unexpected key(s) the caller restores)" in lines[-1]
    with pytest.raises(
        ValueError, match="'extra.bias'"
    ):  # a predicate for the other kind excuses nothing here
        load_pretrained_strict(WanTransformer3DModel, str(tmp_path), tolerate_missing=lambda key: True)
    del tensors["extra.bias"], tensors["proj_out.weight"]
    save_file(tensors, path, metadata={"format": "pt"})
    with pytest.raises(ValueError, match="'proj_out.weight'"):  # a tolerated name does not excuse another key
        load_pretrained_strict(
            WanTransformer3DModel, str(tmp_path), tolerate_missing=lambda key: key == "proj_out.bias"
        )


def test_a_tolerated_missing_key_may_stay_on_the_meta_device(tmp_path):
    """A key the caller restores after the load (``tolerate_missing``) can be left on the meta device by a load that
    lacks it: the meta-device check does not count it. Without the excuse the load is refused."""
    ckpt.save_stock(WanTransformer3DModel(**CFG), tmp_path, "single")
    tolerated = ckpt.drop_key(tmp_path)
    with pytest.raises(ValueError, match=f"the model has and the checkpoint lacks: '{tolerated}'"):
        load_pretrained_strict(WanTransformer3DModel, str(tmp_path))
    model = load_pretrained_strict(
        WanTransformer3DModel, str(tmp_path), tolerate_missing=lambda key: key == tolerated
    )
    assert model.state_dict()[tolerated].is_meta


def test_a_tolerated_key_does_not_excuse_another_tensor_left_on_the_meta_device(tmp_path):
    ckpt.save_stock(WanTransformer3DModel(**CFG), tmp_path, "sharded")
    tolerated = ckpt.drop_key(tmp_path)  # out of its shard and the index: reported as missing
    last = os.path.join(tmp_path, sorted(f for f in os.listdir(tmp_path) if f.endswith(".safetensors"))[-1])
    tensors = load_file(last)
    # taken out of its shard only: the index still lists it, so no key list shows it
    stranded = sorted(tensors)[0]
    del tensors[stranded]
    save_file(tensors, last, metadata={"format": "pt"})
    with pytest.raises(ValueError, match=r"1 tensor\(s\) left on the meta device") as e:
        load_pretrained_strict(
            WanTransformer3DModel, str(tmp_path), tolerate_missing=lambda key: key == tolerated
        )
    assert f"'{stranded}'" in str(e.value) and tolerated not in str(e.value)


def test_long_key_lists_are_cut_with_a_count():
    assert _loading._names(["b", "a"]) == "'a', 'b'"
    names = _loading._names([f"k{i:02d}" for i in range(_loading._SHOWN + 3)])
    assert names.endswith("'k07', and 3 more") and names.count("'") == 2 * _loading._SHOWN


def test_a_shape_mismatch_is_still_refused(tmp_path):
    ckpt.save_stock(WanTransformer3DModel(**CFG), tmp_path, "single")
    path = os.path.join(tmp_path, "diffusion_pytorch_model.safetensors")
    tensors = load_file(path)
    tensors["proj_out.weight"] = torch.zeros(3, 3)
    save_file(tensors, path, metadata={"format": "pt"})
    with pytest.raises((RuntimeError, ValueError), match="size mismatch|expected shape"):
        load_pretrained_strict(WanTransformer3DModel, str(tmp_path))


def test_a_shape_mismatch_diffusers_was_told_to_ignore_is_refused_too(tmp_path):
    """``ignore_mismatched_sizes=True`` keeps the model's initial value for the key and reports it in
    ``mismatched_keys``: the run would train on a random projection, so it is refused with the key named."""
    ckpt.save_stock(WanTransformer3DModel(**CFG), tmp_path, "single")
    path = os.path.join(tmp_path, "diffusion_pytorch_model.safetensors")
    tensors = load_file(path)
    tensors["proj_out.weight"] = torch.zeros(3, 3)
    save_file(tensors, path, metadata={"format": "pt"})
    with pytest.raises(ValueError, match=r"1 key\(s\) whose shape differs.*'proj_out.weight'"):
        load_pretrained_strict(WanTransformer3DModel, str(tmp_path), ignore_mismatched_sizes=True)


@pytest.mark.parametrize("sub", ["", "transformer"])
@pytest.mark.parametrize("layout", ["single", "sharded"])
def test_the_default_load_of_a_registered_model_refuses_bad_keys(isolated_registry, tmp_path, layout, sub):
    """A model registered with ``register_model`` and no ``load`` of its own gets ``PrimusDiffusionModel.load``: it
    refuses a checkpoint with a missing or an extra key, naming it, and loads a clean one."""

    class ToyWan(PrimusDiffusionModel, WanTransformer3DModel):
        pass

    isolated_registry.register_model(WanTransformer3DModel, name="toy-default-load")(ToyWan)
    cls = isolated_registry.get_by_name("toy-default-load").primus_cls
    assert "load" not in vars(cls)  # the inherited default, not an override

    def load(path):
        return cls.load({"load_from_pretrained_path": path, "subfolder": sub or None})

    ckpt.check_strict_load(load, WanTransformer3DModel(**CFG), tmp_path, layout, sub=sub)
