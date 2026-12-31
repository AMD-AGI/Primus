###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Edit a checkpoint saved by stock diffusers (single file or sharded) and check that a Primus ``load`` refuses it.

Used by the per-model loader tests: ``check_strict_load(load, stock_model, tmp_path, layout)`` saves the stock model,
then loads the untouched copy (must work), a copy with one key dropped and a copy with one key added (both must be
refused, naming the key and the counts), and, for a sharded layout, a copy whose shard lacks a tensor that the index
still lists (refused by name, as left on the meta device), on CPU with tiny random models.
"""

import json
import os
import re
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

INDEX = "diffusion_pytorch_model.safetensors.index.json"
EXTRA = "extra_block.weight"


def save_stock(model, directory, layout):
    """``model.save_pretrained(directory)``, as one file or as several shards."""
    model.save_pretrained(directory, max_shard_size="20KB" if layout == "sharded" else "5GB")
    shards = [f for f in os.listdir(directory) if f.endswith(".safetensors")]
    assert (len(shards) > 1) == (layout == "sharded")
    assert os.path.isfile(os.path.join(directory, INDEX)) == (layout == "sharded")


def _edit(directory, mutate):
    index_path = os.path.join(directory, INDEX)
    index = None
    if os.path.isfile(index_path):
        with open(index_path) as f:
            index = json.load(f)
    shards = sorted(f for f in os.listdir(directory) if f.endswith(".safetensors"))
    return mutate(directory, shards, index, index_path)


def drop_key(directory):
    """Remove one tensor from the saved weights (and from the shard index); returns its name."""

    def mutate(directory, shards, index, index_path):
        for name in shards:
            tensors = load_file(os.path.join(directory, name))
            keys = sorted(tensors)
            victim = keys[len(keys) // 2]
            del tensors[victim]
            save_file(tensors, os.path.join(directory, name), metadata={"format": "pt"})
            if index is not None:
                del index["weight_map"][victim]
                with open(index_path, "w") as f:
                    json.dump(index, f)
            return victim

    return _edit(directory, mutate)


def drop_key_from_shard(directory):
    """Remove one tensor from a shard and leave the shard index as it was, so the index still lists it (a directory
    edited by hand; ``save_pretrained`` never writes one). Returns its name."""

    def mutate(directory, shards, index, index_path):
        assert index is not None, "needs a sharded checkpoint"
        name = shards[0]
        tensors = load_file(os.path.join(directory, name))
        keys = sorted(tensors)
        victim = keys[len(keys) // 2]
        del tensors[victim]
        save_file(tensors, os.path.join(directory, name), metadata={"format": "pt"})
        assert victim in index["weight_map"]
        return victim

    return _edit(directory, mutate)


def add_key(directory, key=EXTRA):
    """Add one tensor the model does not have to the saved weights (and to the shard index)."""

    def mutate(directory, shards, index, index_path):
        tensors = load_file(os.path.join(directory, shards[0]))
        tensors[key] = torch.zeros(3)
        save_file(tensors, os.path.join(directory, shards[0]), metadata={"format": "pt"})
        if index is not None:
            index["weight_map"][key] = shards[0]
            with open(index_path, "w") as f:
                json.dump(index, f)
        return key

    return _edit(directory, mutate)


def check_strict_load(load, stock_model, tmp_path, layout, sub=""):
    """``load(path)`` returns the Primus model from a checkpoint directory. ``sub``: where the stock weights sit under
    ``path`` (``"transformer"`` for a pipeline directory)."""
    tmp_path = Path(tmp_path)
    for case in ("clean", "dropped", "added", "both", "short_shard"):
        save_stock(stock_model, tmp_path / case / sub, layout)
    model = load(str(tmp_path / "clean"))
    assert not any(p.is_meta for p in model.parameters())  # the control loads with every weight present

    victim = drop_key(tmp_path / "dropped" / sub)
    with pytest.raises(
        ValueError, match=re.escape(f"1 key(s) the model has and the checkpoint lacks: '{victim}'")
    ):
        load(str(tmp_path / "dropped"))

    add_key(tmp_path / "added" / sub)
    with pytest.raises(
        ValueError, match=re.escape(f"1 key(s) the checkpoint has and the model lacks: '{EXTRA}'")
    ):
        load(str(tmp_path / "added"))

    victim = drop_key(tmp_path / "both" / sub)
    add_key(tmp_path / "both" / sub)
    with pytest.raises(ValueError) as err:
        load(str(tmp_path / "both"))
    assert victim in str(err.value) and EXTRA in str(err.value)

    # the index lists a tensor that its shard does not hold: only the meta device shows it
    if layout == "sharded":
        victim = drop_key_from_shard(tmp_path / "short_shard" / sub)
        left = "1 tensor(s) left on the meta device after loading, which no checkpoint file supplied"
        with pytest.raises(ValueError, match=re.escape(left) + ".*" + re.escape(f"'{victim}'")):
            load(str(tmp_path / "short_shard"))
