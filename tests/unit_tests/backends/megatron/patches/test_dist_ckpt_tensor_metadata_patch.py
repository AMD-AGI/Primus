###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Tests for the dist-checkpoint tensor metadata patch (torch ``TensorProperties.strides``)."""

import dataclasses

import pytest
import torch

strategies = pytest.importorskip("megatron.core.dist_checkpointing.strategies.torch")

from torch.distributed.checkpoint.metadata import (  # noqa: E402
    Metadata,
    TensorProperties,
    TensorStorageMetadata,
)

from primus.backends.megatron.patches import (  # noqa: E402
    dist_ckpt_tensor_metadata_patches as patch_mod,
)


def test_load_tensors_metadata_reads_this_torchs_metadata():
    # Metadata as this torch writes it: on torch builds whose TensorProperties has a
    # strides field, that field is set, and torch.empty rejects it without the patch.
    props = TensorProperties(dtype=torch.bfloat16)
    if "strides" in {f.name for f in dataclasses.fields(TensorProperties)}:
        props = dataclasses.replace(props, strides=(8, 1))
    metadata = Metadata(
        state_dict_metadata={"w": TensorStorageMetadata(properties=props, size=torch.Size([4, 8]), chunks=[])}
    )

    patch_mod.patch_load_tensors_metadata(None)
    sharded = strategies.TorchDistLoadShardedStrategy().load_tensors_metadata(None, metadata)

    assert sharded["w"].dtype == torch.bfloat16
    assert tuple(sharded["w"].global_shape) == (4, 8)
