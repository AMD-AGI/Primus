###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Compatibility for PEFT's pre-wrap checkpoint validation with Megatron-LM."""

import torch
from megatron.core.dist_checkpointing.mapping import ShardedTensor
from megatron.core.dist_checkpointing.strategies.torch import TorchDistLoadShardedStrategy
from torch.distributed.checkpoint.metadata import TensorStorageMetadata


class PeftLoadStrategy(TorchDistLoadShardedStrategy):
    """Keep Megatron's log_all checks without passing DCP's strides to torch.empty."""

    def load_tensors_metadata(self, checkpoint_dir, metadata=None):
        # The pinned Megatron calls this from load_sharded_metadata with the DCP
        # metadata already read. Only the temporary meta tensors need adaptation.
        if metadata is None:
            return super().load_tensors_metadata(checkpoint_dir)
        tensors = {}
        for key, entry in metadata.state_dict_metadata.items():
            if isinstance(entry, TensorStorageMetadata):
                kwargs = vars(entry.properties).copy()
                kwargs.pop("strides", None)
                tensor = torch.empty(entry.size, device="meta", **kwargs)
                tensors[key] = ShardedTensor.from_rank_offsets(key, tensor).without_data()
        return tensors
