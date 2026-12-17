###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Megatron dist-checkpoint tensor metadata patch
==============================================

``TorchDistLoadShardedStrategy.load_tensors_metadata`` builds a meta tensor for each
checkpoint entry with ``torch.empty(tp.size, **tp.properties.__dict__, device='meta')``.
Newer torch adds a ``strides`` field to
``torch.distributed.checkpoint.metadata.TensorProperties``, which ``torch.empty`` doesn't
accept, so reading a checkpoint's metadata fails with
``TypeError: empty() got an unexpected keyword argument 'strides'``. Seen on torch 2.17
when an SFT/LoRA run loads its base checkpoint.

Upstream Megatron-LM already builds the meta tensor from the dtype alone; this applies
the same change to the vendored Megatron-LM. It is skipped when torch's
``TensorProperties`` has no ``strides`` field or Megatron-LM no longer has the old line.
"""

import dataclasses
import inspect

from primus.backends.megatron.patches._patch_guard import is_patched, mark_patched
from primus.backends.megatron.patches._source_patch_utils import patch_method_source
from primus.core.patches import PatchContext, register_patch
from primus.core.utils.module_utils import log_rank_0

_PATCH_KEY = "megatron.dist_ckpt.tensor_metadata_dtype_only"

_ORI = "torch.empty(tp.size, **tp.properties.__dict__, device='meta')"
_NEW = "torch.empty(tp.size, dtype=tp.properties.dtype, device='meta')"


def _torch_tensor_properties_has_strides(ctx: PatchContext) -> bool:
    from torch.distributed.checkpoint.metadata import TensorProperties

    return "strides" in {f.name for f in dataclasses.fields(TensorProperties)}


@register_patch(
    _PATCH_KEY,
    backend="megatron",
    phase="before_train",
    description=(
        "Build dist-checkpoint meta tensors from the dtype only, so torch's "
        "TensorProperties.strides doesn't reach torch.empty."
    ),
    condition=_torch_tensor_properties_has_strides,
)
def patch_load_tensors_metadata(ctx: PatchContext) -> None:
    from megatron.core.dist_checkpointing.strategies.torch import (
        TorchDistLoadShardedStrategy,
    )

    if is_patched(TorchDistLoadShardedStrategy, _PATCH_KEY):
        return
    if _ORI not in inspect.getsource(TorchDistLoadShardedStrategy.load_tensors_metadata):
        log_rank_0(
            f"[Patch:{_PATCH_KEY}] Megatron-LM no longer passes every TensorProperties field; skipping."
        )
        return

    patch_method_source(TorchDistLoadShardedStrategy, "load_tensors_metadata", _ORI, _NEW)
    mark_patched(TorchDistLoadShardedStrategy, _PATCH_KEY)
    log_rank_0(f"[Patch:{_PATCH_KEY}] Patched TorchDistLoadShardedStrategy.load_tensors_metadata.")
