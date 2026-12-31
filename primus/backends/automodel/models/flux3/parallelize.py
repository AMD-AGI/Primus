###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Whole-block activation checkpointing for FLUX.3.

WHY:
  AutoModel has no sidecar for ``Flux3Transformer2DModel``, so the default
  ``ModelParallelizer`` applies. Its layer discovery keeps only the longest
  ``ModuleList`` -- the single-stream blocks -- and its checkpointing wraps
  submodules by conventional name, which in a FLUX.3 block matches only the
  attention. The text blocks and the per-mode image blocks are not checkpointed
  at all, so ``fsdp.activation_checkpointing: true`` saves far less memory than
  it should.

WHAT (NO diffusers / AutoModel fork):
  Installs a block-checkpointing sidecar (``distributed/sidecar.py``) that wraps
  every block in all four lists, then hands the model to upstream's parallelizer
  with checkpointing off. The per-mode image blocks sit in an ``nn.ModuleDict``
  keyed by mode, hence the dotted names. The reference-image list is wrapped
  too: in a text-to-image run its blocks never run, and wrapping costs nothing.
  Sharding, mixed precision and ``reshard_after_forward`` are upstream's. If
  upstream adds a FLUX.3 sidecar it becomes the base, and this can be deleted
  once it checkpoints every list itself.
"""
from __future__ import annotations

from primus.backends.automodel.distributed import sidecar

_LOG_PREFIX = "[PrimusFlux3AC]"
_FLUX3_MODEL_NAME = "Flux3Transformer2DModel"
# In forward order, so the logged count is reproducible.
_FLUX3_BLOCK_ATTRS = (
    "txt_mode_blocks",
    "mode_blocks.image",
    "mode_blocks.image_cond",
    "single_transformer_blocks",
)


def _build(base):
    return sidecar.block_checkpointing(base, block_attrs=_FLUX3_BLOCK_ATTRS, log_prefix=_LOG_PREFIX)


def install() -> bool:
    """Install the FLUX.3 sidecar. Idempotent; edits no AutoModel source."""
    return sidecar.install(_FLUX3_MODEL_NAME, _build, log_prefix=_LOG_PREFIX)
