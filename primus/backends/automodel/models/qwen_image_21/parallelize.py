###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Whole-block activation checkpointing for Qwen-Image-2.1.

WHY:
  AutoModel has no sidecar for ``QwenImage21Transformer2DModel``, so the default
  ``ModelParallelizer`` applies. It finds ``transformer_blocks``, but its
  checkpointing wraps submodules by conventional name, which in a Qwen-Image-2.1
  block matches only the attention. The SwiGLU MLP (three times the model width)
  and both norms keep their activations, so ``fsdp.activation_checkpointing:
  true`` saves far less memory than it should. Upstream's Qwen-Image sidecar is
  registered for the other class, ``QwenImageTransformer2DModel``, and expects
  its dual-stream blocks, so it does not apply.

WHAT (NO diffusers / AutoModel fork):
  Installs a block-checkpointing sidecar (``distributed/sidecar.py``) that wraps
  every one of the transformer blocks whole, then hands the model to upstream's
  parallelizer with checkpointing off. Sharding, mixed precision and
  ``reshard_after_forward`` are upstream's. If upstream adds a Qwen-Image-2.1
  sidecar it becomes the base, and this can be deleted once it checkpoints whole
  blocks itself.
"""
from __future__ import annotations

from primus.backends.automodel.distributed import sidecar

_LOG_PREFIX = "[PrimusQwenImage21AC]"
_QWEN_IMAGE_21_MODEL_NAME = "QwenImage21Transformer2DModel"
_QWEN_IMAGE_21_BLOCK_ATTRS = ("transformer_blocks",)


def _build(base):
    return sidecar.block_checkpointing(base, block_attrs=_QWEN_IMAGE_21_BLOCK_ATTRS, log_prefix=_LOG_PREFIX)


def install() -> bool:
    """Install the Qwen-Image-2.1 sidecar. Idempotent; edits no AutoModel source."""
    return sidecar.install(_QWEN_IMAGE_21_MODEL_NAME, _build, log_prefix=_LOG_PREFIX)
