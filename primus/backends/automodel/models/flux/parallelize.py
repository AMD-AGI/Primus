###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Whole-block activation checkpointing for FLUX.

WHY:
  AutoModel has no sidecar for ``FluxTransformer2DModel``, so the default
  ``ModelParallelizer`` applies. Its layer discovery keeps only the longest
  ``ModuleList`` -- the 38 single-stream blocks -- and its checkpointing wraps
  submodules by conventional name, which in a FLUX block matches only ``attn``.
  The 19 dual-stream blocks are not checkpointed at all, so
  ``fsdp.activation_checkpointing: true`` saves far less memory than it should.

WHAT (NO diffusers / AutoModel fork):
  Installs a block-checkpointing sidecar (``distributed/sidecar.py``) that wraps
  every block in both lists, then hands the model to upstream's parallelizer
  with checkpointing off. Sharding, mixed precision and ``reshard_after_forward``
  are upstream's. If upstream adds a FLUX sidecar it becomes the base, and this
  can be deleted once it checkpoints both lists itself.

  With ``primus_perf.flux_fsdp_copy_engine_gather`` set (``copy`` or ``symm``),
  the sidecar gives every FSDP module the copy-engine weight all-gather once
  upstream has applied ``fully_shard`` (``copy_engine_gather.install``). With
  the key off nothing about the sidecar changes.
"""
from __future__ import annotations

from primus.backends.automodel.distributed import sidecar
from primus.backends.automodel.models.flux import copy_engine_gather

_LOG_PREFIX = "[PrimusFluxAC]"
_FLUX_MODEL_NAME = "FluxTransformer2DModel"
# Dual-stream then single-stream, so the logged count is reproducible.
_FLUX_BLOCK_ATTRS = ("transformer_blocks", "single_transformer_blocks")


def _build(base):
    sidecar_cls = sidecar.block_checkpointing(base, block_attrs=_FLUX_BLOCK_ATTRS, log_prefix=_LOG_PREFIX)
    try:
        gather_impl = copy_engine_gather.configured_impl()
    except ValueError as exc:
        # run_patches swallows an Exception raised by a patch and trains on without it, here without the
        # block-checkpointing sidecar. A misspelt value must stop the run, so escalate to SystemExit.
        raise SystemExit(f"{_LOG_PREFIX} {exc}") from exc
    if gather_impl is not None:
        gather_prefixes = copy_engine_gather.configured_prefixes()

        class PrimusFluxCopyEngineGather(sidecar_cls):
            def parallelize(self, model, mesh_context, /):
                parallelized = super().parallelize(model, mesh_context)
                target = model if parallelized is None else parallelized
                copy_engine_gather.install(
                    target,
                    gather_impl,
                    gather_prefixes,
                    getattr(getattr(mesh_context, "strategy_config", None), "reshard_after_forward", None),
                )
                return parallelized

        sidecar_cls = PrimusFluxCopyEngineGather
    return sidecar_cls


def install() -> bool:
    """Install the FLUX sidecar. Idempotent; edits no AutoModel source."""
    return sidecar.install(_FLUX_MODEL_NAME, _build, log_prefix=_LOG_PREFIX)
