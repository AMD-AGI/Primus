###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Also drop the cross-attention K/V projections that QKV fusion leaves unused.

WHY:
  ``model.fuse_qkv_projections`` calls diffusers' ``fuse_qkv_projections``, which adds
  ``to_qkv`` to self-attention and ``to_kv`` to cross-attention but keeps the original
  projections. ``model.compact_fused_qkv_projections`` then removes ``to_q``/``to_k``/
  ``to_v`` only from modules that have ``to_qkv``, so every Wan cross-attention keeps an
  unused ``to_k`` and ``to_v`` (2 * dim^2 weights per block). FSDP2 still
  all-gathers them each forward and recompute, and the optimizer carries their state.

WHAT:
  Wraps AutoModel's ``_compact_fused_qkv_projection_modules`` so that after its own pass
  it removes ``to_k``/``to_v`` from fused modules that have ``to_kv`` but no ``to_qkv``.
  Cross-attention keeps using ``to_q`` and ``to_kv``, so the forward is unchanged.

Settings (module config, ``primus_wan:`` section):
  compact_cross_kv: false   enable the wrapper (default off). Takes effect only with
                            model.fuse_qkv_projections and model.compact_fused_qkv_projections.
"""
from __future__ import annotations

import logging

from primus.backends.automodel import options

logger = logging.getLogger(__name__)

_LOG_PREFIX = "[PrimusWan-CompactCrossKV]"
_MARKER = "_primus_compact_cross_kv"


def is_enabled() -> bool:
    """Whether the cross-attention K/V projections should be removed after fusion."""
    return options.flag("primus_wan.compact_cross_kv")


def install() -> bool:
    """Wrap AutoModel's fused-QKV compaction. Idempotent."""
    from nemo_automodel._diffusers import auto_diffusion_pipeline as adp

    original = adp._compact_fused_qkv_projection_modules
    if getattr(original, _MARKER, False):
        return False

    def compact(module, module_name):
        removed_modules, removed_parameters = original(module, module_name)
        # The option is read per call, so a later job in the same process that turns it off keeps its K/V.
        if not is_enabled():
            return removed_modules, removed_parameters
        extra_modules = extra_parameters = 0
        for child in list(module.modules()):
            # Wan's attention only: another model's fused cross-attention may still read to_k / to_v.
            if type(child).__name__ != "WanAttention" or not getattr(child, "fused_projections", False):
                continue
            if hasattr(child, "to_qkv") or not hasattr(child, "to_kv"):
                continue
            for projection_name in ("to_k", "to_v"):
                parameter_count = adp._remove_child_module(child, projection_name)
                if parameter_count:
                    extra_modules += 1
                    extra_parameters += parameter_count
        logger.info(
            "%s Removed %d cross-attention projection modules with %s parameters in %s",
            _LOG_PREFIX,
            extra_modules,
            f"{extra_parameters:,}",
            module_name,
        )
        return removed_modules + extra_modules, removed_parameters + extra_parameters

    setattr(compact, _MARKER, True)
    adp._compact_fused_qkv_projection_modules = compact
    logger.info("%s fused-QKV compaction now also removes cross-attention to_k/to_v", _LOG_PREFIX)
    return True
