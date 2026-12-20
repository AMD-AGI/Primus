###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
MaxText patch: Primus-Turbo FlyDSL packed attention.

- ``maxtext.attention.turbo_flydsl_packed`` (Primus): with ``packing: true`` and
  ``use_turbo_attention: true``, ``AttentionOp.cudnn_flash_attention`` sends packed causal
  training attention to the Primus-Turbo FlyDSL varlen kernels
  (``primus.backends.maxtext.kernels.turbo_attention``); every other call, and any shape the
  kernels do not take, runs the original Transformer Engine path. It wraps the method, so it
  runs after the source rewrites of ``attention_patches`` (priority 90).
"""

import functools

from primus.core.patches import PatchContext, register_patch
from primus.core.utils.module_utils import log_rank_0, warning_rank_0

_PATCH_ID = "maxtext.attention.turbo_flydsl_packed"


@register_patch(
    patch_id=_PATCH_ID,
    backend="maxtext",
    phase="setup",
    description="Packed causal attention on the Primus-Turbo FlyDSL varlen kernels (use_turbo_attention)",
    condition=lambda ctx: True,
    priority=90,
)
def patch_turbo_flydsl_packed(ctx: PatchContext) -> None:
    del ctx
    prefix = f"[Patch:{_PATCH_ID}]"
    try:
        from maxtext.common.common_types import MODEL_MODE_TRAIN
        from maxtext.layers import attention_op
    except ImportError as e:
        warning_rank_0(f"{prefix} maxtext.layers.attention_op not importable; skipped: {e}")
        return
    owner = attention_op.AttentionOp
    orig = owner.cudnn_flash_attention
    if getattr(orig, "__primus_turbo_attention__", False):
        log_rank_0(f"{prefix} already installed.")
        return

    from primus.backends.maxtext.kernels import turbo_attention

    @functools.wraps(orig)
    def cudnn_flash_attention(
        self,
        query,
        key,
        value,
        decoder_segment_ids,
        segment_positions,
        model_mode=MODEL_MODE_TRAIN,
        sinks=None,
    ):
        if getattr(self.config, "use_turbo_attention", False):
            reason = turbo_attention.unsupported_reason(self, query, key, value, sinks, model_mode)
            if reason is None:
                return turbo_attention.packed_attention(self, query, key, value, decoder_segment_ids)
            turbo_attention.log_fallback(reason, query)
        return orig(self, query, key, value, decoder_segment_ids, segment_positions, model_mode, sinks=sinks)

    cudnn_flash_attention.__primus_turbo_attention__ = True
    owner.cudnn_flash_attention = cudnn_flash_attention
    log_rank_0(f"{prefix} use_turbo_attention routes packed causal attention to Primus-Turbo FlyDSL.")
