###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""xAttention override for diffusers attention.

Experimental, as ``turbo_attention_backend: xattention`` is in the Megatron backend: the
kernels are the same (see ``primus_turbo.yaml`` there).

WHAT:
  Rebinds the FLASH and AITER backend functions to xAttention's kernels through
  ``XAttentionOp`` (primus/backends/megatron/core/extensions/xattention_attention.py,
  which imports nothing of Megatron), in the batch-first layout diffusers hands
  over. See ``_backend_registry`` for the seam, the fallback conditions and the
  mutual exclusion with the other attention overrides.

PRECISION:
  ``bf16`` runs the model's q/k/v as they are. ``fp8`` quantizes them per tensor
  inside the call, as the Megatron backend's xAttention does for fp8 attention.
  diffusers' dispatch does not say which layer is calling, so every layer of one
  shape shares one op, and with it the op's memory of the backward's dS range
  (see ``XAttentionOp``). The ``sync`` guard redoes a backward whose scale did not
  fit, so sharing costs a rerun now and then and never a wrong gradient; ``async``
  would need a per-step check this backend has no place for, and is not offered.

Settings (module config):
  primus_xattention.enabled: false      enable the override (default off = no-op)
  primus_xattention.precision: bf16     bf16 | fp8
  primus_xattention.fp8_ds_headroom: 8  see XAttentionOp
"""
from __future__ import annotations

import logging
from typing import Optional

from primus.backends.automodel import options
from primus.backends.automodel.attention import _backend_registry

logger = logging.getLogger(__name__)

OVERRIDE_NAME = "xattention"
_LOG_PREFIX = "[xAttention]"

# One op per (precision, q shape, k shape): see PRECISION above.
_ops: dict = {}


def is_enabled() -> bool:
    """Whether the xAttention override was requested."""
    return options.flag("primus_xattention.enabled")


def precision() -> str:
    return str(options.get("primus_xattention.precision", "bf16")).strip().lower()


def unsupported(q, k, v, is_causal: bool = False) -> Optional[str]:
    """Why the xAttention kernels cannot serve this call, or None if they can."""
    import torch

    from primus.backends.megatron.core.extensions.xattention_attention import (
        check_head_dims,
    )

    if q.dtype not in (torch.bfloat16, torch.float16):
        return f"q/k/v are {q.dtype}, and the kernels take bf16 or fp16"
    try:
        check_head_dims(q.shape[-1], k.shape[-1], v.shape[-1], precision())
    except NotImplementedError as e:
        return str(e)
    if q.shape[2] % k.shape[2]:
        return f"{q.shape[2]} query heads do not divide by {k.shape[2]} key heads"
    return None


def xattention_bshd(q, k, v, softmax_scale=None, causal: bool = False):
    """Attention on xAttention's kernels. q is (B, Sq, H, D) and k/v are (B, Skv, Hkv, D); returns (B, Sq, H, D)."""
    from primus.backends.megatron.core.extensions.xattention_attention import (
        XAttentionOp,
    )

    key = (precision(), tuple(q.shape), tuple(k.shape))
    op = _ops.get(key)
    if op is None:
        op = _ops[key] = XAttentionOp(
            precision=key[0],
            ds_guard="sync",
            ds_headroom=float(options.get("primus_xattention.fp8_ds_headroom", 8.0)),
            name=f"diffusers attention {tuple(q.shape)}",
            layout="bshd",
        )
    return op(q, k, v, softmax_scale=softmax_scale, causal=causal)


def install(configured_backend: Optional[str] = None) -> bool:
    """Rebind the target backends to the xAttention kernels."""

    def probe() -> None:
        # Raise before rebinding anything; see install_override's ``probe``.
        from primus.backends.megatron.core.extensions.xattention_attention import (
            check_fp8_quantizer,
            check_precision,
            load_xattention,
        )

        check_precision(precision())
        if precision() == "fp8":
            # the ops are built at the first attention call: an older Primus-Turbo would fail there
            check_fp8_quantizer()
        load_xattention()

    return _backend_registry.install_override(
        kernel=xattention_bshd,
        override_name=OVERRIDE_NAME,
        log_prefix=_LOG_PREFIX,
        description=f"xAttention kernels ({precision()})",
        probe=probe,
        configured_backend=configured_backend,
        unsupported=unsupported,
    )
