###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``attn_implementation: primus_turbo`` for Hugging Face models.

Registers Primus-Turbo flash attention (aiter/CK kernels on ROCm) with the HF
``AttentionInterface`` under the name ``primus_turbo``. GQA is native (no
``repeat_kv`` copies) and no dense mask is built: the mask interface is HF's
flash-attention one, which returns ``None`` for unpadded causal batches.
"""

from __future__ import annotations

from typing import Optional

import torch

ATTN_IMPLEMENTATION = "primus_turbo"


def turbo_flash_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    is_causal: Optional[bool] = None,
    sliding_window: Optional[int] = None,
    **kwargs,
):
    """HF attention function: q/k/v ``[B, H, S, D]`` in, ``([B, S, H, D], None)`` out."""
    if attention_mask is not None:
        raise NotImplementedError(
            f"attn_implementation={ATTN_IMPLEMENTATION!r} supports unpadded causal batches only "
            f"(got an attention mask of shape {tuple(attention_mask.shape)})"
        )
    if kwargs.get("output_attentions", False):
        raise NotImplementedError(f"attn_implementation={ATTN_IMPLEMENTATION!r} cannot return attention weights")
    from primus_turbo.pytorch.ops import flash_attn_func

    causal = is_causal if is_causal is not None else getattr(module, "is_causal", True)
    window = (sliding_window - 1, 0) if sliding_window else (-1, -1)
    out = flash_attn_func(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        dropout_p=dropout if module.training else 0.0,
        softmax_scale=scaling,
        causal=causal,
        window_size=window,
    )
    return out, None


def register_turbo_attention() -> str:
    """Make ``attn_implementation="primus_turbo"`` available to HF models (idempotent)."""
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, flash_attention_mask

    AttentionInterface.register(ATTN_IMPLEMENTATION, turbo_flash_attention_forward)
    AttentionMaskInterface.register(ATTN_IMPLEMENTATION, flash_attention_mask)
    return ATTN_IMPLEMENTATION
