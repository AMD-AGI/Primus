###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
MaxText attention patches (ROCm/maxtext release/v26.10).

- ``maxtext.attention.synthetic_causal_mask`` (0aaedc18c): with
  ``dataset_type: synthetic`` and ``packing: false`` the TE (cudnn_flash_te) attention
  path uses a plain causal mask instead of building the S x S mask. Unpacked synthetic
  batches are unpadded and single-segment, so causal is exact; sliding windows still
  reach the kernel through ``window_size``. Packed synthetic batches carry 2 to
  ``max_segments_per_seq`` segments per row (upstream d20a48da1), so they are left alone.
- ``maxtext.attention.packed_synthetic_thd`` (Primus): packed synthetic data takes the THD
  branch like packed real data. Upstream keeps it off THD (``dataset_type != "synthetic"``,
  written when synthetic data was single-segment), which sends it to the dense-mask branch,
  where TE fused attention keeps only each row's first segment (the dense mask is
  padding-only) and zeroes the rest.
- ``maxtext.attention.packed_unfused_dense_mask`` (Primus): with packed data, a
  ``head_dim`` over 256 (Gemma4's global layers) takes the dense-mask branch: TE's fused
  attention does not support it and its unfused fallback rejects the THD sequence
  descriptor (``sequence_descriptor must be None or ndarray``).
- ``maxtext.models.query_pre_attn_scalar`` (ba34cb9e2): pass
  ``query_pre_attn_scalar=head_dim**-0.5`` to ``Attention`` in the Gemma, Gemma2,
  Llama2, Mistral and Mixtral decoder layers.
"""

import importlib

from primus.backends.maxtext.patches._source_patch_utils import (
    any_in_source,
    rewrite_source,
)
from primus.core.patches import PatchContext, register_patch
from primus.core.utils.module_utils import log_rank_0, warning_rank_0

_MASK_ANCHOR = '    elif model_mode == MODEL_MODE_PREFILL and self.config.attention_kernel == "cudnn":\n'
_SYNTHETIC_UNGUARDED = '    elif self.config.dataset_type == "synthetic":\n'
_SYNTHETIC_GUARDED = '    elif self.config.dataset_type == "synthetic" and not self.config.packing:\n'
_MASK_NEW = (
    _SYNTHETIC_GUARDED
    + "      # Unpacked synthetic batches are unpadded and single-segment (the pipeline hands out an all-ones\n"
    "      # inputs_segmentation), so a causal mask is already exact and the S x S mask built below can\n"
    "      # be skipped. Packed synthetic batches carry several segments per row and must not get here.\n"
    "      # Unlike context parallelism this places no limit on the attention type: a\n"
    "      # sliding window reaches the kernel as window_size rather than through attn_mask.\n"
    "      attn_mask = None\n"
    "      dummy_attn_mask = None\n"
    '      mask_type = "causal"\n' + _MASK_ANCHOR
)


@register_patch(
    patch_id="maxtext.attention.synthetic_causal_mask",
    backend="maxtext",
    phase="setup",
    description="Use a causal mask (no S x S mask) in TE attention when dataset_type is synthetic",
    condition=lambda ctx: True,
)
def patch_synthetic_causal_mask(ctx: PatchContext) -> None:
    del ctx
    prefix = "[Patch:maxtext.attention.synthetic_causal_mask]"
    try:
        from maxtext.layers import attention_op
    except ImportError as e:
        warning_rank_0(f"{prefix} maxtext.layers.attention_op not importable; skipped: {e}")
        return
    owner = attention_op.AttentionOp
    if any_in_source(owner, "cudnn_flash_attention", [_SYNTHETIC_GUARDED]):
        log_rank_0(
            f"{prefix} AttentionOp.cudnn_flash_attention already special-cases unpacked synthetic data."
        )
        return
    if any_in_source(owner, "cudnn_flash_attention", [_SYNTHETIC_UNGUARDED]):
        # ROCm/maxtext release branches carry the shortcut without the packing guard.
        rewrite_source(owner, "cudnn_flash_attention", [(_SYNTHETIC_UNGUARDED, _SYNTHETIC_GUARDED)])
        log_rank_0(f"{prefix} Limited the existing synthetic causal-mask branch to packing=False.")
        return
    rewrite_source(owner, "cudnn_flash_attention", [(_MASK_ANCHOR, _MASK_NEW)])
    log_rank_0(f"{prefix} Unpacked synthetic data uses a causal mask in cudnn_flash_attention.")


_PACKED_SYNTHETIC_ANCHOR = '    if self.config.packing and self.config.dataset_type != "synthetic":\n'
_PACKED_ANCHOR = "    if self.config.packing:\n"
_PACKED_NEW = (
    "    # Packed data uses TE's THD layout, which only the fused kernels take; a head_dim they do not\n"
    "    # support (Gemma4's global layers: 512; ROCm fused attention stops at 256) falls back to TE's unfused\n"
    "    # attention, which needs a dense mask. The dense branch below builds it causal and segment-aware.\n"
    "    if self.config.packing and head_dim <= 256:\n"
)
# Same change when packed_synthetic_thd is left out (PRIMUS_PATCHES) and the upstream line is still there.
_PACKED_SYNTHETIC_NEW = _PACKED_NEW.replace(
    "    if self.config.packing and head_dim <= 256:\n",
    '    if self.config.packing and self.config.dataset_type != "synthetic" and head_dim <= 256:\n',
)


@register_patch(
    patch_id="maxtext.attention.packed_synthetic_thd",
    backend="maxtext",
    phase="setup",
    description="Packed synthetic data takes TE's THD branch, like packed real data",
    condition=lambda ctx: True,
)
def patch_packed_synthetic_thd(ctx: PatchContext) -> None:
    del ctx
    prefix = "[Patch:maxtext.attention.packed_synthetic_thd]"
    try:
        from maxtext.layers import attention_op
    except ImportError as e:
        warning_rank_0(f"{prefix} maxtext.layers.attention_op not importable; skipped: {e}")
        return
    owner = attention_op.AttentionOp
    if any_in_source(owner, "cudnn_flash_attention", [_PACKED_ANCHOR]):
        log_rank_0(f"{prefix} AttentionOp.cudnn_flash_attention already sends packed synthetic data to THD.")
        return
    rewrite_source(owner, "cudnn_flash_attention", [(_PACKED_SYNTHETIC_ANCHOR, _PACKED_ANCHOR)])
    log_rank_0(f"{prefix} Packed synthetic data uses the THD layout in cudnn_flash_attention.")


@register_patch(
    patch_id="maxtext.attention.packed_unfused_dense_mask",
    backend="maxtext",
    phase="setup",
    description="Packed data with a head_dim TE fused attention does not support uses a dense segment mask",
    condition=lambda ctx: True,
)
def patch_packed_unfused_dense_mask(ctx: PatchContext) -> None:
    del ctx
    prefix = "[Patch:maxtext.attention.packed_unfused_dense_mask]"
    try:
        from maxtext.layers import attention_op
    except ImportError as e:
        warning_rank_0(f"{prefix} maxtext.layers.attention_op not importable; skipped: {e}")
        return
    owner = attention_op.AttentionOp
    # The packing line reads either way, depending on whether packed_synthetic_thd ran first.
    for anchor, new_line in (
        (_PACKED_ANCHOR, _PACKED_NEW),
        (_PACKED_SYNTHETIC_ANCHOR, _PACKED_SYNTHETIC_NEW),
    ):
        if any_in_source(owner, "cudnn_flash_attention", [anchor]):
            break
    else:
        warning_rank_0(f"{prefix} packing branch not found in AttentionOp.cudnn_flash_attention; skipped.")
        return
    rewrite_source(owner, "cudnn_flash_attention", [(anchor, new_line)])
    log_rank_0(f"{prefix} Packed data with head_dim > 256 uses a dense causal segment mask.")


_SCALAR_LINE = "        query_pre_attn_scalar=(config.head_dim**-0.5),\n"
_RAGGED_ANCHOR = "        ragged_block_size=config.ragged_block_size,\n"
_SOFTCAP_ANCHOR = "        attn_logits_soft_cap=config.attn_logits_soft_cap,\n"

# module, decoder layer class, anchor the new kwarg follows, number of Attention(...) calls
_DECODER_LAYERS = (
    ("maxtext.models.gemma", "GemmaDecoderLayer", _RAGGED_ANCHOR, 1),
    ("maxtext.models.gemma2", "Gemma2DecoderLayer", _SOFTCAP_ANCHOR, 2),
    ("maxtext.models.llama2", "LlamaDecoderLayer", _RAGGED_ANCHOR, 1),
    ("maxtext.models.mistral", "MistralDecoderLayer", _RAGGED_ANCHOR, 1),
    ("maxtext.models.mixtral", "MixtralDecoderLayer", _RAGGED_ANCHOR, 1),
)


@register_patch(
    patch_id="maxtext.models.query_pre_attn_scalar",
    backend="maxtext",
    phase="setup",
    description="Pass query_pre_attn_scalar=head_dim**-0.5 in the Gemma/Gemma2/Llama2/Mistral/Mixtral decoder layers",
    condition=lambda ctx: True,
)
def patch_query_pre_attn_scalar(ctx: PatchContext) -> None:
    del ctx
    prefix = "[Patch:maxtext.models.query_pre_attn_scalar]"
    patched = []
    for module_name, class_name, anchor, count in _DECODER_LAYERS:
        try:
            module = importlib.import_module(module_name)
        except ImportError as e:
            warning_rank_0(f"{prefix} {module_name} not importable; skipped: {e}")
            continue
        owner = getattr(module, class_name)
        if any_in_source(owner, "__init__", ["query_pre_attn_scalar"]):
            log_rank_0(f"{prefix} {class_name} already passes query_pre_attn_scalar; skipped.")
            continue
        rewrite_source(owner, "__init__", [(anchor, anchor + _SCALAR_LINE, count)])
        patched.append(class_name)
    log_rank_0(f"{prefix} Patched: {patched}")
