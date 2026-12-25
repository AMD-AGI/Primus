###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Qwen4-MoE (``qwen4_moe``, HF ``Qwen4MoeForConditionalGeneration`` text model) transformer config.

Qwen4-35B-A3B is a 40-layer hybrid with the Qwen3.5-35B-A3B base shape:

* gated delta net (GDN) on the ``linear_attention`` layers, gated GQA full attention on every
  ``full_attention_interval``-th layer, each full-attention layer restricted to the
  ``indexer_budget`` key tokens a QSA indexer selects;
* MoE MLP on every layer (softmax top-k router, normalised top-k probabilities, one gated
  shared expert);
* hyper-connections instead of block norms: ``hc_count`` residual streams, a low-rank
  per-stream read gate whose ``hc_norm`` is the pre-block norm, a per-stream inject gate, and a
  read-only mixer instead of the final norm;
* an n-gram per-layer embedding (PLE) added to the residual streams before the attention read
  of the layers in ``ple_layer_ids`` (1-based, as in the HF config);
* partial (``rotary_percent``) neox RoPE. HF's interleaved mRoPE reduces to it for text, where
  the temporal/height/width position ids coincide.

Layer norms are zero-centred (``1 + weight``) RMSNorms, as in the HF checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from megatron.core.transformer.transformer_config import TransformerConfig

__all__ = ["Qwen4MoeTransformerConfig"]


@dataclass
class Qwen4MoeTransformerConfig(TransformerConfig):
    """Config for the Qwen4-MoE text backbone."""

    # ---- per-layer attention pattern ------------------------------------
    # HF ``layer_types`` ("linear_attention" / "full_attention"); empty -> every
    # ``full_attention_interval``-th layer is full attention.
    layer_types: List[str] = field(default_factory=list)
    full_attention_interval: int = 4

    # ---- RoPE (full-attention layers and the QSA indexer) -------------------
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10000000.0

    # ---- gated delta net --------------------------------------------------
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    # activation of the GDN output gate inside its gated RMSNorm
    linear_output_gate_type: str = "sigmoid"

    # ---- hyper-connections -------------------------------------------------
    hc_count: int = 4
    hc_lowrank: int = 256

    # ---- n-gram per-layer embedding ---------------------------------------
    ple_layer_ids: List[int] = field(default_factory=list)
    ple_embed_dim: int = 2048
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    split_ngram_parts: int = 128
    ngram_eos_token_id: int = 248044
    # HF checkpoint holding the frozen n-gram table; it is never part of a Megatron checkpoint.
    ple_hf_checkpoint: Optional[str] = None
    # "triton" reads the pinned host table from the kernel; "torch" indexes on the host and copies.
    ple_gather_backend: str = "triton"

    # ---- QSA indexer -------------------------------------------------------
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4
    indexer_n_heads: int = 4
    indexer_head_dim: int = 128
    indexer_kv_heads: int = 1
    # The released indexer is trained separately; RL keeps it frozen, as SGLang serves it.
    indexer_trainable: bool = False

    def __post_init__(self) -> None:
        if not self.layer_types:
            n, k = int(self.num_layers), int(self.full_attention_interval)
            self.layer_types = ["full_attention" if (i + 1) % k == 0 else "linear_attention" for i in range(n)]
        if len(self.layer_types) != int(self.num_layers):
            raise ValueError(f"layer_types has {len(self.layer_types)} entries, expected num_layers={self.num_layers}")
        bad = sorted(set(self.layer_types) - {"linear_attention", "full_attention"})
        if bad:
            raise ValueError(f"unsupported layer_types {bad}")
        if int(self.hc_count) < 2:
            raise ValueError(f"Qwen4 hyper-connections need hc_count >= 2, got {self.hc_count}")
        if int(self.indexer_budget) % int(self.indexer_compress_ratio):
            raise ValueError(
                f"indexer_budget ({self.indexer_budget}) must be divisible by indexer_compress_ratio "
                f"({self.indexer_compress_ratio})"
            )
        if self.rotary_interleaved:
            raise ValueError("Qwen4 uses neox (non-interleaved) RoPE")
        # PP carrier and the shared GLM-5.3 PP-shape patch read ``hc_mult``.
        self.hc_mult = int(self.hc_count)
        # GDN and QSA layers (and the PLE layer) hold different parameters, so dist-checkpointing
        # must key layers by global index instead of stacking them along a layer axis.
        self.hetereogenous_dist_checkpoint = True
        super().__post_init__()

    def is_linear_attention_layer(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == "linear_attention"

    @property
    def ple_layer_indices(self) -> List[int]:
        """0-based decoder layer indices carrying the PLE."""
        return sorted({int(i) - 1 for i in self.ple_layer_ids})
