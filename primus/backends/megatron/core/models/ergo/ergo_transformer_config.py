###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Ergo (``ergo``, ``Amazon-FMR/Ergo-bf16``) transformer config.

Ergo is a GQA MoE decoder with:

* 3:1 sliding-window / global attention: the global layers (every
  ``ergo_global_attention_every_n_layers``-th) attend to the full context and use no RoPE (NoPE);
  the sliding layers use interleaved (GPT-J) RoPE;
* weighted per-head QK RMSNorm (eps ``layernorm_epsilon``, 1e-12);
* sandwich RMSNorms (plain weight, fp32 math) and a learned per-dimension residual gate after
  attention and after the MLP / MoE, on an fp32 residual stream;
* a dense non-gated ReLU^2 MLP on the first ``ergo_first_k_dense_layers`` layers
  (width ``ergo_dense_ffn_hidden_size``);
* MoE layers: sigmoid top-k router with a selection bias and a routed scaling factor, non-gated
  ReLU^2 experts with a per-expert output RMSNorm applied before the routing prob, and a shared
  ReLU^2 expert with its own output RMSNorm.

Why ``swiglu`` / ``ffn_hidden_size`` / ``window_size`` look the way they do in the presets:
the checkpoint's config.json has no ``hidden_act``, its ``intermediate_size`` is the routed
expert width and it names the window ``local_attention_window``. The Ergo activation is always
ReLU^2 (non-gated): ``__post_init__`` sets it whatever ``swiglu`` says; the dense layer's width is
``ergo_dense_ffn_hidden_size``; the window comes from ``ergo_sliding_window`` (HF count, the
query included) when ``window_size`` is unset, and is passed to TE as ``(W - 1, 0)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from megatron.core.activations import squared_relu
from megatron.core.transformer.transformer_config import TransformerConfig

__all__ = ["ErgoTransformerConfig", "ergo_layer_patterns"]


def ergo_layer_patterns(num_layers: int, every_n: int, first_k_dense: int):
    """(window, nope, moe) per-layer lists for ``num_layers`` layers (0-indexed layer i):
    window 1 / nope 0 on the sliding layers ((i + 1) % every_n != 0), window 0 / nope 1 on the
    global ones; moe 0 on the first ``first_k_dense`` layers, else 1."""
    if every_n < 1:
        raise ValueError(f"ergo_global_attention_every_n_layers must be >= 1, got {every_n}")
    is_global = [(i + 1) % every_n == 0 for i in range(num_layers)]
    window = [0 if g else 1 for g in is_global]
    nope = [1 if g else 0 for g in is_global]
    moe = [0 if i < first_k_dense else 1 for i in range(num_layers)]
    return window, nope, moe


@dataclass
class ErgoTransformerConfig(TransformerConfig):
    """Config for the Ergo text decoder."""

    hidden_dropout: float = 0.0
    attention_dropout: float = 0.0

    ergo_dense_ffn_hidden_size: int = 32768
    """Width of the dense ReLU^2 MLP of the leading layers (HF ``first_dense_intermediate_size``)."""
    ergo_first_k_dense_layers: int = 1
    """Leading layers with a dense MLP instead of the MoE (HF ``num_dense_blocks``)."""
    ergo_global_attention_every_n_layers: int = 4
    """Every n-th layer is global (full context, NoPE); the others are sliding with RoPE."""
    ergo_sliding_window: Optional[int] = 512
    """HF ``local_attention_window``: keys a query sees, itself included (TE left = W - 1)."""
    ergo_global_attention_scale: Optional[float] = None
    """HF ``global_attention_scale`` (null in the released checkpoint). Not supported: a value raises."""
    ergo_residual_gate_init: float = 0.0
    """Initial residual-gate weight for a run from random weights (HF zero-initialises it)."""
    ergo_keep_fp32_params: bool = True
    """Keep the parameters HF keeps in fp32 (embedding, every RMSNorm weight, residual gates,
    router weight, per-expert norm) fp32 through the bf16 cast of a mixed-precision run."""

    def __post_init__(self):
        if self.ergo_global_attention_scale is not None:
            raise ValueError(
                "Ergo: global_attention_scale is not supported by this port "
                f"(got {self.ergo_global_attention_scale}); the released checkpoint has none"
            )
        # Ergo's activation is a non-gated ReLU^2 everywhere (the HF config has no hidden_act).
        self.activation_func = squared_relu
        self.gated_linear_unit = False
        self.bias_activation_fusion = False
        self.use_fused_weighted_squared_relu = False
        n = self.num_layers
        window, nope, moe = ergo_layer_patterns(
            n, int(self.ergo_global_attention_every_n_layers), int(self.ergo_first_k_dense_layers)
        )
        if self.window_size is None and self.ergo_sliding_window:
            self.window_size = (int(self.ergo_sliding_window) - 1, 0)
        if self.window_size is not None:
            self.window_attn_skip_freq = window
        self.no_rope_freq = nope
        if self.num_moe_experts:
            self.moe_layer_freq = moe
        if not self.rotary_interleaved:
            raise ValueError("Ergo uses interleaved (GPT-J) RoPE: set rotary_interleaved: true")
        if self.apply_rope_fusion:
            raise ValueError("Ergo: apply_rope_fusion must be false (interleaved RoPE, fp64 angles)")
        if (self.expert_tensor_parallel_size or 1) > 1:
            raise ValueError(
                "Ergo needs expert_tensor_parallel_size=1 (the per-expert output norm needs full rows), "
                f"got {self.expert_tensor_parallel_size}"
            )
        if self.add_bias_linear or self.add_qkv_bias:
            raise ValueError("Ergo has no linear or QKV biases")
        if self.mtp_num_layers:
            raise ValueError("Ergo has no MTP layers")
        super().__post_init__()
