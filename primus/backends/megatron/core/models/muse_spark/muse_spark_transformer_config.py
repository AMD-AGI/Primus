###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Muse Spark (``muse_spark``) text-decoder transformer config.

The text decoder of ``meta-models/Muse-Spark-Open-816B-A42B`` is a GQA
transformer with:

* a weightless RMSNorm on the token embeddings;
* sandwich norms: centered pre-norms (``1 + w``), a weightless post-attention
  norm and an input-scaled post-MoE norm (both ``post_norm_eps``);
* learned residual gates (``residual_gate_temperature``) in place of the adds;
* gated attention: weightless QK-norm, queries scaled by ``qk_scale_factor``,
  a per-head weightless ``o_norm`` and a sigmoid output gate;
  sliding window (3 of 4 layers) and NoPE on the full-attention layers;
* a latent MoE: sigmoid top-k router on fp32 logits scaled by
  ``moe_router_output_multiplier``, ``pre_expert_proj`` + centered norm,
  SwiGLU experts with a per-expert input-scaled norm before the prob weighting,
  ``post_expert_proj``;
* an untied head scaled by ``output_logit_multiplier`` and soft-capped at
  ``final_logit_softcapping``.

Upstream fields carry the rest: ``softmax_scale`` (= ``qk_scale_factor`` /
sqrt(head_dim)), ``attention_output_gate``, ``window_size`` /
``window_attn_skip_freq``, ``no_rope_freq``, ``moe_latent_size``,
``layernorm_zero_centered_gamma``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from megatron.core.transformer.transformer_config import TransformerConfig

from primus.backends.megatron.core.models.muse_spark.layer_patterns import (
    HF_FINAL_LOGIT_SOFTCAPPING,
    HF_OUTPUT_MULTIPLIER,
    HF_POST_NORM_EPS,
    HF_QK_SCALE_FACTOR,
    HF_RESIDUAL_GATE_TEMPERATURE,
    check_all_moe_layers,
    hf_sliding_window,
    normalize_layer_pattern,
    parse_window_size,
)
from primus.backends.megatron.core.models.muse_spark.model_types import bool_flag
from primus.backends.megatron.core.models.muse_spark.number_utils import parse_softcap

__all__ = ["MuseSparkTransformerConfig"]


@dataclass
class MuseSparkTransformerConfig(TransformerConfig):
    """Config for the Muse Spark text backbone."""

    # HF has no dropout, and the embedding norm runs after Megatron's embedding dropout:
    # 0.0 here (Megatron's default is 0.1); a non-zero value with embedding_norm is rejected
    hidden_dropout: float = 0.0

    # eps of the weightless post-attention norm, the input-scaled post-MoE norm
    # and the per-expert post norm.
    post_norm_eps: float = HF_POST_NORM_EPS
    # residual gate: beta = sigmoid(g / T), alpha = sqrt(clamp(sigmoid(-g / T) * (1 + beta), 1e-3)).
    residual_gate_temperature: float = HF_RESIDUAL_GATE_TEMPERATURE
    muse_spark_fused_post_expert_norm: bool = True
    """Run the per-expert ``post_expert_norm`` and the routing-prob multiply, and the
    input-scaled post-MoE norm, as one Triton kernel per pass
    (``transformer/muse_spark/post_expert_norm.py``; same roundings as the eager path).
    False runs the eager norm modules and the multiply. Parsed strictly (``bool_flag``)."""
    muse_spark_fused_attn_norm: bool = True
    """Run the weightless attention norms (the post-attention ``post_norm``, the per-head
    ``o_norm`` and the Q / K norms) with the same Triton kernel (zero weight, unit probs).
    False runs the eager fp32 formula. Independent of ``muse_spark_fused_post_expert_norm``.
    Parsed strictly (``bool_flag``)."""
    muse_spark_fused_centered_norm: bool = True
    """Run the centered ``(1 + w)`` RMSNorms (the input / pre-MLP norms and the MoE
    ``pre_expert_norm``) as one Triton forward and one backward kernel
    (``transformer/muse_spark/centered_norm.py``). False runs the eager fp32 formula.
    Parsed strictly (``bool_flag``)."""
    muse_spark_compile_norms: bool = False
    """Run each norm region as one ``torch.compile`` graph (``compiled_norms.py``): the gated
    residuals (post-norm + gate coefficients + combine), the per-head ``o_norm`` with the
    sigmoid output gate, the Q / K norms, the centered norms and the expert SwiGLU. Takes
    precedence over the ``muse_spark_fused_*`` flags for those regions (not the per-expert
    ``post_expert_norm``). Parsed strictly (``bool_flag``)."""
    muse_spark_norm_wgrad_accum: bool = False
    """Add the norm weights' and residual gates' gradients into ``main_grad`` in the backward kernels that
    reduce them, instead of one ``add_`` per parameter in Megatron's DDP hook
    (``transformer/muse_spark/norm_wgrad_accum.py``): the Triton ``post_expert_norm`` backward (per-expert and
    post-MoE input-scaled norms on the fused path) and, under ``muse_spark_compile_norms``, the centered norms and
    the gated residuals (not with ``muse_spark_compile_fuse_next_norm``). Needs Megatron DDP's ``main_grad``;
    parameters without one take the usual path. Deterministic, but the weight-gradient sums run in another order
    than the paths they replace (last-bit differences). Parsed strictly (``bool_flag``)."""
    muse_spark_router_bf16x3_gemm: bool = False
    """Compute the FP32 router logits of the FP32 router weight on BF16 matrix cores: the weight and the FP32
    dlogits enter Triton MMAs as three BF16 pieces each (exact products; only the FP32 summation order differs
    from the FP32 GEMM), forward and backward, and the weight gradient is added into its FP32 ``main_grad``
    (``extensions/_triton/router_gemm.py``, ``transformer/muse_spark/moe.py``). gfx1250 only; other GPUs and
    shapes the kernels do not tile (expert count not a power of two in 16..256, hidden not a multiple of 256)
    keep the FP32 GEMM. Parsed strictly (``bool_flag``)."""
    muse_spark_compile_fuse_next_norm: bool = False
    """With ``muse_spark_compile_norms``: compute each centered norm in the graph of the gated
    residual before it (attention residual -> ``pre_mlp_layernorm``; MoE residual -> the next
    layer's ``input_layernorm``), handing the output to the norm. Off by default: no faster
    than the separate graphs on the 4-layer proxy (MI455X). Parsed strictly (``bool_flag``)."""
    muse_spark_fused_qk_norm_rope: bool = False
    """Split the gated packed QKV, apply the weightless Q / K norms and the rotate-half RoPE (none on NoPE
    layers) as Primus-Turbo's ``fused_qkv_rmsnorm_rope`` with a gate block and no norm weights, one kernel per
    pass; the RoPE is rounded once per output, as TE's fused RoPE (``transformer/muse_spark/attention.py``).
    Needs a Primus-Turbo whose ``fused_qkv_rmsnorm_rope`` takes a gate block (otherwise Megatron's path runs).
    TP=1, CP=1, self attention without packed sequences or inference; other calls take Megatron's path. Takes
    precedence over ``muse_spark_compile_norms`` for the Q / K norms. Parsed strictly (``bool_flag``)."""
    muse_spark_triton_softcap: bool = False
    """Run the logit soft-cap as Triton kernels, bitwise the eager ops (``models/muse_spark/softcap_kernels.py``).
    With the deferred TE cross entropy (``deferred_cross_entropy``) the soft-cap runs inside the cross entropy:
    the soft-capped logits are never written. Each path checks itself once against the eager one and keeps the
    eager one on a mismatch. Parsed strictly (``bool_flag``)."""
    muse_spark_triton_swiglu: bool = False
    """With ``muse_spark_compile_norms``: run the expert SwiGLU as two Triton kernels, bitwise the compiled region
    (``transformer/muse_spark/swiglu_kernels.py``); the backward evaluates each half's expression once per element
    pair instead of both for every element. Checked once against the compiled region, which stays on a mismatch
    and for inputs the kernels do not cover. Parsed strictly (``bool_flag``)."""
    residual_gate_init_value: float = -0.9
    """Initial value of every residual gate ``g`` for a run from random weights (a checkpoint
    load overwrites it). HF initialises ``g ~ N(0, 0.02)`` (beta = 0.5, alpha = 0.87): the
    backward pass then grows about 2x per layer through the post-norms, and at the released
    62 layers the local grad norm overflows to Inf at iteration 1. ``g = -0.9`` (beta =
    sigmoid(-3) = 0.05, alpha = 1.0) starts each layer close to an identity residual and
    keeps the 62-layer grad norm O(1). Set 0.0 for the HF-like (zero-mean) start."""
    # Defaults below are the released HF config values; they must match the checkpoint
    # (the native converter copies them from config.json when present).
    # queries are multiplied by this after the weightless QK-norm (HF ``qk_scale_factor``).
    qk_scale_factor: float = HF_QK_SCALE_FACTOR
    # router logits are computed in fp32 and multiplied by this before the sigmoid.
    moe_router_output_multiplier: float = HF_OUTPUT_MULTIPLIER
    # lm-head logits: cap * tanh(logits * output_logit_multiplier / cap), with
    # cap = final_logit_softcapping (HF ``output_multiplier`` and ``final_logit_softcapping``).
    output_logit_multiplier: float = HF_OUTPUT_MULTIPLIER
    final_logit_softcapping: Optional[float] = HF_FINAL_LOGIT_SOFTCAPPING
    # weightless RMSNorm after the embedding lookup (eps = layernorm_epsilon).
    embedding_norm: bool = True

    window_size_is_hf_sliding_window: bool = True
    """``window_size[0]`` is HF ``sliding_window`` (keys incl. the query), as in the presets.

    ``__post_init__`` converts it once to TE's left size (``W - 1``) and then sets this
    flag to False. The flag is part of the dataclass state on purpose: ``dataclasses.replace``
    re-runs ``__post_init__`` with the flag False, so the window is not shifted twice
    (``deepcopy`` does not re-run ``__post_init__``; it copies the converted state). Set it
    to False to pass a TE window directly.
    """

    derived_softmax_scale: Optional[float] = None
    """The ``softmax_scale`` that ``__post_init__`` derived (``qk_scale_factor /
    sqrt(kv_channels)``); internal. When ``softmax_scale`` still equals it, the scale is
    derived again, so ``dataclasses.replace(cfg, qk_scale_factor=..., kv_channels=...)`` gets
    the new scale and never a stale one."""

    def __post_init__(self):
        # Muse Spark booleans may come from env-driven yaml as strings: strict parse
        # ("false" is False, a typo raises) before any module reads them.
        for name in (
            "muse_spark_fused_post_expert_norm",
            "muse_spark_fused_attn_norm",
            "muse_spark_fused_centered_norm",
            "muse_spark_compile_norms",
            "muse_spark_compile_fuse_next_norm",
            "muse_spark_norm_wgrad_accum",
            "muse_spark_router_bf16x3_gemm",
            "muse_spark_fused_qk_norm_rope",
            "muse_spark_triton_softcap",
            "muse_spark_triton_swiglu",
            "embedding_norm",
            "window_size_is_hf_sliding_window",
        ):
            # unset (None / blank) takes the field's own default, not False
            default = self.__dataclass_fields__[name].default
            setattr(self, name, bool_flag(getattr(self, name), name, default))
        # Yaml / CLI may give the per-layer patterns as Python-list strings, or the
        # full pattern for a depth-reduced proxy: parse (no eval) and cut to num_layers.
        for name in ("window_attn_skip_freq", "no_rope_freq"):
            setattr(self, name, normalize_layer_pattern(getattr(self, name), self.num_layers, name))
        # parse_window_size checks the syntax, right == 0 and left >= -1 in either convention.
        self.window_size = parse_window_size(self.window_size)
        if self.window_size is not None and self.window_size_is_hf_sliding_window:
            hf = hf_sliding_window(self.window_size)  # also rejects an HF window of 0
            # HF ``sliding_window`` counts the query token (kv > q - W); TE's left window does
            # not. -1 is TE's "infinite" left window: nothing to convert.
            self.window_size = (-1 if hf is None else hf - 1, 0)
            self.window_size_is_hf_sliding_window = False
        super().__post_init__()
        # After the base __post_init__, which fills kv_channels (hidden / heads) when unset.
        # HF: q = qk_norm(q) * qk_scale_factor, scores * head_dim**-0.5.
        derived = self.qk_scale_factor / math.sqrt(self.kv_channels)
        if self.softmax_scale is None or self.softmax_scale == self.derived_softmax_scale:
            self.softmax_scale = derived  # unset, or a value derived before (maybe stale)
        elif not math.isclose(self.softmax_scale, derived, rel_tol=1e-6):
            raise ValueError(
                f"Muse Spark: softmax_scale={self.softmax_scale} does not match qk_scale_factor / "
                f"sqrt(kv_channels) = {self.qk_scale_factor} / sqrt({self.kv_channels}) = {derived}; "
                "set qk_scale_factor instead (leave softmax_scale unset)"
            )
        self.derived_softmax_scale = self.softmax_scale
        # an inf / NaN / negative / bool cap would make every logit NaN or flip its sign
        self.final_logit_softcapping = parse_softcap(self.final_logit_softcapping)
        t = self.residual_gate_temperature
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not (math.isfinite(t) and t > 0):
            # NaN makes every gate NaN; inf freezes every gate at 0.5
            raise ValueError(f"residual_gate_temperature must be a finite number > 0, got {t!r}")
        if self.num_moe_experts and self.moe_latent_size is None:
            raise ValueError("Muse Spark MoE needs moe_latent_size (HF moe_hidden_size)")
        if self.embedding_norm and self.hidden_dropout:
            # checked on every rank (every pipeline stage builds this config), before any model
            # build: a check in the first stage's model alone would leave the other stages
            # waiting in collectives
            raise ValueError(
                "Muse Spark: hidden_dropout must be 0 (the embedding norm runs after Megatron's "
                f"embedding dropout, which HF does not have); got {self.hidden_dropout}"
            )
        if (self.expert_tensor_parallel_size or 1) > 1:
            # post_expert_norm is an RMSNorm over the full expert output row; expert TP
            # would give each rank a partial row (and 1/tp of the norm-weight gradient).
            raise ValueError(
                "Muse Spark needs expert_tensor_parallel_size=1 (post_expert_norm needs full rows), "
                f"got {self.expert_tensor_parallel_size}"
            )
        # The soft-cap / logit multiplier live in MuseSparkModel._scale_logits, which the
        # output-layer and fused linear-CE loss paths call. The MTP loss path does not, so
        # MTP is rejected here.
        if self.mtp_num_layers:
            raise ValueError("Muse Spark has no MTP layers; the MTP loss would skip the logit soft-cap")
        check_all_moe_layers(self.moe_layer_freq, self.num_layers)
        if self.moe_shared_expert_intermediate_size:
            # the layer spec builds no shared expert (HF num_shared_experts=0): refuse, not drop
            raise ValueError(
                "Muse Spark has no shared expert (HF num_shared_experts=0); "
                f"moe_shared_expert_intermediate_size must be unset, got {self.moe_shared_expert_intermediate_size}"
            )
