###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Muse Spark vision tower config (HF ``vision_config`` of ``MuseSparkForConditionalGeneration``).

:class:`MuseSparkVisionTransformerConfig` is a Megatron ``TransformerConfig`` for the
perception encoder (a pre-LN ViT: LayerNorm, biased linears, exact-erf GELU MLP, 2D axial
RoPE, bidirectional attention within windows or frames) plus the fields of its patch
embedder, its pixel shuffle and the projector (``vision_adapter`` / ``vision_projection`` /
``perception_emb_norm``). The defaults are the released ``config.json`` values.

* ``vision_fields.vision_fields_from_hf`` reads them from an HF config dict (pure Python,
  so the converter's ``derive_megatron_fields`` runs without Megatron);
* :func:`vision_config_from_text_config` builds the vision config next to a text
  :class:`MuseSparkTransformerConfig` (same TP group, dtype and init flags; the tower runs
  whole on the first pipeline stage, without sequence or context parallelism).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn.functional as F
from megatron.core.transformer.transformer_config import TransformerConfig

from primus.backends.megatron.core.models.muse_spark.model_types import config_flag
from primus.backends.megatron.core.models.muse_spark.vision_fields import (
    RELEASED_VISION,
    VISION_IN_CHANNELS,
    VISION_LAYER_TYPES,
    VISION_LINEAR_BACKENDS,
    cut_for_text_config,
    default_vision_layer_types,
    resolve_vision_fields,
    vision_fields_from_hf,
)

__all__ = [
    "MuseSparkVisionTransformerConfig",
    "VISION_LAYER_TYPES",
    "default_vision_layer_types",
    "vision_fields_from_hf",
    "vision_config_from_text_config",
]


@dataclass
class MuseSparkVisionTransformerConfig(TransformerConfig):
    """The vision tower's TransformerConfig (released sizes as defaults: ``RELEASED_VISION``)."""

    num_layers: int = RELEASED_VISION["num_layers"]
    hidden_size: int = RELEASED_VISION["hidden_size"]
    num_attention_heads: int = RELEASED_VISION["num_attention_heads"]
    ffn_hidden_size: int = RELEASED_VISION["ffn_hidden_size"]
    normalization: str = "LayerNorm"
    layernorm_epsilon: float = RELEASED_VISION["layernorm_epsilon"]
    add_bias_linear: bool = True
    add_qkv_bias: bool = True
    gated_linear_unit: bool = False
    activation_func: callable = F.gelu  # exact erf GELU (HF ACT2FN["gelu"])
    bias_activation_fusion: bool = False
    apply_rope_fusion: bool = False
    hidden_dropout: float = 0.0
    attention_dropout: float = 0.0
    masked_softmax_fusion: bool = False
    persist_layer_norm: bool = False
    bias_dropout_fusion: bool = False

    # ---- patch embedder ----
    patch_size: int = RELEASED_VISION["patch_size"]
    patch_temporal: int = RELEASED_VISION["patch_temporal"]
    in_channels: int = VISION_IN_CHANNELS
    # side of the learned square position table (HF pos_emb_height == pos_emb_width); it
    # is also the window side in patches (window = pos_emb_height * patch_size pixels)
    pos_emb_size: int = RELEASED_VISION["pos_emb_size"]
    merge_size: int = RELEASED_VISION["merge_size"]
    vision_rope_theta: float = RELEASED_VISION["vision_rope_theta"]
    # one of VISION_LAYER_TYPES per layer; None: the released pattern for num_layers
    vision_layer_types: Optional[List[str]] = None
    # linears and norms of the tower: "local" (Megatron's ColumnParallelLinear /
    # RowParallelLinear and torch LayerNorm; any device) or "te" (Transformer Engine's
    # TEColumnParallelLinear / TERowParallelLinear / TENorm, ln_pre / ln_post too). The
    # parameter names are the same.
    vision_linear_backend: str = "local"

    # ---- projector (vision_adapter, vision_projection, perception_emb_norm) ----
    out_hidden_size: int = RELEASED_VISION["out_hidden_size"]  # hidden_size * merge_size**2
    projector_hidden_size: int = RELEASED_VISION["projector_hidden_size"]
    text_hidden_size: int = RELEASED_VISION["text_hidden_size"]
    perception_norm_eps: float = RELEASED_VISION["perception_norm_eps"]  # the text rms_norm_eps
    # the weightless perception_emb_norm follows the text model's muse_spark_fused_attn_norm
    # (every weightless norm does): True runs the fused kernel, False HF's eager pow formula
    perception_norm_fused: bool = True
    vision_fp32: bool = False
    """The tower stays fp32 through the model's bf16 cast and runs in fp32
    (``muse_spark_vision_fp32``; :class:`MuseSparkVisionEncoder`)."""
    vision_batch_segments: bool = True
    """Attention segments of one length (equal windows, equal frames) run as one call
    (``muse_spark_vision_batch_segments``; ``vision_attention.segment_attention``). False: one
    call per segment."""
    vision_turbo_attention: bool = False
    """The attention segments run on Primus-Turbo's gfx1250 flash-attention kernels where they
    apply (``muse_spark_vision_turbo_attention``; ``vision_attention._flash_plan``), else as
    without it."""
    vision_fused_attention: bool = False
    """With ``vision_turbo_attention``: the QKV split, the RoPE, the packing for the flash
    kernels and the unpacking run as one operation between the layer's two attention linears
    (``muse_spark_vision_fused_attention``; ``vision_attention.MuseSparkVisionSelfAttention``)."""
    vision_bf16x3_gemm: bool = False
    """The layers' linears are ``vision_linear``'s: an fp32 GEMM runs as three bf16 GEMMs with
    fp32 accumulation where that applies (``muse_spark_vision_bf16x3_gemm``; the ``local``
    backend only)."""
    vision_bf16x1_backward: bool = False
    """With ``vision_bf16x3_gemm``: the linears' backward GEMMs from the leading bf16 pieces
    alone, one GEMM each instead of three (``muse_spark_vision_bf16x1_backward``); the forward
    is unchanged."""
    vision_lean_layers: bool = False
    """With ``vision_fused_attention``: the layers' operations run as one loop over the built
    modules' weights instead of through Megatron's block, layer, attention, MLP and linear
    modules where that applies (``muse_spark_vision_lean_layers``; ``vision_lean.lean_stack``):
    the same operations and bits, without the host time between them."""
    vision_flydsl_attention: bool = False
    """The attention runs on Primus-Turbo's gfx1250 FlyDSL kernels
    (``muse_spark_vision_flydsl_attention``; :class:`MuseSparkVisionCoreAttention`)."""

    def __post_init__(self):
        if self.vision_layer_types is None:
            self.vision_layer_types = default_vision_layer_types(self.num_layers)
        self.vision_layer_types = list(self.vision_layer_types)
        if len(self.vision_layer_types) != self.num_layers:
            raise ValueError(
                f"vision_layer_types has {len(self.vision_layer_types)} entries for {self.num_layers} layers"
            )
        unknown = sorted(set(self.vision_layer_types) - set(VISION_LAYER_TYPES))
        if unknown:
            raise ValueError(
                f"vision_layer_types has unsupported values {unknown} (supported: {VISION_LAYER_TYPES})"
            )
        if self.vision_linear_backend not in VISION_LINEAR_BACKENDS:
            raise ValueError(
                f"vision_linear_backend must be one of {VISION_LINEAR_BACKENDS}, got {self.vision_linear_backend!r}"
            )
        if self.out_hidden_size != self.hidden_size * self.merge_size**2:
            raise ValueError(
                f"out_hidden_size={self.out_hidden_size} must be hidden_size * merge_size**2 = "
                f"{self.hidden_size * self.merge_size ** 2} (the pixel shuffle's width)"
            )
        if self.sequence_parallel or self.context_parallel_size != 1:
            raise ValueError("the Muse Spark vision tower runs without sequence or context parallelism")
        super().__post_init__()
        if self.kv_channels % 4:
            raise ValueError(f"vision head_dim {self.kv_channels} must be a multiple of 4 (2D axial RoPE)")

    def is_window_layer(self, layer_number: int) -> bool:
        """Whether 1-based ``layer_number`` attends within windows (else within frames)."""
        if not 1 <= int(layer_number) <= len(self.vision_layer_types):
            raise IndexError(
                f"vision layer_number {layer_number} is out of range 1..{len(self.vision_layer_types)}"
            )
        return self.vision_layer_types[layer_number - 1] == "window_attention"


# ModelParallelConfig / TransformerConfig fields the tower takes from the text config
_SHARED_FIELDS = (
    "tensor_model_parallel_size",
    "params_dtype",
    "bf16",
    "fp16",
    "use_cpu_initialization",
    "perform_initialization",
    "init_method_std",
    "deterministic_mode",
    "attention_softmax_in_fp32",
)
# bias_dropout_fusion / persist_layer_norm / gradient_accumulation_fusion are not shared:
# the tower keeps its config's defaults (False: no fused kernels, it runs on any device)


def vision_config_from_text_config(text_config, fields: Optional[dict] = None, **overrides):
    """A :class:`MuseSparkVisionTransformerConfig` for the tower beside ``text_config``.

    ``fields`` are the vision sizes (:func:`vision_fields_from_hf`; None:
    ``text_config.muse_spark_vision_fields`` when set (the converter's), else the released
    sizes ``RELEASED_VISION``). Either is cut to ``text_config.muse_spark_vision_num_layers``
    when set (:func:`cut_vision_fields`: the tower's first layers; above the fields' depth
    raises). ``text_hidden_size`` / ``perception_norm_eps`` are always the text model's
    (``hidden_size``, ``layernorm_epsilon``), and ``vision_linear_backend`` is
    ``text_config.muse_spark_vision_linear_backend`` when set. The tower shares the text
    model's TP group, dtype and init flags; it runs whole on the first pipeline stage (no
    PP, VPP, SP or CP of its own) and without recompute."""
    kw = {k: getattr(text_config, k) for k in _SHARED_FIELDS if hasattr(text_config, k)}
    if config_flag(text_config, "muse_spark_vision_fp32", False):
        # an fp32 tower in a bf16 model (muse_spark_vision_fp32): built, kept and run in fp32
        kw.update(params_dtype=torch.float32, bf16=False, fp16=False, vision_fp32=True)
    if fields is None:
        fields = resolve_vision_fields(text_config)  # the same chain as the memory check
    else:
        fields = cut_for_text_config(fields, text_config)  # the text model's width and eps
    kw.update(fields)
    kw["perception_norm_fused"] = config_flag(text_config, "muse_spark_fused_attn_norm", True)
    kw["vision_batch_segments"] = config_flag(text_config, "muse_spark_vision_batch_segments", True)
    kw["vision_turbo_attention"] = config_flag(text_config, "muse_spark_vision_turbo_attention", False)
    kw["vision_fused_attention"] = config_flag(text_config, "muse_spark_vision_fused_attention", False)
    kw["vision_bf16x3_gemm"] = config_flag(text_config, "muse_spark_vision_bf16x3_gemm", False)
    kw["vision_bf16x1_backward"] = config_flag(text_config, "muse_spark_vision_bf16x1_backward", False)
    kw["vision_lean_layers"] = config_flag(text_config, "muse_spark_vision_lean_layers", False)
    kw["vision_flydsl_attention"] = config_flag(text_config, "muse_spark_vision_flydsl_attention", False)
    backend = getattr(text_config, "muse_spark_vision_linear_backend", None)
    if backend:
        kw["vision_linear_backend"] = backend
    kw.update(overrides)
    names = {f.name for f in dataclasses.fields(MuseSparkVisionTransformerConfig)}
    unknown = sorted(set(kw) - names)
    if unknown:
        raise ValueError(f"unknown Muse Spark vision config fields {unknown}")
    return MuseSparkVisionTransformerConfig(**kw)
