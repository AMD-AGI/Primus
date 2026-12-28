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

With ``muse_spark_vision`` the same config also carries the vision tower's settings
(``muse_spark_vision_fields``, ``muse_spark_vision_num_layers``,
``muse_spark_vision_linear_backend``), checked here on every rank; the tower's own config is
``muse_spark_vision_config.MuseSparkVisionTransformerConfig``, built from them.
"""

from __future__ import annotations

import math
import warnings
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
from primus.backends.megatron.core.models.muse_spark.number_utils import (
    PLACEHOLDER_ID_FIELDS,
    check_placeholder_ids,
    parse_softcap,
)
from primus.backends.megatron.core.models.muse_spark.vision_fields import (
    VISION_LINEAR_BACKENDS,
    check_vision_fields,
    check_vision_tp,
    parse_vision_num_layers,
    resolve_vision_fields,
    vision_fields_set,
)

__all__ = ["MuseSparkTransformerConfig", "PLACEHOLDER_ID_FIELDS"]


@dataclass
class MuseSparkTransformerConfig(TransformerConfig):
    """Config for the Muse Spark text backbone, and the settings of the optional vision tower
    (``muse_spark_vision*``)."""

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
    muse_spark_mega_moe: bool = False
    """Run the routed experts as Primus-Turbo's Mega MoE (gfx1250, bf16): stage1 (dispatch + fc1 grouped GEMM)
    and the post-norm stage2 (SwiGLU + fc2 grouped GEMM + ``post_expert_norm`` with the routing prob + combine),
    on the experts' own ``linear_fc1`` / ``linear_fc2`` weights, in place of the token dispatcher and the
    grouped MLP. The router, the latent projections and ``pre_expert_norm`` stay as they are. Needs
    Primus-Turbo grouped GEMM experts, expert parallelism within one node and bf16 parameters. Parsed strictly
    (``bool_flag``)."""
    muse_spark_mega_moe_post_norm_overlap: bool = True
    """With ``muse_spark_mega_moe``: the post-norm stage2 hides its communication in fused launches (the fc2
    grouped GEMM with the combine; the dy dispatch, the norm's backward and the dgrad), Primus-Turbo's
    ``post_norm_overlap``. False runs them one after another (the grouped GEMM, then the combine; the dispatch,
    then the norm's backward and the dgrad). Same results either way. Parsed strictly (``bool_flag``)."""
    muse_spark_mega_moe_wgrad_accum_merge: Optional[int] = None
    """With ``muse_spark_mega_moe``: the most micro-batches the Mega MoE experts merge into one wgrad. Caps
    Primus-Turbo's ``PRIMUS_TURBO_WGRAD_ACCUM_MERGE`` (one setting for every merged wgrad) when the Mega MoE
    layers are built, so a config can merge more micro-batches on the other expert paths than Mega MoE's held
    operands leave memory for. None: no cap."""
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

    muse_spark_vision: bool = False
    """Build the vision tower and its projector (``MuseSparkModel.vision``, a
    :class:`MuseSparkVisionEncoder`) on the first pipeline stage. Its features come from
    ``MuseSparkModel.get_image_features``, and ``forward_with_images`` merges them into the
    text (the image hooks). The training ``forward`` merges them too when the batch carries
    ``pixel_values`` / ``image_grid_thw`` (SFT ``image_qa``). The tower is frozen
    (``requires_grad=False``, eval mode) unless ``muse_spark_vision_trainable``. The converter sets it when it maps a checkpoint's vision tower.
    Parsed strictly (``bool_flag``)."""
    muse_spark_vision_fields: Optional[dict] = None
    """The vision sizes (``vision_fields.vision_fields_from_hf``); None: the released sizes.
    The converter sets them from the checkpoint's ``vision_config``; training reads them from
    the loaded checkpoint's ``muse_spark_vision.json`` (``muse_spark_vision_record_patches``).
    Set explicitly, they are checked (``vision_fields.check_vision_fields``) and must match
    that record."""
    muse_spark_vision_num_layers: Optional[int] = None
    """A depth cut of the vision tower (its first layers), applied to
    ``muse_spark_vision_fields`` or the released sizes; None: every layer of those fields."""
    muse_spark_image_token_id: int = 200092
    """The image placeholder id (HF ``image_token_id``): ``MuseSparkModel.embed_with_images``
    (called by ``forward_with_images``) puts the image features there. Parsed as an int
    (>= 0) in ``__post_init__``."""
    muse_spark_video_token_id: int = 200091
    """The video placeholder id (HF ``video_token_id``). Video is not ported:
    ``embed_with_images`` raises NotImplementedError on an input with this id."""
    muse_spark_audio_token_id: int = 200038
    """The audio placeholder id (HF ``audio_token_id``). Audio is not ported:
    ``embed_with_images`` raises NotImplementedError on an input with this id."""
    muse_spark_vision_trainable: bool = False
    """Train the vision tower and its projector (with ``muse_spark_vision``): the tower's
    parameters take gradients and the tower follows the model's train / eval mode. Images reach
    the training ``forward`` as ``pixel_values`` / ``image_grid_thw`` (the SFT image-QA path);
    a micro-batch without images still runs a zero-weight pass through the tower so its
    gradient buckets reduce. False (the default): the tower is frozen."""
    muse_spark_vision_fp32: bool = False
    """Keep the vision tower and its projector in fp32 (with ``muse_spark_vision``): their
    parameters, compute and gradients, through ``Float16Module``'s bf16 cast; the features are
    cast to the decoder's dtype where they are merged. The released tower is numerically
    fragile in bf16: against fp32, HF's own bf16 tower gives 13 % feature error and a median
    92 % error in the tower's parameter gradients, so training it in bf16 trains it on rounding
    noise. About 1.9B parameters: weights 4 instead of 2 bytes each."""
    muse_spark_vision_flydsl_attention: bool = False
    """Run the vision tower's attention on Primus-Turbo's gfx1250 FlyDSL flash attention (with
    ``muse_spark_vision``) instead of ``scaled_dot_product_attention``: bf16 kernels, so an fp32
    tower (``muse_spark_vision_fp32``) casts q / k / v to bf16 and the output back. A segment
    the kernels cannot take raises; there is no fallback."""

    muse_spark_vision_batch_segments: bool = True
    """The vision attention runs the segments of one length (the equal 32x32 windows of an
    image, equal frames) as one call instead of one call per segment: the same math per
    segment, fewer and larger kernel launches. False: one call per segment (the eager
    reference)."""

    muse_spark_vision_turbo_attention: bool = False
    """The vision attention runs on Primus-Turbo's gfx1250 flash-attention kernels (FlyDSL: bf16
    operands on the matrix cores, fp32 accumulation) instead of
    ``scaled_dot_product_attention``: the tower's head dim (96) zero-padded to the kernels' 128,
    each window / frame padded to a multiple of 64 rows with the padded keys masked through a
    spare head dim, usually one kernel call per layer. The kernels take and return bf16, so an
    fp32 tower (``muse_spark_vision_fp32``) rounds its queries, keys, values and attention
    output to bf16 there; its weights, residual stream and norms stay fp32. Where the kernels
    do not apply (another GPU, no Primus-Turbo, CPU) the attention runs as without the flag."""

    muse_spark_vision_fused_attention: bool = False
    """With ``muse_spark_vision_turbo_attention``: everything between the vision attention's QKV
    and output linears is one operation: one Triton launch for the QKV split, the RoPE (fp32
    math, rounded to bf16 once) and the packing for the flash kernels, the kernels, and one
    launch for the unpacking; the backward likewise. Megatron's path and the packing in torch
    are about thirty launches per layer and direction, and with the attention on the flash
    kernels the tower's step is bound by the host's launch rate. Where it does not apply (the
    flash kernels or Triton missing, a call the tower does not make) the layer runs Megatron's
    ``SelfAttention`` forward."""

    muse_spark_vision_bf16x3_gemm: bool = False
    """The fp32 vision tower's linear layers (``muse_spark_vision_fp32``) run on bf16 matrix
    cores: each fp32 GEMM of a layer's QKV / output projections and MLP, forward and backward,
    as three bf16 GEMMs with fp32 output and accumulation over the bf16 hi + lo pieces of its
    two operands (16 significant bits of each; a few 1e-6 relative error per GEMM, against
    about 1e-6 for an fp32 GEMM and 2e-3 for a bf16 one), and the weight gradient summed
    straight into the weight's fp32 ``main_grad``. gfx1250 with Primus-Turbo and the ``local``
    linear backend; anywhere else, and in a bf16 tower, the linears run as without the flag."""

    muse_spark_vision_bf16x1_backward: bool = False
    """With ``muse_spark_vision_bf16x3_gemm``: the backward GEMMs of those linears (the input
    and the weight gradient) from the leading bf16 pieces alone, ``g_hi W_hi`` and
    ``g_hi^T x_hi``: one bf16 GEMM each instead of three, five GEMMs per linear instead of nine.
    The forward keeps its three GEMMs, so the features and the loss stay the fp32 tower's; the
    gradients carry the rounding of bf16 operands (about 1e-3 of a GEMM's result, with fp32
    accumulation and an fp32 residual stream: between the fp32 tower and a bf16 tower). Off by
    default: a precision / speed tier of the fp32 tower, not the fp32 tower itself."""

    muse_spark_vision_lean_layers: bool = False
    """With ``muse_spark_vision_fused_attention``: the vision layers' operations (norm, QKV
    linear, attention, output linear, residual, norm, MLP, residual) run as one loop over the
    built modules' weights instead of through Megatron's ``TransformerBlock`` /
    ``TransformerLayer`` / ``SelfAttention`` / ``MLP`` / parallel-linear modules: the same
    kernels on the same values in the same order (the same bits), without the host time
    between them, which is what bounds the tower's forward once its attention is fast. The
    forward pre-hooks of the linears still run (DDP's ``overlap_param_gather``). Where it does
    not apply (dropout, recompute, offloading, CUDA graphs, tensor parallelism, the ``te``
    backend, a replaced or hooked module, no autograd) the layers run through Megatron's
    block."""

    muse_spark_vision_linear_backend: str = "local"
    """The vision tower's linears and norms: ``local`` (Megatron's column / row parallel
    linears, torch LayerNorm) or ``te`` (Transformer Engine's); the same parameter names."""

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
            "muse_spark_vision",
            "muse_spark_vision_trainable",
            "muse_spark_vision_fp32",
            "muse_spark_vision_batch_segments",
            "muse_spark_vision_turbo_attention",
            "muse_spark_vision_fused_attention",
            "muse_spark_vision_bf16x3_gemm",
            "muse_spark_vision_bf16x1_backward",
            "muse_spark_vision_lean_layers",
            "muse_spark_vision_flydsl_attention",
            "muse_spark_mega_moe",
            "muse_spark_mega_moe_post_norm_overlap",
            "embedding_norm",
            "window_size_is_hf_sliding_window",
        ):
            # unset (None / blank) takes the field's own default, not False
            default = self.__dataclass_fields__[name].default
            setattr(self, name, bool_flag(getattr(self, name), name, default))
        cap = self.muse_spark_mega_moe_wgrad_accum_merge
        if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 1):
            raise ValueError(
                f"muse_spark_mega_moe_wgrad_accum_merge must be a positive integer or null, got {cap!r}"
            )
        # the vision tower's linear backend: checked here (every rank), not only when the
        # first stage builds the tower; an unset / blank value is the default
        backend = self.muse_spark_vision_linear_backend
        backend = "local" if backend is None or not str(backend).strip() else str(backend).strip().lower()
        if backend not in VISION_LINEAR_BACKENDS:
            raise ValueError(
                f"muse_spark_vision_linear_backend must be one of {VISION_LINEAR_BACKENDS}, "
                f"got {self.muse_spark_vision_linear_backend!r}"
            )
        self.muse_spark_vision_linear_backend = backend
        # the placeholder ids (a CLI / env override may give a string): ints >= 0, checked on
        # every rank, so embed_with_images compares them with the input ids as numbers
        ids = check_placeholder_ids({name: getattr(self, name) for name in PLACEHOLDER_ID_FIELDS})
        for name, value in ids.items():
            setattr(self, name, value)
        # the vision sizes and depth cut: checked here too (every rank, before any stage
        # builds), so a bad value stops every rank at once instead of PP stage 0 alone
        # unset is None or a blank string; any other value (also {}) is checked
        vf = self.muse_spark_vision_fields
        if not self.muse_spark_vision:  # a bool by now (bool_flag above)
            # the tower is off: its sizes are not read, so a leftover value does not stop a
            # text-only run (said once, not checked). The depth cut is kept, parsed: an image
            # hook that attaches the tower to this text model for inference cuts it the same
            # way (add_vision_tower, attach_vision)
            if vision_fields_set(vf):
                warnings.warn(
                    "Muse Spark: muse_spark_vision is false, so muse_spark_vision_fields is ignored"
                )
            self.muse_spark_vision_fields = None
            self.muse_spark_vision_num_layers = parse_vision_num_layers(self.muse_spark_vision_num_layers)
        else:
            self.muse_spark_vision_fields = check_vision_fields(vf) if vision_fields_set(vf) else None
            self.muse_spark_vision_num_layers = parse_vision_num_layers(self.muse_spark_vision_num_layers)
        if self.muse_spark_vision_fp32 and not self.muse_spark_vision:
            raise ValueError("muse_spark_vision_fp32 needs muse_spark_vision: true (the tower is not built)")
        if self.muse_spark_vision_flydsl_attention and not self.muse_spark_vision:
            raise ValueError(
                "muse_spark_vision_flydsl_attention needs muse_spark_vision: true (the tower is not built)"
            )
        if self.muse_spark_vision_trainable and not self.muse_spark_vision:
            raise ValueError(
                "muse_spark_vision_trainable needs muse_spark_vision: true (the tower is not built)"
            )
        if self.muse_spark_vision:
            # the sizes the build uses (unset: RELEASED_VISION; in training the record patch
            # sets muse_spark_vision_fields from the checkpoint record before this runs), cut:
            # a cut above the tower's depth and a size TP cannot split are refused here, not
            # when the first stage builds
            check_vision_tp(resolve_vision_fields(self), self.tensor_model_parallel_size)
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
        # HF: q = qk_norm(q) * qk_scale_factor, scores * head_dim**-0.5. Both factors are folded
        # into the kernel's softmax_scale, applied to the fp32 score accumulator: the same math
        # as HF (and torchtitan's MuseSparkAttention, ``scale_query_by``). HF also rounds
        # q * qk_scale_factor to bf16 before RoPE, an extra zero-mean rounding of each query
        # element (<= 2**-9 relative) that Primus skips; torchtitan's compiled region skips it
        # too. Rounding noise, not a bias: the scale is not split to reproduce it.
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
