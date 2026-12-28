###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Core attention of the Muse Spark vision tower: bidirectional attention within segments.

The tower attends within 32x32-patch windows (``window_attention`` layers) or within each
image / video frame (``full_attention`` layers), as HF ``MuseSparkVisionAttention`` does with
``cu_seqlens``. Megatron's ``SelfAttention`` runs the QKV projection, the 2D RoPE (passed as
``rotary_pos_emb``, rotate-half) and the output projection; this module is its
``core_attention``: it reads both segmentations from :class:`MuseSparkVisionPackedSeqParams`
and picks the one of its layer.

The math is the eager reference (HF ``eager_attention_forward`` per segment):
``softmax(q k^T * scale) v`` with ``scale = head_dim ** -0.5`` (``softmax_scale`` when set),
run per segment with ``torch.nn.functional.scaled_dot_product_attention`` (a fused kernel
on GPU, the math kernel on CPU), or, all segments of a layer in one launch, with
Primus-Turbo's gfx1250 FlyDSL varlen flash attention (``flydsl``, :func:`flydsl_attention`).
No mask inside a segment, no dropout.

:class:`MuseSparkVisionSelfAttention` (``muse_spark_vision_fused_attention``, with ``flydsl``) is
Megatron's ``SelfAttention`` with everything between its two linears as one operation where that
applies: the QKV split, the RoPE and the varlen kernels (:class:`_FusedSegmentAttention`). With
the attention on the FlyDSL kernels the tower's step is bound by the host's launch rate, and this
part of a layer was about twenty launches per direction; it becomes two or three.
"""

import logging
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional

import torch
import torch.nn.functional as F
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.attention import SelfAttention
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.module import MegatronModule

__all__ = [
    "MuseSparkVisionPackedSeqParams",
    "MuseSparkVisionCoreAttention",
    "MuseSparkVisionSelfAttention",
    "flydsl_attention",
    "fused_unavailable_reason",
    "segment_attention",
    "segment_bounds",
]

logger = logging.getLogger(__name__)


@dataclass
class MuseSparkVisionPackedSeqParams(PackedSeqParams):
    """The tower's two segmentations of the (window-ordered) patch sequence, as Python ints
    (read once per forward on the CPU: the layers make no device copy or sync).

    ``frame_bounds``: one segment per frame (``full_attention``); ``window_bounds``: one
    segment per window (``window_attention``). ``qkv_format`` is ``"sbhd"``: Megatron's
    attention then applies the RoPE per token (no THD reshaping)."""

    frame_bounds: Optional[list] = None
    window_bounds: Optional[list] = None
    # (angles, cos, sin) of the last rope_tables call: every layer of a forward shares them
    _rope: Optional[tuple] = field(default=None, repr=False, compare=False)

    def rope_tables(self, freqs):
        """``cos`` / ``sin`` of the RoPE angles ``freqs`` (``[s, ..., head_dim]``, one row per
        token) as contiguous fp32 ``[s, head_dim]``, computed once per ``freqs`` tensor."""
        kept = self._rope
        if kept is None or kept[0] is not freqs:
            angles = freqs.reshape(freqs.shape[0], freqs.shape[-1]).float()
            kept = self._rope = (freqs, torch.cos(angles).contiguous(), torch.sin(angles).contiguous())
        return kept[1], kept[2]

    def __post_init__(self):
        parent = getattr(super(), "__post_init__", None)
        if parent is not None:
            parent()
        # checked once here (as ints), not in each of the layers
        for name in ("frame_bounds", "window_bounds"):
            bounds = getattr(self, name)
            if bounds is not None:
                setattr(self, name, segment_bounds(bounds))


def segment_bounds(cu_seqlens, total=None) -> list:
    """``cu_seqlens`` (a tensor or a sequence) as a list of ints, checked: from 0, non-decreasing,
    ending at ``total`` when given. Raises ValueError otherwise."""
    bounds = [int(x) for x in (cu_seqlens.tolist() if torch.is_tensor(cu_seqlens) else cu_seqlens)]
    if (
        not bounds
        or bounds[0] != 0
        or (total is not None and bounds[-1] != total)
        or any(e < a for a, e in zip(bounds, bounds[1:]))
    ):
        raise ValueError(
            f"vision attention segments {bounds[:4]}...{bounds[-1:]} must start at 0 and be non-decreasing"
            + ("" if total is None else f" and end at {total}")
        )
    return bounds


def segment_attention(query, key, value, cu_seqlens, scale, checked=False, flydsl=False):
    """Bidirectional attention within each ``[cu[i], cu[i+1])`` segment.

    ``query`` / ``key`` / ``value``: ``[s, b, heads, head_dim]`` with as many key / value heads
    as query heads (the tower has no GQA); returns ``[s, b, heads * head_dim]``.
    ``cu_seqlens``: a tensor or a list of ints, non-decreasing, from 0 to ``s``; with
    ``checked`` a list already checked by :func:`segment_bounds` (only its end is compared
    with ``s``). SDPA: consecutive segments of one length run as one batched call.
    ``flydsl``: one :func:`flydsl_attention` call for every segment (the batch folded in)."""
    s, b, nh, hd = query.shape
    if key.shape[2] != nh or value.shape[2] != nh:
        raise ValueError(
            f"vision attention: {nh} query heads but {key.shape[2]} / {value.shape[2]} key / value heads"
        )
    # the key / value shapes on both paths: SDPA would accept another length and slice silently
    if key.shape[0] != s or value.shape[0] != s or key.shape[1] != b or value.shape[1] != b:
        raise ValueError(
            f"vision attention: query is {s}x{b} (s x b), key / value are "
            f"{tuple(key.shape[:2])} / {tuple(value.shape[:2])}"
        )
    if key.shape[3] != hd or value.shape[3] != hd:
        raise ValueError(
            f"vision attention: query head_dim {hd}, key / value head_dim {key.shape[3]} / {value.shape[3]}"
        )
    if checked:
        bounds = cu_seqlens
        if not bounds:
            raise ValueError("vision attention segments are empty: need at least [0]")
        if bounds[-1] != s:
            raise ValueError(f"vision attention segments end at {bounds[-1]}, the sequence has {s} tokens")
    else:
        bounds = segment_bounds(cu_seqlens, s)
    if s == 0:
        return query.new_zeros((0, b, nh * hd))
    if flydsl:
        # one packed sequence [b*s, h, d]: batch i's segments at offset i*s
        q, k, v = (t.transpose(0, 1).reshape(b * s, nh, hd) for t in (query, key, value))
        segments = [i * s + x for i in range(b) for x in bounds[:-1]] + [b * s]
        o = flydsl_attention(q, k, v, segments, scale)  # [b*s, h, d]
        return o.view(b, s, nh * hd).transpose(0, 1).reshape(s, b, nh * hd)
    outs = []
    with _sdpa_backends():
        for start, n, length in _equal_length_runs(bounds):
            # n consecutive segments of one length: one call with the segments as the batch
            end = start + n * length
            q, k, v = (
                t[start:end]
                .reshape(n, length, b, nh, hd)
                .permute(0, 2, 3, 1, 4)
                .reshape(n * b, nh, length, hd)
                for t in (query, key, value)
            )
            o = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, scale=scale)  # [n*b, h, len, d]
            outs.append(o.view(n, b, nh, length, hd).permute(0, 3, 1, 2, 4).reshape(n * length, b, nh * hd))
    return outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)


def _equal_length_runs(bounds):
    """``(start, n, length)`` for each maximal run of ``n`` consecutive non-empty segments of one
    ``length`` (windows of one size are adjacent in the window-ordered sequence)."""
    runs = []
    for start, end in zip(bounds[:-1], bounds[1:]):
        length = end - start
        if length == 0:
            continue
        if runs and runs[-1][2] == length and runs[-1][0] + runs[-1][1] * length == start:
            runs[-1][1] += 1
        else:
            runs.append([start, 1, length])
    return runs


def _flydsl_impl():
    from primus_turbo.pytorch.kernels.attention import (
        attention_flydsl_gfx1250_mha_impl as impl,
    )

    return impl


class _FlyDSLAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, segments, scale):
        o, lse = _flydsl_impl().flash_attn_flydsl_gfx1250_varlen_forward_impl(q, k, v, segments, scale)
        ctx.save_for_backward(q, k, v, o, lse)
        ctx.segments, ctx.scale = segments, scale
        return o

    @staticmethod
    def backward(ctx, do):
        dq, dk, dv = _flydsl_impl().flash_attn_flydsl_gfx1250_varlen_backward_impl(
            do, *ctx.saved_tensors, ctx.segments, ctx.scale
        )
        return dq, dk, dv, None, None


def flydsl_attention(q, k, v, segments, scale):
    """Bidirectional attention within each ``[segments[i], segments[i+1])`` of packed
    ``[tokens, heads, head_dim]`` q / k / v, in one launch per kernel, on Primus-Turbo's gfx1250
    FlyDSL varlen kernels (any lengths; deterministic backward). The kernels are bf16: other
    dtypes are cast to bf16 and the output back. Raises RuntimeError when the kernels cannot
    take the problem: no silent fallback (Turbo's Triton attention backward is wrong at lengths
    off its block size)."""
    dtype = q.dtype
    q, k, v = (t.to(torch.bfloat16).contiguous() for t in (q, k, v))
    reason = _flydsl_impl().flydsl_gfx1250_varlen_unsupported_reason(q, k, v, segments)
    if reason is not None:
        raise RuntimeError(f"vision attention on FlyDSL: {reason}")
    return _FlyDSLAttention.apply(q, k, v, list(segments), float(scale)).to(dtype)


def _sdpa_backends():
    """The SDPA backends of the vision attention: any, unless deterministic algorithms are on
    (``deterministic_mode``): then the math backend, whose backward is deterministic (the fused
    flash / efficient backwards accumulate with atomics on ROCm, and torch does not flag them)."""
    import contextlib

    if not torch.are_deterministic_algorithms_enabled():
        return contextlib.nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel

    return sdpa_kernel([SDPBackend.MATH])


# ---------------------------------------------------------------------------
# The QKV split, the RoPE and the FlyDSL attention as one operation (``fused``)
# ---------------------------------------------------------------------------

# Once resolved: (varlen forward, varlen backward, pack_qkv, unpack_qkv_grad) -- Primus-Turbo's
# kernels and ``extensions/_triton/vision_pack``'s -- or why the fused block cannot run (a str).
_FUSED = None
# Where the kernels' operands live: tensors on any other device type run Megatron's path.
_FUSED_DEVICE = "cuda"


def _resolve_fused():
    try:
        from primus_turbo.pytorch.core.utils import is_gfx1250

        from primus.backends.megatron.core.extensions._triton import vision_pack

        if not torch.cuda.is_available() or not is_gfx1250():
            return "no gfx1250 GPU"
        impl = _flydsl_impl()
        reason = _varlen_reason((0, 64), 1, 64)
        if reason is not None:
            return str(reason)
        return (
            impl.flash_attn_flydsl_gfx1250_varlen_forward_impl,
            impl.flash_attn_flydsl_gfx1250_varlen_backward_impl,
            vision_pack.pack_qkv,
            vision_pack.unpack_qkv_grad,
        )
    except Exception as exc:  # noqa: BLE001 -- no Primus-Turbo or Triton, or ones without these kernels
        return f"{type(exc).__name__}: {exc}"


def fused_unavailable_reason() -> Optional[str]:
    """None when the fused attention block can run here (Primus-Turbo's varlen kernels and the
    Triton pack / unpack kernels around them), else why not. Resolved once per process; the
    reason is logged once."""
    global _FUSED
    if _FUSED is None:
        _FUSED = _resolve_fused()
        if isinstance(_FUSED, str):
            logger.warning(
                "Muse Spark vision attention: the fused QKV split / RoPE / FlyDSL attention is not "
                f"used ({_FUSED}); the layers run Megatron's SelfAttention path"
            )
    return _FUSED if isinstance(_FUSED, str) else None


@lru_cache(maxsize=64)
def _varlen_reason(bounds: tuple, heads: int, head_dim: int) -> Optional[str]:
    """Why the varlen kernels cannot take the segments ``bounds`` of ``[tokens, heads, head_dim]``
    operands, or None. Cached: every layer of a forward reads the same bounds."""
    probe = torch.empty(bounds[-1], heads, head_dim, dtype=torch.bfloat16, device="meta")
    return _flydsl_impl().flydsl_gfx1250_varlen_unsupported_reason(probe, probe, probe, list(bounds))


class _FusedSegmentAttention(torch.autograd.Function):
    """The QKV linear's output ``[tokens, heads * 3 * head_dim]`` (per head ``q | k | v``; fp32 or
    bf16) to the segment attention's output ``[tokens, heads, head_dim]`` in the same dtype.

    Forward: one pack launch (the split, the rotate-half RoPE of q and k by the fp32 ``cos`` /
    ``sin`` tables ``[tokens, head_dim]``, the rounding to bf16) and the varlen forward kernel,
    whose output is the result (a bf16 tower) or is cast to it (an fp32 tower). Backward: the
    varlen backward kernels and one launch that writes dq / dk / dv back through the transpose
    of the rotation. It is what Megatron's split and RoPE and :func:`flydsl_attention` do in
    about twenty launches per direction.

    The rotation is fp32 math rounded to bf16 once, where Megatron's rounds the tables and each
    product to the tower's dtype: the same values for an fp32 tower, closer to the exact ones
    for a bf16 tower."""

    @staticmethod
    def forward(ctx, mixed, cos, sin, segments, scale, sizes, kernels):
        nh, hd = sizes
        qkv = kernels[2](mixed, cos, sin, nh, hd)
        o, lse = kernels[0](qkv[0], qkv[1], qkv[2], segments, scale)
        # saved tensors, not attributes of ctx: a backward without retain_graph releases them
        ctx.save_for_backward(cos, sin, qkv, o, lse)
        ctx.segments, ctx.scale, ctx.sizes = segments, scale, sizes
        ctx.kernels, ctx.dtype = kernels, mixed.dtype
        return o if o.dtype == mixed.dtype else o.to(mixed.dtype)

    @staticmethod
    def backward(ctx, dout):
        cos, sin, qkv, o, lse = ctx.saved_tensors
        nh, hd = ctx.sizes
        if dout.dtype != o.dtype:
            dout = dout.to(o.dtype)
        dq, dk, dv = ctx.kernels[1](dout, qkv[0], qkv[1], qkv[2], o, lse, ctx.segments, ctx.scale)
        dx = torch.empty((cos.shape[0], nh * 3 * hd), dtype=ctx.dtype, device=dq.device)
        ctx.kernels[3](dq, dk, dv, cos, sin, dx, nh, hd)
        return dx, None, None, None, None, None, None


class MuseSparkVisionCoreAttention(MegatronModule):
    """``core_attention`` of the vision layers (see the module docstring). Built by
    Megatron's ``SelfAttention`` (its QKV / output projections, RoPE, TP and selective
    recompute) with Megatron's core-attention arguments.

    New math: bidirectional attention within variable-length segments that differ per
    layer (windows or frames) on an ``sbhd`` sequence whose RoPE is per token (2D axial).
    Megatron's ``DotProductAttention`` has no segments (no packed sequences), and its THD
    path (``TEDotProductAttention``) re-indexes the RoPE per segment, which breaks the 2D
    positions; so this module runs the eager reference per segment.

    Cost: one ``scaled_dot_product_attention`` call per run of consecutive equal-length segments
    and layer (the segments of a run as its batch, :func:`segment_attention`), so an image's
    full 32x32 windows that sit side by side share one call, and each edge window and frame
    takes its own; with ``vision_flydsl_attention`` one varlen call per layer."""

    def __init__(
        self,
        config,
        layer_number: int,
        attn_mask_type=None,
        attention_type: str = "self",
        attention_dropout: Optional[float] = None,
        softmax_scale: Optional[float] = None,
        cp_comm_type: Optional[str] = None,
        pg_collection=None,
        **kwargs,
    ):
        super().__init__(config=config)
        # the vision config has no context parallelism (MuseSparkVisionTransformerConfig)
        # and no attention dropout (HF: 0.0; attention_dropout is refused when set)
        if attention_dropout or config.attention_dropout:
            raise ValueError("the Muse Spark vision attention has no dropout")
        self.layer_number = layer_number
        self.window = config.is_window_layer(layer_number)
        if softmax_scale is None:
            softmax_scale = config.softmax_scale
        self.scale = softmax_scale if softmax_scale is not None else config.kv_channels**-0.5
        self.flydsl = bool(getattr(config, "vision_flydsl_attention", False))

    def forward(
        self,
        query,
        key,
        value,
        attention_mask=None,
        attn_mask_type=None,
        attention_bias=None,
        packed_seq_params: Optional[MuseSparkVisionPackedSeqParams] = None,
    ):
        if attention_bias is not None:
            raise ValueError("the Muse Spark vision attention takes no attention bias")
        if packed_seq_params is None:
            raise ValueError(
                "the Muse Spark vision attention needs MuseSparkVisionPackedSeqParams (its segments)"
            )
        p = packed_seq_params
        cu = p.window_bounds if self.window else p.frame_bounds
        if cu is None:
            raise ValueError(
                f"vision layer {self.layer_number}: no {'window' if self.window else 'frame'} segments"
            )
        # checked by MuseSparkVisionPackedSeqParams.__post_init__
        return segment_attention(query, key, value, cu, self.scale, checked=True, flydsl=self.flydsl)


class MuseSparkVisionSelfAttention(SelfAttention):
    """Megatron's ``SelfAttention`` of the vision layers with everything between its QKV and
    output linears as one operation (:class:`_FusedSegmentAttention`) where that applies
    (``vision_fused_attention`` with ``vision_flydsl_attention``); anywhere else, and for every
    argument combination the tower does not use, it is Megatron's forward unchanged (with
    :func:`flydsl_attention` as its core attention).

    It applies to the tower's own call: one sequence (``[s, 1, hidden]``, fp32 or bf16) on a
    gfx1250 GPU with Primus-Turbo's varlen kernels and Triton, the layer's segments in
    :class:`MuseSparkVisionPackedSeqParams`, rotate-half RoPE angles ``[s, 1, 1, head_dim]``,
    as many key / value heads as query heads on this rank, no QK norm, output gate, inference
    context, cross attention, attention checkpointing or activation offloading."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        cfg, core = self.config, self.core_attention

        def absent(module):
            return module is None or isinstance(module, IdentityOp)

        # what the layer's construction decides; the arguments of each call are checked in forward
        self._fused = bool(
            getattr(cfg, "vision_fused_attention", False)
            and isinstance(core, MuseSparkVisionCoreAttention)
            and core.flydsl
            and self.attention_type == "self"
            and absent(self.q_layernorm)
            and absent(self.k_layernorm)
            and self.num_query_groups_per_partition == self.num_attention_heads_per_partition
            and cfg.num_query_groups >= self.world_size
            and self._yarn_concentration_factor == 1.0
            and not (
                cfg.test_mode
                or cfg.attention_output_gate
                or cfg.flash_decode
                or cfg.no_rope_freq
                or cfg.rotary_interleaved
                or self.checkpoint_core_attention
                or self.offload_qkv_linear
                or self.offload_core_attention
                or self.offload_attn_proj
            )
        )

    def _fused_plan(self, hidden_states, rotary_pos_emb, packed_seq_params):
        """``(segments, cos, sin)`` when this call runs fused, else None."""
        if (
            not torch.is_tensor(rotary_pos_emb)
            or not isinstance(packed_seq_params, MuseSparkVisionPackedSeqParams)
            or packed_seq_params.qkv_format != "sbhd"
            or hidden_states.dim() != 3
            or hidden_states.shape[1] != 1
            or hidden_states.shape[0] == 0
            or hidden_states.dtype not in (torch.float32, torch.bfloat16)
            or hidden_states.device.type != _FUSED_DEVICE
        ):
            return None
        s, hd = hidden_states.shape[0], self.hidden_size_per_attention_head
        if (
            rotary_pos_emb.shape[0] != s
            or rotary_pos_emb.shape[-1] != hd
            or rotary_pos_emb.numel() != s * hd
            or rotary_pos_emb.device != hidden_states.device
            or hd % 2
        ):
            return None
        core = self.core_attention
        bounds = packed_seq_params.window_bounds if core.window else packed_seq_params.frame_bounds
        if bounds is None or bounds[-1] != s or fused_unavailable_reason() is not None:
            return None
        # a problem the kernels refuse goes to Megatron's path, where flydsl_attention raises
        if _varlen_reason(tuple(bounds), self.num_attention_heads_per_partition, hd) is not None:
            return None
        cos, sin = packed_seq_params.rope_tables(rotary_pos_emb)
        return bounds, cos, sin

    def forward(
        self,
        hidden_states,
        attention_mask,
        key_value_states=None,
        inference_context=None,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        rotary_pos_cos_sin=None,
        attention_bias=None,
        packed_seq_params=None,
        sequence_len_offset=None,
        *,
        inference_params=None,
    ):
        fused = None
        if (
            self._fused
            and key_value_states is None
            and inference_context is None
            and inference_params is None
            and rotary_pos_cos is None
            and rotary_pos_sin is None
            and rotary_pos_cos_sin is None
            and attention_bias is None
        ):
            fused = self._fused_plan(hidden_states, rotary_pos_emb, packed_seq_params)
        if fused is None:
            return super().forward(
                hidden_states,
                attention_mask,
                key_value_states=key_value_states,
                inference_context=inference_context,
                rotary_pos_emb=rotary_pos_emb,
                rotary_pos_cos=rotary_pos_cos,
                rotary_pos_sin=rotary_pos_sin,
                rotary_pos_cos_sin=rotary_pos_cos_sin,
                attention_bias=attention_bias,
                packed_seq_params=packed_seq_params,
                sequence_len_offset=sequence_len_offset,
                inference_params=inference_params,
            )
        segments, cos, sin = fused
        nh, hd = self.num_attention_heads_per_partition, self.hidden_size_per_attention_head
        mixed, _ = self.linear_qkv(hidden_states)
        s = mixed.shape[0]
        if mixed.dim() != 3 or mixed.shape[1] != 1 or mixed.shape[2] != nh * 3 * hd:
            raise ValueError(
                f"vision attention: the QKV linear gave {tuple(mixed.shape)}, expected ({s}, 1, {nh * 3 * hd})"
            )
        mixed = mixed.reshape(s, nh * 3 * hd)
        out = _FusedSegmentAttention.apply(
            mixed if mixed.is_contiguous() else mixed.contiguous(),
            cos,
            sin,
            segments,
            float(self.core_attention.scale),
            (nh, hd),
            _FUSED,
        )
        return self.linear_proj(out.view(s, 1, nh * hd))
