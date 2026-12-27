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
"""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.module import MegatronModule

__all__ = [
    "MuseSparkVisionPackedSeqParams",
    "MuseSparkVisionCoreAttention",
    "flydsl_attention",
    "segment_attention",
    "segment_bounds",
]


@dataclass
class MuseSparkVisionPackedSeqParams(PackedSeqParams):
    """The tower's two segmentations of the (window-ordered) patch sequence, as Python ints
    (read once per forward on the CPU: the layers make no device copy or sync).

    ``frame_bounds``: one segment per frame (``full_attention``); ``window_bounds``: one
    segment per window (``window_attention``). ``qkv_format`` is ``"sbhd"``: Megatron's
    attention then applies the RoPE per token (no THD reshaping)."""

    frame_bounds: Optional[list] = None
    window_bounds: Optional[list] = None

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
