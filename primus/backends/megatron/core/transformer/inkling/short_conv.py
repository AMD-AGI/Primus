###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Inkling's depthwise causal short convolution with a residual.

``y = x + conv1d_causal(x)`` per channel, computed in fp32
(``InklingShortConvolution`` in ``modeling_inkling.py``). Inkling applies
it to K and V inside attention, and to the attention and MLP outputs before
each residual add.

The weight keeps the checkpoint's ``nn.Conv1d`` layout ``[channels, 1,
kernel]`` so the importer copies it unchanged.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from megatron.core.transformer.module import MegatronModule

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except ImportError:  # pragma: no cover
    _HAVE_TRITON = False

__all__ = ["InklingShortConv"]

_BT = 64  # rows (sequence positions) per tile
_BN = 128  # flattened (batch, channel) columns per tile


if _HAVE_TRITON:

    @triton.jit
    def _sconv_fwd_kernel(
        X,
        W,
        Y,
        S,
        N,
        C,
        sxs,
        sxb,
        sxc,
        K: tl.constexpr,
        BT: tl.constexpr,
        BN: tl.constexpr,
    ):
        # y[t, n] = sum_j w[c, j] * x[t + j - (K-1), n] + x[t, n], in fp32.
        pid_t = tl.program_id(0)
        pid_n = tl.program_id(1)
        t = pid_t * BT + tl.arange(0, BT)
        n = pid_n * BN + tl.arange(0, BN)
        nmask = n < N
        ci = n % C
        xoff = (n // C) * sxb + ci * sxc
        acc = tl.zeros((BT, BN), dtype=tl.float32)
        xcur = tl.zeros((BT, BN), dtype=tl.float32)
        for j in tl.static_range(K):
            tt = t + (j - (K - 1))
            m = ((tt >= 0) & (tt < S))[:, None] & nmask[None, :]
            xv = tl.load(X + tt.to(tl.int64)[:, None] * sxs + xoff[None, :], mask=m, other=0.0).to(tl.float32)
            wj = tl.load(W + ci * K + j, mask=nmask, other=0.0).to(tl.float32)
            acc += xv * wj[None, :]
            if j == K - 1:
                xcur = xv
        y = acc + xcur
        om = (t < S)[:, None] & nmask[None, :]
        tl.store(Y + t.to(tl.int64)[:, None] * N + n[None, :], y.to(Y.dtype.element_ty), mask=om)

    @triton.jit
    def _sconv_bwd_kernel(
        G,
        X,
        W,
        DX,
        DWP,
        S,
        N,
        C,
        sxs,
        sxb,
        sxc,
        K: tl.constexpr,
        BT: tl.constexpr,
        BN: tl.constexpr,
    ):
        # dx[t, n] = g[t, n] + sum_j w[c, j] * g[t + (K-1) - j, n]
        # dwp[pid_t, j, n] = sum_{t in tile} g[t, n] * x[t + j - (K-1), n]   (fp32)
        pid_t = tl.program_id(0)
        pid_n = tl.program_id(1)
        t = pid_t * BT + tl.arange(0, BT)
        n = pid_n * BN + tl.arange(0, BN)
        nmask = n < N
        ci = n % C
        xoff = (n // C) * sxb + ci * sxc
        tmask = t < S
        m0 = tmask[:, None] & nmask[None, :]
        g = tl.load(G + t.to(tl.int64)[:, None] * N + n[None, :], mask=m0, other=0.0).to(tl.float32)
        acc = tl.zeros((BT, BN), dtype=tl.float32)
        for j in tl.static_range(K):
            wj = tl.load(W + ci * K + j, mask=nmask, other=0.0).to(tl.float32)
            # dx term: g at t + (K-1) - j
            tg = t + ((K - 1) - j)
            mg = (tg < S)[:, None] & nmask[None, :]
            gv = tl.load(G + tg.to(tl.int64)[:, None] * N + n[None, :], mask=mg, other=0.0).to(tl.float32)
            acc += gv * wj[None, :]
            # dw term: x at t + j - (K-1)
            tx = t + (j - (K - 1))
            mx = ((tx >= 0) & (tx < S))[:, None] & nmask[None, :]
            xv = tl.load(X + tx.to(tl.int64)[:, None] * sxs + xoff[None, :], mask=mx, other=0.0).to(
                tl.float32
            )
            dwj = tl.sum(g * xv, axis=0)
            tl.store(DWP + (pid_t * K + j).to(tl.int64) * N + n, dwj, mask=nmask)
        dx = acc + g
        tl.store(DX + t.to(tl.int64)[:, None] * N + n[None, :], dx.to(DX.dtype.element_ty), mask=m0)


class _ShortConvFn(torch.autograd.Function):
    """Fused depthwise causal conv + residual on ``[s, b, c]``; fp32 math, output in x's dtype."""

    @staticmethod
    def forward(ctx, x, weight):
        S, B, C = x.shape
        K = weight.shape[-1]
        N = B * C
        w = weight.reshape(C, K)
        if not w.is_contiguous():
            w = w.contiguous()
        y = torch.empty((S, B, C), dtype=x.dtype, device=x.device)
        grid = (triton.cdiv(S, _BT), triton.cdiv(N, _BN))
        _sconv_fwd_kernel[grid](
            x, w, y, S, N, C, x.stride(0), x.stride(1), x.stride(2), K=K, BT=_BT, BN=_BN, num_warps=4
        )
        ctx.save_for_backward(x, weight)
        return y

    @staticmethod
    def backward(ctx, g):
        x, weight = ctx.saved_tensors
        S, B, C = x.shape
        K = weight.shape[-1]
        N = B * C
        w = weight.reshape(C, K)
        if not w.is_contiguous():
            w = w.contiguous()
        g = g.contiguous()
        nt = triton.cdiv(S, _BT)
        dx = torch.empty((S, B, C), dtype=x.dtype, device=x.device)
        dwp = torch.empty((nt, K, N), dtype=torch.float32, device=x.device)
        grid = (nt, triton.cdiv(N, _BN))
        _sconv_bwd_kernel[grid](
            g, x, w, dx, dwp, S, N, C, x.stride(0), x.stride(1), x.stride(2), K=K, BT=_BT, BN=_BN, num_warps=4
        )
        dw = dwp.sum(0).view(K, B, C).sum(1).t().reshape(C, 1, K).to(weight.dtype)
        return dx, dw


def short_conv_reference(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """The F.conv1d formulation (the checkpoint's ``nn.Conv1d`` semantics)."""
    k = weight.shape[-1]
    in_dtype = x.dtype
    xf = x.float()
    h = xf.permute(1, 2, 0)  # [b, c, s]
    out = F.conv1d(h, weight.float(), padding=k - 1, groups=weight.shape[0])
    out = out[..., : h.shape[-1]].permute(2, 0, 1)
    return (out + xf).to(in_dtype)


def short_conv(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x + causal_depthwise_conv(x)`` over dim 0 of ``[s, b, c]``."""
    if _HAVE_TRITON and x.is_cuda and x.dim() == 3:
        return _ShortConvFn.apply(x, weight)
    return short_conv_reference(x, weight)


class InklingShortConv(MegatronModule):
    """Depthwise causal conv + residual over the last dim of ``[s, b, c]``.

    Args:
        config: transformer config (for ``params_dtype``).
        channels: channels held on this rank.
        kernel_size: conv taps.
        tensor_parallel: the channels are a TP shard (K/V convs); the
            attention/MLP output convs act on the full hidden size and are
            replicated.
    """

    def __init__(self, config, channels: int, kernel_size: int, tensor_parallel: bool = False):
        super().__init__(config=config)
        self.channels = channels
        self.kernel_size = kernel_size
        self.weight = torch.nn.Parameter(torch.empty(channels, 1, kernel_size, dtype=config.params_dtype))
        if tensor_parallel:
            self.weight.tensor_model_parallel = True
            self.weight.partition_dim = 0
            self.weight.partition_stride = 1
        else:
            setattr(self.weight, "sequence_parallel", config.sequence_parallel)
        self.reset_parameters()

    def reset_parameters(self):
        if self.weight.device.type != "meta" and self.config.perform_initialization:
            self.config.init_method(self.weight)

    def forward(self, x: torch.Tensor, seq_lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``x``: ``[s, b, c]``. Packed sequences (``seq_lengths``) are optional item O8.

        The conv runs over the whole row and ignores the attention mask, so
        padded rows and per-document masking (``reset_attention_mask``) are
        unsupported; the builder rejects the latter.
        """
        if seq_lengths is not None:
            raise NotImplementedError("Packed-sequence short convolution is optional item O8")
        return short_conv(x, self.weight)
