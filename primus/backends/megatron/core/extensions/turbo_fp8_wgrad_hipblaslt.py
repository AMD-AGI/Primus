###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""FP8 tensorwise expert wgrad as hipBLASLt GEMMs on K-contiguous FP8 copies.

Turbo's tensorwise grouped GEMM backward computes the expert weight gradient
``dW_g = dY_g^T X_g`` with a variable-K kernel that contracts over the token rows of
the row-major FP8 operands it already has (``go_qdata`` [T, N], ``a_fp8`` [T, K]).
:func:`wgrad_hipblaslt` instead transposes those FP8 bytes (no requantize: same values,
same scales) into ``[N, Tp]`` and ``[K, Tp]`` copies where each expert's rows start at
a multiple of ``ALIGN`` and the gap is zero, then runs ``torch._scaled_mm`` (hipBLASLt,
TN, K-contiguous operands) per expert, and per ``ROW_CHUNK`` output rows, into the beta=0
output. The zero padding adds
nothing, so the result differs from Turbo's only by FP32 accumulation order.
"""

import torch
import triton
import triton.language as tl

ALIGN = 128
# Output rows per hipBLASLt call; larger outputs are split into row chunks of this size.
ROW_CHUNK = 2880
# Transpose tile (token rows x columns) and warps.
TRANSPOSE_TILE = (128, 128, 8)


@triton.jit
def _transpose_grouped_kernel(
    src_ptr,
    dst_ptr,
    offs_ptr,
    poffs_ptr,
    C,
    Tp,
    stride_src,
    G: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """dst[c, p] = src[row(p), c] for padded column p, 0 where p is in a group's pad."""
    pid_t = tl.program_id(0)
    pid_c = tl.program_id(1)
    p = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    row = tl.zeros([BLOCK_T], dtype=tl.int64) - 1
    for g in tl.static_range(G):
        s = tl.load(offs_ptr + g)
        e = tl.load(offs_ptr + g + 1)
        ps = tl.load(poffs_ptr + g)
        r = s + (p - ps)
        inside = (p >= ps) & (r < e)
        row = tl.where(inside, r, row)
    valid = row >= 0
    x = tl.load(
        src_ptr + row[:, None] * stride_src + c[None, :],
        mask=valid[:, None] & (c[None, :] < C),
        other=0,
    )
    tl.store(
        dst_ptr + c[None, :].to(tl.int64) * Tp + p[:, None],
        x,
        mask=(p[:, None] < Tp) & (c[None, :] < C),
    )


def padded_offsets(lens, align=ALIGN):
    """Host list of padded group starts (len G + 1)."""
    poffs = [0]
    for n in lens:
        poffs.append(poffs[-1] + (n + align - 1) // align * align)
    return poffs


def transpose_grouped(x, group_offs, poffs_dev, Tp, C=None):
    """FP8 ``x`` [T, >=C] -> [C, Tp] with each group's rows at its padded start, gaps zero."""
    C = x.shape[1] if C is None else C
    G = group_offs.numel() - 1
    out = torch.empty(C, Tp, device=x.device, dtype=x.dtype)
    BLOCK_T, BLOCK_C, num_warps = TRANSPOSE_TILE
    grid = (triton.cdiv(Tp, BLOCK_T), triton.cdiv(C, BLOCK_C))
    _transpose_grouped_kernel[grid](
        x.view(torch.uint8),
        out.view(torch.uint8),
        group_offs,
        poffs_dev,
        C,
        Tp,
        x.stride(0),
        G=G,
        BLOCK_T=BLOCK_T,
        BLOCK_C=BLOCK_C,
        num_warps=num_warps,
    )
    return out


def wgrad_hipblaslt(
    go, a, go_scale_inv, a_scale_inv, group_lens, group_offs, n_real, k_real, out_dtype, out=None
):
    """``out[g] = (go_g^T a_g) * go_scale_inv * a_scale_inv``, shape [G, n_real, k_real].

    ``go`` [T, >=n_real] and ``a`` [T, >=k_real] are row-major FP8 with tensorwise scales.
    Reads ``group_lens`` on the host (one sync), as Turbo's hipBLASLt grouped GEMM does.
    """
    lens = group_lens.tolist()
    G = len(lens)
    poffs = padded_offsets(lens)
    Tp = poffs[-1]
    poffs_dev = torch.tensor(poffs, device=go.device, dtype=torch.int64)
    go_t = transpose_grouped(go, group_offs, poffs_dev, Tp, n_real)
    a_t = transpose_grouped(a, group_offs, poffs_dev, Tp, k_real)
    if out is None:
        out = torch.empty(G, n_real, k_real, device=go.device, dtype=out_dtype)
    chunk = ROW_CHUNK or n_real
    for g in range(G):
        if lens[g] == 0:
            out[g].zero_()
            continue
        s, e = poffs[g], poffs[g + 1]
        b = a_t[:, s:e].t()
        for r in range(0, n_real, chunk):
            torch._scaled_mm(
                go_t[r : r + chunk, s:e],
                b,
                scale_a=go_scale_inv,
                scale_b=a_scale_inv,
                out_dtype=out_dtype,
                out=out[g, r : r + chunk],
            )
    return out
