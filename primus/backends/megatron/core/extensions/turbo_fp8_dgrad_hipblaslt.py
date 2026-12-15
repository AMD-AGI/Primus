###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""FP8 tensorwise expert dgrad as per-expert hipBLASLt GEMMs on a cached transposed weight.

Turbo's tensorwise grouped GEMM backward computes ``dX_g = dY_g W_g`` with its Triton
persistent kernel (``trans_b=False``: ``W_g`` [Np, Kp] is read N-major). hipBLASLt
(``torch._scaled_mm``) needs the second operand K-contiguous along the contraction, so
:func:`dgrad_hipblaslt` keeps one copy ``W^T`` [G, n_out, Np] of the FP8 weight per
weight tensor (same bytes, same scale) and runs one ``_scaled_mm`` per expert on the
row slices of ``dY``. The copy is made once per weight tensor and version: with several
micro-batches Primus caches the quantized weight for the whole step, so every
micro-batch's dgrad after the first reuses the copy. Contracting over the padded pitch
adds zeros only, so the result differs from Triton's by FP32 accumulation order.
"""

import weakref

import torch

# id(weight) -> (weakref to weight, weight._version, transposed copy)
_WT_CACHE = {}


def transposed_weight(b, n_out):
    """``b`` [G, Np, >=n_out] -> contiguous [G, n_out, Np], cached per tensor and version."""
    key = id(b)
    hit = _WT_CACHE.get(key)
    if hit is not None and hit[0]() is b and hit[1] == b._version and hit[2].shape[1] == n_out:
        return hit[2]
    wt = b[:, :, :n_out].transpose(1, 2).contiguous()
    _WT_CACHE[key] = (weakref.ref(b, lambda _, key=key: _WT_CACHE.pop(key, None)), b._version, wt)
    return wt


def dgrad_hipblaslt(a, b, a_scale_inv, b_scale_inv, group_lens, n_out, out_dtype):
    """``out[rows_g] = (a[rows_g] @ b[g][:, :n_out]) * a_scale_inv * b_scale_inv``, [a.shape[0], n_out].

    ``a`` [T, Np] and ``b`` [G, Np, Kp] are row-major FP8 with tensorwise scales. Reads
    ``group_lens`` on the host (one sync). Rows past the last group are zero, as Turbo's.
    """
    lens = group_lens.tolist()
    wt = transposed_weight(b, n_out)
    out = torch.empty(a.shape[0], n_out, device=a.device, dtype=out_dtype)
    s = 0
    for g, n in enumerate(lens):
        if n:
            torch._scaled_mm(
                a[s : s + n],
                wt[g].t(),
                scale_a=a_scale_inv,
                scale_b=b_scale_inv,
                out_dtype=out_dtype,
                out=out[s : s + n],
            )
        s += n
    if s < a.shape[0]:
        out[s:].zero_()
    return out
