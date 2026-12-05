###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""A CPU reference of the tensorwise FP8 quantize, written from the kernel's source
(Primus-Turbo csrc/kernels/quantization/quantization_tensorwise.cu and quant_utils.cuh at
9ad9d38 / b789820), for the unit tests. It is NOT the device kernel: tests built on it show
that the decomposition (shards, group maximum, placement) is arithmetically the same function,
not that the device takes the same bytes on every launch path.

  amax       exact absolute maximum; accumulator from 0; NaN dropped (fmaxf)
  scale      float32: q_max / max(amax, 1e-12);  scale_inv = 1 / scale, float32
  element    clamp(float32(x) * scale, -q_max, q_max) converted to FP8 E4M3
  padding    last dim to a multiple of pad_last, penultimate to pad_penultimate; pads are zero
"""
import torch

Q_MAX = 448.0  # float8_e4m3fn


def amax_bits(x16: torch.Tensor) -> torch.Tensor:
    """The packed kernel's form: unsigned max of the sign-cleared 16-bit patterns. No NaN handling."""
    bits = x16.contiguous().view(torch.int16).to(torch.int32) & 0x7FFF
    top = bits.max().to(torch.int16).reshape(1)
    return top.view(torch.bfloat16).to(torch.float32).reshape(())


def amax_scalar(x: torch.Tensor) -> torch.Tensor:
    """The scalar kernel's form: acc = fmaxf(acc, fabsf(float(x))) from 0 (drops NaN)."""
    mag = x.to(torch.float32).abs().reshape(-1)
    mag = torch.where(torch.isnan(mag), torch.zeros_like(mag), mag)
    return mag.max() if mag.numel() else torch.zeros((), dtype=torch.float32)


def scale_of(amax: torch.Tensor):
    amax = amax.to(torch.float32)
    clamped = torch.maximum(amax, torch.tensor(1e-12, dtype=torch.float32))
    scale = torch.tensor(Q_MAX, dtype=torch.float32) / clamped
    scale_inv = torch.tensor(1.0, dtype=torch.float32) / scale
    return scale, scale_inv


def cast(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    v = x.to(torch.float32) * scale
    return torch.clamp(v, -Q_MAX, Q_MAX).to(torch.float8_e4m3fn)


def quantize_with_partials(x: torch.Tensor, partials: torch.Tensor):
    """Stand-in for quantize_fp8_tensorwise_pad_impl(x, e4m3, pad_n=False, k_align=1, amax_partials=...)."""
    assert partials.dtype == torch.float32 and 1 <= partials.numel() <= 2048 and partials.is_contiguous()
    scale, scale_inv = scale_of(amax_scalar(partials))
    return cast(x, scale), scale_inv


def quantize_whole(w: torch.Tensor, pad_last: int = 0, pad_penultimate: int = 0, amax=None):
    """The default cache: the whole [G, N, K] tensor, its own maximum, padded layout. Returns (uint8 data, scale_inv)."""
    g, n, k = w.shape
    scale, scale_inv = scale_of(amax_bits(w) if amax is None else amax)
    kp = -(-k // pad_last) * pad_last if pad_last > 1 else k
    np_ = -(-n // pad_penultimate) * pad_penultimate if pad_penultimate > 1 else n
    out = torch.zeros((g, np_, kp), dtype=torch.uint8)
    out[:, :n, :k] = cast(w, scale).view(torch.uint8)
    return out, scale_inv
