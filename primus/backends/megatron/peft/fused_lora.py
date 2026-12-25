###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Fused LoRA adapter path (opt-in), after LoRAFusion (EuroSys '26, arXiv 2510.00206).

Why
---
With a frozen base model the adapter is tiny in FLOPs but expensive in memory
traffic.  The unfused module (``ParallelLinearAdapter`` -> ``LoRALinear``) runs

    dropout(x)                  read+write [T, k]   (+ saves a mask / copy)
    S   = x_hat @ A^T           skinny GEMM, [T, r]
    Y_l = S @ B^T               write [T, n]
    Y_l = Y_l * (alpha / r)     read+write [T, n]
    Y   = Y0 + Y_l              read 2 + write [T, n]

so the large ``[T, n]`` activation is touched ~6 times, and the backward repeats
the pattern.  These ops are memory bound, which is why LoRA layers run ~35-40%
slower than the frozen linear they wrap even though they add <1% of the FLOPs
(LoRAFusion, sec. 2).  ``torch.compile`` does not help (same paper).

What this module does
---------------------
LoRAFusion's *graph splitting*: cut the LoRA graph at the rank-``r`` tensor
``S`` (cheap to materialise) and fuse everything around the big tensors.

* forward: ``Y0 += (alpha/r) * S @ B^T`` is one GEMM with a ``beta=1`` epilogue
  (``addmm_``), written in place into the base GEMM output whenever autograd
  allows it (see :func:`_can_update_in_place`).  No ``Y_l``, no scale pass, no
  separate add.
* backward: the scale is folded into the rank-``r`` tensors, so ``dY`` is only
  read by the two skinny GEMMs (``dS`` and ``dB``) and never rewritten.
* dropout (``p > 0``) is fused into the skinny GEMMs (LoRAFusion fig. 10, step 1)
  with three small Triton kernels that regenerate the mask from a seed:

      fwd  S  = dropout(x) @ A^T                 reads x once, writes [T, r]
      bwd  dA = dS^T @ dropout(x)                reads x once (split-T reduction)
      bwd  dX = mask * (dS @ A)                  mask applied in the GEMM epilogue

  Nothing of size ``[T, k]`` is materialised or saved for dropout: no ``x_hat``
  (the stock path saves one), no mask, no separate dropout passes.  Backward only
  needs ``x`` itself, which the base layer already keeps for its own backward.

What it deliberately does NOT do (yet)
--------------------------------------
* It does not fuse the adapter into the *base* GEMM (LoRAFusion's FusedLoRA
  kernel does, because it owns the base GEMM).  Here the base GEMM is TE /
  Primus-Turbo and stays untouched, so FP8 / MXFP4 base paths keep working.
  The cost is one extra read+write of the ``[T, n]`` output (the ``beta=1`` epilogue).
* It does not fuse the two backward skinny GEMMs (``dS``, ``dB``) into one read of ``dY``.
* There is no multi-adapter scheduler (LoRAFusion sec. 5.2): Primus trains one adapter per job.
* TP>1, expert (MoE) adapters, ``dropout_position='post'``, custom dropout modules and
  non-identity adapter activations take the stock path (see :func:`fused_lora_static_reason`).

The dropout mask is a pure function of ``(seed, flat element index)`` computed by a 32-bit
integer hash (see :func:`_hash32`).  Triton and the torch fallback implement the same hash, so
masks are bit-identical across code paths.  The per-call seed is drawn on the device RNG stream
and handed to the kernels through a pointer, so CUDA/HIP graph replays get a fresh mask.

This file imports only torch (+ optional triton) so it can be unit tested
without Megatron / TE installed.
"""

from __future__ import annotations

import atexit
import logging
import os
import weakref
from collections import Counter
from typing import Optional, Union

import torch
import torch.nn as nn

try:  # Triton is only needed for the dropout / skinny-GEMM kernels on GPU.
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:  # pragma: no cover - exercised on CPU-only machines
    triton = None
    tl = None
    HAVE_TRITON = False

_PROBE_ERRORS: tuple = ()
if HAVE_TRITON:  # errors that mean "this tile config does not fit / compile here", not "something is broken"
    try:
        from triton.runtime.errors import OutOfResources

        _PROBE_ERRORS += (OutOfResources,)
    except ImportError:  # pragma: no cover - triton layout without this module
        pass
    try:
        from triton.compiler.errors import CompilationError

        _PROBE_ERRORS += (CompilationError,)
    except ImportError:  # pragma: no cover - triton layout without this module
        pass

Seed = Union[int, torch.Tensor]


# --------------------------------------------------------------------------- #
# Seeded dropout: mask = f(seed, flat index); forward and backward agree      #
# --------------------------------------------------------------------------- #

_BLOCK = 4096
# Triton index math is int32: keep a margin below int32 max because the elementwise kernel computes
# ``pid * BLOCK`` for the last block.  Larger tensors take the torch path.
_MAX_TRITON_NUMEL = 2**31 - 1 - 4 * _BLOCK
_MAX_TRITON_RANK = 256  # ranks up to 256 are served by the Triton kernels
_MIN_RANK_BUCKET = 16  # tl.dot needs a rank tile of at least 16
_LOG = logging.getLogger(__name__)
_WARNED = set()


def _warn_once(key: str, msg: str) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        _LOG.warning(msg)


def _env_flag(name: str, default: bool = True) -> bool:
    """Boolean environment switch: ``0`` / ``false`` / ``off`` / ``no`` (any case) turn it off; unset or empty
    keeps ``default``."""
    value = os.environ.get(name, "").strip().lower()
    if not value:
        return default
    return value not in ("0", "false", "off", "no")


# PRIMUS_FUSED_LORA_DROPOUT_GEMM=0 keeps dropout out of the Triton GEMMs: dropout(x) is then materialised on the
# torch path (debugging / A-B switch).  Read once at import.
USE_FUSED_DROPOUT_GEMM = _env_flag("PRIMUS_FUSED_LORA_DROPOUT_GEMM")

_M32 = 0xFFFFFFFF
_MIX1 = 0x7FEB352D  # lowbias32 multipliers (Chris Wellons' hash-prospector)
_MIX2 = 0x846CA68B
_MIX3 = 0x45D9F3B  # third round
_THRESH_BITS = 24  # keep iff (hash >> 8) >= p * 2^24


def _scramble_seed(seed: int) -> int:
    """Whiten a (possibly tiny / sequential) seed into 32 bits; same arithmetic as the in-kernel
    ``_seed_from_ptr`` and :func:`_scramble_seed_tensor`."""
    h = ((seed & _M32) * 0x85EBCA6B + 0x165667B1) & _M32
    h ^= h >> 15
    h = (h * 0x2C1B3C6D) & _M32
    h ^= h >> 12
    return h


def _scramble_seed_tensor(seed: torch.Tensor) -> torch.Tensor:
    """:func:`_scramble_seed` on a tensor seed (int64 carrier): stays on the device, so no host sync and it is
    safe under graph capture."""
    h = seed.to(torch.int64) & _M32
    h = (h * 0x85EBCA6B + 0x165667B1) & _M32
    h = h ^ (h >> 15)
    h = (h * 0x2C1B3C6D) & _M32
    h = h ^ (h >> 12)
    return h


def _threshold_ok(p: float) -> bool:
    """Whether the 24-bit keep threshold can express ``p``: a p whose threshold rounds to 2^24 would keep
    (almost) nothing and scale the survivors by up to 2^24."""
    return 0.0 <= p and int(round(p * (1 << _THRESH_BITS))) < (1 << _THRESH_BITS)


def _dropout_threshold(p: float):
    """``(threshold, inv_keep)``: an element is kept iff the top 24 hash bits are ``>= threshold``.

    ``inv_keep`` uses the *effective* p (threshold / 2^24), so the mask stays exactly unbiased after the
    quantisation.  A p below 2^-25 rounds to threshold 0 (keep everything)."""
    if not _threshold_ok(p):
        raise ValueError(
            f"dropout p={p} cannot be expressed by the 24-bit mask threshold (use the stock path)"
        )
    thresh = int(round(p * (1 << _THRESH_BITS)))
    return thresh, 1.0 / (1.0 - thresh / float(1 << _THRESH_BITS))


def _dropout_params(p: float, seed: int):
    """``(scrambled seed as signed int32, threshold, inv_keep)`` for a python-int seed."""
    thresh, inv_keep = _dropout_threshold(p)
    s = _scramble_seed(seed)
    if s >= 2**31:
        s -= 2**32
    return s, thresh, inv_keep


def _hash32(idx: torch.Tensor, seed32) -> torch.Tensor:
    """Torch reference of the Triton ``_keep`` hash (int64 carrier, 32-bit semantics).

    Three xorshift-multiply rounds with the lowbias32 multipliers plus a third one.  The scrambled seed is
    added after the first two rounds, not to the raw index: an index-additive seed would make the masks of two
    seeds shifted copies of one stream (``mask(s1)[i] == mask(s2)[i + s1 - s2]``).  ``seed32`` is a python
    int or an int64 tensor that broadcasts against ``idx``.  The keep decision uses the top 24 bits.
    """
    h = idx & _M32
    h = h ^ (h >> 16)
    h = (h * _MIX1) & _M32
    h = h ^ (h >> 15)
    h = (h * _MIX2) & _M32
    h = (h + (seed32 & _M32)) & _M32
    h = h ^ (h >> 16)
    h = (h * _MIX3) & _M32
    return h


_TORCH_CHUNK = 1 << 26  # elements per chunk on the torch path: bounds the int64 index temporaries


def _keep_mask_torch(shape, p_thresh: int, seed32: int, device) -> torch.Tensor:
    n = 1
    for s in shape:
        n *= s
    out = torch.empty(n, dtype=torch.bool, device=device)
    for lo in range(0, n, _TORCH_CHUNK):
        hi = min(n, lo + _TORCH_CHUNK)
        idx = torch.arange(lo, hi, device=device, dtype=torch.int64)
        out[lo:hi] = (_hash32(idx, seed32) >> 8) >= p_thresh
    return out.view(shape)


if HAVE_TRITON:

    @triton.jit
    def _keep(rows, cols, K, seed, thresh):
        """Keep-mask for element (row, col) of a row-major [*, K] tensor (same hash as :func:`_hash32`)."""
        h = (rows * K + cols).to(tl.uint32)
        h = h ^ (h >> 16)
        h = h * 0x7FEB352D
        h = h ^ (h >> 15)
        h = h * 0x846CA68B
        h = h + seed
        h = h ^ (h >> 16)
        h = h * 0x45D9F3B
        return (h >> 8).to(tl.int32) >= thresh

    @triton.jit
    def _seed_from_ptr(seed_ptr):
        """The seed lives in a 1-element int32 device tensor (graph-replay safe); scramble it in-kernel.
        Same arithmetic as the host-side :func:`_scramble_seed` (uint32 wrap-around)."""
        s = tl.load(seed_ptr).to(tl.uint32)
        h = s * 0x85EBCA6B + 0x165667B1
        h = h ^ (h >> 15)
        h = h * 0x2C1B3C6D
        h = h ^ (h >> 12)
        return h

    @triton.jit
    def _seeded_dropout_kernel(x_ptr, out_ptr, n_elements, thresh, inv_keep, seed_ptr, BLOCK: tl.constexpr):
        seed = _seed_from_ptr(seed_ptr)
        pid = tl.program_id(axis=0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        in_bounds = offs < n_elements
        x = tl.load(x_ptr + offs, mask=in_bounds, other=0.0)
        keep = _keep(offs, 0, 1, seed, thresh)  # idx = offs * 1 + 0 == flat index
        y = tl.where(keep, x.to(tl.float32) * inv_keep, 0.0)
        tl.store(out_ptr + offs, y.to(x.dtype), mask=in_bounds)


def _as_seed_tensor(seed: Seed, device) -> torch.Tensor:
    """``seed`` (python int or tensor) -> int32 tensor of shape [1] on ``device`` (no copy if it already is one).

    Python ints wrap to 32 bits.  A tensor seed that is already an int32 ``[1]`` tensor on ``device`` (what
    :func:`fused_lora_apply` passes) is returned as is, so this is free under graph capture."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if isinstance(seed, torch.Tensor):
        if seed.dtype != torch.int32 or seed.device != device:
            seed = seed.to(device=device, dtype=torch.int32)
        return seed.reshape(1)
    s = int(seed) & _M32
    return torch.tensor([s - 2**32 if s >= 2**31 else s], dtype=torch.int32, device=device)


def _new_seed_tensor(device) -> torch.Tensor:
    """Per-call dropout seed as an int32 ``[1]`` tensor drawn on ``device``'s RNG stream.

    Under CUDA/HIP graph capture the generator's Philox offset advances on every replay, so each replay draws a
    fresh seed and the mask changes (a host ``.item()`` seed would be baked into the graph).  The seed is saved
    for backward; an activation recompute re-draws it, which gives the same value because torch and Megatron
    checkpointing restore the device RNG state before recomputing.  CPU tensors use the host generator."""
    device = torch.device(device)
    if device.type == "cpu":
        return torch.randint(0, 2**31 - 1, (1,), dtype=torch.int32)
    return torch.randint(0, 2**31 - 1, (1,), dtype=torch.int32, device=device)


def _seeded_dropout_triton(x: torch.Tensor, p: float, seed: Seed) -> torch.Tensor:
    """``dropout(x, p)`` as a pure function of ``(seed, flat index)``."""
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    thresh, inv_keep = _dropout_threshold(p)
    seed_t = _as_seed_tensor(seed, x.device)
    grid = (triton.cdiv(n, _BLOCK),)
    _seeded_dropout_kernel[grid](x, out, n, thresh, inv_keep, seed_t, BLOCK=_BLOCK)
    return out


def _seeded_dropout_torch(x: torch.Tensor, p: float, seed: Seed) -> torch.Tensor:
    """Torch implementation of the same mask.  A tensor seed stays on the device (no sync, capture safe)."""
    thresh, inv_keep = _dropout_threshold(p)
    if isinstance(seed, torch.Tensor):
        s32 = _scramble_seed_tensor(_as_seed_tensor(seed, x.device))
    else:
        s32 = _scramble_seed(int(seed))
    flat = x.reshape(-1) if x.is_contiguous() else x.contiguous().view(-1)
    out = torch.empty_like(flat)
    zero = torch.zeros((), dtype=x.dtype, device=x.device)
    for lo in range(0, flat.numel(), _TORCH_CHUNK):
        hi = min(flat.numel(), lo + _TORCH_CHUNK)
        idx = torch.arange(lo, hi, device=x.device, dtype=torch.int64)
        keep = (_hash32(idx, s32) >> 8) >= thresh
        out[lo:hi] = torch.where(keep, (flat[lo:hi].float() * inv_keep).to(x.dtype), zero)
    return out.view(x.shape)


def seeded_dropout(x: torch.Tensor, p: float, seed: Seed) -> torch.Tensor:
    """Deterministic dropout: the same ``(x.shape, p, seed)`` always gives the same mask.

    Applying it to ``dX_hat`` in backward with the forward's seed is exactly the
    dropout backward, so no mask has to be saved.  ``seed`` is a python int or an
    int32 ``[1]`` tensor.
    """
    if HAVE_TRITON and x.is_cuda and x.numel() <= _MAX_TRITON_NUMEL:
        return _seeded_dropout_triton(x, p, seed)
    return _seeded_dropout_torch(x, p, seed)


def _scaled(t: torch.Tensor, scale: float) -> torch.Tensor:
    return t if scale == 1.0 else t * scale


# --------------------------------------------------------------------------- #
# Dropout fused into the skinny (rank-r) GEMMs                                #
# --------------------------------------------------------------------------- #

if HAVE_TRITON:

    @triton.jit
    def _dropout_down_kernel(
        x_ptr, a_ptr, s_ptr, T, K, R, seed_ptr, thresh, inv_keep,
        BM: tl.constexpr, BK: tl.constexpr, RP: tl.constexpr, DROP: tl.constexpr,
    ):  # fmt: skip
        """S[T, R] = dropout(x[T, K]) @ A[R, K]^T  (single pass over x)."""
        seed = _seed_from_ptr(seed_ptr)
        pid = tl.program_id(0)
        rows = pid * BM + tl.arange(0, BM)
        rr = tl.arange(0, RP)
        acc = tl.zeros((BM, RP), dtype=tl.float32)
        for k0 in range(0, K, BK):
            cols = k0 + tl.arange(0, BK)
            xm = (rows[:, None] < T) & (cols[None, :] < K)
            x = tl.load(x_ptr + rows[:, None] * K + cols[None, :], mask=xm, other=0.0)
            if DROP:
                keep = _keep(rows[:, None], cols[None, :], K, seed, thresh)
                x = tl.where(keep, x.to(tl.float32) * inv_keep, 0.0).to(x.dtype)
            am = (rr[None, :] < R) & (cols[:, None] < K)
            a = tl.load(a_ptr + rr[None, :] * K + cols[:, None], mask=am, other=0.0)
            acc += tl.dot(x, a)
        sm = (rows[:, None] < T) & (rr[None, :] < R)
        tl.store(s_ptr + rows[:, None] * R + rr[None, :], acc.to(s_ptr.dtype.element_ty), mask=sm)

    @triton.jit
    def _dropout_wgrad_a_kernel(
        x_ptr, ds_ptr, out_ptr, T, K, R, seed_ptr, thresh, inv_keep, T_PER_SPLIT,
        BT: tl.constexpr, BK: tl.constexpr, RP: tl.constexpr, DROP: tl.constexpr,
    ):  # fmt: skip
        """Partial ``dA[split, R, K]`` = ``dS[slice, R]^T @ dropout(x)[slice, K]`` as ``x_hat^T @ dS``.

        x is the A operand (``[BK, BT]`` tile, loaded transposed): that keeps the hash/mask math in the load
        layout and was ~1.4x faster than the ``dS^T @ x_hat`` orientation on MI355X.  fp32 partials per T-slice;
        a second tiny kernel sums the slices (deterministic, no atomics).
        """
        seed = _seed_from_ptr(seed_ptr)
        pk = tl.program_id(0)
        ps = tl.program_id(1)
        cols = pk * BK + tl.arange(0, BK)
        rr = tl.arange(0, RP)
        acc = tl.zeros((BK, RP), dtype=tl.float32)
        t_begin = ps * T_PER_SPLIT
        t_end = tl.minimum(t_begin + T_PER_SPLIT, T)
        for t0 in range(t_begin, t_end, BT):
            rows = t0 + tl.arange(0, BT)
            rm = rows < t_end
            xt = tl.load(
                x_ptr + rows[None, :] * K + cols[:, None], mask=rm[None, :] & (cols[:, None] < K), other=0.0
            )
            if DROP:
                keep = _keep(rows[None, :], cols[:, None], K, seed, thresh)
                xt = tl.where(keep, xt.to(tl.float32) * inv_keep, 0.0).to(xt.dtype)
            ds = tl.load(
                ds_ptr + rows[:, None] * R + rr[None, :], mask=rm[:, None] & (rr[None, :] < R), other=0.0
            )
            acc += tl.dot(xt, ds)
        om = (rr[None, :] < R) & (cols[:, None] < K)
        tl.store(out_ptr + ps * R * K + rr[None, :] * K + cols[:, None], acc, mask=om)

    @triton.jit
    def _sum_splits_kernel(part_ptr, out_ptr, N, SPLITS, BLOCK: tl.constexpr):
        """out[n] = sum_s part[s, n], cast to out's dtype (one launch instead of sum + cast)."""
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for sp in range(0, SPLITS):
            acc += tl.load(part_ptr + sp * N + offs, mask=m, other=0.0)
        tl.store(out_ptr + offs, acc.to(out_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _dropout_dgrad_x_kernel(
        ds_ptr, a_ptr, dx_ptr, T, K, R, seed_ptr, thresh, inv_keep,
        BM: tl.constexpr, BK: tl.constexpr, RP: tl.constexpr, DROP: tl.constexpr,
    ):  # fmt: skip
        """dX[T, K] = mask * inv_keep * (dS[T, R] @ A[R, K])  (mask applied in the GEMM epilogue)."""
        seed = _seed_from_ptr(seed_ptr)
        pm = tl.program_id(0)
        pk = tl.program_id(1)
        rows = pm * BM + tl.arange(0, BM)
        cols = pk * BK + tl.arange(0, BK)
        rr = tl.arange(0, RP)
        ds = tl.load(
            ds_ptr + rows[:, None] * R + rr[None, :], mask=(rows[:, None] < T) & (rr[None, :] < R), other=0.0
        )
        a = tl.load(
            a_ptr + rr[:, None] * K + cols[None, :], mask=(rr[:, None] < R) & (cols[None, :] < K), other=0.0
        )
        acc = tl.dot(ds, a)
        if DROP:
            keep = _keep(rows[:, None], cols[None, :], K, seed, thresh)
            acc = tl.where(keep, acc * inv_keep, 0.0)
        om = (rows[:, None] < T) & (cols[None, :] < K)
        tl.store(dx_ptr + rows[:, None] * K + cols[None, :], acc.to(dx_ptr.dtype.element_ty), mask=om)


def _next_pow2(v: int) -> int:
    return 1 << max(0, (v - 1).bit_length())


def _rank_bucket(r: int) -> int:
    """Rank tile (the kernels' constexpr ``RP``): next power of two, at least 16 (the ``tl.dot`` minimum)."""
    return max(_MIN_RANK_BUCKET, _next_pow2(r))


# Tile configs per kernel, in order of preference: fwd (BM, BK), wgrad (BT, BK), dgrad (BM, BK).  The first
# entry of each list is what a graph-timed sweep picked on MI355X (r = 16..256, T = 4k..8k, K = 4096 / 14336);
# Triton's autotuner picked worse configs in some cases (e.g. 85 us vs 56 us for wgrad) and added first-call
# latency.  The later entries need less LDS and are used on devices where the earlier ones do not fit (MI300X
# has 64 KB of LDS per CU, MI355X 160 KB).  All use 4 warps / 2 stages.
_TILE_CANDIDATES = {
    "fwd": ((16, 256), (16, 128), (16, 64), (16, 32)),
    "wgrad": ((64, 64), (32, 64), (32, 32)),
    "dgrad": ((64, 128), (64, 64), (32, 64), (32, 32)),
}
# Rank 129..256 (rank bucket 256): the default tiles need ~264 KB of LDS on MI355X.
_TILE_CANDIDATES_RP256 = {
    "fwd": ((32, 128), (16, 64), (16, 32)),
    "wgrad": ((32, 64), (32, 32)),
    "dgrad": ((64, 64), (32, 64), (32, 32)),
}

_TILES = (
    {}
)  # (rank bucket, dtype, device index) -> {"fwd": .., "wgrad": .., "dgrad": ..} or None (torch path)


def _down_proj(x2, a, thresh, inv_keep, seed_t, drop, tiles):
    t, k = x2.shape
    r = a.shape[0]
    bm, bk = tiles
    s = torch.empty(t, r, device=x2.device, dtype=x2.dtype)
    _dropout_down_kernel[(triton.cdiv(t, bm),)](
        x2, a, s, t, k, r, seed_t, thresh, inv_keep,
        BM=bm, BK=bk, RP=_rank_bucket(r), DROP=drop, num_warps=4, num_stages=2,
    )  # fmt: skip
    return s


def _wgrad_a(x2, ds, r, thresh, inv_keep, seed_t, drop, tiles):
    t, k = x2.shape
    bt, bk = tiles
    # Aim for ~1k programs on a 256-CU part: (k / 64) * splits.  Power-of-two split counts, <= 16.
    splits = min(16, _next_pow2(max(1, triton.cdiv(1024, triton.cdiv(k, 64)))), max(1, t // 256))
    splits = 1 << (splits.bit_length() - 1)
    t_per_split = triton.cdiv(triton.cdiv(t, splits), 64) * 64
    splits = triton.cdiv(t, t_per_split)
    part = torch.empty(splits, r, k, device=x2.device, dtype=torch.float32)
    _dropout_wgrad_a_kernel[(triton.cdiv(k, bk), splits)](
        x2, ds, part, t, k, r, seed_t, thresh, inv_keep, t_per_split,
        BT=bt, BK=bk, RP=_rank_bucket(r), DROP=drop, num_warps=4, num_stages=2,
    )  # fmt: skip
    out = torch.empty(r, k, device=x2.device, dtype=x2.dtype)
    n = r * k
    _sum_splits_kernel[(triton.cdiv(n, 1024),)](part, out, n, splits, BLOCK=1024)
    return out


def _dgrad_x(ds, a, thresh, inv_keep, seed_t, drop, tiles):
    t = ds.shape[0]
    r, k = a.shape
    bm, bk = tiles
    dx = torch.empty(t, k, device=ds.device, dtype=ds.dtype)
    _dropout_dgrad_x_kernel[(triton.cdiv(t, bm), triton.cdiv(k, bk))](
        ds, a, dx, t, k, r, seed_t, thresh, inv_keep,
        BM=bm, BK=bk, RP=_rank_bucket(r), DROP=drop, num_warps=4, num_stages=2,
    )  # fmt: skip
    return dx


def _probe_tiles(r: int, rp: int, dtype, device: torch.device):
    """Launch each kernel on a tiny problem with its candidate tiles until one compiles and fits the device.

    Only OutOfResources / CompilationError move on to the next candidate; any other error propagates (a HIP
    fault or a kernel bug must not be hidden behind a silent fallback).  ``None`` = no candidate fits."""
    cands = _TILE_CANDIDATES_RP256 if rp >= 256 else _TILE_CANDIDATES
    t, k = 64, 256
    x = torch.zeros(t, k, device=device, dtype=dtype)
    a = torch.zeros(r, k, device=device, dtype=dtype)
    ds = torch.zeros(t, r, device=device, dtype=dtype)
    seed = torch.zeros(1, dtype=torch.int32, device=device)
    thresh, inv_keep = _dropout_threshold(0.1)
    launch = {
        "fwd": lambda tiles: _down_proj(x, a, thresh, inv_keep, seed, True, tiles),
        "wgrad": lambda tiles: _wgrad_a(x, ds, r, thresh, inv_keep, seed, True, tiles),
        "dgrad": lambda tiles: _dgrad_x(ds, a, thresh, inv_keep, seed, True, tiles),
    }
    chosen = {}
    errors = []
    for name, fn in launch.items():
        for tiles in cands[name]:
            try:
                fn(tiles)
                torch.cuda.synchronize(device)
            except _PROBE_ERRORS as e:
                errors.append(f"{name}{tiles}: {type(e).__name__}: {str(e)[:100]}")
                continue
            chosen[name] = tiles
            break
        else:
            _warn_once(
                f"rank_probe_{rp}_{dtype}_{device}",
                f"[fused_lora] no Triton tile config for the {name} dropout kernel fits rank bucket {rp} "
                f"({dtype}) on {torch.cuda.get_device_name(device)}; this rank takes the torch dropout path "
                f"(dropout(x) is materialised, so the memory saving is reduced). Last error: {errors[-1]}",
            )
            return None
    return chosen


def _kernel_tiles(r: int, dtype, device):
    """Tile configs of the three dropout kernels for rank ``r`` on ``device``; ``None`` means the torch path.

    The first call per (rank bucket, dtype, device) probes the candidates (see :func:`_probe_tiles`) and caches
    the result.  Inside a graph capture an unprobed bucket returns ``None`` without caching: probing launches and
    synchronises, which a capture does not allow, and the torch path is capture safe."""
    device = torch.device(device)
    index = device.index if device.index is not None else torch.cuda.current_device()
    rp = _rank_bucket(r)
    key = (rp, dtype, index)
    if key in _TILES:
        return _TILES[key]
    if torch.cuda.is_current_stream_capturing():
        return None
    tiles = _probe_tiles(r, rp, dtype, torch.device("cuda", index))
    _TILES[key] = tiles
    return tiles


def _dropout_gemm_tiles(x2: torch.Tensor, a: torch.Tensor):
    """Tiles for the Triton dropout GEMMs, or ``None`` when this call takes the torch dropout path."""
    if not (
        USE_FUSED_DROPOUT_GEMM
        and HAVE_TRITON
        and x2.is_cuda
        and x2.dtype in (torch.bfloat16, torch.float16)
        and x2.is_contiguous()
        and a.is_contiguous()
        and x2.numel() <= _MAX_TRITON_NUMEL
        and a.shape[0] <= _MAX_TRITON_RANK
    ):
        return None
    return _kernel_tiles(a.shape[0], x2.dtype, x2.device)


def can_use_dropout_gemm(x2: torch.Tensor, a: torch.Tensor) -> bool:
    """The Triton skinny-GEMM kernels serve 16-bit activations on GPU with rank <= 256 (when a tile config fits)."""
    return _dropout_gemm_tiles(x2, a) is not None


def _require_tiles(r: int, dtype, device):
    tiles = _kernel_tiles(r, dtype, device)
    if tiles is None:
        raise RuntimeError(
            f"no Triton tile config of the fused LoRA dropout kernels fits rank {r} on {device}"
        )
    return tiles


def _launch_args(p: float, seed: Seed, device):
    thresh, inv_keep = _dropout_threshold(p) if p > 0.0 else (0, 1.0)
    return thresh, inv_keep, _as_seed_tensor(seed, device), p > 0.0


def dropout_down_proj(x2: torch.Tensor, a: torch.Tensor, p: float, seed: Seed) -> torch.Tensor:
    """``dropout(x2, p, seed) @ a^T`` -> ``[T, r]`` without materialising the dropped-out x."""
    tiles = _require_tiles(a.shape[0], x2.dtype, x2.device)
    return _down_proj(x2, a, *_launch_args(p, seed, x2.device), tiles["fwd"])


def dropout_wgrad_a(x2: torch.Tensor, ds: torch.Tensor, r: int, p: float, seed: Seed) -> torch.Tensor:
    """``ds^T @ dropout(x2, p, seed)`` -> ``[r, k]`` (reduction over T, split for occupancy)."""
    tiles = _require_tiles(r, x2.dtype, x2.device)
    return _wgrad_a(x2, ds, r, *_launch_args(p, seed, x2.device), tiles["wgrad"])


def dropout_dgrad_x(ds: torch.Tensor, a: torch.Tensor, p: float, seed: Seed) -> torch.Tensor:
    """``dropout_mask * (ds @ a)`` -> ``[T, k]``: the dropout backward folded into the GEMM epilogue."""
    tiles = _require_tiles(a.shape[0], ds.dtype, ds.device)
    return _dgrad_x(ds, a, *_launch_args(p, seed, ds.device), tiles["dgrad"])


# --------------------------------------------------------------------------- #
# Autograd function                                                           #
# --------------------------------------------------------------------------- #


def _can_update_in_place(y: torch.Tensor) -> bool:
    """Whether ``y`` may be updated in place and marked dirty.

    Autograd rejects in-place updates of a leaf that requires grad, of a view of such a leaf, and of views it
    created specially (in no_grad / inference mode, by a multi-output op or inside a custom Function).  Ordinary
    views, such as the ``[s, b, h]`` reshape of a linear output, are fine."""
    if y.is_leaf and y.requires_grad:
        return False
    base = y._base
    if base is None:
        return True
    if base.is_leaf and base.requires_grad:
        return False
    try:
        return torch._C._autograd._get_creation_meta(y) == torch._C._autograd.CreationMeta.DEFAULT
    except (AttributeError, RuntimeError):  # private API missing in this torch build: be conservative
        return False


class FusedLoRAFunction(torch.autograd.Function):
    """``y + scale * dropout(x) @ A^T @ B^T`` with a graph-split backward.

    Args:
        y: base linear output ``[..., n]``, contiguous.  It is updated in place and returned when autograd
           allows that (see :func:`_can_update_in_place`); otherwise the sum goes to a new tensor.  Always
           use the return value.  ``y`` is the first argument because, when it is a view updated in place,
           autograd's ``CopySlices`` takes the gradient of the Function's *first* input as the gradient of
           the modified view.
        x: adapter input ``[..., k]`` (the linear's input / layernorm output).
        a: LoRA A ``[r, k]``.
        b: LoRA B ``[n, r]``.
        scale: ``alpha / r``.
        p: dropout probability applied to ``x`` (0 disables).
        seed: dropout seed, a python int or an int32 ``[1]`` tensor (ignored when ``p == 0``).
    """

    @staticmethod
    def forward(ctx, y, x, a, b, scale, p, seed):
        k = x.shape[-1]
        n = y.shape[-1]
        x2 = x.reshape(-1, k)

        # Dropout folded into the skinny GEMMs: nothing of size [T, k] is created or saved for it.
        tiles = _dropout_gemm_tiles(x2, a) if p > 0.0 else None
        if tiles is not None:
            thresh, inv_keep, seed_t, _ = _launch_args(p, seed, x2.device)
            s = _down_proj(x2, a, thresh, inv_keep, seed_t, True, tiles["fwd"])  # [T, r]
            saved_x = x2
        else:
            if p > 0.0:
                _warn_once(
                    "torch_dropout",
                    "[fused_lora] dropout(x) is materialised on the torch path (rank > 256, non-16-bit dtype, "
                    "non-contiguous input, tensor > int32 elements, no Triton tile config fits, or "
                    "PRIMUS_FUSED_LORA_DROPOUT_GEMM=0): the fused path still avoids the stock mask/scale/add "
                    "passes, but the activation-memory saving of the Triton dropout path is reduced.",
                )
            x_hat = seeded_dropout(x2, p, seed) if p > 0.0 else x2
            s = torch.mm(x_hat, a.t())  # [T, r]
            # Unfused dropout: keep x_hat (what the stock path also keeps for A's wgrad) instead of
            # x, so backward needs one dropout pass (dX), not two.
            saved_x = x_hat

        if _can_update_in_place(y):
            y.view(-1, n).addmm_(s, b.t(), alpha=scale)  # beta=1 epilogue into the base output
            ctx.mark_dirty(y)
            out = y
        else:  # same GEMM traffic, one extra [T, n] buffer
            out = torch.addmm(y.reshape(-1, n), s, b.t(), alpha=scale).view(y.shape)

        # A tensor seed goes through save_for_backward, so it takes part in autograd's version checks and
        # saved-tensor hooks (e.g. activation offload) like every other saved tensor.
        ctx.seed_is_tensor = isinstance(seed, torch.Tensor)
        if ctx.seed_is_tensor:
            ctx.save_for_backward(saved_x, a, b, s, seed)
        else:
            ctx.save_for_backward(saved_x, a, b, s)
            ctx.seed = seed
        ctx.scale = scale
        ctx.p = p
        ctx.tiles = tiles
        ctx.x_shape = x.shape
        return out

    @staticmethod
    def backward(ctx, dy):
        if ctx.seed_is_tensor:
            saved_x, a, b, s, seed = ctx.saved_tensors
        else:
            saved_x, a, b, s = ctx.saved_tensors
            seed = ctx.seed
        scale, p = ctx.scale, ctx.p
        need_y, need_x, need_a, need_b = ctx.needs_input_grad[:4]

        dx = da = db = None
        dy2 = dy.reshape(-1, b.shape[0])

        # dB = scale * dY^T S           [n, r]
        if need_b:
            db = torch.mm(dy2.t(), _scaled(s, scale))

        if need_x or need_a:
            # dS = scale * dY B           [T, r]
            ds = _scaled(torch.mm(dy2, b), scale)
            if ctx.tiles is not None:
                thresh, inv_keep, seed_t, _ = _launch_args(p, seed, ds.device)
                if need_a:
                    da = _wgrad_a(saved_x, ds, a.shape[0], thresh, inv_keep, seed_t, True, ctx.tiles["wgrad"])
                if need_x:
                    dx = _dgrad_x(ds, a, thresh, inv_keep, seed_t, True, ctx.tiles["dgrad"]).view(ctx.x_shape)
            else:
                if need_a:
                    da = torch.mm(ds.t(), saved_x)  # [r, k]
                if need_x:
                    dx_hat = torch.mm(ds, a)  # [T, k]
                    dx = seeded_dropout(dx_hat, p, seed) if p > 0.0 else dx_hat
                    dx = dx.view(ctx.x_shape)

        # Y0 enters with coefficient 1: its gradient is dY unchanged.
        return (dy if need_y else None), dx, da, db, None, None, None


# --------------------------------------------------------------------------- #
# Module-level helpers (duck-typed on ParallelLinearAdapter)                  #
# --------------------------------------------------------------------------- #


def _dropout_module_reason(adapter: nn.Module) -> Optional[str]:
    drop = getattr(adapter, "dropout", None)
    if drop is not None and not isinstance(drop, (nn.Dropout, nn.Identity)):
        return "dropout_module"  # only nn.Dropout semantics are reproduced by the seeded mask
    return None


def fused_lora_static_reason(adapter: nn.Module, *, is_expert: bool, tp_size: int) -> Optional[str]:
    """Static (transform-time) reason why an adapter cannot take the fused path (``None`` = eligible)."""
    if is_expert:
        return "moe_expert"
    if tp_size != 1:
        return "tp>1"
    if getattr(adapter, "use_a2a", False):
        return "a2a"
    if not getattr(adapter, "disable_sequence_parallel_comm", True):
        return "sequence_parallel_comm"
    if not isinstance(getattr(adapter, "activation", nn.Identity()), nn.Identity):
        return "adapter_activation"
    cfg = getattr(adapter, "config", None)
    if cfg is not None and getattr(cfg, "cpu_offloading", False):
        return "cpu_offloading"
    if not (hasattr(adapter, "linear_in") and hasattr(adapter, "linear_out")):
        return "adapter_layout"
    reason = _dropout_module_reason(adapter)
    if reason is not None:
        return reason
    drop = getattr(adapter, "dropout", None)
    if isinstance(drop, nn.Dropout) and drop.p > 0.0 and getattr(adapter, "dropout_position", "pre") != "pre":
        return "dropout_position=post"
    return None


def can_use_fused_lora(adapter: nn.Module, *, is_expert: bool, tp_size: int) -> bool:
    """Static (transform-time) eligibility of an adapter for the fused path."""
    return fused_lora_static_reason(adapter, is_expert=is_expert, tp_size=tp_size) is None


def _dropout_p(adapter: nn.Module) -> float:
    """Dropout probability in effect for this call (0 in eval mode); follows the dropout module's own mode."""
    drop = getattr(adapter, "dropout", None)
    if isinstance(drop, nn.Dropout) and drop.training:
        return float(drop.p)
    return 0.0


def fused_lora_unsupported_reason(adapter: nn.Module, x: torch.Tensor, y: torch.Tensor) -> Optional[str]:
    """Per-call guard; a string is the reason to use the stock adapter path, ``None`` means "fused path"."""
    reason = _dropout_module_reason(adapter)
    if reason is not None:
        return reason
    a = adapter.linear_in.weight
    b = adapter.linear_out.weight
    p = _dropout_p(adapter)
    if p > 0.0 and getattr(adapter, "dropout_position", "pre") != "pre":
        return "dropout_position=post"
    if not _threshold_ok(p):
        return "p_too_close_to_1"
    if not (x.dtype == y.dtype == a.dtype == b.dtype):
        return "dtype_mismatch"
    if not y.is_contiguous():
        return "y_not_contiguous"
    if a.dim() != 2 or b.dim() != 2 or a.shape[1] != x.shape[-1] or b.shape[0] != y.shape[-1]:
        return "shape_mismatch"
    if a.shape[0] != b.shape[1]:
        return "rank_mismatch"
    if x.shape[:-1] != y.shape[:-1]:
        return "batch_shape_mismatch"
    return None


def fused_lora_supported_at_runtime(adapter: nn.Module, x: torch.Tensor, y: torch.Tensor) -> bool:
    """Per-call guard; ``False`` means "use the stock adapter path"."""
    return fused_lora_unsupported_reason(adapter, x, y) is None


def fused_lora_path(adapter: nn.Module, x: torch.Tensor) -> str:
    """Which fused sub-path a supported call takes: ``p0`` (no dropout), ``triton_dropout`` (dropout folded into
    Triton skinny GEMMs, no [T,k] activation saved) or ``torch_dropout`` (dropout(x) materialised; reduced memory
    saving)."""
    if _dropout_p(adapter) <= 0.0:
        return "p0"
    x2 = x.reshape(-1, x.shape[-1])
    return "triton_dropout" if can_use_dropout_gemm(x2, adapter.linear_in.weight) else "torch_dropout"


class FusedLoRAStats:
    """Runtime accounting of which adapters really take the fused path.

    ``register`` is called for every :class:`FusedLoRALinear` at transform time and ``note`` from its forward
    while :meth:`pending` says so.  The first-forward breakdown is logged once: when every registered adapter has
    run, or as soon as one of them runs a second time (a full forward pass has finished, so adapters that never
    run, e.g. disabled ones, do not hold the report back).  Modules are held through weak references, so a
    rebuilt model does not leave stale entries behind."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.registered = weakref.WeakKeyDictionary()
        self.first = weakref.WeakKeyDictionary()
        self.static_fallbacks = Counter()
        self.reported = False

    def register(self, module, name: str = ""):
        self.registered[module] = name
        self.reported = False

    def register_static_fallback(self, reason: str):
        self.static_fallbacks[reason] += 1

    def pending(self, module) -> bool:
        """Whether :meth:`note` still wants to hear about ``module`` (cheap check for the forward path)."""
        return not self.reported and module in self.registered

    def note(self, module, kind: str):
        if self.reported or module not in self.registered:
            return
        if module in self.first:
            self.report()
            return
        self.first[module] = kind
        if len(self.first) >= len(self.registered):
            self.report()

    def summary(self) -> dict:
        return {
            "registered_fused_wrappers": len(self.registered),
            "first_forward_paths": dict(Counter(self.first.values())),
            "static_fallbacks": dict(self.static_fallbacks),
        }

    def report(self):
        self.reported = True
        d = self.summary()
        _LOG.info(
            "[LoRA-AUDIT] fused LoRA runtime summary (first forward of every fused-eligible adapter): "
            "wrappers=%d paths=%s static_fallbacks(not wrapped as fused)=%s",
            d["registered_fused_wrappers"],
            d["first_forward_paths"],
            d["static_fallbacks"],
        )


FUSED_LORA_STATS = FusedLoRAStats()


@atexit.register
def _report_stats_at_exit():  # pragma: no cover
    if (FUSED_LORA_STATS.registered or FUSED_LORA_STATS.static_fallbacks) and not FUSED_LORA_STATS.reported:
        FUSED_LORA_STATS.report()


def fused_lora_apply(adapter: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Return ``y + adapter(x)`` computed by :class:`FusedLoRAFunction` (``y`` may be updated in place)."""
    p = _dropout_p(adapter)
    scale = adapter.alpha / adapter.dim
    seed = _new_seed_tensor(x.device) if p > 0.0 else 0
    return FusedLoRAFunction.apply(y, x, adapter.linear_in.weight, adapter.linear_out.weight, scale, p, seed)


__all__ = [
    "FusedLoRAFunction",
    "can_use_dropout_gemm",
    "can_use_fused_lora",
    "dropout_dgrad_x",
    "dropout_down_proj",
    "dropout_wgrad_a",
    "fused_lora_apply",
    "fused_lora_supported_at_runtime",
    "fused_lora_unsupported_reason",
    "fused_lora_static_reason",
    "fused_lora_path",
    "FusedLoRAStats",
    "FUSED_LORA_STATS",
    "seeded_dropout",
]
