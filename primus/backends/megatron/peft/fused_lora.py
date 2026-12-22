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
  (``addmm_``), written **in place** into the base GEMM output.  No ``Y_l``,
  no scale pass, no separate add, no output allocation.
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
* TP>1, expert (MoE) adapters, ``dropout_position='post'`` and non-identity
  adapter activations take the stock path (see :func:`can_use_fused_lora`).

The dropout mask is a pure function of ``(seed, flat element index)`` computed by a 32-bit
integer hash (see :func:`_hash32`).  Triton and the torch fallback implement the same hash, so
masks are bit-identical across devices and code paths.

This file imports only torch (+ optional triton) so it can be unit tested
without Megatron / TE installed.
"""

from __future__ import annotations

import atexit
import logging
import os
from collections import Counter
from typing import Optional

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


# --------------------------------------------------------------------------- #
# Seeded dropout: mask = f(seed, flat index); forward and backward agree      #
# --------------------------------------------------------------------------- #

_BLOCK = 4096
# Triton index math is int32; larger tensors use the torch path.
# keep a margin below int32 max: the elementwise kernels compute ``pid * BLOCK`` in int32 for the last block
_MAX_TRITON_NUMEL = 2**31 - 1 - 4 * 4096
_MAX_TRITON_RANK = 256  # rp = next_pow2(r) <= 256 is served by the Triton kernels (tile sizes below)
_LOG = logging.getLogger(__name__)
_WARNED = set()


def _warn_once(key: str, msg: str) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        _LOG.warning(msg)
        logging.warning(msg)
_M32 = 0xFFFFFFFF
_MIX1 = 0x7FEB352D  # lowbias32 constants (Chris Wellons' hash-prospector)
_MIX2 = 0x846CA68B
_MIX3 = 0x45D9F3B  # [v2] third multiplier (extra mixing round)
_THRESH_BITS = 24  # keep iff (hash >> 8) >= p * 2^24

# Set PRIMUS_FUSED_LORA_DROPOUT_GEMM=0 to fall back to "x_hat materialised" dropout (A/B switch).
USE_FUSED_DROPOUT_GEMM = os.environ.get("PRIMUS_FUSED_LORA_DROPOUT_GEMM", "1") != "0"


def _scramble_seed(seed: int) -> int:
    """Whiten a (possibly tiny / sequential) user seed into 32 bits."""
    h = (seed * 0x85EBCA6B + 0x165667B1) & _M32
    h ^= h >> 15
    h = (h * 0x2C1B3C6D) & _M32
    h ^= h >> 12
    return h


def _dropout_params(p: float, seed: int):
    """``(seed32 as signed int32, threshold, inv_keep)``; ``inv_keep`` uses the *effective* p so the
    mask stays exactly unbiased after the p -> 24-bit threshold quantisation."""
    thresh = int(round(p * (1 << _THRESH_BITS)))
    thresh = max(1, min(thresh, (1 << _THRESH_BITS) - 1))
    p_eff = thresh / float(1 << _THRESH_BITS)
    s = _scramble_seed(seed)
    if s >= 2**31:
        s -= 2**32  # Triton scalar args are signed int32
    return s, thresh, 1.0 / (1.0 - p_eff)


def _hash32(idx: torch.Tensor, seed32: int) -> torch.Tensor:
    """Torch reference of the Triton hash (int64 carrier, 32-bit semantics).

    ``lowbias32`` without its last xor-shift: two 32-bit multiplies (integer multiply is quarter rate on
    CDNA).  The keep decision uses the *top* 24 bits, which the final multiply mixes best.
    """
    h = (idx + (seed32 & _M32)) & _M32
    h = h ^ (h >> 16)
    h = (h * _MIX1) & _M32
    h = h ^ (h >> 15)
    h = (h * _MIX2) & _M32
    h = h ^ (h >> 16)  # [v2] extra round (same as the Triton kernel)
    h = (h * _MIX3) & _M32
    return h


_TORCH_CHUNK = 1 << 26  # elements per chunk on the torch path (int64 temporaries: ~8 B x several per element)


def _keep_mask_torch(shape, p_thresh: int, seed32: int, device) -> torch.Tensor:
    n = 1
    for s in shape:
        n *= s
    out = torch.empty(n, dtype=torch.bool, device=device)
    for lo in range(0, n, _TORCH_CHUNK):  # [v2] chunked: a single int64 arange over >2^31 elements needed >100 GiB of temporaries
        hi = min(n, lo + _TORCH_CHUNK)
        idx = torch.arange(lo, hi, device=device, dtype=torch.int64)
        out[lo:hi] = (_hash32(idx, seed32) >> 8) >= p_thresh
    return out.view(shape)


if HAVE_TRITON:

    @triton.jit
    def _keep(rows, cols, K, seed, thresh):
        """Keep-mask for element (row, col) of a row-major [*, K] tensor."""
        idx = (rows * K + cols).to(tl.uint32)
        h = idx + seed.to(tl.uint32)
        h = h ^ (h >> 16)
        h = h * 0x7FEB352D
        h = h ^ (h >> 15)
        h = h * 0x846CA68B
        h = h ^ (h >> 16)  # [v2] extra round: the 2-multiply hash had weak serial correlation (see r3 A5)
        h = h * 0x45D9F3B
        return (h >> 8).to(tl.int32) >= thresh

    @triton.jit
    def _seed_from_ptr(seed_ptr):
        """[opt] The seed lives in a 1-element device tensor (graph-replay safe); scramble it in-kernel.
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


def _seeded_dropout_triton(x: torch.Tensor, p: float, seed: int) -> torch.Tensor:
    """``dropout(x, p)`` as a pure function of ``(seed, flat index)``."""
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    _, thresh, inv_keep = _dropout_params(p, 0)
    seed_t = _as_seed_tensor(seed, x.device)
    grid = (triton.cdiv(n, _BLOCK),)
    _seeded_dropout_kernel[grid](x, out, n, thresh, inv_keep, seed_t, BLOCK=_BLOCK)
    return out


def _seed_int(seed) -> int:
    """Host int for the torch (non-Triton) paths; a device tensor costs one sync here (fallback only)."""
    return int(seed.item()) if isinstance(seed, torch.Tensor) else int(seed)


def _as_seed_tensor(seed, device) -> torch.Tensor:
    """``seed`` (python int or tensor) -> int32 tensor of shape [1] on ``device``."""
    if isinstance(seed, torch.Tensor):
        return seed if seed.device == torch.device(device) or seed.device.type == torch.device(device).type else seed.to(device)
    return torch.tensor([int(seed)], dtype=torch.int32, device=device)


def _new_seed_tensor(device) -> torch.Tensor:
    """[opt] Draw the per-call seed on the *device* RNG stream: under CUDA/HIP graph capture the Philox offset is
    advanced per replay, so every replay gets a fresh mask (a host-side ``.item()`` seed would be baked into the
    graph).  CPU tensors keep the host generator (Megatron's checkpoint restores both CPU and device RNG state)."""
    device = torch.device(device)
    if device.type == "cpu":
        return torch.tensor([_new_seed()], dtype=torch.int32)
    return torch.randint(0, 2**31 - 1, (1,), dtype=torch.int32, device=device)


def _seeded_dropout_torch(x: torch.Tensor, p: float, seed) -> torch.Tensor:
    s32, thresh, inv_keep = _dropout_params(p, _seed_int(seed))
    flat = x.reshape(-1) if x.is_contiguous() else x.contiguous().view(-1)
    out = torch.empty_like(flat)
    zero = torch.zeros((), dtype=x.dtype, device=x.device)
    for lo in range(0, flat.numel(), _TORCH_CHUNK):  # [v2] chunked (see _keep_mask_torch)
        hi = min(flat.numel(), lo + _TORCH_CHUNK)
        idx = torch.arange(lo, hi, device=x.device, dtype=torch.int64)
        keep = (_hash32(idx, s32) >> 8) >= thresh
        out[lo:hi] = torch.where(keep, (flat[lo:hi].float() * inv_keep).to(x.dtype), zero)
    return out.view(x.shape)


def seeded_dropout(x: torch.Tensor, p: float, seed: int) -> torch.Tensor:
    """Deterministic dropout: the same ``(x.shape, p, seed)`` always gives the same mask.

    Applying it to ``dX_hat`` in backward with the forward's seed is exactly the
    dropout backward, so no mask has to be saved.
    """
    if HAVE_TRITON and x.is_cuda and x.numel() <= _MAX_TRITON_NUMEL:
        return _seeded_dropout_triton(x, p, seed)
    return _seeded_dropout_torch(x, p, seed)


def _new_seed() -> int:
    # CPU generator on purpose: no device sync, and Megatron's activation
    # checkpointing saves/restores the CPU RNG state, so a recompute draws the
    # same seed as the original forward.
    return int(torch.randint(0, 2**31 - 1, (1,), dtype=torch.int64).item())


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


# Static tile configs, chosen by a graph-timed sweep on MI355X (r = 16..64, T = 4k..8k, K = 4096 / 14336):
# the winners were the same across shapes, and Triton's autotuner picked worse configs in some cases
# (e.g. 85 us vs 56 us for wgrad) while adding first-call latency.  All use 4 warps / 2 stages.
_FWD_BM, _FWD_BK = 16, 256  # T/16 programs; x is read exactly once
_WG_BT, _WG_BK = 64, 64  # + 8..16 T-splits, see dropout_wgrad_a
_DG_BM, _DG_BK = 64, 128
# rank 129..256 (rp = 256): the default tiles need ~264 KB of LDS (> 160 KB on MI355X -> OutOfResources), so use
# narrower K tiles.  (FWD_BM, FWD_BK, WG_BT, WG_BK, DG_BM, DG_BK)
_TILES_RP256 = (32, 128, 32, 64, 64, 64)  # graph-timed sweep on MI355X (r3/unit/v2_first/tile_sweep.json)


def _tiles(rp: int):
    if rp >= 256:
        return _TILES_RP256
    return (_FWD_BM, _FWD_BK, _WG_BT, _WG_BK, _DG_BM, _DG_BK)


_RP_OK = {}


def _triton_rank_ok(r: int, dtype, device) -> bool:
    """One-time per (rank bucket, dtype) probe: launch the three dropout kernels on a tiny problem.  A kernel that
    does not fit the device (OutOfResources, ...) disables the Triton dropout path for that rank bucket and the
    call takes the torch path (with a one-time warning) instead of crashing the training job."""
    rp = max(16, _next_pow2(r))
    key = (rp, dtype)
    ok = _RP_OK.get(key)
    if ok is not None:
        return ok
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return True  # cannot probe inside a graph capture; assume the config validated in warm-up
    try:
        t, k = 64, 256
        x = torch.zeros(t, k, device=device, dtype=dtype)
        a = torch.zeros(r, k, device=device, dtype=dtype)
        ds = torch.zeros(t, r, device=device, dtype=dtype)
        seed = torch.zeros(1, dtype=torch.int32, device=device)
        dropout_down_proj(x, a, 0.1, seed, _probe=True)
        dropout_wgrad_a(x, ds, r, 0.1, seed, _probe=True)
        dropout_dgrad_x(ds, a, 0.1, seed, _probe=True)
        torch.cuda.synchronize()
        ok = True
    except Exception as e:  # noqa: BLE001 - OutOfResources / compile errors: fall back instead of crashing
        ok = False
        _warn_once(f"rank_probe_{rp}", f"[fused_lora] Triton dropout kernels unavailable for rank bucket {rp} ({type(e).__name__}: "
                   f"{str(e)[:120]}); falling back to the torch dropout path for this rank (dropout(x) is then materialised "
                   "per adapter, so the memory saving of the fused path is reduced).")
    _RP_OK[key] = ok
    return ok


def can_use_dropout_gemm(x2: torch.Tensor, a: torch.Tensor) -> bool:
    """The Triton skinny-GEMM kernels serve 16-bit activations on GPU with a small rank."""
    return (
        USE_FUSED_DROPOUT_GEMM
        and HAVE_TRITON
        and x2.is_cuda
        and x2.dtype in (torch.bfloat16, torch.float16)
        and x2.is_contiguous()
        and a.is_contiguous()
        and x2.numel() <= _MAX_TRITON_NUMEL
        and a.shape[0] <= _MAX_TRITON_RANK  # [v2] rank 129..256 served by narrower tiles (see _TILES_RP256)
        and _triton_rank_ok(a.shape[0], x2.dtype, x2.device)
    )


def dropout_down_proj(x2: torch.Tensor, a: torch.Tensor, p: float, seed: int, _probe: bool = False) -> torch.Tensor:
    """``dropout(x2, p, seed) @ a^T`` -> ``[T, r]`` without materialising the dropped-out x."""
    t, k = x2.shape
    r = a.shape[0]
    _, thresh, inv_keep = _dropout_params(p, 0) if p > 0.0 else (0, 0, 1.0)
    seed_t = _as_seed_tensor(seed, x2.device)
    s = torch.empty(t, r, device=x2.device, dtype=x2.dtype)
    rp = max(16, _next_pow2(r))
    fbm, fbk = _tiles(rp)[:2]
    _dropout_down_kernel[(triton.cdiv(t, fbm),)](
        x2, a, s, t, k, r, seed_t, thresh, inv_keep,
        BM=fbm, BK=fbk, RP=rp, DROP=p > 0.0, num_warps=4, num_stages=2,
    )  # fmt: skip
    return s


def dropout_wgrad_a(x2: torch.Tensor, ds: torch.Tensor, r: int, p: float, seed: int, _probe: bool = False) -> torch.Tensor:
    """``ds^T @ dropout(x2, p, seed)`` -> ``[r, k]`` (reduction over T, split for occupancy)."""
    t, k = x2.shape
    _, thresh, inv_keep = _dropout_params(p, 0) if p > 0.0 else (0, 0, 1.0)
    seed_t = _as_seed_tensor(seed, x2.device)
    rp = max(16, _next_pow2(r))
    _, _, wbt, wbk, _, _ = _tiles(rp)
    # Aim for ~1k programs on a 256-CU part: (k / 64) * splits.  Power-of-two split counts, <= 16.
    splits = min(16, _next_pow2(max(1, triton.cdiv(1024, triton.cdiv(k, 64)))), max(1, t // 256))
    splits = 1 << (splits.bit_length() - 1)
    t_per_split = triton.cdiv(triton.cdiv(t, splits), 64) * 64
    splits = triton.cdiv(t, t_per_split)
    part = torch.empty(splits, r, k, device=x2.device, dtype=torch.float32)
    _dropout_wgrad_a_kernel[(triton.cdiv(k, wbk), splits)](
        x2, ds, part, t, k, r, seed_t, thresh, inv_keep, t_per_split,
        BT=wbt, BK=wbk, RP=rp, DROP=p > 0.0, num_warps=4, num_stages=2,
    )  # fmt: skip
    out = torch.empty(r, k, device=x2.device, dtype=x2.dtype)
    n = r * k
    _sum_splits_kernel[(triton.cdiv(n, 1024),)](part, out, n, splits, BLOCK=1024)
    return out


def dropout_dgrad_x(ds: torch.Tensor, a: torch.Tensor, p: float, seed: int, _probe: bool = False) -> torch.Tensor:
    """``dropout_mask * (ds @ a)`` -> ``[T, k]``: the dropout backward folded into the GEMM epilogue."""
    t = ds.shape[0]
    r, k = a.shape
    _, thresh, inv_keep = _dropout_params(p, 0) if p > 0.0 else (0, 0, 1.0)
    seed_t = _as_seed_tensor(seed, ds.device)
    rp = max(16, _next_pow2(r))
    _, _, _, _, gbm, gbk = _tiles(rp)
    dx = torch.empty(t, k, device=ds.device, dtype=ds.dtype)
    _dropout_dgrad_x_kernel[(triton.cdiv(t, gbm), triton.cdiv(k, gbk))](
        ds, a, dx, t, k, r, seed_t, thresh, inv_keep,
        BM=gbm, BK=gbk, RP=rp, DROP=p > 0.0, num_warps=4, num_stages=2,
    )  # fmt: skip
    return dx


# --------------------------------------------------------------------------- #
# Autograd function                                                           #
# --------------------------------------------------------------------------- #


class FusedLoRAFunction(torch.autograd.Function):
    """``y += scale * dropout(x) @ A^T @ B^T`` in place, with a graph-split backward.

    Args:
        x: adapter input ``[..., k]`` (the linear's input / layernorm output).
        y: base linear output ``[..., n]``, contiguous; **modified in place**
           and returned.
        a: LoRA A ``[r, k]``.
        b: LoRA B ``[n, r]``.
        scale: ``alpha / r``.
        p: dropout probability applied to ``x`` (0 disables).
        seed: dropout seed (ignored when ``p == 0``).
    """

    @staticmethod
    def forward(ctx, x, y, a, b, scale, p, seed):
        k = x.shape[-1]
        n = y.shape[-1]
        x2 = x.reshape(-1, k)

        # Dropout folded into the skinny GEMMs: nothing of size [T, k] is created or saved for it.
        fused_drop = p > 0.0 and can_use_dropout_gemm(x2, a)
        if fused_drop:
            s = dropout_down_proj(x2, a, p, seed)  # [T, r]
            saved_x = x2
        else:
            if p > 0.0:
                _warn_once("torch_dropout", "[fused_lora] dropout(x) is materialised on the torch path (rank>256, non-16-bit dtype, "
                           "non-contiguous input, tensor > int32 elements, Triton kernel unavailable, or "
                           "PRIMUS_FUSED_LORA_DROPOUT_GEMM=0): the fused path still avoids the stock mask/scale/add passes, "
                           "but the activation-memory saving of the Triton dropout path is reduced.")
            x_hat = seeded_dropout(x2, p, seed) if p > 0.0 else x2
            s = torch.mm(x_hat, a.t())  # [T, r]
            # Unfused dropout: keep x_hat (what the stock path also keeps for A's wgrad) instead of
            # x, so backward needs one dropout pass (dX), not two.
            saved_x = x_hat

        # Autograd forbids in-place writes into a view that was created under no_grad (the
        # base linear output is such a view on the v26.9 image).  For those, write the sum to
        # a fresh tensor: same GEMM traffic, one extra [T, n] buffer.  Otherwise accumulate in
        # place as before (beta=1 GEMM epilogue).
        y_is_view = y._base is not None
        if y_is_view:
            out = torch.addmm(y.reshape(-1, n), s, b.t(), alpha=scale).view(y.shape)
        else:
            y.view(-1, n).addmm_(s, b.t(), alpha=scale)
            out = y

        # [v2] a device-tensor seed is saved through save_for_backward (not kept as a bare attribute): it then takes
        # part in autograd's version checking / saved-tensor hooks (activation offload) like every other saved tensor.
        ctx.seed_is_tensor = isinstance(seed, torch.Tensor)
        if ctx.seed_is_tensor:
            ctx.save_for_backward(saved_x, a, b, s, seed)
        else:
            ctx.save_for_backward(saved_x, a, b, s)
            ctx.seed = seed
        ctx.scale = scale
        ctx.p = p
        ctx.fused_drop = fused_drop
        ctx.x_shape = x.shape
        if not y_is_view:
            ctx.mark_dirty(y)
        return out

    @staticmethod
    def backward(ctx, dy):
        if ctx.seed_is_tensor:
            saved_x, a, b, s, seed = ctx.saved_tensors
        else:
            saved_x, a, b, s = ctx.saved_tensors
            seed = ctx.seed
        scale, p = ctx.scale, ctx.p
        need_x, need_y, need_a, need_b = ctx.needs_input_grad[:4]

        dx = da = db = None
        dy2 = dy.reshape(-1, b.shape[0])

        # dB = scale * dY^T S           [n, r]
        if need_b:
            db = torch.mm(dy2.t(), _scaled(s, scale))

        if need_x or need_a:
            # dS = scale * dY B           [T, r]
            ds = _scaled(torch.mm(dy2, b), scale)
            if ctx.fused_drop:
                if need_a:
                    da = dropout_wgrad_a(saved_x, ds, a.shape[0], p, seed)  # [r, k]
                if need_x:
                    dx = dropout_dgrad_x(ds, a, p, seed).view(ctx.x_shape)
            else:
                if need_a:
                    da = torch.mm(ds.t(), saved_x)  # [r, k]
                if need_x:
                    dx_hat = torch.mm(ds, a)  # [T, k]
                    dx = seeded_dropout(dx_hat, p, seed) if p > 0.0 else dx_hat
                    dx = dx.view(ctx.x_shape)

        # Y0 enters with coefficient 1: its gradient is dY unchanged.
        return dx, (dy if need_y else None), da, db, None, None, None


# --------------------------------------------------------------------------- #
# Module-level helpers (duck-typed on ParallelLinearAdapter)                  #
# --------------------------------------------------------------------------- #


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
    return None


def can_use_fused_lora(adapter: nn.Module, *, is_expert: bool, tp_size: int) -> bool:
    """Static (transform-time) eligibility of an adapter for the fused path."""
    return fused_lora_static_reason(adapter, is_expert=is_expert, tp_size=tp_size) is None


def _dropout_p(adapter: nn.Module) -> float:
    drop = getattr(adapter, "dropout", None)
    if isinstance(drop, nn.Dropout) and adapter.training:
        return float(drop.p)
    return 0.0


def fused_lora_unsupported_reason(adapter: nn.Module, x: torch.Tensor, y: torch.Tensor) -> Optional[str]:
    """Per-call guard; a string is the reason to use the stock adapter path, ``None`` means "fused path"."""
    a = adapter.linear_in.weight
    b = adapter.linear_out.weight
    p = _dropout_p(adapter)
    if p > 0.0 and getattr(adapter, "dropout_position", "pre") != "pre":
        return "dropout_position=post"
    if p >= 1.0:
        return "p>=1"  # the 24-bit threshold cannot express p=1 (would keep ~1/2^24 of the elements, scaled by 2^24)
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
    """Which fused sub-path a supported call takes: ``p0`` (no dropout), ``triton_dropout`` (dropout folded into Triton
    skinny GEMMs, no [T,k] activation saved) or ``torch_dropout`` (dropout(x) materialised; reduced memory saving)."""
    if _dropout_p(adapter) <= 0.0:
        return "p0"
    x2 = x.reshape(-1, x.shape[-1])
    return "triton_dropout" if can_use_dropout_gemm(x2, adapter.linear_in.weight) else "torch_dropout"


class FusedLoRAStats:
    """Runtime accounting of which adapters really took the fused path (the startup ``[LoRA-AUDIT]`` lines are static).

    ``register`` is called for every :class:`FusedLoRALinear` at transform time; ``note`` on every forward.  When every
    registered adapter has run once the first-forward breakdown is logged (once)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.registered = {}
        self.static_fallbacks = Counter()
        self.first = {}
        self.calls = Counter()
        self.reported = False

    def register(self, key, name: str = ""):
        self.registered[key] = name

    def register_static_fallback(self, reason: str):
        self.static_fallbacks[reason] += 1

    def note(self, key, kind: str):
        self.calls[kind] += 1
        if key not in self.first:
            self.first[key] = kind
            if not self.reported and len(self.first) >= len(self.registered):
                self.report()

    def summary(self) -> dict:
        return {"registered_fused_wrappers": len(self.registered), "first_forward_paths": dict(Counter(self.first.values())),
                "static_fallbacks": dict(self.static_fallbacks), "calls_by_path": dict(self.calls)}

    def report(self):
        self.reported = True
        d = self.summary()
        msg = (f"[LoRA-AUDIT] runtime summary (first forward of every fused-eligible adapter): wrappers={d['registered_fused_wrappers']} "
               f"paths={d['first_forward_paths']} static_fallbacks(not wrapped as Fused)={d['static_fallbacks']}")
        logging.info(msg)


FUSED_LORA_STATS = FusedLoRAStats()


@atexit.register
def _report_stats_at_exit():  # pragma: no cover
    if (FUSED_LORA_STATS.first or FUSED_LORA_STATS.static_fallbacks) and not FUSED_LORA_STATS.reported:
        FUSED_LORA_STATS.report()


def fused_lora_apply(adapter: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Return ``y + adapter(x)``, computed by :class:`FusedLoRAFunction` (``y`` is modified in place)."""
    p = _dropout_p(adapter)
    scale = adapter.alpha / adapter.dim
    seed = _new_seed_tensor(x.device) if p > 0.0 else 0  # [opt] device-side seed: CUDA/HIP-graph safe
    return FusedLoRAFunction.apply(x, y, adapter.linear_in.weight, adapter.linear_out.weight, scale, p, seed)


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
