"""Primus-Turbo FP8 attention for FLUX (Triton, gfx1250), as opaque custom ops for torch.compile.

FLUX_ATTN_FP8=1 routes every eligible attention() call here: e4m3 Q/K/V/dO with per-tensor current
scaling, fp32 softmax and row sums, P x 2^8, per-row power-of-2 dS scales, bf16 O/dQ/dK/dV. The WMMA
floor-bias scheme is the Primus-Turbo FP8 attention selector (A4_SCHEME, default NUMBUG_SCHEME: plain,
Scheme 1 or Scheme 4). Under Scheme 4 every call draws a new seed word (fp8_attn_signs.CallSeed) from
the device seed that scheme2.set_iteration(step) renews, so the GEMMs must run Scheme 4 too.
"""

from __future__ import annotations

import functools
import math
import os
import warnings

import torch
from primus_turbo.triton.attention import flux_attn_fp8 as _fa
from primus_turbo.triton.attention.fp8_attn_signs import CallSeed

if os.environ.get("FLUX_ATTN_REGION", "0") == "1":
    raise ValueError("FLUX_ATTN_FP8=1 needs FLUX_ATTN_REGION=0 (the attention region bypasses attention())")
if _fa.SCH == 4:
    from primus_turbo.pytorch.ops import scheme2 as _scheme2

    if not _scheme2.TILE:
        raise ValueError("FP8 attention under Scheme 4 needs NUMBUG_SCHEME=s4 (per-step device seed)")

# cudagraph_unsafe: the Scheme 4 seed counter is host-created state a graph capture must not create.
_custom_op = functools.partial(torch.library.custom_op, tags=(torch._C.Tag.cudagraph_unsafe,))

_HEAD_DIM = 128
_SEEDS: dict[torch.device, CallSeed] = {}
_WARNED = set()


def _word(device):
    if _fa.SCH != 4:
        return None
    seed = _SEEDS.get(device)
    if seed is None:
        seed = _SEEDS[device] = CallSeed(0)
        seed.ensure(device)
    return seed.next(device, "FLUX FP8 attention")


@_custom_op("flux_fp8::attn_fwd", mutates_args=(), device_types="cuda")
def _attn_fwd(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    scale = 1.0 / math.sqrt(q.shape[-1])
    o, lse, (q8, k8, v8, sc, sds) = _fa.flux_attn_fp8_fwd(q, k, v, scale, word=_word(q.device))
    return o, lse, q8, k8, v8, sc, sds


@_attn_fwd.register_fake
def _(q, k, v):
    B, S, H, _ = q.shape
    f8 = [torch.empty(q.shape, dtype=_fa.FP8, device=q.device) for _ in range(3)]
    return (
        torch.empty(q.shape, dtype=q.dtype, device=q.device),
        q.new_empty((B, H, S), dtype=torch.float32),
        *f8,
        q.new_empty((4,), dtype=torch.float32),
        q.new_empty((1,), dtype=torch.int32),
    )


@_custom_op("flux_fp8::attn_bwd", mutates_args=(), device_types="cuda")
def _attn_bwd(
    dout: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    q8: torch.Tensor,
    k8: torch.Tensor,
    v8: torch.Tensor,
    sc: torch.Tensor,
    sds: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _fa.flux_attn_fp8_bwd(dout, out, lse, (q8, k8, v8, sc, sds), 1.0 / math.sqrt(q8.shape[-1]))


@_attn_bwd.register_fake
def _(dout, out, lse, q8, k8, v8, sc, sds):
    return tuple(torch.empty(out.shape, dtype=out.dtype, device=out.device) for _ in range(3))


def _setup_context(ctx, inputs, output):
    out, lse, q8, k8, v8, sc, sds = output
    ctx.mark_non_differentiable(lse, q8, k8, v8, sc, sds)
    ctx.save_for_backward(out, lse, q8, k8, v8, sc, sds)


def _backward(ctx, dout, *_):
    out, lse, q8, k8, v8, sc, sds = ctx.saved_tensors
    return _attn_bwd(dout.contiguous(), out, lse, q8, k8, v8, sc, sds)


_attn_fwd.register_autograd(_backward, setup_context=_setup_context)


def eligible(q, k, v, q_lens, k_lens, dropout_p, softmax_scale, q_scale, causal, window_size):
    ok = (
        _fa.supported(q, k, v)
        and q_lens is None
        and k_lens is None
        and dropout_p == 0.0
        and q_scale is None
        and not causal
        and tuple(window_size)[:2] == (-1, -1)
        and (softmax_scale is None or abs(softmax_scale - 1.0 / math.sqrt(_HEAD_DIM)) < 1e-6)
    )
    if not ok:
        key = (tuple(q.shape), q.dtype, bool(causal))
        if key not in _WARNED:
            _WARNED.add(key)
            msg = f"FLUX_ATTN_FP8=1: attention {key} is not eligible; it runs on attention_backend"
            warnings.warn(msg, stacklevel=3)
    return ok


def fp8_flux_attention(q, k, v):
    return _attn_fwd(q.contiguous(), k.contiguous(), v.contiguous())[0]
