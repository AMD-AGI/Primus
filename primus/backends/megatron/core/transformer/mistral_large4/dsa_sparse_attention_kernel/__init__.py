###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Top-k sparse attention for Mistral Large 4 on MI355X (gfx950), forward and backward: the attention restricted to
each query's top-k keys, computed from the index tensor itself, in place of the eager path (the ``[b, s, s]`` bool
keep mask, then SDPA with it).

* ``index_form(topk, s)``: the indexer's top-k ``[b, s, 2048]`` as the kernel takes it: int32, keys past a query's
  position set to ``-1`` (the rows with fewer than 2048 causal keys name such keys, which the keep mask drops).
* ``index_form_wanted(topk, s, heads, softmax_scale, dropout_p, bf16)``: whether a layer should keep that form instead
  of building the bool mask: the kernels can run on its device and the call will be inside their limits (logged once
  when it declines).
* ``dsa_sparse_attention(query, key, value, idx, softmax_scale, dropout_p)``: ``query``, ``key``, ``value``
  ``[s, b, H, 128]`` bf16, ``idx`` the index form ``[b, s, 2048]``; returns ``[s, b, H * 128]`` as
  ``sparse_topk_attention`` does, with its backward, or ``None`` outside the kernels' limits; the caller then runs the
  eager path on the mask.
* Limits: gfx950; bf16; micro-batch 1, 2 or 4; 8, 16 or 32 attention heads of 128 per rank (64 heads at
  tensor-parallel size 8, 4 or 2); the scale ``128^-0.5``; no attention dropout; a sequence past 2048 (at most 2048
  tokens every causal key is selected and the model runs dense attention), a multiple of 256, at most 8192.
* The kernels take one batch element and 8 heads per call. Micro-batch 1 with 8 heads is one call on the inputs.
  Otherwise each slice (batch element ``i``, head group ``g``) runs through the same batch-1 8-head kernels in turn:
  ``query``, ``key``, ``value`` ``[:, i:i+1, 8g:8g+8]``, the output and its gradient ``[:, i:i+1, 1024g:1024g+1024]``
  and ``idx[i:i+1]`` (shared by the element's head groups; attention is independent per head). The slices of
  ``[s, b, H, d]`` tensors are strided, so each is copied to a contiguous tensor (the kernels take contiguous inputs)
  and its results copied into the whole call's. Each slice's output and gradients are bitwise those of a batch-1
  8-head call on it. Between forward and backward the call keeps each slice's kernel state (2.1 MiB at 4096) and the
  whole call's inputs and output, no copies; one slice's copies are alive at a time.

Accuracy: the output and the three gradients carry the eager bf16 path's error against an fp32 reference (each
tensor's max absolute error over the reference's largest magnitude): on random inputs at most twice the eager path's
on the same call; in a training run of the model, the same distribution as the eager path's, with a small share of
calls above twice the eager path's own (unusually small) error. The first call for a length and device loads the code
objects; the caches doing so are not locked, so the first calls should not race across threads. Under CUDA-graph
capture the eager path runs.

The kernels are four code objects built with FlyDSL from the sources beside this file (``BUILD.md``); ``kernel.py``
loads them through the HIP runtime torch has loaded and launches them on the current stream.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

from primus.backends.megatron.core.transformer.mistral_large4.dsa_indexer_kernel import (
    _capturing,
)
from primus.backends.megatron.core.transformer.mistral_large4.dsa_indexer_kernel import (
    dsa_indexer_kernel_available as _available,
)
from primus.backends.megatron.core.transformer.mistral_large4.dsa_sparse_attention_kernel.kernel import (
    KernelError,
)

__all__ = ["index_form", "index_form_wanted", "dsa_sparse_attention", "in_regime"]

TOPK, HEADS, HEAD_DIM = 2048, 8, 128  # HEADS: per kernel call
# the micro-batch sizes and heads per rank (tensor-parallel size 8, 4, 2) the slice loop takes: the sizes it is
# checked at on MI355X (the test file's gfx950 tests); others run the eager path
BATCHES = (1, 2, 4)
HEADS_PER_RANK = (8, 16, 32)
MAX_SEQ, SEQ_STEP = 8192, 256
SCALE = HEAD_DIM**-0.5
SCALE_RTOL = 1e-6

log = logging.getLogger(__name__)

_ARMS = {}
_FAILED = set()  # devices whose kernels could not be loaded or launched: the eager path from then on
_NOTED = set()


def _length_ok(s: int) -> bool:
    return TOPK < s <= MAX_SEQ and s % SEQ_STEP == 0


def _call_ok(softmax_scale: float, dropout_p: float) -> bool:
    return abs(float(softmax_scale) - SCALE) <= SCALE_RTOL * SCALE and float(dropout_p) == 0.0


def index_form(topk: torch.Tensor, s: int) -> torch.Tensor:
    """``topk`` ``[b, s, k]`` with keys past each query's position set to ``-1``, int32, contiguous."""
    i = torch.arange(s, device=topk.device)[:, None]
    return torch.where((topk >= 0) & (topk <= i), topk, -1).to(torch.int32).contiguous()


def _index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def index_form_wanted(
    topk: torch.Tensor, s: int, heads: int, softmax_scale: float, dropout_p: float, bf16: bool
) -> bool:
    """Whether to keep the index form for the attention: the kernels can run on ``topk``'s device and the layer's
    call will be inside their limits (length, batch, top-k, heads per rank, scale, dropout, bf16 activations), and no
    CUDA graph is being captured. A decline is logged once per reason."""
    if not _available(topk) or _index(topk.device) in _FAILED:
        return False
    why = [
        name
        for name, ok in (
            ("micro-batch or top-k", topk.dim() == 3 and topk.size(0) in BATCHES and topk.size(-1) == TOPK),
            ("sequence length", _length_ok(int(s))),
            (
                "heads per rank (the kernels take 8, 16 or 32: tensor-parallel size 8, 4 or 2)",
                int(heads) in HEADS_PER_RANK,
            ),
            ("softmax scale or attention dropout", _call_ok(softmax_scale, dropout_p)),
            ("activations not bf16", bool(bf16)),
        )
        if not ok
    ]
    if why:
        _note_once(
            ("declined", tuple(why)),
            "DSA sparse attention kernel: %s outside its limits: the eager path runs",
            ", ".join(why),
        )
        return False
    return not _capturing(topk)


def in_regime(query, key, value, idx, softmax_scale, dropout_p=0.0) -> bool:
    """The kernels' limits (module docstring); outside them the eager path runs."""
    if query.dim() != 4 or key.dim() != 4 or value.dim() != 4 or idx.dim() != 3:
        return False
    s, b, h = query.size(0), query.size(1), query.size(2)
    return (
        b in BATCHES
        and h in HEADS_PER_RANK
        and _length_ok(s)
        and query.size(3) == HEAD_DIM
        and tuple(key.shape) == (s, b, h, HEAD_DIM)
        and tuple(value.shape) == (s, b, h, HEAD_DIM)
        and tuple(idx.shape) == (b, s, TOPK)
        and idx.dtype == torch.int32
        and all(t.dtype == torch.bfloat16 for t in (query, key, value))
        and all(t.device == query.device for t in (key, value, idx))
        and _call_ok(softmax_scale, dropout_p)
        and _available(query)
    )


class _ContiguousGrad(torch.autograd.Function):
    """Identity whose backward hands the kernel's backward a contiguous output gradient (it refuses any other)."""

    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return g.contiguous()


def _col(x, i, g, w):
    """Slice (element ``i``, head group ``g``) of an ``[s, b, W, ...]`` tensor, ``x[:, i:i+1, g*w:(g+1)*w]``, as a
    contiguous tensor (a copy: the slice is strided)."""
    return x[:, i : i + 1, g * w : (g + 1) * w].contiguous()


class _Slices(torch.autograd.Function):
    """``b x H/8`` calls of the 8-head batch-1 kernels ``f`` (``f.fwd``, ``f.bwd``) as one differentiable function of
    the ``[s, b, H, 128]`` tensors (module docstring). Returns ``(o, lse)``, ``lse`` ``[b, H, s]`` not
    differentiable. Every slice's kernel state is saved with the inputs and the output, so saved-tensor hooks see
    all of it."""

    @staticmethod
    def forward(ctx, f, query, key, value, idx):
        s, b, h = query.size(0), query.size(1), query.size(2)
        w = HEADS * HEAD_DIM
        o = torch.empty((s, b, h * HEAD_DIM), dtype=query.dtype, device=query.device)
        lse = torch.empty((b, h, s), dtype=torch.float32, device=query.device)
        kept = []
        for i in range(b):
            for g in range(h // HEADS):
                oi, lsei, mask, nl2 = f.fwd(
                    _col(query, i, g, HEADS), _col(key, i, g, HEADS), _col(value, i, g, HEADS), idx[i : i + 1]
                )
                o[:, i : i + 1, g * w : (g + 1) * w].copy_(oi)
                lse[i : i + 1, g * HEADS : (g + 1) * HEADS].copy_(lsei)
                kept += [mask, nl2]
                del oi, lsei
        ctx.f = f
        ctx.save_for_backward(query, key, value, o, *kept)
        ctx.mark_non_differentiable(lse)
        ctx.set_materialize_grads(False)  # no zero tensor for lse's gradient
        return o, lse

    @staticmethod
    def backward(ctx, g_o, g_lse):
        if g_o is None:
            return None, None, None, None, None
        query, key, value, o, *kept = ctx.saved_tensors
        s, b, h = query.size(0), query.size(1), query.size(2)
        w = HEADS * HEAD_DIM
        dq, dk, dv = (torch.empty(t.shape, dtype=t.dtype, device=t.device) for t in (query, key, value))
        n = 0
        for i in range(b):
            for g in range(h // HEADS):
                dqi, dki, dvi = ctx.f.bwd(
                    _col(g_o, i, g, w),
                    _col(query, i, g, HEADS),
                    _col(key, i, g, HEADS),
                    _col(value, i, g, HEADS),
                    _col(o, i, g, w),
                    kept[2 * n],
                    kept[2 * n + 1],
                )
                for d, di in ((dq, dqi), (dk, dki), (dv, dvi)):
                    d[:, i : i + 1, g * HEADS : (g + 1) * HEADS].copy_(di)
                del dqi, dki, dvi
                n += 1
        need = ctx.needs_input_grad
        return None, dq if need[1] else None, dk if need[2] else None, dv if need[3] else None, None


def _arm(s: int, device: torch.device):
    key = (int(s), _index(device))
    if key not in _ARMS:
        from primus.backends.megatron.core.transformer.mistral_large4.dsa_sparse_attention_kernel import (
            kernel,
        )

        f = kernel.build(int(s), 1, HEADS, device)
        f.on_failure = lambda index=key[1]: _FAILED.add(
            index
        )  # a failed backward launch turns the device off too
        _ARMS[key] = f
    return _ARMS[key]


def _note_once(key, msg, *args):
    if key not in _NOTED:
        _NOTED.add(key)
        log.info(msg, *args)


def dsa_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    idx: torch.Tensor,
    softmax_scale: float,
    dropout_p: float = 0.0,
) -> Optional[torch.Tensor]:
    """The attention ``[s, b, H * 128]`` from the index form, differentiable, or ``None`` and the eager path runs:
    outside the kernels' limits (logged once per shape), under CUDA-graph capture, or once the kernels failed to load
    or launch on this device (logged; the device then stays on the eager path). Any other error propagates, an
    out-of-memory error included: the eager path builds the [b, s, s] keep mask and the full scores, so it needs more
    memory than the kernels and is no fallback for one."""
    if not in_regime(query, key, value, idx, softmax_scale, dropout_p):
        _note_once(
            ("outside", tuple(query.shape), query.dtype, float(dropout_p)),
            "DSA sparse attention kernel: q %s %s, dropout %s is outside its limits: the eager path runs",
            tuple(query.shape),
            query.dtype,
            dropout_p,
        )
        return None
    index = _index(query.device)
    if index in _FAILED or _capturing(query):
        return None
    try:
        f = _arm(query.size(0), query.device)
    except (OSError, ValueError, KernelError) as e:  # the loader's own: no code object, a refusal
        # any other error while building (a fault of an earlier kernel surfacing there) is not the kernels' to hide
        _FAILED.add(index)
        log.warning(
            "DSA sparse attention kernel not loaded on %s (%s): the eager path runs from now on",
            query.device,
            e,
        )
        return None
    try:
        if query.size(1) == 1 and query.size(2) == HEADS:  # one call on the inputs
            o, _lse = f(query.contiguous(), key.contiguous(), value.contiguous(), idx)
            o = _ContiguousGrad.apply(o.reshape(query.size(0), query.size(1), -1))
        else:  # one call per (batch element, head group)
            o, _lse = _Slices.apply(f, query, key, value, idx)
    except ValueError as e:  # the wrapper's check of this call's inputs: this call only
        _note_once(
            ("refused", str(e)), "DSA sparse attention kernel refused a call (%s): the eager path runs", e
        )
        return None
    # the runtime refused a launch: off for this device. Any other error (a fault of an earlier kernel surfacing
    # here, a failed copy) is not the kernels' to hide: it propagates.
    except KernelError as e:
        _FAILED.add(index)
        log.warning(
            "DSA sparse attention kernel failed on %s (%s): the eager path runs from now on", query.device, e
        )
        return None
    return o
