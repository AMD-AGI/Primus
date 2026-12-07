###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""DSA lightning indexer with top-k for Mistral Large 4 on MI355X (gfx950): the scores and the top-k selection as two
hand-written kernels, in place of Megatron's ``fused_qk_topk_naive`` (fp32 scores over every key, then ``torch.topk``).

* ``dsa_indexer_topk(q, k, weights, index_topk)``: ``q`` ``[s, 1, 32, 128]`` bf16, ``k`` ``[s, 1, 128]`` bf16,
  ``weights`` ``[s, 1, 32]`` fp32 (the head weights with the score scale folded in), the causal mask applied by the
  kernel. Returns the top-k indices ``[1, s, index_topk]`` as ``fused_qk_topk_naive`` does (int64), or ``None`` when
  the call is outside the kernels' limits; the caller then runs ``fused_qk_topk_naive``.
* ``in_regime(q, k, weights, index_topk)``: the limits. gfx950; bf16 query and key and fp32 weights; batch 1; 32
  index heads of 128; top-k 2048; a sequence past the top-k (at most ``index_topk`` tokens, every causal key is
  selected and the model runs dense attention), a multiple of 256, at most 8192.

The scores are ``sum_h relu(q_h . k) * w_h`` in fp32, as the naive path's. The selection is the same set per row as
``torch.topk`` over those scores, except where two keys' scores are equal or within rounding of the row's 2048th
score: there either key is a correct top-k by the scores, and which one each path returns depends on the rounding of
its score computation. Rows with at most 2048 earlier keys select exactly the naive path's set.

Memory: one fp32 score buffer ``[1, S, S]`` per device for the longest length ``S`` run in the process (64 MiB at
4096, 256 MiB at 8192), shared by every layer, in place of the naive path's per-call fp32 score matrix. Calls must not
interleave across threads, as the model's forward runs them; calls on several streams are ordered on the buffer. Under
CUDA-graph capture the naive path runs (the shared buffer is not graph-safe). A length whose workspace does not fit
runs the naive path; the lengths built before keep their kernels.

The kernels' sources are ``k1v0.s`` (scores) and ``k1c2_select.s`` (selection), emitted by ``gen_k1v0.py`` and
``gen_k1c2_select.py``; ``BUILD.md`` assembles them into the shipped code objects and ``SHA256SUMS`` lists the
kernel files.
``kernel.py`` loads the code objects through the HIP runtime torch has loaded and launches them on the current stream.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

from primus.backends.megatron.core.transformer.mistral_large4.dsa_indexer_kernel import (
    kernel as _kernel,
)
from primus.core.utils.gpu_arch import is_gfx950

__all__ = ["dsa_indexer_topk", "in_regime", "dsa_indexer_kernel_available"]

TOPK, HEADS, HEAD_DIM, MAX_SEQ = _kernel.TOPK, _kernel.HEADS, _kernel.HEAD_DIM, _kernel.MAX_SEQ

log = logging.getLogger(__name__)


def dsa_indexer_kernel_available(x: torch.Tensor) -> bool:
    """Whether the kernels can run for ``x``: a GPU tensor, a ROCm build of torch, a gfx950 device (the process's
    current device's architecture, as the model's processes each drive one GPU of one kind)."""
    return bool(x.is_cuda and getattr(torch.version, "hip", None) and is_gfx950())


def in_regime(q: torch.Tensor, k: torch.Tensor, weights: torch.Tensor, index_topk: int) -> bool:
    """The kernels' limits (module docstring); outside them the naive path runs."""
    if q.dim() != 4 or k.dim() != 3 or weights.dim() != 3:
        return False
    s, b = q.size(0), q.size(1)
    return (
        isinstance(index_topk, int)
        and index_topk == TOPK
        and b == 1
        and TOPK < s <= MAX_SEQ
        and s % _kernel.SEQ_STEP == 0
        and tuple(q.shape[2:]) == (HEADS, HEAD_DIM)
        and tuple(k.shape) == (s, b, HEAD_DIM)
        and tuple(weights.shape) == (s, b, HEADS)
        and q.dtype == torch.bfloat16
        and k.dtype == torch.bfloat16
        and weights.dtype == torch.float32
        and k.device == q.device
        and weights.device == q.device
        and dsa_indexer_kernel_available(q)
    )


_ARMS = {}
_FAILED = set()  # devices whose kernels could not be loaded or launched: the naive path from then on
_NO_ROOM = set()  # (length, device) whose workspace did not fit: the naive path at that length
_NOTED = set()


def _arm(s: int, device: torch.device):
    key = (int(s), device.index)
    if key not in _ARMS:
        _ARMS[key] = _kernel.build(int(s), 1, device)
    return _ARMS[key]


def _note_once(key, msg, *args):
    if key not in _NOTED:
        _NOTED.add(key)
        log.info(msg, *args)


def _note_outside(q, k, weights, index_topk):
    """Once per device or shape: the switch is on but the kernels do not run for this call."""
    if not dsa_indexer_kernel_available(q):
        _note_once(
            ("device", str(q.device)),
            "DSA indexer kernel: not available on %s (gfx950 with ROCm only): " "fused_qk_topk_naive runs",
            q.device,
        )
        return
    _note_once(
        (tuple(q.shape), q.dtype, k.dtype, weights.dtype, index_topk, str(q.device)),
        "DSA indexer kernel: q %s %s, k %s, weights %s, top-k %s on %s is outside its limits: "
        "fused_qk_topk_naive runs",
        tuple(q.shape),
        q.dtype,
        k.dtype,
        weights.dtype,
        index_topk,
        q.device,
    )


def _ready(t):
    """``t`` as the kernels read it: contiguous and at a 16-byte aligned address. A contiguous view at an offset into
    a larger buffer (``.contiguous()`` returns it as it is) is copied into storage of its own."""
    t = t.contiguous()
    return t if t.data_ptr() % _kernel.ALIGN == 0 else t.clone()


def _pad(topk):
    """-1 in the slots past each row's causal keys, as ``fused_qk_topk_naive`` gives them: a row with fewer than
    ``index_topk`` earlier keys fills its other slots with keys past the query in the kernels' output."""
    rows = torch.arange(topk.size(1), device=topk.device).view(1, -1, 1)
    return topk.masked_fill_(topk > rows, -1)


def dsa_indexer_topk(
    q: torch.Tensor, k: torch.Tensor, weights: torch.Tensor, index_topk: int
) -> Optional[torch.Tensor]:
    """The top-k indices ``[1, s, index_topk]`` (int64), or ``None``, and the naive path runs: outside the kernels'
    limits (logged once per shape), under CUDA-graph capture, at a length whose workspace did not fit (logged once),
    or once the kernels failed to load or launch on this device (logged; the device then stays on the naive path).
    Any other error at a call propagates: it is not the kernels' to hide. Slots past a row's causal keys hold -1, as
    the naive path's do.
    """
    if not in_regime(q, k, weights, index_topk):
        _note_outside(q, k, weights, index_topk)
        return None
    s = q.size(0)
    index = q.device.index if q.device.index is not None or not q.is_cuda else torch.cuda.current_device()
    if index in _FAILED or (s, index) in _NO_ROOM or torch.cuda.is_current_stream_capturing():
        return None
    try:
        f = _arm(s, q.device)
    except torch.cuda.OutOfMemoryError:
        _NO_ROOM.add((s, index))
        if not _kernel.holds(index):  # not even the shorter buffer came back: the other lengths rebuild
            for key in [key for key in _ARMS if key[1] == index]:
                del _ARMS[key]
        log.warning(
            "DSA indexer kernel: no room for its workspace at length %d on %s: fused_qk_topk_naive runs "
            "at that length",
            s,
            q.device,
        )
        return None
    except (OSError, ValueError, _kernel.KernelError) as e:  # the loader's own: no code object, a refusal
        # any other error while building (a fault of an earlier kernel surfacing at the workspace's allocation) is
        # not the kernels' to hide
        _FAILED.add(index)
        log.warning(
            "DSA indexer kernel not loaded on %s (%s): fused_qk_topk_naive runs from now on", q.device, e
        )
        return None
    try:
        with torch.no_grad():
            return _pad(f(_ready(q), _ready(k), _ready(weights)).long())
    except torch.cuda.OutOfMemoryError:
        return None  # a per-call allocation (the output, a copy): this call only
    except ValueError as e:  # the wrapper's check of this call's inputs: this call only
        _note_once(("refused", str(e)), "DSA indexer kernel refused a call (%s): fused_qk_topk_naive runs", e)
        return None
    except _kernel.KernelError as e:  # the runtime refused a launch, or no workspace: off for this device
        # any other error (a fault of an earlier kernel surfacing here, a failed copy) is not the kernels' to hide
        _FAILED.add(index)
        _kernel.release(index)
        log.warning("DSA indexer kernel failed on %s (%s): fused_qk_topk_naive runs from now on", q.device, e)
        return None
