###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""DSA lightning indexer with top-k for Mistral Large 4 on MI355X (gfx950): the scores and the top-k selection as two
hand-written kernels, in place of Megatron's ``fused_qk_topk_naive`` (fp32 scores over every key, then ``torch.topk``).

* ``dsa_indexer_topk(q, k, weights, index_topk)``: ``q`` ``[s, b, 32, 128]`` bf16, ``k`` ``[s, b, 128]`` bf16,
  ``weights`` ``[s, b, 32]`` fp32 (the head weights with the score scale folded in), the causal mask applied by the
  kernel. Returns the top-k indices ``[b, s, index_topk]`` as ``fused_qk_topk_naive`` does (int64), or ``None`` when
  the call is outside the kernels' limits; the caller then runs ``fused_qk_topk_naive``.
* ``in_regime(q, k, weights, index_topk)``: the limits. gfx950; bf16 query and key and fp32 weights; micro-batch
  1, 2 or 4 (``BATCHES``); 32 index heads of 128; top-k 2048; a sequence past the top-k (at most ``index_topk``
  tokens, every causal key is selected and the model runs dense attention), a multiple of 256, at most 8192.

The kernels run one sequence per call. A micro-batch of 2 or 4 runs them on each batch element in turn (the element's
slice made contiguous, as the kernels read it) and writes each result into its row of the batch's int64 output;
batch 1 is one call on the inputs as given. Each element's result is bitwise that of a batch-1 call on it (checked on
MI355X), and the workspace does not grow with the batch. Other micro-batch sizes run the naive path (the reason is
logged once).

The scores are ``sum_h relu(q_h . k) * w_h`` in fp32, as the naive path's. The selection is the same set per row as
``torch.topk`` over those scores, except where two keys' scores are equal or within rounding of the row's 2048th
score: there either key is a correct top-k by the scores, and which one each path returns depends on the rounding of
its score computation. Rows with at most 2048 earlier keys select exactly the naive path's set.

Memory: one fp32 score buffer ``[1, S, S]`` per device for the longest length ``S`` run in the process (64 MiB at
4096, 256 MiB at 8192), shared by every layer and every batch element, in place of the naive path's per-call fp32
score matrix ``[b, S, S]``. Calls must not interleave across threads, as the model's forward runs them; calls on
several streams are ordered on the buffer. Under CUDA-graph capture the naive path runs (the shared buffer is not
graph-safe). An out-of-memory error while allocating the workspace is raised: the naive path's per-call score
matrix is larger, so it is no fallback.

The kernels' sources are ``k1v0.s`` (scores) and ``k1c2_select.s`` (selection), emitted by ``gen_k1v0.py`` and
``gen_k1c2_select.py``; ``BUILD.md`` assembles them into the shipped code objects and ``SHA256SUMS`` lists the
kernel files.
``kernel.py`` loads the code objects through the HIP runtime torch has loaded and launches them on the current stream.
"""

from __future__ import annotations

import functools
import logging
from typing import Optional

import torch

from primus.backends.megatron.core.transformer.mistral_large4.dsa_indexer_kernel import (
    kernel as _kernel,
)

__all__ = ["dsa_indexer_topk", "in_regime", "dsa_indexer_kernel_available"]

TOPK, HEADS, HEAD_DIM, MAX_SEQ = _kernel.TOPK, _kernel.HEADS, _kernel.HEAD_DIM, _kernel.MAX_SEQ
# The micro-batch sizes run on the kernels, one batch element per call: the sizes validated on MI355X (bitwise
# against batch-1 calls, and timed). Others run the naive path until they are measured.
BATCHES = (1, 2, 4)

log = logging.getLogger(__name__)


@functools.lru_cache(maxsize=None)
def _arch(index: int) -> str:
    """The architecture of GPU ``index`` without its feature flags (``"gfx950"``), once per device, or ``""`` when the
    probe fails: it never raises (as ``primus.core.utils.gpu_arch.gfx_arch`` for the current device)."""
    try:
        return str(getattr(torch.cuda.get_device_properties(index), "gcnArchName", "")).split(":")[0]
    except Exception:  # noqa: BLE001 - an arch probe must never abort a run: the naive path runs
        return ""


def dsa_indexer_kernel_available(x: torch.Tensor) -> bool:
    """Whether the kernels can run for ``x``: a GPU tensor, a ROCm build of torch, and ``x``'s own device a gfx950
    (not the process's current device: a process may hold layers on several devices)."""
    if not (x.is_cuda and getattr(torch.version, "hip", None)):
        return False
    index = x.device.index if x.device.index is not None else torch.cuda.current_device()
    return _arch(index) == "gfx950"


def _capturing(x: torch.Tensor) -> bool:
    """Whether ``x``'s device's current stream is capturing a CUDA graph (not the current device's)."""
    if not x.is_cuda:
        return torch.cuda.is_current_stream_capturing()
    with torch.cuda.device(x.device):
        return torch.cuda.is_current_stream_capturing()


def in_regime(q: torch.Tensor, k: torch.Tensor, weights: torch.Tensor, index_topk: int) -> bool:
    """The kernels' limits (module docstring): micro-batch 1, 2 or 4 (``BATCHES``) among them; outside them the naive
    path runs."""
    if q.dim() != 4 or k.dim() != 3 or weights.dim() != 3:
        return False
    s, b = q.size(0), q.size(1)
    return (
        isinstance(index_topk, int)
        and index_topk == TOPK
        and b in BATCHES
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
    if q.dim() == 4 and q.size(1) not in BATCHES:
        _note_once(
            ("batch", q.size(1), str(q.device)),
            "DSA indexer kernel: micro-batch %d (q %s %s, k %s, weights %s, top-k %s) on %s is outside its limits "
            "(micro-batch %s): fused_qk_topk_naive runs",
            q.size(1),
            tuple(q.shape),
            q.dtype,
            k.dtype,
            weights.dtype,
            index_topk,
            q.device,
            ", ".join(str(b) for b in BATCHES),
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


def dsa_indexer_topk(
    q: torch.Tensor, k: torch.Tensor, weights: torch.Tensor, index_topk: int
) -> Optional[torch.Tensor]:
    """The top-k indices ``[b, s, index_topk]`` (int64), or ``None``, and the naive path runs: outside the kernels'
    limits (logged once per shape; once per micro-batch size for a size outside ``BATCHES``), under CUDA-graph
    capture, or once the kernels failed to load or launch on this device (logged; the device then stays on the naive
    path). Any other error propagates, an out-of-memory error included: the naive path needs more memory than the
    kernels, so it is no fallback for one.

    Batch 1 is one call on the inputs as given. Micro-batch 2 or 4 is one call per batch element, in order on the
    current stream (the device's one workspace is reused, never shared by two calls at once), on the element's slice
    ``x[:, i : i + 1]`` made contiguous (the slice of a ``[s, b, ...]`` tensor is not, and the kernels' wrapper
    refuses non-contiguous inputs); each element's result ``[1, s, index_topk]`` is copied into its row of the int64
    output, allocated once before the first call. Each element's selection is bitwise that of a batch-1 call on it.
    A failure in any element's call falls back for the whole call, by the same rule as at batch 1: a refused call for
    this call only, a launch the runtime refused for the device. Any other error propagates, an out-of-memory error
    included: it is not the kernels' to hide. Slots past a row's causal keys hold -1 (the kernels write it), as
    the naive path's do.
    """
    if not in_regime(q, k, weights, index_topk):
        _note_outside(q, k, weights, index_topk)
        return None
    s = q.size(0)
    index = q.device.index if q.device.index is not None or not q.is_cuda else torch.cuda.current_device()
    if index in _FAILED or _capturing(q):
        return None
    try:
        f = _arm(s, q.device)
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
            if q.size(1) == 1:
                return f(_ready(q), _ready(k), _ready(weights)).long()
            # one batch element per call, in order, on the one workspace; each element's int32 result is copied
            # into its row of the int64 output and freed before the next call, so no more than one is held
            out = torch.empty((q.size(1), s, index_topk), dtype=torch.long, device=q.device)
            for i in range(q.size(1)):
                one = slice(i, i + 1)
                out[one].copy_(f(_ready(q[:, one]), _ready(k[:, one]), _ready(weights[:, one])))
            return out
    except ValueError as e:  # the wrapper's check of this call's inputs: this call only
        _note_once(("refused", str(e)), "DSA indexer kernel refused a call (%s): fused_qk_topk_naive runs", e)
        return None
    except _kernel.KernelError as e:  # the runtime refused a launch, or no workspace: off for this device
        # any other error (a fault of an earlier kernel surfacing here, a failed copy) is not the kernels' to hide
        _FAILED.add(index)
        _kernel.release(index)
        log.warning("DSA indexer kernel failed on %s (%s): fused_qk_topk_naive runs from now on", q.device, e)
        return None
