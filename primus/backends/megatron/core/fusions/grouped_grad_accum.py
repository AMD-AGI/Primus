###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``main_grad += g_1; main_grad += g_2; ...`` for BF16 gradients as one pass, bit for bit.

Megatron DDP's backward hook runs ``param.main_grad.add_(param.grad)`` once per parameter and
micro-batch: with a BF16 gradient buffer, 2 B + 2 B read and 2 B written per element, each time.
``accumulate_`` adds up to ``MAX_GRADS`` held gradients in one Triton launch,
``main = bf16(...bf16(bf16(main + g_1) + g_2)... + g_k)``: every addition in FP32 on the
widened operands and rounded to the buffer's dtype before the next one, in the same order, as
``k`` calls of ``add_`` do. One pass reads ``main`` and writes it once: ``2k + 4`` instead of
``6k`` bytes per element (FP32 buffer: ``2k + 8`` instead of ``10k``; the rounding step is then
the identity).

Depends on ATen's BF16 addition (FP32 add, round to nearest even), so a torch change can break
it silently: ``bitwise_check`` compares it, before its first use for a group size and buffer
dtype, with the ``add_`` loop on probes holding every BF16 bit pattern and sums whose
intermediate rounding matters, and the caller keeps ``add_`` on a mismatch.

``flush_many`` adds the held gradients of many parameters at once: small ones (at most
``MAX_SMALL`` elements, BF16 or FP32 gradients) with one launch per dtype pair from a table of
their addresses, one program per parameter, with the same additions and roundings; the
rest through ``accumulate_``. For norm weights and residual gates that is one launch instead of
one ``add_`` per parameter (``grad_accum_batch_small``). The table kernel has its own
``bitwise_check`` against the ``add_`` loop.

``grad_accum_first_write`` (``grad_first_write.py``): under Primus-Turbo's gradient-buffer ownership contract the
step's first pass over a parameter of at least ``FIRST_WRITE_MIN`` elements starts from +0.0 instead of reading
``main``: the same bits as the pass over a cleared buffer (``+0.0 + g`` is ``g`` but for ``-0.0``, which becomes
``+0.0`` either way), with ``main`` neither cleared before nor read (``2k + 4`` bytes per element for an FP32
buffer and no 4-byte clear). It has its own ``bitwise_check``, against the ``add_`` loop on a cleared buffer.

What the caller that holds gradients (``grouped_grad_accum_patches.py``) assumes beyond that:
a held gradient is not a tensor that a later backward node of the same micro-batch overwrites in
place (the hook's ``data_ptr`` guard only sees a storage that comes back in a later micro-batch;
the per-step gradient hashes of a model cover the rest), and a parameter whose gradient route
changes to a fused write into ``main_grad`` (``grad_added_to_main_grad``) inside a step gets its
held gradients added after that write unless the fused path flushes them first, as
``embedding_rows_grad`` does (``gradient_accumulation_fusion`` is all or nothing per parameter).
"""

from __future__ import annotations

from functools import partial
from typing import Dict, Iterable, List, Sequence, Tuple

import torch
import triton
import triton.language as tl

from primus.backends.megatron.core.fusions import bitwise_check, grad_first_write

MAX_GRADS = 8
_BLOCK = 4096
# Elements per launch. Triton types the element count as int32 below 2**31 and as int64 from
# there on, so one launch over a larger tensor would run a kernel variant the self-check (small
# probes) never ran. Larger tensors (the expert weights) take several launches over consecutive
# slices instead: an elementwise kernel, so the result is the same.
MAX_ELEMS = 2**30
# Attribute of a parameter: the list of its gradients held for a later pass (the DDP hook of
# grouped_grad_accum_patches.py owns it).
HELD = "_primus_held_grads"
# Smallest parameter (elements) whose first pass of a step may replace main_grad (grad_accum_first_write). A
# smaller one is always added to: the clear and the read a store saves are nothing for it, and its other
# writers (the table kernel, fused kernels of its own) only add.
FIRST_WRITE_MIN = 2**20


@triton.jit
def _add1(acc, G, off, m, out_ty: tl.constexpr):
    g = tl.load(G + off, mask=m, other=0.0).to(tl.float32)
    return (acc + g).to(out_ty).to(tl.float32)


@triton.jit
def _accum(
    MAIN, G0, G1, G2, G3, G4, G5, G6, G7, n, K: tl.constexpr, FIRST: tl.constexpr, BLOCK: tl.constexpr
):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = off < n
    ty: tl.constexpr = MAIN.dtype.element_ty
    if FIRST:
        acc = tl.zeros([BLOCK], dtype=tl.float32)  # a cleared buffer, not read
    else:
        acc = tl.load(MAIN + off, mask=m, other=0.0).to(tl.float32)
    acc = _add1(acc, G0, off, m, ty)
    if K > 1:
        acc = _add1(acc, G1, off, m, ty)
    if K > 2:
        acc = _add1(acc, G2, off, m, ty)
    if K > 3:
        acc = _add1(acc, G3, off, m, ty)
    if K > 4:
        acc = _add1(acc, G4, off, m, ty)
    if K > 5:
        acc = _add1(acc, G5, off, m, ty)
    if K > 6:
        acc = _add1(acc, G6, off, m, ty)
    if K > 7:
        acc = _add1(acc, G7, off, m, ty)
    tl.store(MAIN + off, acc.to(ty), mask=m)


def can_fuse(main: torch.Tensor, grad: torch.Tensor) -> bool:
    """A contiguous BF16 CUDA gradient for a contiguous BF16 or FP32 buffer view of its size."""
    return (
        main.is_cuda
        and grad.device == main.device
        and grad.dtype == torch.bfloat16
        and main.dtype in (torch.bfloat16, torch.float32)
        and main.numel() == grad.numel()
        and main.numel() > 0
        and main.is_contiguous()
        and grad.is_contiguous()
    )


def _kernel(main: torch.Tensor, grads: Sequence[torch.Tensor], first: bool = False) -> None:
    k = len(grads)
    flat = main.view(-1)
    flat_grads = [g.view(-1) for g in grads]
    for start in range(0, flat.numel(), MAX_ELEMS):
        part = flat[start : start + MAX_ELEMS]
        n = part.numel()
        ptrs = [g[start : start + MAX_ELEMS] for g in flat_grads]
        ptrs = ptrs + [ptrs[0]] * (MAX_GRADS - k)
        _accum[(triton.cdiv(n, _BLOCK),)](part, *ptrs, n, K=k, FIRST=first, BLOCK=_BLOCK, num_warps=4)


def _add_loop(main: torch.Tensor, grads: Sequence[torch.Tensor]) -> None:
    for g in grads:
        main.add_(g)  # the DDP hook's statement


def _clear_add_loop(main: torch.Tensor, grads: Sequence[torch.Tensor]) -> None:
    main.zero_()  # the framework's clear of the buffer
    _add_loop(main, grads)


def _probe(k: int, main_dtype, device):
    """``main`` and ``k`` gradients: every BF16 bit pattern against partners of nearby and of
    distant exponents (ties and sticky bits of the intermediate roundings, cancellations to
    +-0, overflow to inf, inf - inf, NaN), plus plain normal samples."""
    gen = torch.Generator(device=device)
    gen.manual_seed(4321 + k)
    bits = torch.arange(65536, dtype=torch.int32, device=device).to(torch.int16).view(torch.bfloat16)
    reps = 6
    n = 65536 * reps + 4097

    def sample(i):
        r = torch.randn(n, generator=gen, device=device)
        # exponents spread over +-12 binades so sums land on and off rounding ties
        r = r * torch.exp2(torch.randint(-12, 13, (n,), generator=gen, device=device).float())
        t = r.to(torch.bfloat16)
        t[i * 65536 : (i + 1) * 65536] = bits  # one operand sweeps every pattern
        return t

    main = sample(0).to(main_dtype)
    main[-4097::2] = 0.0  # a freshly zeroed buffer
    grads = [sample(1 + (i % (reps - 1))) for i in range(k)]
    if k > 1:
        grads[1][: 65536 * 2] = -grads[0][: 65536 * 2]  # exact cancellation, then +-0 sums
    return main, grads


def _checked(k: int, main_dtype, device, first: bool = False) -> bool:
    def run(fn):
        main, grads = _probe(k, main_dtype, device)  # main: for a first pass, what an uncleared buffer holds
        fn(main, grads)
        return [main]

    name, loop = "grouped_grad_accum", _add_loop
    if first:
        name, loop = name + "_first_write", _clear_add_loop
    return bitwise_check.passed(
        name, lambda: run(partial(_kernel, first=first)), lambda: run(loop), key=(k, str(main_dtype))
    )


def accumulate_(main: torch.Tensor, grads: Sequence[torch.Tensor]) -> None:
    """``for g in grads: main.add_(g)``, in one pass per ``MAX_GRADS`` gradients where every
    pair passes ``can_fuse`` and the kernel has matched the loop for that count. Under the gradient-buffer
    ownership contract (``grad_first_write``) the step's first pass over a large ``main`` replaces it."""
    grads = list(grads)
    # the step's first write of a slice the consumer may have left uncleared
    first = bool(grads) and main.numel() >= FIRST_WRITE_MIN and grad_first_write.due(main)
    while grads:
        chunk, grads = grads[:MAX_GRADS], grads[MAX_GRADS:]
        fused = all(can_fuse(main, g) for g in chunk) and _checked(len(chunk), main.dtype, main.device)
        if first and fused and _checked(len(chunk), main.dtype, main.device, first=True):
            _kernel(main, chunk, first=True)
            grad_first_write.record(main)
        else:
            if first:
                grad_first_write.clear_if_left(main)  # this pass only adds ...
                grad_first_write.note_added(main)  # ... so no later pass of the step replaces its sum
            if fused:
                _kernel(main, chunk)
            else:
                _add_loop(main, chunk)
        first = False


def flush_held(param: torch.Tensor) -> None:
    """Add ``param``'s held gradients into ``param.main_grad`` now, in the order they arrived.
    For code that writes into ``main_grad`` itself between two micro-batches (a later addition
    must not land before the held ones)."""
    held = getattr(param, HELD, None)
    if held:
        accumulate_(param.main_grad, held)
        held.clear()


# Largest parameter the table kernel takes (elements): one program walks a whole tensor, so a
# large one would serialize on one compute unit.
MAX_SMALL = 65536
_TABLE_BLOCK = 1024
_ROW = 3 + MAX_GRADS  # main address, element count, gradient count, gradient addresses
_TL = {torch.float32: tl.float32, torch.bfloat16: tl.bfloat16}


@triton.jit
def _accum_table(TABLE, ROW: tl.constexpr, MAIN_TY: tl.constexpr, GRAD_TY: tl.constexpr, BLOCK: tl.constexpr):
    row = TABLE + tl.program_id(0) * ROW
    main = tl.load(row).to(tl.pointer_type(MAIN_TY))
    n = tl.load(row + 1)
    k = tl.load(row + 2)
    for start in range(0, n, BLOCK):
        off = start + tl.arange(0, BLOCK)
        m = off < n
        acc = tl.load(main + off, mask=m, other=0.0).to(tl.float32)
        for j in range(0, k):
            g = tl.load(row + 3 + j).to(tl.pointer_type(GRAD_TY))
            acc = (acc + tl.load(g + off, mask=m, other=0.0).to(tl.float32)).to(MAIN_TY).to(tl.float32)
        tl.store(main + off, acc.to(MAIN_TY), mask=m)


def can_batch(main: torch.Tensor, grads: Sequence[torch.Tensor]) -> bool:
    """1 to ``MAX_GRADS`` contiguous gradients of one dtype (BF16 / FP32) for a contiguous BF16 /
    FP32 CUDA buffer view of their size, at most ``MAX_SMALL`` elements."""
    return (
        0 < len(grads) <= MAX_GRADS
        and main.is_cuda
        and main.dtype in _TL
        and 0 < main.numel() <= MAX_SMALL
        and main.is_contiguous()
        and all(
            g.device == main.device
            and g.dtype == grads[0].dtype
            and g.dtype in _TL
            and g.numel() == main.numel()
            and g.is_contiguous()
            for g in grads
        )
    )


def _table_kernel(entries: Sequence[Tuple[torch.Tensor, Sequence[torch.Tensor]]]) -> None:
    """One launch for ``(main, grads)`` entries that share the main dtype, the gradient dtype and
    the device."""
    rows = []
    for main, grads in entries:
        rows += [main.data_ptr(), main.numel(), len(grads)] + [g.data_ptr() for g in grads]
        rows += [0] * (MAX_GRADS - len(grads))
    main0, grads0 = entries[0]
    table = torch.tensor(rows, dtype=torch.int64, pin_memory=True).to(main0.device, non_blocking=True)
    _accum_table[(len(entries),)](
        table,
        ROW=_ROW,
        MAIN_TY=_TL[main0.dtype],
        GRAD_TY=_TL[grads0[0].dtype],
        BLOCK=_TABLE_BLOCK,
        num_warps=4,
    )


def _table_probe(main_dtype, grad_dtype, device):
    """Entries of every gradient count and of the sizes the kernel walks (one element, a partial
    block, several blocks, the largest taken), with every BF16 bit pattern in an operand."""
    main_bf16, grads_bf16 = _probe(MAX_GRADS, torch.bfloat16, device)
    entries = []
    for k in range(1, MAX_GRADS + 1):
        n = (MAX_SMALL, 1, 1000, 4097)[k % 4]
        lo = (k * 4099) % (main_bf16.numel() - n)
        main = main_bf16[lo : lo + n].to(main_dtype, copy=True)
        if k == MAX_GRADS:
            main[1::2] = 0.0  # a freshly zeroed buffer
        grads = [g[lo : lo + n].to(grad_dtype, copy=True) for g in grads_bf16[:k]]
        entries.append((main, grads))
    return entries


def _table_checked(main_dtype, grad_dtype, device) -> bool:
    def run(fn):
        entries = _table_probe(main_dtype, grad_dtype, device)
        fn(entries)
        return [m for m, _ in entries]

    def loop(entries):
        for main, grads in entries:
            _add_loop(main, grads)

    return bitwise_check.passed(
        "grouped_grad_accum_table",
        lambda: run(_table_kernel),
        lambda: run(loop),
        key=(str(main_dtype), str(grad_dtype)),
    )


def flush_many(params: Iterable[torch.Tensor]) -> None:
    """``flush_held`` for each of ``params``: the small ones with one launch per dtype pair once
    the table kernel has matched the ``add_`` loop for that pair, the rest one at a time."""
    groups: Dict[tuple, List[Tuple[torch.Tensor, List[torch.Tensor]]]] = {}
    for param in dict.fromkeys(params):
        held = getattr(param, HELD, None)
        if not held:
            continue
        main, grads = param.main_grad, list(held)
        held.clear()
        if can_batch(main, grads):
            groups.setdefault((main.dtype, grads[0].dtype, main.device), []).append((main, grads))
        else:
            accumulate_(main, grads)
    for (main_dtype, grad_dtype, device), entries in groups.items():
        if len(entries) > 1 and _table_checked(main_dtype, grad_dtype, device):
            _table_kernel(entries)
        else:
            for main, grads in entries:
                accumulate_(main, grads)
