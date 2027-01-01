###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Muse Spark logit soft-cap ``cap * tanh(x * m / cap)`` as Triton kernels, bitwise the eager ops.

The eager soft-cap (HF order) rounds each step to the logits' dtype::

    t1 = round(x * m);  t2 = round(t1 / cap);  t3 = round(tanh(t2));  z = round(t3 * cap)

and its autograd::

    g1 = round(g * cap);  g2 = round(g1 * round(1 - t3 * t3));  g3 = round(g2 / cap);  dx = round(g3 * m)

(``aten.tanh_backward`` rounds ``1 - t3 * t3`` before the product on some builds, e.g. gfx1250 / ROCm torch
2.14 nightly; others compute ``g1 * (1 - t3 * t3)`` in fp32 and round once. :func:`tanh_backward_rounds`
probes the installed torch once per device and the kernels follow it).

* :func:`fused_softcap`: one kernel per pass (the forward writes z, the backward recomputes t3 from x).
* :func:`softcap_cross_entropy`: the soft-cap folded into the deferred TE cross entropy
  (``te_patches/cross_entropy_deferred_patches.py``), or into TE's own where the installed TE builds the gradient
  in backward with the same geometry. The forward reads x and never writes z; the backward
  chains the cross-entropy gradient of z (rounded like the installed TE: ``round_once``, as the deferred cross
  entropy decides) through the soft-cap backward and writes dx over x. Loss and dx are bitwise those of the
  soft-cap followed by the deferred cross entropy: the reductions keep TE's geometry, and the forward reads z
  from a 65536-entry table built once per ``(m, cap)`` with the eager ops (indexed by the logit's bit pattern).
  The backward reads t3 and z by the same index from a table of the kernels' own formulas (``softcap_tz_table``),
  each row's columns split over several programs. On gfx1250 both passes run as persistent kernels that hold
  their table in LDS, with the same bits: Primus-Turbo's FlyDSL ones (``muse_softcap_ce_impl``) where the installed
  Primus-Turbo has them, else the Gluon ones (``softcap_gluon``). Both passes are custom ops
  (``primus::muse_softcap_ce_fwd`` / ``_bwd``), so torch.compile keeps them in its graph and they pick their
  kernels when they run.
"""

from typing import Tuple

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice

from primus.backends.megatron.core.extensions._triton.direct_launch import direct_launch
from primus.backends.megatron.core.fusions import bitwise_check
from primus.backends.megatron.patches.te_patches.cross_entropy_deferred_patches import (
    IGNORE_INDEX,
    MAX_BLOCK,
    NUM_WARPS,
)

__all__ = [
    "fused_softcap",
    "softcap_cross_entropy",
    "softcap_cross_entropy_matches",
    "softcap_matches_eager",
    "softcap_table",
    "softcap_tz_table",
    "tanh_backward_rounds",
]

# elementwise passes: the launch config changes no value
ELEMENTWISE_BLOCK = 2048
SOFTCAP_NUM_WARPS = 4
# the cross-entropy gradient: each row's columns split over CE_GRAD_SPLITS programs (gfx1250, 202048 vocab)
CE_GRAD_BLOCK = 4096
CE_GRAD_SPLITS = 4
CE_GRAD_NUM_WARPS = 16
# bf16 aten.tanh_backward is wrong past the last multiple of 4096 elements on gfx1250 (ROCm torch 2.14
# nightly), so the eager reference of the one-time check only sees whole 4096-element blocks
CHECK_BLOCK = 4096
CHECK_ELEMENTS = 64 * CHECK_BLOCK
# leading sequence positions the cross-entropy check takes from the real logits
CHECK_ROWS = 16

_TABLES = {}
_TZ_TABLES = {}
_TANH_BWD_ROUNDS = {}


def tanh_backward_rounds(device) -> bool:
    """Whether bf16 ``aten.tanh_backward`` on ``device`` rounds ``1 - t * t`` to bf16 before the product (else it
    computes ``g * (1 - t * t)`` in fp32 and rounds once). Probed once per device on one whole 4096-element block.
    """
    device = torch.device(device)
    rounds = _TANH_BWD_ROUNDS.get(device)
    if rounds is None:
        t = torch.tanh(3 * bitwise_check.randn((CHECK_BLOCK,), device, seed=1)).bfloat16()
        g = (20 * bitwise_check.randn((CHECK_BLOCK,), device, seed=2)).bfloat16()
        eager = torch.ops.aten.tanh_backward(g, t)
        tf = t.float()
        once = (g.float() * (1 - tf * tf)).bfloat16()
        rounds = _TANH_BWD_ROUNDS[device] = not torch.equal(eager, once)
    return rounds


def softcap_table(m: float, cap: float, device) -> torch.Tensor:
    """z over all 65536 bf16 bit patterns (index = the pattern as an unsigned 16-bit integer), eager ops."""
    key = (float(m), float(cap), torch.device(device))
    table = _TABLES.get(key)
    if table is None:
        v = torch.arange(65536, dtype=torch.int32, device=device).to(torch.int16).view(torch.bfloat16)
        table = _TABLES[key] = ((v * m).div_(cap).tanh_() * cap).contiguous()
    return table


def softcap_tz_table(m: float, cap: float, device) -> torch.Tensor:
    """int32 ``t3 << 16 | z`` (their bf16 bits) over all 65536 bf16 bit patterns of x, from the kernels' own
    ``_softcap_z``: a lookup gives the bits that computing them would."""
    key = (float(m), float(cap), torch.device(device))
    table = _TZ_TABLES.get(key)
    if table is None:
        v = torch.arange(65536, dtype=torch.int32, device=device).to(torch.int16)
        table = _TZ_TABLES[key] = torch.empty(65536, dtype=torch.int32, device=device)
        with torch.cuda.device(v.device):
            _softcap_tz_kernel[(65536 // ELEMENTWISE_BLOCK,)](v, table, m, cap, BLOCK=ELEMENTWISE_BLOCK)
    return table


@triton.jit
def _softcap_z(x, m, cap):
    t1 = (x * m).to(tl.bfloat16).to(tl.float32)
    t2 = tl.math.div_rn(t1, cap).to(tl.bfloat16).to(tl.float32)
    t3 = libdevice.tanh(t2).to(tl.bfloat16).to(tl.float32)
    return t3, (t3 * cap).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _softcap_dx(g, t3, m, cap, ROUND_DT: tl.constexpr):
    g1 = (g * cap).to(tl.bfloat16).to(tl.float32)
    dt = 1.0 - t3 * t3
    if ROUND_DT:
        dt = dt.to(tl.bfloat16).to(tl.float32)
    g2 = (g1 * dt).to(tl.bfloat16).to(tl.float32)
    g3 = tl.math.div_rn(g2, cap).to(tl.bfloat16).to(tl.float32)
    return (g3 * m).to(tl.bfloat16)


@direct_launch
@triton.jit
def _softcap_tz_kernel(XI, TZ, m, cap, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    t3, z = _softcap_z(tl.load(XI + offs).to(tl.bfloat16, bitcast=True).to(tl.float32), m, cap)
    t3b = t3.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32)
    zb = z.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32)
    tl.store(TZ + offs, (t3b << 16) | (zb & 0xFFFF))


@triton.jit
def _softcap_fwd_kernel(X, Z, n, m, cap, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    _, z = _softcap_z(x, m, cap)
    tl.store(Z + offs, z.to(tl.bfloat16), mask=mask)


@direct_launch
@triton.jit
def _softcap_bwd_kernel(X, G, DX, n, m, cap, ROUND_DT: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(G + offs, mask=mask, other=0.0).to(tl.float32)
    t3, _ = _softcap_z(x, m, cap)
    tl.store(DX + offs, _softcap_dx(g, t3, m, cap, ROUND_DT), mask=mask)


class _FusedSoftcap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, m, cap):
        x = x.contiguous()
        z = torch.empty_like(x)
        n = x.numel()
        with torch.cuda.device(x.device):
            _softcap_fwd_kernel[(triton.cdiv(n, ELEMENTWISE_BLOCK),)](
                x, z, n, m, cap, BLOCK=ELEMENTWISE_BLOCK, num_warps=SOFTCAP_NUM_WARPS
            )
        ctx.save_for_backward(x)
        ctx.m, ctx.cap = m, cap
        return z

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        g = g.contiguous()
        dx = torch.empty_like(x)
        n = x.numel()
        with torch.cuda.device(x.device):
            _softcap_bwd_kernel[(triton.cdiv(n, ELEMENTWISE_BLOCK),)](
                x, g, dx, n, ctx.m, ctx.cap, tanh_backward_rounds(x.device),
                BLOCK=ELEMENTWISE_BLOCK, num_warps=SOFTCAP_NUM_WARPS,
            )  # fmt: skip
        return dx, None, None


def fused_softcap(x: torch.Tensor, m: float, cap: float) -> torch.Tensor:
    """``cap * tanh(x * m / cap)`` of bf16 CUDA logits, bitwise the eager ops (forward and gradient)."""
    return _FusedSoftcap.apply(x, float(m), float(cap))


@direct_launch
@triton.jit
def _softcap_ce_stats_kernel(XI, ZT, Y, STATS, LOSS, n_cols, IGNORE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    XI += row * n_cols
    y = tl.load(Y + row)
    # the deferred cross entropy's fp32 online recurrence, exp and reduction geometry, over z
    mx = float("-inf")
    d = 0.0
    for i in range(0, n_cols, BLOCK):
        offsets = i + tl.arange(0, BLOCK)
        mask = offsets < n_cols
        xb = tl.load(XI + offsets, mask, other=0)
        z = tl.load(ZT + (xb.to(tl.int32) & 0xFFFF)).to(tl.float32)
        z = tl.where(mask, z, float("-inf"))
        m_new = tl.maximum(mx, tl.max(z))
        d = d * tl.exp(mx - m_new) + tl.sum(tl.exp(z - m_new))
        mx = m_new
    tl.store(STATS + row * 2, mx)
    tl.store(STATS + row * 2 + 1, d)
    valid = (y >= 0) & (y < n_cols)
    xyb = tl.load(XI + y, valid, other=0)
    zy = tl.where(valid, tl.load(ZT + (xyb.to(tl.int32) & 0xFFFF)).to(tl.float32), float("-inf"))
    loss = -(zy - mx - tl.log(d))
    tl.store(LOSS + row, tl.where(y == IGNORE, 0.0, loss))


@direct_launch
@triton.jit
def _softcap_ce_grad_kernel(
    XI,
    TZ,
    Y,
    STATS,
    UPSTREAM,
    n_cols,
    cols_per_prog,
    m,
    cap,
    IGNORE: tl.constexpr,
    ROUND_ONCE: tl.constexpr,
    ZERO_IGNORED: tl.constexpr,
    ROUND_DT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # program (row, s) writes the row's columns [s * cols_per_prog, (s + 1) * cols_per_prog); t3 and z come from
    # softcap_tz_table by x's bit pattern
    row = tl.program_id(0).to(tl.int64)
    XI += row * n_cols
    y = tl.load(Y + row)
    mx = tl.load(STATS + row * 2)
    d = tl.load(STATS + row * 2 + 1)
    upstream = tl.load(UPSTREAM + row).to(tl.float32)
    if ZERO_IGNORED:
        # an ignored row's cross-entropy gradient is +0, not 0 * upstream
        upstream = tl.where(y == IGNORE, 0.0, upstream)
    c0 = tl.program_id(1) * cols_per_prog
    for i in range(c0, tl.minimum(c0 + cols_per_prog, n_cols), BLOCK):
        offsets = i + tl.arange(0, BLOCK)
        mask = offsets < n_cols
        tz = tl.load(TZ + (tl.load(XI + offsets, mask, other=0).to(tl.int32) & 0xFFFF))
        t3 = (tz >> 16).to(tl.int16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        z = (tz & 0xFFFF).to(tl.int16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        p = tl.exp(z - mx) / d
        # the deferred cross entropy's gradient roundings
        if ROUND_ONCE:
            target_grad = p - 1.0
        else:
            p = p.to(tl.bfloat16).to(tl.float32)
            target_grad = (p - 1.0).to(tl.bfloat16).to(tl.float32)
        unscaled = tl.where(offsets == y, target_grad, p)
        unscaled = tl.where(y == IGNORE, 0.0, unscaled)
        g = (unscaled * upstream).to(tl.bfloat16).to(tl.float32)
        tl.store(XI + offsets, _softcap_dx(g, t3, m, cap, ROUND_DT).to(tl.int16, bitcast=True), mask)


_T3_HALF = {}
_TURBO = []
_GLUON = []


def _turbo():
    """Primus-Turbo's gfx1250 soft-capped cross entropy: (its ``muse_softcap_ce_supported``, its FlyDSL launchers),
    or None where the installed Primus-Turbo has none."""
    if not _TURBO:
        try:
            from primus_turbo import capabilities
        except ImportError:
            capabilities = None
        if capabilities is not None and capabilities.has("cross_entropy.flydsl.muse_softcap", arch="gfx1250"):
            from primus_turbo.flydsl.cross_entropy.gfx1250 import muse_softcap_ce_kernel
            from primus_turbo.pytorch.kernels.cross_entropy.muse_softcap_ce_impl import (
                muse_softcap_ce_supported,
            )

            _TURBO.append((muse_softcap_ce_supported, muse_softcap_ce_kernel))
        else:
            _TURBO.append(None)
    return _TURBO[0]


def _t3_half(tz: torch.Tensor):
    """t3 (bf16) of the logits >= +0 from ``softcap_tz_table``, or None unless t3(-x) = -t3(x) bit for bit."""
    key = (tz.data_ptr(), tz.device)
    if key not in _T3_HALF:
        t3 = (tz >> 16) & 0xFFFF
        odd = torch.equal(t3[32768:], t3[:32768] ^ 0x8000)
        _T3_HALF[key] = t3[:32768].to(torch.int16).view(torch.bfloat16).contiguous() if odd else None
    return _T3_HALF[key]


def _gluon_kernels(x, cap, tz):
    """``softcap_gluon`` where its kernels take ``x`` (gfx1250, a Triton with Gluon), else None."""
    if not _GLUON:
        try:
            from primus.backends.megatron.core.models.muse_spark import softcap_gluon
        except ImportError:
            softcap_gluon = None
        _GLUON.append(softcap_gluon)
    mod = _GLUON[0]
    return mod if mod is not None and mod.usable(x, cap, tz) else None


def _lds_kernels(x, m, cap):
    """Primus-Turbo's FlyDSL launchers where they take ``x`` (gfx1250, rows of >= 32768 columns in 16-byte
    multiples, cap <= 32, t3 odd), else None."""
    turbo = _turbo()
    if turbo is None or not turbo[0](x, cap) or _t3_half(softcap_tz_table(m, cap, x.device)) is None:
        return None
    return turbo[1]


def _softcap_ce_fwd_eager(
    x: torch.Tensor, target: torch.Tensor, m: float, cap: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    vocab = x.shape[-1]
    rows = target.numel()
    table = softcap_table(m, cap, x.device)
    stats = torch.empty((rows, 2), dtype=torch.float32, device=x.device)
    loss = torch.empty(target.shape, dtype=torch.float32, device=x.device)
    block = min(MAX_BLOCK, triton.next_power_of_2(vocab))
    lds = _lds_kernels(x, m, cap)
    gluon = None if lds is not None else _gluon_kernels(x, cap, softcap_tz_table(m, cap, x.device))
    with torch.cuda.device(x.device):
        if lds is not None:
            lds.muse_softcap_ce_stats(x, table, target, stats, loss, IGNORE_INDEX)
        elif gluon is not None:
            gluon.stats(x, table, target, stats, loss, IGNORE_INDEX, block, NUM_WARPS)
        else:
            _softcap_ce_stats_kernel[(rows,)](
                x.view(torch.int16),
                table,
                target,
                stats,
                loss,
                vocab,
                IGNORE_INDEX,
                block,
                num_warps=NUM_WARPS,
            )
    return loss, stats


def _softcap_ce_bwd_eager(
    x: torch.Tensor,
    target: torch.Tensor,
    stats: torch.Tensor,
    grad_output: torch.Tensor,
    m: float,
    cap: float,
    round_once: bool,
    zero_ignored: bool,
) -> None:
    vocab = x.shape[-1]
    tz = softcap_tz_table(m, cap, x.device)
    lds = _lds_kernels(x, m, cap)
    gluon = None if lds is not None else _gluon_kernels(x, cap, tz)
    with torch.cuda.device(x.device):
        if lds is not None:
            lds.muse_softcap_ce_grad(
                x, _t3_half(tz), target, stats, grad_output, m, cap, IGNORE_INDEX, round_once, zero_ignored,
                tanh_backward_rounds(x.device),
            )  # fmt: skip
        elif gluon is not None:
            gluon.grad(
                x, tz, target, stats, grad_output, m, cap, IGNORE_INDEX, round_once, zero_ignored,
                tanh_backward_rounds(x.device),
            )  # fmt: skip
        else:
            block = min(CE_GRAD_BLOCK, MAX_BLOCK, triton.next_power_of_2(vocab))
            cols = triton.cdiv(triton.cdiv(vocab, CE_GRAD_SPLITS), block) * block
            _softcap_ce_grad_kernel[(target.numel(), triton.cdiv(vocab, cols))](
                x.view(torch.int16), tz, target, stats, grad_output, vocab, cols, m, cap, IGNORE_INDEX, round_once,
                zero_ignored, tanh_backward_rounds(x.device), block, num_warps=CE_GRAD_NUM_WARPS,
            )  # fmt: skip


@torch.library.custom_op("primus::muse_softcap_ce_fwd", mutates_args=(), device_types="cuda")
def _softcap_ce_fwd(
    x: torch.Tensor, target: torch.Tensor, m: float, cap: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    """(loss, per-row (max, sum of exp)) of the soft-capped cross entropy of ``x``."""
    return _softcap_ce_fwd_eager(x, target, m, cap)


@_softcap_ce_fwd.register_fake
def _(x, target, m, cap):
    return x.new_empty(target.shape, dtype=torch.float32), x.new_empty(
        (target.numel(), 2), dtype=torch.float32
    )


@torch.library.custom_op("primus::muse_softcap_ce_bwd", mutates_args=("x",), device_types="cuda")
def _softcap_ce_bwd(
    x: torch.Tensor,
    target: torch.Tensor,
    stats: torch.Tensor,
    grad_output: torch.Tensor,
    m: float,
    cap: float,
    round_once: bool,
    zero_ignored: bool,
) -> None:
    """Writes the gradient of ``sum(loss * grad_output)`` over ``x``."""
    _softcap_ce_bwd_eager(x, target, stats, grad_output, m, cap, round_once, zero_ignored)


@_softcap_ce_bwd.register_fake
def _(x, target, stats, grad_output, m, cap, round_once, zero_ignored):
    return None


class _SoftcapCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, target, m, cap, round_once, zero_ignored):
        fwd = _softcap_ce_fwd if torch.compiler.is_compiling() else _softcap_ce_fwd_eager
        loss, stats = fwd(x, target, m, cap)
        ctx.save_for_backward(x.detach(), target, stats)
        ctx.m, ctx.cap, ctx.round_once = m, cap, bool(round_once)
        ctx.zero_ignored = bool(zero_ignored)
        ctx.consumed = False
        return loss

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        if ctx.consumed:
            raise RuntimeError("the soft-capped deferred cross entropy supports one backward per forward")
        ctx.consumed = True
        x, target, stats = ctx.saved_tensors
        grad_output = grad_output.float().contiguous()
        if torch.compiler.is_compiling():
            _softcap_ce_bwd(x, target, stats, grad_output, ctx.m, ctx.cap, ctx.round_once, ctx.zero_ignored)
        else:
            _softcap_ce_bwd_eager(
                x, target, stats, grad_output, ctx.m, ctx.cap, ctx.round_once, ctx.zero_ignored
            )
            torch.autograd.graph.increment_version(x)
        return x, None, None, None, None, None


def softcap_cross_entropy(
    x: torch.Tensor, target: torch.Tensor, m: float, cap: float, round_once: bool, zero_ignored: bool = False
) -> torch.Tensor:
    """``loss[t] = CE(cap * tanh(x[t] * m / cap), target[t])`` (fp32, IGNORE_INDEX -> 0) for contiguous bf16 logits
    ``x`` ``[..., V]`` and int64 ``target`` ``[...]``; the backward writes dx over ``x``. ``round_once``: the
    deferred cross entropy's gradient rounding for the installed TE; ``zero_ignored``: an ignored row's
    cross-entropy gradient is +0 (TE's own backward kernel) rather than 0 * upstream (the deferred one)."""
    return _SoftcapCrossEntropy.apply(x, target, float(m), float(cap), bool(round_once), bool(zero_ignored))


def softcap_matches_eager(logits: torch.Tensor, m: float, cap: float, eager) -> bool:
    """Whether :func:`fused_softcap` is bit-identical to ``eager(x, m, cap)`` in this process (decided once per
    ``(m, cap, dtype)``): on the leading whole 4096-element blocks of ``logits`` and wide random values."""

    def probe():
        flat = logits.detach().reshape(-1)[:CHECK_ELEMENTS]
        flat = flat[: flat.numel() // CHECK_BLOCK * CHECK_BLOCK]
        wide = (300 * bitwise_check.randn((CHECK_ELEMENTS,), logits.device)).to(logits.dtype)
        return (torch.cat([flat, wide]),)

    return bitwise_check.passed(
        "muse_spark_triton_softcap",
        lambda: bitwise_check.outputs_and_grads(lambda x: fused_softcap(x, m, cap), *probe()),
        lambda: bitwise_check.outputs_and_grads(lambda x: eager(x, m, cap), *probe()),
        key=(float(m), float(cap), logits.dtype),
    )


def softcap_cross_entropy_matches(
    logits: torch.Tensor,
    target: torch.Tensor,
    m: float,
    cap: float,
    round_once: bool,
    cross_entropy,
    tp_group,
    zero_ignored: bool = False,
) -> bool:
    """Whether :func:`softcap_cross_entropy` is bit-identical to :func:`fused_softcap` followed by
    ``cross_entropy(z, target, tp_group, False)`` (Megatron's ``te_parallel_cross_entropy``: the deferred one, which
    checks itself against TE, or TE's own where it builds the gradient in backward) in this process, decided once
    per ``(vocab, m, cap, round_once, zero_ignored)``: on the leading positions of the real logits and as many wide
    random ones with one ignored label."""

    def probe():
        x, y = logits[:CHECK_ROWS].detach(), target[:CHECK_ROWS]
        wide = (300 * bitwise_check.randn(x.shape, x.device)).to(x.dtype)
        y_ignored = y.clone()
        y_ignored.view(-1)[0] = IGNORE_INDEX
        return torch.cat([x, wide]), torch.cat([y, y_ignored])

    return bitwise_check.passed(
        "muse_spark_softcap_cross_entropy",
        lambda: bitwise_check.outputs_and_grads(
            lambda x, y: softcap_cross_entropy(x, y, m, cap, round_once, zero_ignored), *probe()
        ),
        lambda: bitwise_check.outputs_and_grads(
            lambda x, y: cross_entropy(fused_softcap(x, m, cap), y, tp_group, False), *probe()
        ),
        key=(logits.shape[-1], float(m), float(cap), bool(round_once), bool(zero_ignored)),
    )
