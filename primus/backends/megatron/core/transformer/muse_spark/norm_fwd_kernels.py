###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Triton forwards of the Muse Spark norm regions on gfx1250 (``muse_spark_compile_norms``).

The compiled regions of ``compiled_norms.py`` run each norm forward as an Inductor reduction kernel. These kernels
compute the same formulas in one pass over each row (the row held in registers: one read of every input row, one
write of the output row):

* :func:`centered_norm_fwd`: ``round(x * r * gain)``, ``r = rsqrt(mean(x**2) + eps)``, ``gain = centered_gain(w)``
  (``centered_norm_math``);
* :func:`gated_residual_fwd`: ``round(alpha * residual + beta * round(norm(u)))``, ``u = branch`` or ``round(branch *
  post_gain)`` (``gated_residual_math``); the gate coefficients are computed once per program;

Both take the norm weight and form its centered gain in the kernel (bitwise ``centered_gain``: ``1 + w`` rounded in
the weight's dtype), returning it for the backward: no separate add / cast launches per call.
* :func:`o_norm_gate`: ``round(round(norm(x per head)) * sigmoid(gate))`` (``o_norm_gate_math``) with its backward,
  as an autograd Function; :func:`o_norm_gate_mx` writes its output's MXFP8 copies instead (Primus-Turbo's gfx1250
  quantizer computes the same values, bit for bit), for an MXFP8 GEMM that reads them.

The rows are walked by a persistent grid (a few programs per CU), each program loading its next row while it reduces
the current one. Each row is reduced by one program in a fixed order: deterministic, and independent of the grid.

Roundings: those of the eager formulas (HF's): a ``round`` above is a cast to the input dtype. Inductor keeps some of
those intermediates in fp32 (the post-norm output of the gated residual, the head norm before the output gate), so
the outputs differ from the compiled regions in the last bit for ~1 % (gated residual) and ~25 % (o_norm_gate) of the
elements, and from the eager formulas only by the fp32 reduction order. The backward of the o_norm gate rounds the
gradients of the two bf16 tensors (the head norm, the gate) as autograd does.

Used on gfx1250 for bf16 rows of a power-of-two width (``muse_spark_norm_wgrad_accum``'s autograd Functions for the
first two, ``MuseSparkSelfAttention`` for the o_norm gate); anything else takes the compiled regions.
"""

import torch
import triton
import triton.language as tl

from primus.backends.megatron.core.extensions._triton.direct_launch import direct_launch

__all__ = [
    "takes",
    "takes_o_norm_gate",
    "takes_o_norm_gate_mx",
    "centered_norm_fwd",
    "gated_residual_fwd",
    "o_norm_gate",
    "o_norm_gate_mx",
]

_MAX_WIDTH = 16384


def _enabled() -> bool:
    from primus.core.utils.gpu_arch import is_gfx1250

    return is_gfx1250()


def takes(x: torch.Tensor) -> bool:
    """Whether :func:`centered_norm_fwd` / :func:`gated_residual_fwd` run rows of ``x``: bf16 on a gfx1250, a
    power-of-two width up to 16384, a 32-bit index space."""
    if not (x.is_cuda and x.dtype == torch.bfloat16 and x.dim() >= 1 and x.numel() > 0):
        return False
    h = x.shape[-1]
    return 256 <= h <= _MAX_WIDTH and h & (h - 1) == 0 and (x.numel() // h + 8192) * h < 2**31 and _enabled()


def takes_o_norm_gate(x: torch.Tensor, gate: torch.Tensor, head_dim: int) -> bool:
    """Whether :func:`o_norm_gate` runs ``x`` / ``gate``: bf16 on a gfx1250, the gate of ``x``'s size, a power-of-two
    head dim from 16 to 256."""
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and gate.dtype == torch.bfloat16
        and gate.numel() == x.numel() > 0
        and 16 <= head_dim <= 256
        and head_dim & (head_dim - 1) == 0
        and x.shape[-1] % head_dim == 0
        and x.numel() < 2**31
        and _enabled()
    )


_CUS = {}


def _num_cus(device) -> int:
    n = _CUS.get(device)
    if n is None:
        n = _CUS[device] = torch.cuda.get_device_properties(device).multi_processor_count
    return n


@triton.jit
def _centered_gain(W, GAIN, cols, pid):
    # 1 + w rounded in w's dtype, as centered_gain
    w = tl.load(W + cols)
    gain = (w.to(tl.float32) + 1.0).to(W.dtype.element_ty).to(tl.float32)
    if pid == 0:
        tl.store(GAIN + cols, gain)
    return gain


@direct_launch
@triton.jit
def _centered_fwd_kernel(X, W, GAIN, Y, n_rows, eps, H: tl.constexpr):
    cols = tl.arange(0, H)
    pid, nprog = tl.program_id(0), tl.num_programs(0)
    gain = _centered_gain(W, GAIN, cols, pid)
    x_next = tl.load(X + pid * H + cols)
    for row in range(pid, n_rows, nprog):
        x = x_next.to(tl.float32)
        nxt = row + nprog
        x_next = tl.load(X + nxt * H + cols, mask=(cols < H) & (nxt < n_rows), other=0.0)
        r = tl.rsqrt(tl.sum(x * x, axis=0) / H + eps)
        tl.store(Y + row * H + cols, (x * r * gain).to(Y.dtype.element_ty))


@triton.jit
def _gated_residual_row(
    b, res, alpha, beta, pg, eps, H: tl.constexpr, HAS_POST: tl.constexpr, OUT: tl.constexpr
):
    u = b.to(tl.float32)
    if HAS_POST:
        u = (u * pg).to(OUT).to(tl.float32)
    # the post-norm in fp64, rounded ONCE to OUT (round-to-nearest-even on the fp64 bits for bf16): an fp32 scale
    # (reduction order, approximate rsqrt) or an fp64 -> fp32 -> bf16 double rounding flips the post-norm at bf16
    # boundaries, and beta (~1) carries that flip straight into the output
    u64 = u.to(tl.float64)
    p64 = u64 * (1.0 / tl.sqrt(tl.sum(u64 * u64, axis=0) / H + eps))
    if OUT == tl.bfloat16:
        bits = p64.to(tl.int64, bitcast=True)
        bits = (bits + ((1 << 44) - 1) + ((bits >> 45) & 1)) & (-(1 << 45))
        post = bits.to(tl.float64, bitcast=True).to(tl.float32)
    else:
        post = p64.to(OUT).to(tl.float32)
    return (alpha * res.to(tl.float32) + beta * post).to(OUT)


@direct_launch
@triton.jit
def _gated_residual_fwd_kernel(
    B,
    RES,
    GATE,
    PW,
    PGAIN,
    Y,
    n_rows,
    temperature,
    eps,
    H: tl.constexpr,
    HAS_POST: tl.constexpr,
    STAGES: tl.constexpr,
):
    cols = tl.arange(0, H)
    w = tl.load(GATE + cols).to(tl.float32) / temperature
    beta = tl.sigmoid(w)
    alpha = tl.sqrt(tl.maximum(tl.sigmoid(-w) * (1.0 + beta), 1e-3))
    pid, nprog = tl.program_id(0), tl.num_programs(0)
    if HAS_POST:
        pg = _centered_gain(PW, PGAIN, cols, pid)
    else:
        pg = w
    if STAGES == 0:
        # the next row's loads issued by hand before this row's reduction
        b_next = tl.load(B + pid * H + cols)
        r_next = tl.load(RES + pid * H + cols)
        for row in range(pid, n_rows, nprog):
            b, res = b_next, r_next
            nxt = row + nprog
            m = (cols < H) & (nxt < n_rows)
            b_next = tl.load(B + nxt * H + cols, mask=m, other=0.0)
            r_next = tl.load(RES + nxt * H + cols, mask=m, other=0.0)
            y = _gated_residual_row(b, res, alpha, beta, pg, eps, H, HAS_POST, Y.dtype.element_ty)
            tl.store(Y + row * H + cols, y)
    else:
        # Triton's loop pipeliner
        for row in tl.range(pid, n_rows, nprog, num_stages=STAGES):
            b = tl.load(B + row * H + cols)
            res = tl.load(RES + row * H + cols)
            y = _gated_residual_row(b, res, alpha, beta, pg, eps, H, HAS_POST, Y.dtype.element_ty)
            tl.store(Y + row * H + cols, y)


# (programs per CU, warps[, loop pipeline stages]) by width, measured on gfx1250 at 4096 rows; for the gated residual
# also by post norm (weightless / input-scaled): stages 0 = the next row prefetched by hand
_CENTERED_CFG = {4096: (8, 4), 8192: (4, 4)}
_GATED_CFG = {(8192, False): (2, 16, 3), (8192, True): (2, 16, 0)}


def _rows(x):
    h = x.shape[-1]
    return x.reshape(-1, h).contiguous(), h


def centered_norm_fwd(x: torch.Tensor, weight: torch.Tensor, eps: float):
    """``centered_norm_math(x, centered_gain(weight), eps)`` and that gain (fp32), formed in the kernel. The caller
    checks :func:`takes`."""
    x2, h = _rows(x)
    n = x2.shape[0]
    per_cu, warps = _CENTERED_CFG.get(h, (4, 4))
    y = torch.empty_like(x2)
    gain = torch.empty(weight.shape, dtype=torch.float32, device=weight.device)
    grid = (min(n, per_cu * _num_cus(x.device)),)
    _centered_fwd_kernel[grid](x2, weight.contiguous(), gain, y, n, float(eps), H=h, num_warps=warps)
    return y.view(x.shape), gain


def gated_residual_fwd(branch, residual, gate, post_weight, temperature: float, eps: float):
    """``gated_residual_math(branch, residual, gate, centered_gain(post_weight), temperature, eps)`` and that gain
    (fp32, formed in the kernel; None for a weightless post norm, ``post_weight`` None). The caller checks
    :func:`takes` and the shapes.
    """
    b2, h = _rows(branch)
    r2 = residual.reshape(-1, h).contiguous()
    n = b2.shape[0]
    has_post = post_weight is not None
    per_cu, warps, stages = _GATED_CFG.get((h, has_post), (2, 16 if h >= 8192 else 8, 0))
    y = torch.empty_like(r2)
    gate = gate.contiguous()
    pw = post_weight.contiguous() if has_post else gate
    post_gain = (
        torch.empty(post_weight.shape, dtype=torch.float32, device=branch.device) if has_post else None
    )
    grid = (min(n, per_cu * _num_cus(branch.device)),)
    _gated_residual_fwd_kernel[grid](
        b2,
        r2,
        gate,
        pw,
        post_gain if has_post else gate,
        y,
        n,
        float(temperature),
        float(eps),
        H=h,
        HAS_POST=has_post,
        STAGES=stages,
        num_warps=warps,
    )
    return y.view(residual.shape), post_gain


@triton.jit
def _gate_offsets(rows, nh, npg, s_tok, s_grp, HD: tl.constexpr):
    # head row -> its gate in a [tokens, groups, npg * HD] view (row strides s_tok / s_grp)
    tok = rows // nh
    h = rows % nh
    base = tok.to(tl.int64) * s_tok + (h // npg).to(tl.int64) * s_grp + (h % npg) * HD
    return base[:, None] + tl.arange(0, HD)[None, :]


@direct_launch
@triton.jit
def _o_norm_gate_fwd_kernel(X, G, Y, eps, nh, npg, s_tok, s_grp, HD: tl.constexpr, HEADS: tl.constexpr):
    rows = tl.program_id(0) * HEADS + tl.arange(0, HEADS)
    off = rows[:, None] * HD + tl.arange(0, HD)[None, :]
    x = tl.load(X + off).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=1) / HD + eps)
    y = (x * r[:, None]).to(Y.dtype.element_ty).to(tl.float32)
    s = tl.sigmoid(tl.load(G + _gate_offsets(rows, nh, npg, s_tok, s_grp, HD)).to(tl.float32))
    tl.store(Y + off, (y * s).to(Y.dtype.element_ty))


@direct_launch
@triton.jit
def _o_norm_gate_bwd_kernel(
    X, G, GO, DX, DG, eps, nh, npg, s_tok, s_grp, HD: tl.constexpr, HEADS: tl.constexpr
):
    rows = tl.program_id(0) * HEADS + tl.arange(0, HEADS)
    off = rows[:, None] * HD + tl.arange(0, HD)[None, :]
    x = tl.load(X + off).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=1) / HD + eps)[:, None]
    n = x * r
    y = n.to(DX.dtype.element_ty).to(tl.float32)
    s = tl.sigmoid(tl.load(G + _gate_offsets(rows, nh, npg, s_tok, s_grp, HD)).to(tl.float32))
    go = tl.load(GO + off).to(tl.float32)
    # autograd rounds the gradients of the bf16 tensors: the gate and the head norm output
    tl.store(DG + off, (go * y * ((1.0 - s) * s)).to(DG.dtype.element_ty))
    dy = (go * s).to(DX.dtype.element_ty).to(tl.float32)
    m = tl.sum(dy * n, axis=1)[:, None] / HD
    tl.store(DX + off, (r * (dy - n * m)).to(DX.dtype.element_ty))


def _heads_per_program(n_heads: int, head_dim: int) -> int:
    hp = max(1, 8192 // head_dim)  # one 8192-element tile per program
    while n_heads % hp:
        hp //= 2
    return hp


def _gate_rows(gate, n_heads, head_dim):
    """``gate`` as (tensor, heads per token, heads per group, token stride, group stride): a view
    [tokens, groups, heads per group * head_dim] of it read in place (the gate slice of a packed QKV), else a
    contiguous copy."""
    if gate.dim() >= 2 and gate.stride(-1) == 1 and gate.shape[-1] % head_dim == 0:
        try:
            g3 = gate.view(-1, gate.shape[-2], gate.shape[-1])
        except RuntimeError:
            g3 = None
        if g3 is not None and n_heads % g3.shape[0] == 0 and g3.stride(0) * g3.shape[0] < 2**31:
            return g3, n_heads // g3.shape[0], g3.shape[-1] // head_dim, g3.stride(0), g3.stride(1)
    g2 = gate.contiguous()
    return g2, n_heads, n_heads, n_heads * head_dim, 0


def _mx_quantizer():
    """Primus-Turbo's gfx1250 MXFP8 quantizer module when it has the fused o_norm gate, else None."""
    try:
        from primus_turbo.flydsl.quantization.gfx1250 import mxfp8_quant_kernel
    except ImportError:
        return None
    return mxfp8_quant_kernel if hasattr(mxfp8_quant_kernel, "o_norm_gate_quant_mxfp8") else None


def _mx_gate(g2, gate_rows, tokens):
    """The gate (``_gate_rows``) as Primus-Turbo's fused o_norm gate reads it, 64-element heads: (token rows, heads
    per group, group stride); a token's heads one after another are one group."""
    npg, s_grp = gate_rows[1], gate_rows[3]
    if g2.dim() != 3:  # a contiguous copy
        g2 = g2.view(tokens, -1)
        return g2, g2.shape[1] // 64, g2.shape[1]
    if s_grp == npg * 64:
        return g2, g2.shape[1] * npg, g2.shape[1] * s_grp
    return g2, npg, s_grp


def takes_o_norm_gate_mx(x: torch.Tensor, gate: torch.Tensor, head_dim: int) -> bool:
    """Whether :func:`o_norm_gate_mx` runs ``x`` / ``gate`` (which :func:`takes_o_norm_gate` takes): 64-element heads,
    rows of a multiple of 128, an even number of heads per gate group, Primus-Turbo's fused o_norm gate present.
    """
    k = x.shape[-1]
    if head_dim != 64 or k % 128 or _mx_quantizer() is None:
        return False
    n_heads = x.numel() // head_dim
    g2, *gate_rows = _gate_rows(gate, n_heads, head_dim)
    return _mx_gate(g2, gate_rows, x.numel() // k)[1] % 2 == 0


class _ONormGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, head_dim, eps, mx=False):
        x2 = x.contiguous()
        n_heads = x2.numel() // head_dim
        hp = _heads_per_program(n_heads, head_dim)
        g2, *gate_rows = _gate_rows(gate, n_heads, head_dim)
        y = torch.empty_like(x2)
        if mx:
            k = x2.shape[-1]
            q = _mx_quantizer()
            g, npg, s_grp = _mx_gate(g2, gate_rows, x2.numel() // k)
            copies = q.o_norm_gate_quant_mxfp8(
                x2.view(-1, k), g, npg, s_grp, float(eps), layout=q.SHUF_ROW | q.SHUF_COL
            )
            ctx.mark_non_differentiable(*copies)
        else:
            _o_norm_gate_fwd_kernel[(n_heads // hp,)](
                x2,
                g2,
                y,
                float(eps),
                *gate_rows,
                HD=head_dim,
                HEADS=hp,
                num_warps=8 if hp * head_dim >= 8192 else 4,
            )
        ctx.save_for_backward(x2, g2)
        ctx.head_dim, ctx.eps, ctx.hp = head_dim, eps, hp
        ctx.gate_shape, ctx.gate_rows = gate.shape, gate_rows
        return (y.view(x.shape), *copies) if mx else y.view(x.shape)

    @staticmethod
    def backward(ctx, go, *_):
        x2, g2 = ctx.saved_tensors
        hp = ctx.hp
        dx, dg = torch.empty_like(x2), torch.empty(ctx.gate_shape, dtype=g2.dtype, device=g2.device)
        _o_norm_gate_bwd_kernel[(x2.numel() // ctx.head_dim // hp,)](
            x2,
            g2,
            go.contiguous(),
            dx,
            dg,
            float(ctx.eps),
            *ctx.gate_rows,
            HD=ctx.head_dim,
            HEADS=hp,
            num_warps=8 if hp * ctx.head_dim >= 8192 else 4,
        )
        return dx.view(go.shape), dg, None, None, None


def o_norm_gate(x: torch.Tensor, gate: torch.Tensor, head_dim: int, eps: float) -> torch.Tensor:
    """``o_norm_gate_math(x, gate, head_dim, eps)`` with its backward (one Triton kernel each). The caller checks
    :func:`takes_o_norm_gate`."""
    return _ONormGate.apply(x, gate, head_dim, eps)


def o_norm_gate_mx(x: torch.Tensor, gate: torch.Tensor, head_dim: int, eps: float):
    """:func:`o_norm_gate` for an MXFP8 GEMM: ``(y, (q_row, s_row, q_col, s_col))``, the copies being
    ``quant_mxfp8(y.view(-1, K), layout=SHUF_ROW | SHUF_COL)``'s, byte for byte and in its allocations, written by
    Primus-Turbo's fused o_norm gate; ``y`` carries the autograd edge only (its bytes are not written), the backward
    is :func:`o_norm_gate`'s. The caller checks :func:`takes_o_norm_gate` and :func:`takes_o_norm_gate_mx`."""
    y, *copies = _ONormGate.apply(x, gate, head_dim, eps, True)
    return y, tuple(copies)
