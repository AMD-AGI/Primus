###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
MXFP6 fusions of the Flux blocks, on the MXFP6 local-spec linears (``primus_turbo_mxfp6_local``).

The generic MXFP6 layers -- the linear, the fused MLP, per-direction precision, the weight-gradient modes
and the packing and GEMM-layout helpers -- stay in ``primus_turbo_mxfp6_local``. This module holds what
only the Flux blocks use:

- ``mark_joint_fp4_forwards``: the joint-block linears that ``mxfp6_fwd_fp4_joint_mlp`` (``_parts``) and
  ``mxfp6_fwd_fp4_joint_txt_proj`` move to the MXFP4 forward (``MMDiTLayer`` calls it when it is built).
- The attention prologue (``mxfp6_fused_qkv``, ``mxfp6_strided_v``, ``mxfp6_joint_qkv``): the QKV projection,
  QK RMSNorm and RoPE as one autograd Function per stream (``mxfp6_qkv_norm_rope``) or for both streams of a
  joint block (``mxfp6_joint_qkv_norm_rope``).

Every key is opt-in (``BaseDiffusionConfig``) and off by default; the Flux attention modules and layer specs
import this module only when one is set.
"""

import inspect

import torch

from primus.backends.megatron.core.extensions.mxfp6_precision import joint_mlp_parts
from primus.backends.megatron.core.extensions.primus_turbo_mxfp6_local import (
    _GRAN_VALUE,
    WGRAD_RETURN,
    MXFP6ColumnParallelLinear,
    MXFP6RowParallelLinear,
    _forward_gemm,
    _gemm_bias,
    _linear_layouts,
    _pack,
    _precision,
    _require_fp4_turbo,
    _role,
    _select_wgrad_mode,
    _wgrad,
    gemm_fp6_impl,
    gemm_fp6_out_impl,
)

# ---------------------------------------------------------------------------
# Which linears run the MXFP4 forward (mxfp6_fwd_fp4_joint_*)
# ---------------------------------------------------------------------------


def mark_joint_fp4_forwards(img_mlp, txt_mlp, txt_proj, config) -> list:
    """Set ``_mxfp6_fwd_fp4`` on a Flux joint block's MXFP6 linears that the config moves to the MXFP4
    forward: the stream MLPs' fc1 / fc2 named by ``mxfp6_fwd_fp4_joint_mlp`` (``_parts``), and the
    text stream's attention out-projection under ``mxfp6_fwd_fp4_joint_txt_proj``. ``None`` for a
    module the block does not have (the last joint block has no text MLP or out-projection).
    Returns the linears marked."""
    marked = []
    if getattr(config, "mxfp6_fwd_fp4_joint_mlp", False):
        parts = joint_mlp_parts(getattr(config, "mxfp6_fwd_fp4_joint_mlp_parts", "all"))
        for stream, mlp in (("img", img_mlp), ("txt", txt_mlp)):
            if mlp is None:
                continue
            for fc in ("fc1", "fc2"):
                if f"{stream}_{fc}" in parts:
                    marked.append(getattr(mlp, f"linear_{fc}"))
    if getattr(config, "mxfp6_fwd_fp4_joint_txt_proj", False) and txt_proj is not None:
        marked.append(txt_proj)
    for linear in marked:
        if not isinstance(linear, (MXFP6ColumnParallelLinear, MXFP6RowParallelLinear)):
            raise ValueError(
                f"mxfp6_fwd_fp4_joint_*: {type(linear).__name__} is not an MXFP6 linear (needs fp6='mxfp6')."
            )
        _require_fp4_turbo(type(linear).__name__)
        linear._mxfp6_fwd_fp4 = True
    return marked


# ---------------------------------------------------------------------------
# Attention QKV: projection + QK RMSNorm + RoPE as one op (mxfp6_fused_qkv)
# ---------------------------------------------------------------------------
#
# Flux normalizes q and k of every head (RMSNorm over head_dim) and rotates them (interleaved RoPE)
# between the QKV projection and the attention. Split across modules, the backward writes
# d(mixed_qkv) -- the norm and rotation backward of q and k next to dv -- in bf16 for the
# projection's packer to read straight back. One autograd Function over projection -> norm -> RoPE
# lets the packer compute d(mixed_qkv) while it stages it (Primus-Turbo's QK-norm + RoPE prologue,
# ``quantize_mxfp6_qk_norm_rope_bwd``), from mixed_qkv (saved anyway: the norm's input), dq / dk / dv,
# the RoPE table, the norm weights and the norm's rstd. The forward is the projection GEMM and the
# fused Triton norm + RoPE (Primus-Turbo's ``dit_qk_norm_rope`` with ``return_rstd=True``, which also
# stores the rstd the prologue needs); only where the backward's gradient lives changes.
# The norm weights' gradients come back as packer partials (their source tensor is never written).
#
# The joint blocks' variant (``mxfp6_joint_qkv``) projects both streams into one [m_a + m_b, n]
# buffer and normalizes / rotates each stream into its half of joint q / k tensors, so the three
# torch.cat calls of the joint attention have nothing left to do; v is one strided view of the joint
# buffer. The backward runs per stream (each has its own norm weights, table and rstd).
#
# Same arithmetic, layouts and reductions as the MXFP6 / MXFP4 Flux recipe's MXFP6QKVNormRopeFunction /
# MXFP6JointQKVFunction with its small-gradient routing off: the norm weights' and the QKV bias's
# gradients go back through autograd.

try:  # a Primus-Turbo with the QK-norm + RoPE packer prologue
    from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
        quantize_mxfp6_qk_norm_rope_bwd,
    )
except ImportError:
    quantize_mxfp6_qk_norm_rope_bwd = None

try:  # a Primus-Turbo with the DiT QK-norm + RoPE Triton op
    from primus_turbo.pytorch.ops import dit_qk_norm_rope, dit_qk_norm_rope_cos_sin
except ImportError as exc:  # an older one, or no triton
    dit_qk_norm_rope = dit_qk_norm_rope_cos_sin = None
    _qk_norm_rope_import_error = exc


def _dit_returns_rstd() -> bool:
    """Whether ``dit_qk_norm_rope`` can return the norm's rstd (``return_rstd``): older ones cannot."""
    if dit_qk_norm_rope is None:
        return False
    try:
        return "return_rstd" in inspect.signature(dit_qk_norm_rope).parameters
    except (TypeError, ValueError):
        return False


# The prologue's tile width is head_dim.
QKV_PROLOGUE_HEAD_DIM = 128


def qkv_prologue_unavailable_reason() -> str:
    """Why this Primus-Turbo cannot run the fused QKV backward, or ``""``."""
    if quantize_mxfp6_qk_norm_rope_bwd is None:
        return "this Primus-Turbo has no QK-norm + RoPE packer prologue (quantize_mxfp6_qk_norm_rope_bwd)"
    if dit_qk_norm_rope is None:
        return f"this Primus-Turbo has no dit_qk_norm_rope ({_qk_norm_rope_import_error})"
    if not _dit_returns_rstd():
        return "this Primus-Turbo's dit_qk_norm_rope has no return_rstd (the packer prologue needs the rstd)"
    return ""


def _qkv_grads(grads, rows: int, width: int, dtype):
    """dq / dk / dv as the prologue reads them: ``[rows, heads * head_dim]`` contiguous, ``dtype``."""
    out = []
    for g in grads:
        if g.dtype != dtype:
            g = g.to(dtype)
        out.append(g.contiguous().reshape(rows, width))
    return out


def _qkv_backward(saved, grads, mode, weight, mnk, layouts, out_dtype, want_bias_grad):
    """One stream's backward: the prologue pack of d(mixed_qkv), dgrad, wgrad, bias and norm partials.

    ``saved`` = (mixed_qkv [m, n], wq, wk, cos, sin, q_rstd, k_rstd, a_col, a_col_s, b_col, b_col_s).
    Returns (grad_x 2-D, grad_w, col_sum or None, dwq partials, dwk partials)."""
    mixed_qkv, wq, wk, cos, sin, q_rstd, k_rstd, a_col, a_col_s, b_col, b_col_s = saved
    m, n, k = mnk
    _, dgrad, wgrad = layouts
    dq, dk, dv = _qkv_grads(grads, m, n // 3, mixed_qkv.dtype)
    g_row, g_row_s, g_col, g_col_s, col_sum, dwq, dwk = quantize_mxfp6_qk_norm_rope_bwd(
        mixed_qkv,
        dq,
        dk,
        dv,
        cos,
        sin,
        wq,
        wk,
        q_rstd,
        k_rstd,
        want_bias_grad,
        _role(dgrad, True),
        _role(wgrad, True),
    )
    # dgrad [m, k] = d(mixed_qkv) @ W; wgrad [n, k] = d(mixed_qkv)^T @ X.
    grad_x = gemm_fp6_impl(g_row, g_row_s, b_col, b_col_s, m, k, n, out_dtype, _GRAN_VALUE, layout=dgrad)
    grad_w = _wgrad(mode, weight, g_col, g_col_s, a_col, a_col_s, n, k, m, out_dtype, wgrad)
    return grad_x, grad_w, (col_sum if want_bias_grad else None), dwq, dwk


class MXFP6QKVNormRopeFunction(torch.autograd.Function):
    """``linear_qkv -> QK RMSNorm -> interleaved RoPE`` with MXFP6 GEMMs; returns ``(q, k, v)``.

    Forward: the QKV projection (bias in the GEMM), then the fused Triton norm + RoPE of q and k
    (``dit_qk_norm_rope``, with its rstd) on the ``[s, b, heads, 3 * head_dim]`` view of its output. ``v`` is a
    contiguous copy, or with ``strided_v`` the strided view of the projection output (the copy is
    then skipped; attention takes v with any row stride). Backward: d(mixed_qkv) is packed by
    Primus-Turbo's QK-norm + RoPE prologue without being written, then dgrad / wgrad as for
    ``MXFP6LinearFunction`` (same plan, same ``wgrad_mode`` handling, same ``precision`` bits).

    Args (forward): hidden_states ``[s, b, K]``, w_qkv ``[N, K]``, b_qkv ``[N]`` or None, wq / wk
    ``[head_dim]``, cos / sin ``[s * b, head_dim]`` (one row per token), eps, wgrad_mode,
    grad_enabled, operand_layout, precision, strided_v. Extra outputs (non-differentiable) carry what
    the backward saves.
    """

    @staticmethod
    def forward(
        hidden_states,
        w_qkv,
        b_qkv,
        wq,
        wk,
        cos,
        sin,
        eps,
        wgrad_mode,
        grad_enabled,
        operand_layout,
        precision,
        strided_v,
    ):
        out_dtype = hidden_states.dtype
        orig_shape = hidden_states.shape
        x = hidden_states.reshape(-1, orig_shape[-1])
        m, k = x.shape
        n = w_qkv.shape[0]
        d = wq.shape[0]
        h = n // (3 * d)
        fwd, dgrad, wgrad = _linear_layouts(operand_layout, m, n, k, b_qkv is not None, precision)
        a_row, a_row_s, a_col, a_col_s = _pack(x, grad_enabled, _role(fwd, True), _role(wgrad, False))
        b_row, b_row_s, b_col, b_col_s = _pack(w_qkv, grad_enabled, _role(fwd, False), _role(dgrad, False))
        mixed_qkv = _forward_gemm(
            a_row, a_row_s, b_row, b_row_s, m, n, k, out_dtype, _gemm_bias(b_qkv, out_dtype), fwd
        )

        qkv = mixed_qkv.reshape(*orig_shape[:-1], h, 3 * d)
        # round_normed=False: the norm is rounded once, after the RoPE. With strided_v, v is a view of a
        # tensor made here (not of an input), and grad mode is off inside forward, so no second autograd path
        # appears.
        q, k_out, v, q_rstd, k_rstd = dit_qk_norm_rope(
            qkv,
            wq,
            wk,
            cos,
            sin,
            eps,
            layout="sbhd",
            rope="interleaved",
            round_normed=False,
            v_out="none" if strided_v else "copy",
            return_rstd=True,
        )
        return q, k_out, v, mixed_qkv, q_rstd, k_rstd, a_col, a_col_s, b_col, b_col_s

    @staticmethod
    def setup_context(ctx, inputs, output):
        (
            hidden_states,
            w_qkv,
            b_qkv,
            wq,
            wk,
            cos,
            sin,
            eps,
            wgrad_mode,
            grad_enabled,
            operand_layout,
            precision,
            _sv,
        ) = inputs
        if not grad_enabled:
            return
        _, _, _, mixed_qkv, q_rstd, k_rstd, *blobs = output
        ctx.mark_non_differentiable(mixed_qkv, q_rstd, k_rstd, *blobs)
        ctx.wgrad_mode = wgrad_mode
        ctx.out_dtype = hidden_states.dtype
        ctx.orig_shape = hidden_states.shape
        ctx.bias_dtype = None if b_qkv is None else b_qkv.dtype
        ctx.mnk = (hidden_states.numel() // hidden_states.shape[-1], w_qkv.shape[0], hidden_states.shape[-1])
        ctx.layouts = _linear_layouts(operand_layout, *ctx.mnk, b_qkv is not None, precision)
        extra = (w_qkv,) if wgrad_mode != WGRAD_RETURN else ()
        ctx.save_for_backward(mixed_qkv, wq, wk, cos, sin, q_rstd, k_rstd, *blobs, *extra)

    @staticmethod
    def backward(ctx, dq, dk, dv, *_):
        saved = ctx.saved_tensors
        weight = saved[11] if len(saved) > 11 else None
        want_bias_grad = ctx.needs_input_grad[2]
        grad_x, grad_w, col_sum, dwq, dwk = _qkv_backward(
            saved[:11],
            (dq, dk, dv),
            ctx.wgrad_mode,
            weight,
            ctx.mnk,
            ctx.layouts,
            ctx.out_dtype,
            want_bias_grad,
        )
        wq, wk = saved[1], saved[2]
        grad_b = col_sum.sum(0).to(ctx.bias_dtype) if want_bias_grad else None
        # The norm weight is shared by every head: its gradient reduces over rows and heads.
        grad_wq = dwq.sum((0, 1)).to(wq.dtype) if ctx.needs_input_grad[3] else None
        grad_wk = dwk.sum((0, 1)).to(wk.dtype) if ctx.needs_input_grad[4] else None
        return (grad_x.reshape(ctx.orig_shape), grad_w, grad_b, grad_wq, grad_wk) + (None,) * 8


class MXFP6JointQKVFunction(torch.autograd.Function):
    """Both joint-block streams' ``MXFP6QKVNormRopeFunction`` with joint outputs: ``(q, k, v)`` over the
    joint sequence ``[a; b]`` (stream ``a``, the text / added stream, leads -- the order of the joint
    attention's ``torch.cat``).

    The two projections write the two halves of one ``[m_a + m_b, N]`` buffer (each with its own bias
    in the GEMM), and one ``dit_qk_norm_rope`` call (stream ``a`` as its text stream) writes joint q / k / v
    and the rstd of both streams (stream ``a`` first); v is one strided view over both streams. Each stream keeps its own weights and norm weights;
    the RoPE table is the joint one, stream ``a``'s positions first. The backward runs per stream on the joint
    gradients' halves. Args: per stream ``x``, ``w``, ``b``, ``wq``, ``wk`` (a then b), the joint ``cos`` /
    ``sin``, then eps, the two wgrad modes, grad_enabled, operand_layout, precision.
    """

    @staticmethod
    def forward(
        x_a,
        x_b,
        w_a,
        w_b,
        b_a,
        b_b,
        wq_a,
        wk_a,
        wq_b,
        wk_b,
        cos,
        sin,
        eps,
        mode_a,
        mode_b,
        grad_enabled,
        operand_layout,
        precision,
    ):
        out_dtype = x_a.dtype
        xa = x_a.reshape(-1, x_a.shape[-1])
        xb = x_b.reshape(-1, x_b.shape[-1])
        m_a, k = xa.shape
        m_b = xb.shape[0]
        n = w_a.shape[0]
        d = wq_a.shape[0]
        h = n // (3 * d)
        mixed_qkv = torch.empty(m_a + m_b, n, device=xa.device, dtype=out_dtype)
        blobs = []
        for x, w, b, rows in ((xa, w_a, b_a, slice(0, m_a)), (xb, w_b, b_b, slice(m_a, m_a + m_b))):
            m = x.shape[0]
            fwd, dgrad, wgrad = _linear_layouts(operand_layout, m, n, k, b is not None, precision)
            a_row, a_row_s, a_col, a_col_s = _pack(x, grad_enabled, _role(fwd, True), _role(wgrad, False))
            b_row, b_row_s, b_col, b_col_s = _pack(w, grad_enabled, _role(fwd, False), _role(dgrad, False))
            gemm_fp6_out_impl(
                a_row,
                a_row_s,
                b_row,
                b_row_s,
                mixed_qkv[rows],
                m,
                n,
                k,
                _GRAN_VALUE,
                _gemm_bias(b, out_dtype),
                False,
                layout=fwd,
            )
            blobs += [a_col, a_col_s, b_col, b_col_s]

        s_a, s_b, batch = x_a.shape[0], x_b.shape[0], x_a.shape[1]
        qkv = mixed_qkv.reshape(s_a + s_b, batch, h, 3 * d)
        # Both streams in one call: stream a (text) leads the joint sequence, as in the joint attention's cat.
        # v_out="none": the joint v is one strided view of the joint buffer (the two streams are adjacent slices
        # of it), so attention reads v in place.
        q, k_out, v, q_rstd, k_rstd = dit_qk_norm_rope(
            qkv[s_a:],
            wq_b,
            wk_b,
            cos,
            sin,
            eps,
            layout="sbhd",
            rope="interleaved",
            round_normed=False,
            txt_qkv=qkv[:s_a],
            w_txt_q=wq_a,
            w_txt_k=wk_a,
            v_out="none",
            return_rstd=True,
        )
        return (q, k_out, v, mixed_qkv, q_rstd, k_rstd, *blobs)

    @staticmethod
    def setup_context(ctx, inputs, output):
        (
            x_a,
            x_b,
            w_a,
            w_b,
            b_a,
            b_b,
            wq_a,
            wk_a,
            wq_b,
            wk_b,
            cos,
            sin,
            eps,
            mode_a,
            mode_b,
            grad_enabled,
            operand_layout,
            precision,
        ) = inputs
        if not grad_enabled:
            return
        mixed_qkv, *rest = output[3:]
        ctx.mark_non_differentiable(mixed_qkv, *rest)
        ctx.modes = (mode_a, mode_b)
        ctx.out_dtype = x_a.dtype
        ctx.shapes = (x_a.shape, x_b.shape)
        ctx.s_a = x_a.shape[0]
        n, k = w_a.shape
        ma, mb = x_a.numel() // k, x_b.numel() // k
        ctx.mnk = ((ma, n, k), (mb, n, k))
        ctx.layouts = (
            _linear_layouts(operand_layout, ma, n, k, b_a is not None, precision),
            _linear_layouts(operand_layout, mb, n, k, b_b is not None, precision),
        )
        ctx.bias_dtypes = (None if b_a is None else b_a.dtype, None if b_b is None else b_b.dtype)
        weights = tuple(w for w, mode in ((w_a, mode_a), (w_b, mode_b)) if mode != WGRAD_RETURN)
        ctx.save_for_backward(wq_a, wk_a, wq_b, wk_b, cos, sin, mixed_qkv, *rest, *weights)

    @staticmethod
    def backward(ctx, dq, dk, dv, *_):
        (
            wq_a,
            wk_a,
            wq_b,
            wk_b,
            cos,
            sin,
            mixed_qkv,
            q_rstd,
            k_rstd,
            *rest,
        ) = ctx.saved_tensors
        blobs, weights = rest[:8], list(rest[8:])
        (ma, n, k), (mb, _, _) = ctx.mnk
        # The op's rstd are [(m_a + m_b) * heads], stream a's rows first.
        heads = n // (3 * wq_a.shape[0])
        ra, rb = slice(0, ma * heads), slice(ma * heads, None)
        # The joint table's rows are (position, batch element): stream a's are the first m_a, b's the rest.
        ca, cb = slice(0, ma), slice(ma, None)
        s_a = ctx.s_a
        grads = tuple(g.contiguous() for g in (dq, dk, dv))
        outs = []
        streams = (
            (slice(0, s_a), slice(0, ma), wq_a, wk_a, cos[ca], sin[ca], q_rstd[ra], k_rstd[ra], blobs[:4], 0),
            (
                slice(s_a, None),
                slice(ma, ma + mb),
                wq_b,
                wk_b,
                cos[cb],
                sin[cb],
                q_rstd[rb],
                k_rstd[rb],
                blobs[4:],
                1,
            ),
        )
        for seq, rows, wq, wk, cos, sin, q_rstd, k_rstd, packs, i in streams:
            mode = ctx.modes[i]
            weight = weights.pop(0) if mode != WGRAD_RETURN else None
            want_bias_grad = ctx.needs_input_grad[4 + i]
            grad_x, grad_w, col_sum, dwq, dwk = _qkv_backward(
                (mixed_qkv[rows], wq, wk, cos, sin, q_rstd, k_rstd, *packs),
                tuple(g[seq] for g in grads),
                mode,
                weight,
                ctx.mnk[i],
                ctx.layouts[i],
                ctx.out_dtype,
                want_bias_grad,
            )
            outs.append(
                (
                    grad_x.reshape(ctx.shapes[i]),
                    grad_w,
                    col_sum.sum(0).to(ctx.bias_dtypes[i]) if want_bias_grad else None,
                    dwq.sum((0, 1)).to(wq.dtype) if ctx.needs_input_grad[6 + 2 * i] else None,
                    dwk.sum((0, 1)).to(wk.dtype) if ctx.needs_input_grad[7 + 2 * i] else None,
                )
            )
        (gx_a, gw_a, gb_a, gwq_a, gwk_a), (gx_b, gw_b, gb_b, gwq_b, gwk_b) = outs
        return (gx_a, gx_b, gw_a, gw_b, gb_a, gb_b, gwq_a, gwk_a, gwq_b, gwk_b) + (None,) * 8


def mxfp6_qkv_norm_rope(linear, hidden_states, q_norm, k_norm, freqs, strided_v: bool):
    """``(q, k, v)`` of an attention's MXFP6 ``linear_qkv`` + QK RMSNorm + RoPE (``MXFP6QKVNormRopeFunction``).

    ``freqs``: this stream's RoPE frequencies ``[s, b, 1, head_dim]``. The caller has checked the module
    (``fused_qkv_unusable_reason``) and the step's tensors."""
    cos, sin = dit_qk_norm_rope_cos_sin(freqs, hidden_states.dtype)
    mode = _select_wgrad_mode(linear._mxfp6_fuse_wgrad, linear._mxfp6_overwrite_allowed, linear.weight)
    return MXFP6QKVNormRopeFunction.apply(
        hidden_states,
        linear.weight,
        linear.bias,
        q_norm.weight,
        k_norm.weight,
        cos,
        sin,
        q_norm.eps,
        mode,
        torch.is_grad_enabled(),
        linear._mxfp6_operand_layout,
        _precision(linear),
        strided_v,
    )[:3]


def joint_qkv_pair_ok(linear_a, linear_b, x_a, x_b) -> bool:
    """Whether the two streams can share one projection buffer: same weight shape, same layer
    settings, inputs that differ in sequence length only."""
    return (
        linear_a.weight.shape == linear_b.weight.shape
        and x_a.shape[1:] == x_b.shape[1:]
        and linear_a._mxfp6_operand_layout == linear_b._mxfp6_operand_layout
        and _precision(linear_a) == _precision(linear_b)
    )


def mxfp6_joint_qkv_norm_rope(linear_a, linear_b, x_a, x_b, norms_a, norms_b, freqs):
    """Joint ``(q, k, v)`` over ``[a; b]`` of both streams' QKV + norm + RoPE (``MXFP6JointQKVFunction``).
    ``norms_*`` = (q_norm, k_norm) of the stream, ``freqs`` the RoPE frequencies ``[s_a + s_b, b, 1, head_dim]``
    over the joint sequence."""
    cos, sin = dit_qk_norm_rope_cos_sin(freqs, x_a.dtype)
    mode_a = _select_wgrad_mode(
        linear_a._mxfp6_fuse_wgrad, linear_a._mxfp6_overwrite_allowed, linear_a.weight
    )
    mode_b = _select_wgrad_mode(
        linear_b._mxfp6_fuse_wgrad, linear_b._mxfp6_overwrite_allowed, linear_b.weight
    )
    return MXFP6JointQKVFunction.apply(
        x_a,
        x_b,
        linear_a.weight,
        linear_b.weight,
        linear_a.bias,
        linear_b.bias,
        norms_a[0].weight,
        norms_a[1].weight,
        norms_b[0].weight,
        norms_b[1].weight,
        cos,
        sin,
        norms_a[0].eps,
        mode_a,
        mode_b,
        torch.is_grad_enabled(),
        linear_a._mxfp6_operand_layout,
        _precision(linear_a),
    )[:3]
