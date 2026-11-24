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
- The out-projection fusions (``mxfp6_shared_grad_pack``, ``mxfp6_gate_mul_pack``,
  ``mxfp6_single_linear2_cat``, ``mxfp6_joint_proj``): a single block's MLP and attention out-projection
  as one Function (``mlp_proj_shared``, ``mlp_proj_gated``), a joint block's two out-projections as one
  (``mxfp6_joint_proj``).

With ``mxfp6_fused_small_grads`` these Functions also write the gradients they reduce themselves (the QKV
bias, the QK-norm weights, the single block's biases) into ``main_grad`` (``_qkv_small_modes``, and the
generic ``_small_grad_mode`` / ``_small_grad``).

Every key is opt-in (``BaseDiffusionConfig``) and off by default; the Flux attention modules and layer specs
import this module only when one is set.
"""

import inspect
import warnings

import torch

from primus.backends.megatron.core.extensions.mxfp6_precision import joint_mlp_parts
from primus.backends.megatron.core.extensions.primus_turbo_mxfp6_local import (
    _GRAN_VALUE,
    AITER,
    MXFP6_ALIGNMENT,
    TILESCALE,
    WGRAD_RETURN,
    MXFP6ColumnParallelLinear,
    MXFP6FusedMLP,
    MXFP6RowParallelLinear,
    _backend_value,
    _forward_gemm,
    _gemm_bias,
    _linear_bwd,
    _linear_fwd,
    _linear_layouts,
    _mlp_bwd,
    _mlp_fwd,
    _mlp_layouts,
    _mlp_precision,
    _pack,
    _pack_grad,
    _precision,
    _require_fp4_turbo,
    _role,
    _select_wgrad_mode,
    _small_grad,
    _small_grad_mode,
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


# Packed per-parameter small-gradient modes of one QKV stream (an int, so it traces): the QKV bias, the
# q norm weight and the k norm weight, two bits each; a joint call carries stream b's six bits above a's.
_SMALL_BIAS, _SMALL_WQ, _SMALL_WK = 0, 2, 4


def _small_mode(modes: int, shift: int) -> int:
    return (modes >> shift) & 3


def _qkv_small_modes(linear, q_norm_weight, k_norm_weight) -> int:
    """``_small_grad_mode`` of one QKV stream's bias and norm weights, packed (``_SMALL_*``)."""
    return (
        (_small_grad_mode(linear, linear.bias) << _SMALL_BIAS)
        | (_small_grad_mode(linear, q_norm_weight) << _SMALL_WQ)
        | (_small_grad_mode(linear, k_norm_weight) << _SMALL_WK)
    )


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
# MXFP6JointQKVFunction. The norm weights' and the QKV bias's gradients go back through autograd, or with
# mxfp6_fused_small_grads into their main_grad (``small_modes``, ``_qkv_small_modes``) as the recipe's
# fused_small_grads writes them.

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
    grad_x = gemm_fp6_impl(
        g_row,
        g_row_s,
        b_col,
        b_col_s,
        m,
        k,
        n,
        out_dtype,
        _GRAN_VALUE,
        layout=dgrad,
        default_backend=_backend_value(),
    )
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
    grad_enabled, operand_layout, precision, strided_v, small_modes (``_qkv_small_modes``: where the bias's
    and the norm weights' gradients go). Extra outputs (non-differentiable) carry what the backward saves.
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
        small_modes=0,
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
            *rest,
        ) = inputs
        ctx.n_inputs = len(inputs)
        if not grad_enabled:
            return
        small_modes = rest[0] if rest else 0
        _, _, _, mixed_qkv, q_rstd, k_rstd, *blobs = output
        ctx.mark_non_differentiable(mixed_qkv, q_rstd, k_rstd, *blobs)
        ctx.wgrad_mode = wgrad_mode
        ctx.small_modes = small_modes
        ctx.out_dtype = hidden_states.dtype
        ctx.orig_shape = hidden_states.shape
        ctx.bias_dtype = None if b_qkv is None else b_qkv.dtype
        ctx.mnk = (hidden_states.numel() // hidden_states.shape[-1], w_qkv.shape[0], hidden_states.shape[-1])
        ctx.layouts = _linear_layouts(operand_layout, *ctx.mnk, b_qkv is not None, precision)
        ctx.has_weight = wgrad_mode != WGRAD_RETURN
        # The bias rides along when the backward writes its main_grad (wq / wk are saved anyway).
        ctx.has_bias = _small_mode(small_modes, _SMALL_BIAS) != WGRAD_RETURN
        extra = ((w_qkv,) if ctx.has_weight else ()) + ((b_qkv,) if ctx.has_bias else ())
        ctx.save_for_backward(mixed_qkv, wq, wk, cos, sin, q_rstd, k_rstd, *blobs, *extra)

    @staticmethod
    def backward(ctx, dq, dk, dv, *_):
        saved = ctx.saved_tensors
        extra = list(saved[11:])
        weight = extra.pop(0) if ctx.has_weight else None
        bias = extra.pop(0) if ctx.has_bias else None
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
        modes = ctx.small_modes
        grad_b = (
            _small_grad(_small_mode(modes, _SMALL_BIAS), bias, col_sum, 0, ctx.bias_dtype)
            if want_bias_grad
            else None
        )
        # The norm weight is shared by every head: its gradient reduces over rows and heads.
        grad_wq = (
            _small_grad(_small_mode(modes, _SMALL_WQ), wq, dwq, (0, 1), wq.dtype)
            if ctx.needs_input_grad[3]
            else None
        )
        grad_wk = (
            _small_grad(_small_mode(modes, _SMALL_WK), wk, dwk, (0, 1), wk.dtype)
            if ctx.needs_input_grad[4]
            else None
        )
        return (grad_x.reshape(ctx.orig_shape), grad_w, grad_b, grad_wq, grad_wk) + (None,) * (
            ctx.n_inputs - 5
        )


class MXFP6JointQKVFunction(torch.autograd.Function):
    """Both joint-block streams' ``MXFP6QKVNormRopeFunction`` with joint outputs: ``(q, k, v)`` over the
    joint sequence ``[a; b]`` (stream ``a``, the text / added stream, leads -- the order of the joint
    attention's ``torch.cat``).

    The two projections write the two halves of one ``[m_a + m_b, N]`` buffer (each with its own bias
    in the GEMM), and one ``dit_qk_norm_rope`` call (stream ``a`` as its text stream) writes joint q / k / v
    and the rstd of both streams (stream ``a`` first); v is one strided view over both streams. Each stream keeps its own weights and norm weights;
    the RoPE table is the joint one, stream ``a``'s positions first. The backward runs per stream on the joint
    gradients' halves. Args: per stream ``x``, ``w``, ``b``, ``wq``, ``wk`` (a then b), the joint ``cos`` /
    ``sin``, then eps, the two wgrad modes, grad_enabled, operand_layout, precision, small_modes (stream a's
    ``_qkv_small_modes``, stream b's shifted by 6).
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
        small_modes=0,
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
                default_backend=_backend_value(),
            )
            blobs += [a_col, a_col_s, b_col, b_col_s]

        s_a, s_b, batch = x_a.shape[0], x_b.shape[0], x_a.shape[1]
        qkv = mixed_qkv.reshape(s_a + s_b, batch, h, 3 * d)
        # Both streams in one call: stream a (text) leads the joint sequence, as in the joint attention's cat. The
        # joint buffer holds both streams (text first), which is what ``txt_seq_len`` names: with it
        # v_out="none" returns the joint v as one strided view of the buffer, so attention reads v in place.
        q, k_out, v, q_rstd, k_rstd = dit_qk_norm_rope(
            qkv,
            wq_b,
            wk_b,
            cos,
            sin,
            eps,
            layout="sbhd",
            rope="interleaved",
            round_normed=False,
            txt_seq_len=s_a,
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
            *small,
        ) = inputs
        ctx.n_inputs = len(inputs)
        if not grad_enabled:
            return
        small_modes = small[0] if small else 0
        mixed_qkv, *rest = output[3:]
        ctx.mark_non_differentiable(mixed_qkv, *rest)
        ctx.modes = (mode_a, mode_b)
        ctx.small_modes = (small_modes & 63, small_modes >> 6)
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
        # The biases whose gradient the backward writes into main_grad (_SMALL_BIAS), a then b.
        biases = tuple(
            b
            for b, modes in ((b_a, ctx.small_modes[0]), (b_b, ctx.small_modes[1]))
            if _small_mode(modes, _SMALL_BIAS) != WGRAD_RETURN
        )
        ctx.save_for_backward(wq_a, wk_a, wq_b, wk_b, cos, sin, mixed_qkv, *rest, *weights, *biases)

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
        blobs, weights = rest[:8], list(rest[8:])  # the weights, then the biases (setup_context)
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
        n_weights = sum(mode != WGRAD_RETURN for mode in ctx.modes)
        biases = weights[n_weights:]
        weights = weights[:n_weights]
        for seq, rows, wq, wk, cos, sin, q_rstd, k_rstd, packs, i in streams:
            mode = ctx.modes[i]
            weight = weights.pop(0) if mode != WGRAD_RETURN else None
            small = ctx.small_modes[i]
            bias = biases.pop(0) if _small_mode(small, _SMALL_BIAS) != WGRAD_RETURN else None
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
                    (
                        _small_grad(_small_mode(small, _SMALL_BIAS), bias, col_sum, 0, ctx.bias_dtypes[i])
                        if want_bias_grad
                        else None
                    ),
                    (
                        _small_grad(_small_mode(small, _SMALL_WQ), wq, dwq, (0, 1), wq.dtype)
                        if ctx.needs_input_grad[6 + 2 * i]
                        else None
                    ),
                    (
                        _small_grad(_small_mode(small, _SMALL_WK), wk, dwk, (0, 1), wk.dtype)
                        if ctx.needs_input_grad[7 + 2 * i]
                        else None
                    ),
                )
            )
        (gx_a, gw_a, gb_a, gwq_a, gwk_a), (gx_b, gw_b, gb_b, gwq_b, gwk_b) = outs
        return (gx_a, gx_b, gw_a, gw_b, gb_a, gb_b, gwq_a, gwk_a, gwq_b, gwk_b) + (None,) * (
            ctx.n_inputs - 10
        )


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
        _qkv_small_modes(linear, q_norm.weight, k_norm.weight),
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
        _qkv_small_modes(linear_a, norms_a[0].weight, norms_a[1].weight)
        | (_qkv_small_modes(linear_b, norms_b[0].weight, norms_b[1].weight) << 6),
    )[:3]


# ---------------------------------------------------------------------------
# Flux block fusions around the out-projections: one gradient pack for a single block's MLP and
# out-projection, the gated residual inside it, the single block's linear2 as one GEMM, and the joint
# block's two out-projections writing one dO
# ---------------------------------------------------------------------------
#
# A Flux single block computes ``residual + gate * (mlp(norm) + b2 + proj(attn))``: fc2 and the attention
# out-projection receive the same gradient ``gate * dy``. As separate Functions each packs it (two identical
# [M, hidden] packs per block) and Inductor materialises ``gate * dy`` for them. ``mxfp6_shared_grad_pack`` runs
# the MLP and the out-projection as one Function that packs the gradient once; ``mxfp6_gate_mul_pack`` moves the
# gate multiply into it, so its backward receives ``dy`` and Primus-Turbo's gate prologue
# (``quantize_mxfp6_gate_mul``) forms ``gate * dy`` while packing; ``mxfp6_gate_mul_pack_bias`` takes fc2's bias
# gradient from that pack's column sums. ``mxfp6_single_linear2_cat`` then runs the out-projection and fc2
# forward GEMMs as one two-segment tilescale GEMM whose epilogue adds fc2's bias, stores h and the block output
# ``residual + gate * h`` (Turbo's ``gemm_fp6_cat_out_impl``): proj and fc2 are summed in one fp32 accumulator and
# rounded once, so that path is not bitwise the separate one.
#
# A joint block splits the attention output [txt; img] and projects each slice with its own out-projection; as two
# Functions autograd reassembles dO with a zero-fill + slice-scatter + add. ``mxfp6_joint_proj`` runs both as one
# Function whose dgrads store their halves of one dO (beta = 0), so nothing needs zeroing. Same GEMMs, bitwise.
#
# Same arithmetic, layouts and reductions as the MXFP6 / MXFP4 Flux recipe's MXFP6MLPProjFunction /
# MXFP6GatedMLPProjFunction / MXFP6JointProjFunction (with its small-gradient routing off: fc2's bias gradient
# goes back through autograd). Each linear keeps its own wgrad mode and per-GEMM precision.

try:  # a Primus-Turbo with the gate prologue in the MXFP6 packer
    from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
        quantize_mxfp6_gate_mul,
    )
except ImportError:
    quantize_mxfp6_gate_mul = None
try:  # a Primus-Turbo with the two-segment GEMM behind a backend dispatcher: the kernel is FLYDSL_HYBRID's, and
    # two ``gemm_fp6`` calls plus a torch epilogue are the FLYDSL entry for the same contract (the kernel op itself is
    # private to Turbo's hybrid entry: nothing here runs it outside the dispatcher)
    from primus_turbo.pytorch.kernels.gemm.gemm_fp6_cat_impl import (
        gemm_fp6_cat_out_impl,
    )
except ImportError:
    gemm_fp6_cat_out_impl = None
try:  # a Primus-Turbo with the two-segment GEMM's shape rule
    from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import mxfp6_cat_supported
except ImportError:  # an older one: no two-segment GEMM
    mxfp6_cat_supported = None
try:  # a Primus-Turbo with the shared gradient pack's layout rule
    from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import mxfp6_shared_pack_layout
except ImportError:  # an older one: no shared pack (mxfp6_shared_grad_pack refuses the block)
    mxfp6_shared_pack_layout = None


_FALLBACK_WARNED = set()  # (key, reason) already reported


def _warn_fallback(key: str, reason: str) -> None:
    """Say (once per key and reason) that ``key`` is set but this call runs the separate Functions. Not while
    torch.compile traces: the decision is then made once per graph, and a warning there would break it."""
    if torch.compiler.is_compiling() or (key, reason) in _FALLBACK_WARNED:
        return
    _FALLBACK_WARNED.add((key, reason))
    warnings.warn(f"{key} is set, but this call runs the separate Functions: {reason}.", stacklevel=3)


def _mlp_proj_plan(mlp, proj, x, o):
    """The single block's (MLP layouts, out-projection layouts, mlp precision, proj precision) for these inputs,
    or None when the two cannot share one gradient pack: the gradient's row (dgrad) and column (wgrad) packs must
    be in the same layout for fc2 and for the out-projection. Plain arithmetic on shapes."""
    fc1, fc2 = mlp.linear_fc1, mlp.linear_fc2
    if o.numel() // o.shape[-1] != x.numel() // x.shape[-1] or proj.weight.shape[0] != fc2.weight.shape[0]:
        return None
    mlp_prec = _mlp_precision(fc1, fc2)
    proj_prec = _precision(proj)
    mlp_layouts, proj_layouts = _mlp_proj_layouts(
        x, fc1.weight, fc2.weight, o, proj.weight, fc1._mxfp6_operand_layout, mlp_prec, proj_prec
    )
    fc2_l = mlp_layouts[1]
    # the gradient is dgrad's and wgrad's A operand in both (Turbo's shared-pack rule)
    if any(mxfp6_shared_pack_layout((fc2_l[i], proj_layouts[i]), True) is None for i in (1, 2)):
        return None
    return mlp_layouts, proj_layouts, mlp_prec, proj_prec


def mlp_proj_unusable_reason(mlp, proj) -> str:
    """Why a single block's MLP and out-projection cannot run as one shared-pack Function (``mxfp6_shared_grad_pack``),
    or ``""``. Properties of the modules only; checked when the block is built."""
    if mxfp6_shared_pack_layout is None:
        return "this Primus-Turbo has no shared-pack layout rule (mxfp6_shared_pack_layout)"
    if not isinstance(mlp, MXFP6FusedMLP):
        return f"the MLP is {type(mlp).__name__}, not MXFP6FusedMLP (needs mxfp6_fused_mlp)"
    if not isinstance(proj, MXFP6RowParallelLinear):
        return f"the out-projection is {type(proj).__name__}, not an MXFP6 row-parallel linear"
    if proj.bias is not None:
        return "the out-projection has a bias (the shared pack carries fc2's column sums only)"
    if proj._mxfp6_operand_layout != mlp.linear_fc1._mxfp6_operand_layout:
        return "the out-projection and the MLP differ in GEMM layout"
    return ""


def _gate_ok(gate, x) -> bool:
    b = gate.shape[0]
    return (
        gate.dim() == 2
        and b > 0
        and not b & (b - 1)
        and x.dim() == 3
        and x.shape[1] == b
        and gate.shape[1] == x.shape[2]
    )


def _cat_gemm(*args) -> None:
    """The two-segment GEMM on tilescale operands, through Turbo's dispatcher op ``gemm_fp6_cat_out_impl`` (its
    FLYDSL_HYBRID entry, which the layout plan makes the resolved backend: ``mxfp6_default_backend: flydsl_hybrid`` or
    a pin; recorded in the dispatch report). ``args`` are the op's operands (A / B packs and scales of both segments,
    bias, residual, gate, out, h, K, K2). A call the kernel refuses raises: tilescale operands have no other reader.
    """
    gemm_fp6_cat_out_impl(*args, TILESCALE, _backend_value())


def _linear2_cat_unusable_reason(plan, mlp, x, o, gate, residual) -> str:
    """Why the out-projection and fc2 forward GEMMs cannot run as one two-segment GEMM here, or ``""``: both MXFP6
    on the tilescale layout (Turbo's plan), fc2 biased, the residual contiguous and shaped like the output, a gate
    with unit column stride, and a kernel for the shape (Turbo's ``mxfp6_cat_supported``). Plain arithmetic.
    """
    if gemm_fp6_cat_out_impl is None or mxfp6_cat_supported is None:
        return "this Primus-Turbo has no two-segment GEMM"
    if residual is None:
        return "no residual"
    if mlp.linear_fc2.bias is None:
        return "fc2 has no bias"
    if residual.shape != x.shape or not residual.is_contiguous() or gate.stride(-1) != 1:
        return (
            "the residual is not contiguous and shaped like the output, or the gate has no unit column stride"
        )
    mlp_layouts, proj_layouts, _, _ = plan
    m, h = x.numel() // x.shape[-1], mlp.linear_fc2.weight.shape[0]
    f, pk = mlp.linear_fc1.weight.shape[0], o.shape[-1]
    # segment 0 the out-projection (K = pk), segment 1 fc2 (K = f): Turbo's cat rule on their planned layouts
    layouts = (proj_layouts[0], mlp_layouts[1][0])
    if layouts != (TILESCALE, TILESCALE):
        return (
            f"the out-projection and fc2 forward GEMMs plan to the {layouts[0]!r} / {layouts[1]!r} layouts, not "
            f"tilescale (Turbo plans the tilescale layout only where its FLYDSL_HYBRID backend is the resolved one: "
            "set mxfp6_default_backend: flydsl_hybrid; the default native FLYDSL backend, an AITER or FLYDSL pin, an "
            "MXFP4 forward or operand_layout='aiter' all take them off it)"
        )
    if not mxfp6_cat_supported(m, h, pk, f, gate.shape[0], layouts):
        return (
            f"no two-segment kernel for {m}x{h}x({pk}+{f}) with {gate.shape[0]} gate rows, or MXFP6 autotune is on "
            "with no backend pinned (Turbo then decides the layouts by timing, and the two-segment GEMM, which "
            "rounds differently, stays off so no rank's numerics depend on a race)"
        )
    return ""


def _warn_cat_off(reason: str) -> None:
    """Say (once per reason) that ``mxfp6_single_linear2_cat`` is set but this call runs without the two-segment
    GEMM. Not while torch.compile traces: the decision is then made once per graph, and a warning there would
    break it."""
    if torch.compiler.is_compiling():
        return
    warnings.warn(
        f"mxfp6_single_linear2_cat is set, but the two-segment GEMM (the gated-residual fusion) is off here: {reason}. "
        "The out-projection and fc2 run as separate GEMMs and the gated residual as tensor ops (two roundings "
        "where the fusion rounds once).",
        stacklevel=3,
    )


def linear2_cat_policy_reason(mlp, proj) -> str:
    """Why a single block whose config sets ``mxfp6_single_linear2_cat`` can never run the two-segment GEMM, from
    the modules alone, or ``""``: its MXFP6 GEMMs pack AITER's layout (operand-layout policy ``"aiter"``: Turbo's
    MXFP6 backend set to AITER). Checked when the block is built; per-shape reasons are warned per call."""
    for name, lin in (("the out-projection", proj), ("fc2", mlp.linear_fc2)):
        layout = getattr(lin, "_mxfp6_operand_layout", None)
        if layout == AITER:
            return (
                f"{name}'s MXFP6 GEMMs pack AITER's layout (operand-layout policy 'aiter', e.g. "
                "PRIMUS_TURBO_GEMM_BACKEND=fp6:aiter or fp6:flydsl); the two-segment GEMM reads the tilescale layout only"
            )
    return ""


def _modes(*linears):
    return tuple(
        _select_wgrad_mode(lin._mxfp6_fuse_wgrad, lin._mxfp6_overwrite_allowed, lin.weight) for lin in linears
    )


def _mlp_proj_layouts(x, w1, w2, o, wp, operand_layout, mlp_prec, proj_prec):
    """``(MLP layouts, out-projection layouts)`` of a single block's pair (``_mlp_layouts`` / ``_linear_layouts``)."""
    m, k = x.numel() // x.shape[-1], x.shape[-1]
    pm, pk = o.numel() // o.shape[-1], o.shape[-1]
    return (
        _mlp_layouts(operand_layout, m, k, w1.shape[0], w2.shape[0], mlp_prec),
        _linear_layouts(operand_layout, pm, wp.shape[0], pk, False, proj_prec),
    )


def _mlp_proj_fwd(x, w1, b1, w2, o, wp, grad_enabled, layouts, out_dtype, run_gemms):
    """The forwards of the MLP and the out-projection (2-D views). Returns (mlp out or fc2's row packs, y1, mlp
    blobs, proj out or its row packs, proj cols)."""
    mlp_layouts, proj_layouts = layouts
    mlp_out, y1, blobs = _mlp_fwd(
        x.reshape(-1, x.shape[-1]), w1, b1, w2, grad_enabled, mlp_layouts, out_dtype, run_fc2=run_gemms
    )
    proj_out, cols = _linear_fwd(
        o.reshape(-1, o.shape[-1]), wp, None, grad_enabled, proj_layouts, out_dtype, run_gemms
    )
    return mlp_out, y1, blobs, proj_out, cols


def _save_mlp_proj(ctx, x, w1, b1, w2, o, wp, modes, plan, y1, blobs, cols, extra=(), small_modes=0, b2=None):
    """Saves for ``_mlp_proj_bwd``. ``small_modes``: ``_mlp_proj_small_modes`` (fc1's and fc2's bias gradients,
    ``mxfp6_fused_small_grads``); ``b2`` is saved (``ctx.saved_b2``) when its gradient goes into ``main_grad``.
    """
    w1_mode, w2_mode, wp_mode = modes
    ctx.modes = modes
    ctx.b1_mode = _small_mode(small_modes, _SMALL_B1)
    ctx.b2_mode = _small_mode(small_modes, _SMALL_B2)
    ctx.saved_b2 = b2 is not None and ctx.b2_mode != WGRAD_RETURN
    if ctx.saved_b2:
        extra = tuple(extra) + (b2,)
    ctx.layouts = plan
    ctx.out_dtype = x.dtype
    ctx.x_shape = x.shape
    ctx.o_shape = o.shape
    ctx.has_b1 = b1 is not None
    ctx.b1_dtype = None if b1 is None else b1.dtype
    ctx.mkfh = (x.numel() // x.shape[-1], x.shape[-1], w1.shape[0], w2.shape[0])
    ctx.pmnk = (o.numel() // o.shape[-1], wp.shape[0], o.shape[-1])
    weights = tuple(w for w, mode in ((w1, w1_mode), (w2, w2_mode), (wp, wp_mode)) if mode != WGRAD_RETURN)
    ctx.save_for_backward(y1, *blobs, *cols, *((b1,) if b1 is not None else ()), *weights, *extra)


def _mlp_proj_bwd(ctx, saved, g_packs):
    """Both backwards on one gradient pack. ``saved``: the tensors ``_save_mlp_proj`` saved (extras removed).
    Returns (grad_x, grad_w1, grad_b1, grad_w2, grad_o, grad_wp)."""
    y1, *rest = saved
    blobs, cols, rest = tuple(rest[:8]), tuple(rest[8:12]), list(rest[12:])
    b1 = rest.pop(0) if ctx.has_b1 else None
    w1_mode, w2_mode, wp_mode = ctx.modes
    w1 = rest.pop(0) if w1_mode != WGRAD_RETURN else None
    w2 = rest.pop(0) if w2_mode != WGRAD_RETURN else None
    wp = rest.pop(0) if wp_mode != WGRAD_RETURN else None
    mlp_layouts, proj_layouts = ctx.layouts
    want_b1_grad = ctx.needs_input_grad[2]
    grad_x, grad_w1, b1_sum, grad_w2 = _mlp_bwd(
        g_packs, y1, blobs, b1, w1, w2, (w1_mode, w2_mode), ctx.mkfh, mlp_layouts, ctx.out_dtype, want_b1_grad
    )
    grad_o, grad_wp = _linear_bwd(g_packs, cols, wp_mode, wp, ctx.pmnk, proj_layouts, ctx.out_dtype)
    grad_b1 = _small_grad(ctx.b1_mode, b1, b1_sum, 0, ctx.b1_dtype) if want_b1_grad else None
    return grad_x.reshape(ctx.x_shape), grad_w1, grad_b1, grad_w2, grad_o.reshape(ctx.o_shape), grad_wp


# Packed small-gradient modes of a single block's pair (``_small_mode``): fc1's bias, and fc2's when the Function
# takes its gradient from the pack's column sums (mxfp6_shared_grad_pack_bias / mxfp6_gate_mul_pack_bias).
_SMALL_B1, _SMALL_B2 = 0, 2


def _mlp_proj_small_modes(mlp, b2_from_pack: bool) -> int:
    """``_small_grad_mode`` of fc1's bias and (``b2_from_pack``) fc2's, packed. Claims what it routes, so it is
    called only once the Function is sure to run."""
    fc1, fc2 = mlp.linear_fc1, mlp.linear_fc2
    b2_mode = _small_grad_mode(fc2, fc2.bias) if b2_from_pack else WGRAD_RETURN
    return (_small_grad_mode(fc1, fc1.bias) << _SMALL_B1) | (b2_mode << _SMALL_B2)


class MXFP6MLPProjFunction(torch.autograd.Function):
    """A Flux single block's MLP and attention out-projection sharing one gradient pack (``mxfp6_shared_grad_pack``).

    The block sums the two outputs (``mlp + b2 + proj``), so both receive the same gradient. Forward runs the
    fused MLP and the out-projection as ``MXFP6MLPFunction`` / ``MXFP6LinearFunction`` do and returns the two
    outputs separately (the caller's sum and gated residual stay ordinary tensor ops). Backward packs the gradient
    once -- with fc2's bias gradient as the pack's column sums when ``b2`` is given (``mxfp6_shared_grad_pack_bias``;
    the caller then adds ``b2`` detached) -- and runs both backwards on it. Precondition (the caller's): the two
    outputs are only summed, so ``grad_mlp`` serves both.

    Args (forward): x ``[s, b, K]``, w1, b1, w2, o ``[s, b, Kp]``, wp, b2 or None, the three wgrad modes
    (fc1, fc2, out-projection), grad_enabled, operand_layout, the MLP's and the out-projection's precision bits
    (``_mlp_precision`` / ``_precision``), small_modes (``_mlp_proj_small_modes``: where fc1's and fc2's bias
    gradients go, ``mxfp6_fused_small_grads``; default all through autograd).
    """

    @staticmethod
    def forward(
        x,
        w1,
        b1,
        w2,
        o,
        wp,
        b2,
        w1_mode,
        w2_mode,
        wp_mode,
        grad_enabled,
        operand_layout,
        mlp_prec,
        proj_prec,
        small_modes=0,
    ):
        layouts = _mlp_proj_layouts(x, w1, w2, o, wp, operand_layout, mlp_prec, proj_prec)
        mlp_out, y1, blobs, proj_out, cols = _mlp_proj_fwd(
            x, w1, b1, w2, o, wp, grad_enabled, layouts, x.dtype, True
        )
        return (mlp_out.reshape(*x.shape[:-1], -1), proj_out.reshape(*o.shape[:-1], -1), y1) + blobs + cols

    @staticmethod
    def setup_context(ctx, inputs, output):
        (
            x,
            w1,
            b1,
            w2,
            o,
            wp,
            b2,
            w1_mode,
            w2_mode,
            wp_mode,
            grad_enabled,
            operand_layout,
            mlp_prec,
            proj_prec,
            *rest,
        ) = inputs
        ctx.n_inputs = len(inputs)  # ``small_modes`` may be left to its default
        if not grad_enabled:
            return
        ctx.mark_non_differentiable(*output[2:])
        ctx.b2_dtype = None if b2 is None else b2.dtype
        _save_mlp_proj(
            ctx,
            x,
            w1,
            b1,
            w2,
            o,
            wp,
            (w1_mode, w2_mode, wp_mode),
            _mlp_proj_layouts(x, w1, w2, o, wp, operand_layout, mlp_prec, proj_prec),
            output[2],
            tuple(output[3:11]),
            tuple(output[11:15]),
            small_modes=rest[0] if rest else 0,
            b2=b2,
        )

    @staticmethod
    def backward(ctx, grad_mlp, grad_proj, *_):
        saved = ctx.saved_tensors
        b2 = None
        if ctx.saved_b2:
            *saved, b2 = saved
        h = ctx.mkfh[3]
        g2 = grad_mlp.reshape(-1, h)
        if g2.dtype != ctx.out_dtype:
            g2 = g2.to(ctx.out_dtype)
        _, fc2_dgrad, fc2_wgrad = ctx.layouts[0][1]
        want_b2 = ctx.b2_dtype is not None and ctx.needs_input_grad[6]
        *g_packs, b2_sum = _pack_grad(
            g2.contiguous(), want_b2, _role(fc2_dgrad, True), _role(fc2_wgrad, True)
        )
        grads = _mlp_proj_bwd(ctx, saved, g_packs)
        # b2_sum is already the column sum; [None] makes it the one-row partial _small_grad reduces (exactly).
        grad_b2 = _small_grad(ctx.b2_mode, b2, b2_sum[None], 0, ctx.b2_dtype) if want_b2 else None
        return grads[:6] + (grad_b2,) + (None,) * (ctx.n_inputs - 7)


class MXFP6GatedMLPProjFunction(torch.autograd.Function):
    """``MXFP6MLPProjFunction`` with the single block's gate multiply inside it (``mxfp6_gate_mul_pack``).

    Forward returns ``gate * h`` with ``h = mlp + b2 + proj`` (the caller's expression, as tensor ops), and ``h``.
    Its backward receives ``dy`` itself and packs ``gate * dy`` with Primus-Turbo's gate prologue, so the product is
    never written; fc2's bias gradient is ``(dy * gate).sum((0, 1))`` -- or with ``b2_from_pack``
    (``mxfp6_gate_mul_pack_bias``) the column sums of that pack, which are summed per 64-row tile over the
    rounded product, so not bitwise the tensor op -- and the gate's is ``(dy * h).sum(0)``.

    With ``residual`` (``mxfp6_single_linear2_cat``) the out-projection and fc2 run as one two-segment tilescale
    GEMM whose epilogue adds ``b2`` and stores ``h`` and the block output ``residual + gate * h``
    (Turbo's ``gemm_fp6_cat_out_impl``); the Function returns that output and passes ``dy`` to the residual.

    Args (forward): x ``[s, b, K]``, w1, b1, w2, o ``[s, b, Kp]``, wp, b2 ``[H]``, gate ``[b, H]``, residual
    ``[s, b, H]`` or None, the three wgrad modes, grad_enabled, operand_layout, the MLP's and the out-projection's
    precision bits, b2_from_pack, small_modes (``_mlp_proj_small_modes``; fc2's bit only with b2_from_pack).
    """

    @staticmethod
    def forward(
        x,
        w1,
        b1,
        w2,
        o,
        wp,
        b2,
        gate,
        residual,
        w1_mode,
        w2_mode,
        wp_mode,
        grad_enabled,
        operand_layout,
        mlp_prec,
        proj_prec,
        b2_from_pack,
        small_modes=0,
    ):
        cat = residual is not None
        layouts = _mlp_proj_layouts(x, w1, w2, o, wp, operand_layout, mlp_prec, proj_prec)
        mlp_out, y1, blobs, proj_out, cols = _mlp_proj_fwd(
            x, w1, b1, w2, o, wp, grad_enabled, layouts, x.dtype, not cat
        )
        if cat:
            hid = residual.shape[-1]
            out = torch.empty_like(residual)
            h = torch.empty_like(residual)
            pa, pa_s, pb, pb_s = proj_out
            ma, ma_s, mb, mb_s = mlp_out
            _cat_gemm(
                pa,
                pa_s,
                pb,
                pb_s,
                ma,
                ma_s,
                mb,
                mb_s,
                _gemm_bias(b2, x.dtype),
                residual.view(-1, hid),
                gate,
                out.view(-1, hid),
                h.view(-1, hid),
                o.shape[-1],
                w1.shape[0],
            )
            return (out, h, y1) + blobs + cols
        h = mlp_out.reshape(*x.shape[:-1], -1) + b2 + proj_out.reshape(*o.shape[:-1], -1)
        return (gate * h, h, y1) + blobs + cols

    @staticmethod
    def setup_context(ctx, inputs, output):
        (
            x,
            w1,
            b1,
            w2,
            o,
            wp,
            b2,
            gate,
            residual,
            w1_mode,
            w2_mode,
            wp_mode,
            grad_enabled,
            operand_layout,
            mlp_prec,
            proj_prec,
            b2_from_pack,
            *rest,
        ) = inputs
        ctx.n_inputs = len(inputs)  # ``small_modes`` may be left to its default
        if not grad_enabled:
            return
        ctx.mark_non_differentiable(*output[1:])
        ctx.cat = residual is not None
        ctx.b2_from_pack = b2_from_pack
        ctx.b2_dtype = b2.dtype
        _save_mlp_proj(
            ctx,
            x,
            w1,
            b1,
            w2,
            o,
            wp,
            (w1_mode, w2_mode, wp_mode),
            _mlp_proj_layouts(x, w1, w2, o, wp, operand_layout, mlp_prec, proj_prec),
            output[2],
            tuple(output[3:11]),
            tuple(output[11:15]),
            extra=(output[1], gate),
            small_modes=rest[0] if rest else 0,
            b2=b2,
        )

    @staticmethod
    def backward(ctx, dy, *_):
        saved = ctx.saved_tensors
        b2 = None
        if ctx.saved_b2:
            *saved, b2 = saved
        *saved, h, gate = saved
        if dy.dtype != ctx.out_dtype:
            dy = dy.to(ctx.out_dtype)
        if not dy.is_contiguous():
            dy = dy.contiguous()
        g2 = dy.reshape(-1, ctx.mkfh[3])
        _, fc2_dgrad, fc2_wgrad = ctx.layouts[0][1]
        want_b2 = ctx.needs_input_grad[6]
        b2_from_pack = ctx.b2_from_pack and want_b2
        *g_packs, b2_sum = quantize_mxfp6_gate_mul(
            g2, gate, b2_from_pack, _role(fc2_dgrad, True), _role(fc2_wgrad, True)
        )
        # What autograd derives from `gate * h` and `mlp + b2 + proj`, as the same tensor ops.
        if b2_from_pack:
            grad_b2 = _small_grad(ctx.b2_mode, b2, b2_sum, 0, ctx.b2_dtype)
        else:
            grad_b2 = (dy * gate).sum((0, 1)) if want_b2 else None
        grad_gate = (dy * h).sum(0) if ctx.needs_input_grad[7] else None
        grads = _mlp_proj_bwd(ctx, saved, g_packs)
        grad_res = dy if ctx.cat else None
        return grads[:6] + (grad_b2, grad_gate, grad_res) + (None,) * (ctx.n_inputs - 9)


def mlp_proj_shared(mlp, proj, x, o):
    """A single block's MLP and out-projection as one ``MXFP6MLPProjFunction``: ``(mlp_out, mlp_bias, proj_out)``
    shaped like ``mlp(x)`` and ``proj(o)``, or None when this call cannot share the pack (the caller then runs them
    separately). The caller guarantees the two outputs are only summed."""
    plan = _mlp_proj_plan(mlp, proj, x, o)
    if plan is None:
        _warn_fallback("mxfp6_shared_grad_pack", _UNSHARED)
        return None
    b2 = mlp.linear_fc2.bias if getattr(mlp.config, "mxfp6_shared_grad_pack_bias", False) else None
    out = MXFP6MLPProjFunction.apply(
        x,
        mlp.linear_fc1.weight,
        mlp.linear_fc1.bias,
        mlp.linear_fc2.weight,
        o,
        proj.weight,
        b2,
        *_modes(mlp.linear_fc1, mlp.linear_fc2, proj),
        torch.is_grad_enabled(),
        proj._mxfp6_operand_layout,
        plan[2],
        plan[3],
        _mlp_proj_small_modes(mlp, b2 is not None),
    )
    # With b2 owned by the Function, the caller's bias add must not open a second gradient path into it.
    return out[0], (b2.detach() if b2 is not None else mlp.linear_fc2.bias), out[1]


_UNSHARED = (
    "the gradient's packs for fc2 and the out-projection plan to different layouts (or precisions), or the "
    "two inputs differ in rows"
)


def gate_mul_pack_unusable_reason(mlp) -> str:
    """Why ``mxfp6_gate_mul_pack`` can never apply to a single block with this MLP, or ``""``; checked when the
    block is built (``mxfp6_shared_grad_pack_bias`` with it is refused by the config)."""
    if quantize_mxfp6_gate_mul is None:
        return "this Primus-Turbo has no gate prologue in its MXFP6 packer (quantize_mxfp6_gate_mul)"
    if mlp.linear_fc2.bias is None:
        return "fc2 has no bias"
    return ""


def mlp_proj_gated(mlp, proj, x, o, gate, residual):
    """``residual + gate * (mlp(x) + b2 + proj(o))`` -- a single block's output -- as one
    ``MXFP6GatedMLPProjFunction`` (``mxfp6_gate_mul_pack``), the out-projection and fc2 as one two-segment GEMM
    under ``mxfp6_single_linear2_cat`` when a kernel serves the shape; or None when this call is not eligible
    (no fc2 bias, a gate that is not ``[b, H]`` with a power-of-two ``b``, no shared plan), and the caller takes
    the shared or separate path."""
    config = mlp.config
    if quantize_mxfp6_gate_mul is None or mlp.linear_fc2.bias is None:
        return None  # refused when the block is built (gate_mul_pack_unusable_reason)
    if getattr(config, "mxfp6_shared_grad_pack_bias", False):
        return None  # the config refuses it with mxfp6_gate_mul_pack: the ungated shared pack
    if not _gate_ok(gate, x):
        _warn_fallback("mxfp6_gate_mul_pack", "the gate is not [b, hidden] with a power-of-two b")
        return None
    plan = _mlp_proj_plan(mlp, proj, x, o)
    if plan is None:
        _warn_fallback("mxfp6_gate_mul_pack", _UNSHARED)
        return None
    cat = False
    if getattr(config, "mxfp6_single_linear2_cat", False):
        reason = _linear2_cat_unusable_reason(plan, mlp, x, o, gate, residual)
        cat = not reason
        if reason:
            _warn_cat_off(reason)
    b2_from_pack = bool(getattr(config, "mxfp6_gate_mul_pack_bias", False))
    out = MXFP6GatedMLPProjFunction.apply(
        x,
        mlp.linear_fc1.weight,
        mlp.linear_fc1.bias,
        mlp.linear_fc2.weight,
        o,
        proj.weight,
        mlp.linear_fc2.bias,
        gate,
        residual if cat else None,
        *_modes(mlp.linear_fc1, mlp.linear_fc2, proj),
        torch.is_grad_enabled(),
        proj._mxfp6_operand_layout,
        plan[2],
        plan[3],
        b2_from_pack,
        _mlp_proj_small_modes(mlp, b2_from_pack),
    )
    return out[0] if cat else residual + out[0]


class MXFP6JointProjFunction(torch.autograd.Function):
    """A joint block's two attention out-projections, writing one shared dO in the backward (``mxfp6_joint_proj``).

    The attention output ``o = [txt; img]`` (sbhd, the text rows first) is projected per stream with its own
    weight. Forward runs ``MXFP6LinearFunction``'s forward on each slice (no bias: both linears are skip_bias_add,
    the caller adds them). Backward packs each stream's gradient and stores both dgrads into their rows of one
    ``dO`` (beta = 0), so autograd has no slices to reassemble. Bitwise the two separate Functions.

    Args (forward): o ``[s, b, K]``, txt_rows (the text stream's sequence length), w_img, w_txt, the two wgrad
    modes, grad_enabled, operand_layout, the two streams' precision bits (the text stream's out-projection may run
    the MXFP4 forward, ``mxfp6_fwd_fp4_joint_txt_proj``).
    """

    @staticmethod
    def forward(
        o, txt_rows, w_img, w_txt, mode_img, mode_txt, grad_enabled, operand_layout, prec_img, prec_txt
    ):
        k = o.shape[-1]
        outs, cols = [], []
        for part, w, prec in ((o[txt_rows:], w_img, prec_img), (o[:txt_rows], w_txt, prec_txt)):
            x = part.reshape(-1, k)
            layouts = _linear_layouts(operand_layout, x.shape[0], w.shape[0], k, False, prec)
            out, c = _linear_fwd(x, w, None, grad_enabled, layouts, o.dtype)
            outs.append(out.reshape(*part.shape[:-1], -1))
            cols += c
        return (outs[0], outs[1]) + tuple(cols)

    @staticmethod
    def setup_context(ctx, inputs, output):
        (o, txt_rows, w_img, w_txt, mode_img, mode_txt, grad_enabled, operand_layout, prec_img, prec_txt) = (
            inputs
        )
        if not grad_enabled:
            return
        ctx.mark_non_differentiable(*output[2:])
        ctx.modes = (mode_img, mode_txt)
        ctx.out_dtype = o.dtype
        ctx.o_shape = o.shape
        k = o.shape[-1]
        rows_txt = txt_rows * (o.numel() // (o.shape[0] * k))
        rows_img = o.numel() // k - rows_txt
        ctx.rows = (slice(rows_txt, rows_txt + rows_img), slice(0, rows_txt))
        ctx.mnk = ((rows_img, w_img.shape[0], k), (rows_txt, w_txt.shape[0], k))
        ctx.layouts = (
            _linear_layouts(operand_layout, *ctx.mnk[0], False, prec_img),
            _linear_layouts(operand_layout, *ctx.mnk[1], False, prec_txt),
        )
        weights = tuple(w for w, mode in ((w_img, mode_img), (w_txt, mode_txt)) if mode != WGRAD_RETURN)
        ctx.save_for_backward(*output[2:], *weights)

    @staticmethod
    def backward(ctx, grad_img, grad_txt, *_):
        saved = ctx.saved_tensors
        cols, weights = (tuple(saved[0:4]), tuple(saved[4:8])), list(saved[8:])
        grad_o = torch.empty(ctx.o_shape, dtype=ctx.out_dtype, device=grad_img.device)
        grad_o_2d = grad_o.view(-1, ctx.o_shape[-1])
        grads_w = []
        for i, grad in enumerate((grad_img, grad_txt)):
            mode = ctx.modes[i]
            weight = weights.pop(0) if mode != WGRAD_RETURN else None
            g = grad.reshape(-1, grad.shape[-1])
            if g.dtype != ctx.out_dtype:
                g = g.to(ctx.out_dtype)
            _, dgrad, wgrad = ctx.layouts[i]
            *g_packs, _ = _pack_grad(g.contiguous(), False, _role(dgrad, True), _role(wgrad, True))
            _, grad_w = _linear_bwd(
                g_packs,
                cols[i],
                mode,
                weight,
                ctx.mnk[i],
                ctx.layouts[i],
                ctx.out_dtype,
                grad_o_2d[ctx.rows[i]],
            )
            grads_w.append(grad_w)
        return (grad_o, None, grads_w[0], grads_w[1]) + (None,) * 6


def joint_proj_unusable_reason(proj_img, proj_txt) -> str:
    """Why a joint block's two out-projections cannot run as one ``MXFP6JointProjFunction``, or ``""``."""
    for p in (proj_img, proj_txt):
        if not isinstance(p, MXFP6RowParallelLinear):
            return f"an out-projection is {type(p).__name__}, not an MXFP6 row-parallel linear"
    if proj_img.weight.shape != proj_txt.weight.shape:
        return "the two out-projections differ in shape"
    if proj_img._mxfp6_operand_layout != proj_txt._mxfp6_operand_layout:
        return "the two out-projections differ in GEMM layout"
    return ""


def mxfp6_joint_proj(proj_img, proj_txt, o, txt_rows):
    """``(img_out, txt_out)`` of a joint block's out-projections over ``o = [txt; img]`` (without biases), or None
    when this call cannot share dO: ``o`` not a contiguous 3-D tensor, or a stream's rows or the hidden size not
    a multiple of 256 (the dgrads store unpadded row blocks of one buffer)."""
    if o.dim() != 3 or not o.is_contiguous():
        _warn_fallback("mxfp6_joint_proj", "the attention output is not a contiguous 3-D tensor")
        return None
    batch, k = o.shape[1], o.shape[-1]
    if any(v % MXFP6_ALIGNMENT for v in (txt_rows * batch, (o.shape[0] - txt_rows) * batch, k)):
        _warn_fallback(
            "mxfp6_joint_proj", f"a stream's rows or the hidden size is not a multiple of {MXFP6_ALIGNMENT}"
        )
        return None
    out = MXFP6JointProjFunction.apply(
        o,
        txt_rows,
        proj_img.weight,
        proj_txt.weight,
        *_modes(proj_img, proj_txt),
        torch.is_grad_enabled(),
        proj_img._mxfp6_operand_layout,
        _precision(proj_img),
        _precision(proj_txt),
    )
    return out[0], out[1]
