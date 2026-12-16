###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""FLUX attention's q/k RMSNorm, RoPE and stream concat as one op, Primus-Turbo's ``dit_qk_norm_rope``.

WHY:
  Between the fused QKV GEMM and flash attention, every FLUX block runs RMSNorm on q and k
  (separate weights for the text stream in dual-stream blocks), concatenates text and image
  along the sequence (dual-stream), and applies RoPE. Inductor splits that into many kernels
  that move the tensors well below the GPU's copy bandwidth: the forward re-reads q and k with a
  permuted index for RoPE's pair swap and reloads the cos/sin tables for every (token, head)
  row, and the backward runs RoPE's backward as separate elementwise passes before the RMSNorm
  backward.

WHAT:
  ``dit_qk_norm_rope(qkv, w_q, w_k, cos, sin, eps, layout="bshd", txt_qkv, w_txt_q, w_txt_k, bias,
  txt_bias)`` takes the QKV GEMM output(s) ``[B, S, 3 * H * D]`` and returns q, k, v as
  ``[B, S_txt + S, H, D]`` -- q and k normalized and rotated, v copied -- exactly as diffusers'
  ``FluxAttnProcessor`` computes them (RMSNorm in FP32 with one rounding to BF16, then RoPE in FP32),
  in one pass that writes attention's layout directly. Its backward undoes the rotation, computes the
  RMSNorm input gradient and writes the gradient of the QKV GEMM output (v's slice included), so
  autograd needs no concat; it also adds the QKV biases and sums that gradient over tokens, which is
  the QKV bias gradient, so the GEMMs here run without biases and autograd's separate column sum, which
  re-reads the whole gradient, goes. The weight and bias gradients are reduced from partial sums in a
  fixed order, so they are deterministic.

  ``install()`` makes ``attn_processor.PrimusFluxAttnProcessor``, a subclass of diffusers'
  ``FluxAttnProcessor`` whose ``__call__`` is diffusers' with the op in the middle, the processor
  every FLUX attention module is built with, so it must run before the model is built. Two changes are
  needed because diffusers 0.43.0's blocks (``FluxTransformerBlock``, ``FluxSingleTransformerBlock``)
  pass ``processor=FluxAttnProcessor()`` explicitly, and ``FluxAttention.__init__`` consults
  ``_default_processor_cls`` only when ``processor`` is None: the default class is set (for modules built
  without a processor), and ``FluxAttention.__init__`` is wrapped so that a module that ends up holding
  exactly diffusers' ``FluxAttnProcessor`` gets ``PrimusFluxAttnProcessor`` through ``set_processor``.
  Subclasses and other processors (IP-adapter and the like) are left alone. Nothing in diffusers is replaced, so no diffusers source is
  pinned: the processor reads only the attention module's projections, norms and head size (the same
  in diffusers 0.38.0 to 0.43.0), and the block tests compare it with diffusers' processor on the
  installed diffusers. Other calls (unfused projections, no RoPE, other dtypes, head_dim != 128,
  weightless norms) take diffusers' ``__call__``; projections that are not stock ``nn.Linear``
  modules keep their own forward and autograd sums their bias gradients.

NUMERICS:
  The QKV GEMMs run without their biases and the op adds them to the BF16 GEMM output (and rounds the sum to
  BF16 before the norm, as a separate bias add does), where diffusers' GEMM adds the bias before its one
  rounding: the outputs and gradients stay within the BF16 noise of diffusers' block, which the block tests
  check. The bias gradients sum the same BF16 values as autograd's column sum, in another order.

  An ``MXLinear`` QKV projection (``model.fuse_qkv_projections`` before the MX swap) keeps its own
  forward, bias included, unless ``flux_qkv_bias_in_op`` is set: the processor then calls its
  ``forward_no_bias`` (the MX GEMM without the bias add) and passes the bias to the op, as for plain
  linears, so the separate bias pass and the autograd column sum of the bias gradient go. The bias is then
  added to the GEMM's BF16 output inside the op, which is what the MX linear's own add computes.

Settings (module config, ``primus_perf:`` section):
    flux_fused_qk_norm_rope: false    apply this patch
    flux_qkv_bias_in_op: false        MX QKV projections: the op adds their biases (needs the above)
"""
from __future__ import annotations

import functools
import logging
from typing import Optional

import torch

from primus.backends.automodel import options
from primus.backends.automodel.models.flux.turbo_ops import turbo_ops

logger = logging.getLogger(__name__)

_SECTION = "primus_perf"
_PATCHED_ATTR = "_primus_fused_qk_norm_rope"
_HEAD_DIM = 128


def is_enabled() -> bool:
    return options.flag(f"{_SECTION}.flux_fused_qk_norm_rope")


def bias_in_op_enabled() -> bool:
    return options.flag(f"{_SECTION}.flux_qkv_bias_in_op")


def _describe(t) -> str:
    """Type, shape and dtype of a tensor, or just the type, for a fallback message."""
    if isinstance(t, torch.Tensor):
        return f"{type(t).__name__}{tuple(t.shape)} {t.dtype} on {t.device.type}"
    return type(t).__name__


def _norm_eps_reason(norms, names):
    """``(eps, None)`` for the common eps of affine torch.nn.RMSNorm modules over head_dim, else
    ``(None, (reason, detail))``."""
    eps = set()
    for name, n in zip(names, norms):
        if not isinstance(n, torch.nn.RMSNorm):
            return None, ("norm_type", f"{name} is {type(n).__module__}.{type(n).__qualname__}")
        if tuple(n.normalized_shape) != (_HEAD_DIM,):
            return None, ("norm_shape", f"{name}.normalized_shape is {tuple(n.normalized_shape)}")
        if n.weight is None:
            return None, ("norm_weight", f"{name} has no weight")
        eps.add(n.eps)
    if len(eps) != 1 or None in eps:
        return None, ("eps", f"the norms' eps values are {sorted(map(str, eps))}")
    return eps.pop(), None


def fused_eps_reason(attn, hidden_states, encoder_hidden_states, image_rotary_emb):
    """``(eps, None)`` if this call is one the op computes exactly as diffusers does, else
    ``(None, (reason, detail))``: a short key naming the failed check and a description of the offender."""
    if not getattr(attn, "fused_projections", False):
        value = getattr(attn, "fused_projections", "missing")
        return None, ("fused_projections", f"attn.fused_projections is {value!r}")
    if attn.head_dim != _HEAD_DIM:
        return None, ("head_dim", f"attn.head_dim is {attn.head_dim}")
    if hidden_states.dtype != torch.bfloat16 or not hidden_states.is_cuda:
        reason = "not_cuda" if hidden_states.dtype == torch.bfloat16 else "dtype"
        return None, (reason, f"hidden_states is {_describe(hidden_states)}")
    if not isinstance(image_rotary_emb, (tuple, list)) or len(image_rotary_emb) != 2:
        return None, ("rotary_not_pair", f"image_rotary_emb is {_describe(image_rotary_emb)}")
    cos, sin = image_rotary_emb
    # FSDP2's mixed precision casts the block inputs, these tables included, to BF16.
    if cos.dtype not in (torch.float32, torch.bfloat16) or sin.dtype != cos.dtype:
        return None, ("rotary_dtype", f"cos is {_describe(cos)}, sin is {_describe(sin)}")
    if cos.shape != sin.shape or cos.shape[-1] != _HEAD_DIM:
        return None, ("rotary_shape", f"cos is {_describe(cos)}, sin is {_describe(sin)}")
    dual = attn.added_kv_proj_dim is not None
    if dual != (encoder_hidden_states is not None):
        return None, (
            "dual_mismatch",
            f"added_kv_proj_dim is {attn.added_kv_proj_dim}, encoder_hidden_states is "
            f"{_describe(encoder_hidden_states)}",
        )
    if dual and not hasattr(attn, "to_added_qkv"):
        return None, ("no_to_added_qkv", "the dual-stream attention has no to_added_qkv")
    names = ["norm_q", "norm_k"] + (["norm_added_q", "norm_added_k"] if dual else [])
    return _norm_eps_reason([getattr(attn, n, None) for n in names], names)


def fused_eps(attn, hidden_states, encoder_hidden_states, image_rotary_emb) -> Optional[float]:
    """eps for the op if this call is one it computes exactly as diffusers does, else None."""
    return fused_eps_reason(attn, hidden_states, encoder_hidden_states, image_rotary_emb)[0]


def install() -> bool:
    """Make every FLUX attention module built from now on use ``PrimusFluxAttnProcessor``. Idempotent;
    edits no diffusers source. Declines, changing nothing, when diffusers' default processor is not its
    own ``FluxAttnProcessor`` (another patch replaced it, or diffusers builds processors otherwise)."""
    from diffusers.models.transformers.transformer_flux import (
        FluxAttention,
        FluxAttnProcessor,
    )

    if getattr(FluxAttention, _PATCHED_ATTR, False):
        return True
    if getattr(FluxAttention, "_default_processor_cls", None) is not FluxAttnProcessor:
        logger.warning(
            "[PrimusFluxQkNormRope] FluxAttention's default processor is not diffusers' FluxAttnProcessor; "
            "not applied."
        )
        return False
    ops = turbo_ops("PrimusFluxQkNormRope", "dit_qk_norm_rope")
    if ops is None:
        return False
    from primus.backends.automodel.models.flux.attn_processor import (
        PrimusFluxAttnProcessor,
    )

    PrimusFluxAttnProcessor.dit_qk_norm_rope = staticmethod(ops.dit_qk_norm_rope)
    PrimusFluxAttnProcessor.qkv_bias_in_op = bias_in_op_enabled()
    FluxAttention._default_processor_cls = PrimusFluxAttnProcessor
    original_init = FluxAttention.__init__

    @functools.wraps(original_init)
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        # The blocks pass FluxAttnProcessor() explicitly, so the default class above is never consulted.
        if type(self.processor) is FluxAttnProcessor:
            self.set_processor(PrimusFluxAttnProcessor())

    FluxAttention.__init__ = init
    if PrimusFluxAttnProcessor not in FluxAttention._available_processors:
        FluxAttention._available_processors = [*FluxAttention._available_processors, PrimusFluxAttnProcessor]
    setattr(FluxAttention, _PATCHED_ATTR, True)
    logger.info(
        "[PrimusFluxQkNormRope] FLUX attention's q/k RMSNorm, stream concat and RoPE run as Primus-Turbo's "
        "dit_qk_norm_rope (fused QKV projections only; the op adds the QKV biases and returns their gradients)%s.",
        "; MX QKV projections run bias-free, the op adds their biases" if PrimusFluxAttnProcessor.qkv_bias_in_op else "",
    )
    return True
