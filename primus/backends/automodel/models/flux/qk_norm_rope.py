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

  The cos/sin tables reach the blocks in FP32, as diffusers' ``FluxPosEmbed`` builds them: AutoModel's
  diffusion recipe sets ``cast_forward_inputs=False`` in its FSDP2 mixed-precision policy, so nothing casts
  them. The op takes FP32 tables, but Primus-Turbo runs the op's FlyDSL backward (gfx950) only for BF16
  tables and the Triton backward otherwise. With ``flux_qk_rope_bf16_tables`` the processor hands the op
  the tables rounded to BF16 (``bf16_tables``), so the FlyDSL backward can run. RoPE then rotates by cos
  and sin rounded to BF16, which moves the outputs and gradients within the BF16 noise of diffusers' block
  (the block tests check both table dtypes). Calls the op does not take keep diffusers' FP32 tables.

Settings (module config, ``primus_perf:`` section):
    flux_fused_qk_norm_rope: false    apply this patch
    flux_qkv_bias_in_op: false        MX QKV projections: the op adds their biases (needs the above)
    flux_qk_rope_bf16_tables: false   hand the op BF16 cos/sin tables (needs flux_fused_qk_norm_rope)
"""
from __future__ import annotations

import functools
import logging
from typing import Optional, Tuple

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


def rope_bf16_tables_enabled() -> bool:
    return options.flag(f"{_SECTION}.flux_qk_rope_bf16_tables")


# The FP32 tables last cast by ``bf16_tables`` in eager mode: (cos, sin, key, cos in BF16, sin in BF16).
_bf16_cache: Optional[tuple] = None


def _cacheable(cos: torch.Tensor, sin: torch.Tensor) -> bool:
    """Whether a cast of these tables may be kept for later calls: plain tensors without gradients, outside
    inference mode, and not inference tensors (which have no version counter)."""
    return (
        type(cos) is torch.Tensor
        and type(sin) is torch.Tensor
        and not (cos.requires_grad or sin.requires_grad)
        and not torch.is_inference_mode_enabled()
        and not (cos.is_inference() or sin.is_inference())
    )


def _cache_key(cos: torch.Tensor, sin: torch.Tensor) -> tuple:
    """What must match for a kept cast to stand for these tables, besides their identity: their version
    counters (an in-place change bumps them), storage, shape, strides, dtype and device, and the stream."""

    def key(t):
        return t._version, t.data_ptr(), tuple(t.shape), t.stride(), t.dtype, t.device

    stream = torch.cuda.current_stream(cos.device).cuda_stream if cos.is_cuda else None
    return key(cos), key(sin), stream


def bf16_tables(cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """``cos`` and ``sin`` in BF16, for ``flux_qk_rope_bf16_tables``; BF16 tables are returned as they are.

    Every block of a step gets the same two tables, so in eager mode the last cast is kept, with references
    to the tables it came from, and returned while the call's tables are those same tensors, unchanged in
    place, on the same stream. The references keep the tables alive, so a new table at a freed table's
    address cannot match. Compiled code casts on every call instead: the cast is then a small kernel in
    the block's graph, while a cache read from compiled code would make Dynamo guard on tensors that change
    every step, and keeping it out of the graph would break the block's graph on every call.
    """
    global _bf16_cache
    if cos.dtype == torch.bfloat16 and sin.dtype == torch.bfloat16:
        return cos, sin
    if torch.compiler.is_compiling() or not _cacheable(cos, sin):
        return cos.to(torch.bfloat16), sin.to(torch.bfloat16)
    key = _cache_key(cos, sin)
    cached = _bf16_cache
    if cached is not None and cached[0] is cos and cached[1] is sin and cached[2] == key:
        return cached[3], cached[4]
    cos16, sin16 = cos.to(torch.bfloat16), sin.to(torch.bfloat16)
    _bf16_cache = (cos, sin, key, cos16, sin16)
    return cos16, sin16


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
    # FP32 under AutoModel's diffusion recipe, whose FSDP2 policy leaves the block inputs uncast
    # (cast_forward_inputs=False). Primus-Turbo runs the op's FlyDSL backward only for BF16 tables, which
    # flux_qk_rope_bf16_tables hands it; FP32 tables take the Triton backward.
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
    edits no diffusers source. Declines, changing nothing in diffusers, when diffusers' default processor is not its
    own ``FluxAttnProcessor`` (another patch replaced it, or diffusers builds processors otherwise)."""
    from diffusers.models.transformers.transformer_flux import (
        FluxAttention,
        FluxAttnProcessor,
    )

    from primus.backends.automodel.models.flux.attn_processor import (
        PrimusFluxAttnProcessor,
    )

    # Set on every call, so that a later install sees the current settings even when the patch is in place.
    PrimusFluxAttnProcessor.qkv_bias_in_op = bias_in_op_enabled()
    PrimusFluxAttnProcessor.rope_bf16_tables = rope_bf16_tables_enabled()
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
    PrimusFluxAttnProcessor.dit_qk_norm_rope = staticmethod(ops.dit_qk_norm_rope)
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
        "dit_qk_norm_rope (fused QKV projections only; the op adds the QKV biases and returns their "
        "gradients)%s%s.",
        (
            "; MX QKV projections run bias-free, the op adds their biases"
            if PrimusFluxAttnProcessor.qkv_bias_in_op
            else ""
        ),
        (
            "; the op takes the cos/sin tables cast to BF16 (primus_perf.flux_qk_rope_bf16_tables)"
            if PrimusFluxAttnProcessor.rope_bf16_tables
            else ""
        ),
    )
    return True
