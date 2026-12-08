###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Run Wan self-attention's QK RMSNorm + RoPE as one Primus-Turbo op.

WHY:
  diffusers' ``WanAttnProcessor`` runs ``norm_q`` / ``norm_k`` (one RMSNorm across all channels of q and of k) and
  an interleaved RoPE as separate ops; Inductor turns them into several kernels that round-trip fp32
  intermediates through memory. One pass over the packed QKV does the same work.

WHAT (no diffusers fork, no kernel in Primus):
  Wraps ``WanAttnProcessor.__call__``. Self-attention calls on packed QKV (fused projections), bf16, with a RoPE pair
  go through Primus-Turbo's ``qk_rmsnorm_rope_across_heads``; every other call (cross attention, I2V, unpacked
  projections, other dtypes) keeps the stock path. The fused QKV projection runs as the module does, so a projection
  routed through ``primus_automodel::kept_linear`` stays kept.

  Any head count and RoPE head dimension the op supports qualifies (see its documentation): an even head dimension,
  and at most 16384 channels for q (heads x head dimension); a larger layout runs the stock processor. The op
  computes an RMSNorm
  with a weight and reads the weights of ``norm_q`` / ``norm_k`` without calling them, so it applies only when both
  are ``torch.nn.RMSNorm`` (what diffusers builds for ``rms_norm_across_heads``) with a weight and an explicit eps, and
  without forward hooks or a forward set on the instance; anything else keeps the stock processor.

  Declines with a warning when the installed Primus-Turbo has no ``qk_rmsnorm_rope_across_heads``, or when
  ``WanAttnProcessor.__call__`` is not the diffusers code this re-implements (another release, or another patch
  wrapped it).

Settings (module config, ``primus_perf:`` section):
  wan_fused_qk_norm_rope: false        enable the wrapper (default off)
"""
from __future__ import annotations

import logging

from primus.backends.automodel import options
from primus.backends.automodel.models.flux import pinned_source
from primus.backends.automodel.models.wan import ffn_down_fused
from primus.backends.automodel.turbo_ops import turbo_ops

logger = logging.getLogger(__name__)

_LOG_PREFIX = "[PrimusWan-FusedQkNormRope]"
_TURBO_TAG = "PrimusWan-FusedQkNormRope"
_MARKER = "_primus_fused_qk_norm_rope"
# ``pinned_source.digest`` of the diffusers ``WanAttnProcessor.__call__`` this re-implements
PROCESSOR_CALL_DIGEST = "c0610b4e8fe7fa434a89b5cc4349534672cf2bad5f8a41bf3d703265c634938f"
# Primus-Turbo's qk_rmsnorm_rope_across_heads holds a row of q (or k) in one program: its documented channel limit.
_MAX_CHANNELS = 16384


def is_enabled() -> bool:
    return options.flag("primus_perf.wan_fused_qk_norm_rope")


def _on_gpu(tensor) -> bool:
    """The Turbo op runs on GPU tensors only; a CPU call keeps the stock processor."""
    return tensor.is_cuda


def _eligible(attn, hidden_states, encoder_hidden_states, rotary_emb) -> bool:
    import torch

    norm_q, norm_k = getattr(attn, "norm_q", None), getattr(attn, "norm_k", None)
    # the op computes an RMSNorm with a weight, as diffusers' torch.nn.RMSNorm for ``rms_norm_across_heads``; another
    # norm of the same size (a LayerNorm, a subclass with its own forward) keeps the stock processor
    if type(norm_q) is not torch.nn.RMSNorm or type(norm_k) is not torch.nn.RMSNorm:
        return False
    norm_q_weight, norm_k_weight = norm_q.weight, norm_k.weight
    if rotary_emb is None or norm_q_weight is None or norm_k_weight is None:
        return False
    head_dim = rotary_emb[0].shape[-1]
    channels = attn.heads * head_dim
    return (
        encoder_hidden_states is None
        and getattr(attn, "fused_projections", False)
        and not getattr(attn, "is_cross_attention", True)
        and getattr(attn, "add_k_proj", None) is None
        and hidden_states.dtype == torch.bfloat16
        and _on_gpu(hidden_states)
        and hidden_states.dim() == 3
        and head_dim > 0
        and head_dim % 2 == 0  # interleaved RoPE pairs
        and channels <= _MAX_CHANNELS
        and norm_q_weight.numel() == channels  # one RMSNorm across all heads of q, and of k
        and norm_k_weight.numel() == channels
        and not ffn_down_fused.is_dtensor(norm_q_weight)  # not under tensor parallelism
        and not ffn_down_fused.is_dtensor(norm_k_weight)
        and norm_q.eps is not None
        and norm_q.eps == norm_k.eps
        # the fused op reads the norms' weights and never calls the modules
        and ffn_down_fused.unmodified(attn.norm_q)
        and ffn_down_fused.unmodified(attn.norm_k)
        and rotary_emb[0].shape[1] == hidden_states.shape[1]
    )


def install() -> bool:
    """Wrap ``WanAttnProcessor.__call__``. Idempotent."""
    from diffusers.models.transformers import transformer_wan as tw

    processor = tw.WanAttnProcessor
    original_call = processor.__call__
    if getattr(original_call, _MARKER, False):
        return False
    ops = turbo_ops(_TURBO_TAG, "qk_rmsnorm_rope_across_heads")
    if ops is None:
        return False
    if pinned_source.digest(original_call) != PROCESSOR_CALL_DIGEST:
        logger.warning(
            "%s WanAttnProcessor.__call__ is not the diffusers code this re-implements (another release, or another "
            "patch wrapped it); the stock processor is kept.",
            _LOG_PREFIX,
        )
        return False
    qk_rmsnorm_rope_across_heads = ops.qk_rmsnorm_rope_across_heads

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, rotary_emb=None):
        # the option is read per call, so a later job in the same process that turns it off gets the stock processor
        if not (is_enabled() and _eligible(attn, hidden_states, encoder_hidden_states, rotary_emb)):
            return original_call(self, attn, hidden_states, encoder_hidden_states, attention_mask, rotary_emb)
        batch, seq, _ = hidden_states.shape
        qkv = attn.to_qkv(hidden_states).reshape(batch * seq, 3 * attn.norm_q.weight.numel())
        query, key, value = qk_rmsnorm_rope_across_heads(
            qkv, attn.norm_q.weight, attn.norm_k.weight, rotary_emb[0], rotary_emb[1], attn.norm_q.eps
        )
        query = query.view(batch, seq, attn.heads, -1)
        key = key.view(batch, seq, attn.heads, -1)
        value = value.reshape(batch, seq, attn.heads, -1)
        out = tw.dispatch_attention_fn(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        )
        out = out.flatten(2, 3).type_as(query)
        out = attn.to_out[0](out)
        return attn.to_out[1](out)

    setattr(__call__, _MARKER, True)
    processor.__call__ = __call__
    logger.info("%s WanAttnProcessor self-attention QK RMSNorm + RoPE runs as one Turbo op", _LOG_PREFIX)
    return True
