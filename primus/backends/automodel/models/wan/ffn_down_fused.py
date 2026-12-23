###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Wan feed-forward down-projection + gated residual as one kept op (``primus_perf.wan_ac_keep_ffn_down_fused``).

WHY:
  Under full activation checkpointing the recompute of a Wan block runs the FFN down-projection GEMM only so that the
  backward can form ``dgate = sum_t g * ffn_out``; the block output it feeds is never read again. The Primus-Turbo op
  ``primus_turbo::ffn_down_gated_residual`` computes ``resid + gate * (a @ W^T + b)`` and its backward gets ``dgate`` and
  ``dW`` from per-batch weight-gradient GEMMs without ``ffn_out``. The checkpoint policy keeps the op's output (the block
  output, i.e. the next block's checkpoint input: the same storage), so the recompute skips both the GEMM and the
  residual kernel without extra memory, and one of the three FFN-down GEMMs of forward and backward disappears.

WHAT (no diffusers fork, no kernel in Primus):
  The Wan parallelizer calls ``ensure()`` when it applies full activation checkpointing with
  ``primus_wan.ac_keep_self_attention`` and no tensor parallelism; that call is the one place that decides whether the
  op is used (``in_use()``), and the checkpoint policy keeps the op's output only then. ``ensure()`` replaces
  ``WanTransformerBlock.forward`` with the stock math whose last step (``ffn`` + gated residual) calls the op, unless
  the ``primus_perf.wan_fused_adaln_ln_bwd`` forward is already installed: that forward calls the op itself once
  ``ensure()``
  has decided for it. Only the stock bf16 path qualifies (``temb`` of rank 3; bf16 hidden states; diffusers'
  ``FeedForward`` itself, not a subclass, whose dropout is an identity (``nn.Dropout(p=0)`` or ``nn.Identity``) and
  whose down-projection is a plain bf16 ``nn.Linear`` with plain-tensor weights, so not under tensor parallelism;
  ``ffn``, ``ffn.net`` and the down-projection, which the fused forward does not call, without forward hooks or a
  forward set on the instance); every other call keeps the stock forward.

  Declines with a warning (the FFN-down output is then not kept) when the installed Primus-Turbo has no
  ``ffn_down_gated_residual``, or when ``WanTransformerBlock.forward`` is not the diffusers code this re-implements
  (another diffusers release, or another patch already replaced it).

Settings (module config, ``primus_perf:`` section):
  wan_ac_keep_ffn_down_fused: false   enable (default off; needs full AC with ac_keep_self_attention)
"""
from __future__ import annotations

import logging

from primus.backends.automodel import options
from primus.backends.automodel.models.flux import pinned_source
from primus.backends.automodel.turbo_ops import turbo_ops

logger = logging.getLogger(__name__)

_LOG_PREFIX = "[PrimusWan-FfnDownFused]"
_TURBO_TAG = "PrimusWan-FfnDownFused"
_MARKER = "_primus_ffn_down_fused"
MARKER = _MARKER
# set by fused_adaln_ln_bwd on its forward: that forward calls the op itself whenever in_use() is True
PROVIDED_MARKER = "_primus_ffn_down_fused_in_forward"
# the forward a replacement stands in for, so the other replacement can check it against the pinned digest
STOCK_FORWARD_ATTR = "_primus_stock_forward"
KEPT_OPS = ("primus_turbo::ffn_down_gated_residual.default",)
# Kept ops that are safe from Inductor's buffer reuse in a compiled Wan block (see ``apply_keeping_self_attention``),
# one ``namespace::name`` per op. The op's output is the block's residual output, which the compiled block returns.
# Checked on GPU on Wan blocks with Inductor's reuse on, narrow and at a Wan model's width, including that the output
# leaves the compiled forward (``test_keep_policy_inductor_reuse.py``).
REUSE_SAFE_OPS = ("primus_turbo::ffn_down_gated_residual",)

# ``pinned_source.digest`` of the diffusers ``WanTransformerBlock.forward`` this re-implements
BLOCK_FORWARD_DIGEST = "a093a1899b5854b6133a0295e5d388721d69a4dafafc928c3e6ac8e58f28584e"

# decided once, by ensure(), before activation checkpointing is applied; read by both block forwards
_state = {"in_use": False, "op": None}


def is_enabled() -> bool:
    return options.flag("primus_perf.wan_ac_keep_ffn_down_fused")


def in_use() -> bool:
    """Whether the block forwards call ``primus_turbo::ffn_down_gated_residual`` (decided by ``ensure()``)."""
    return _state["in_use"]


def op():
    """The Turbo op ``ensure()`` found; None until then."""
    return _state["op"]


def is_dtensor(tensor) -> bool:
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:  # pragma: no cover - torch without DTensor
        return False
    return isinstance(tensor, DTensor)


_HOOK_ATTRS = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")


def has_hooks(module) -> bool:
    """``module`` has forward or backward hooks (full or legacy backward hooks, backward pre-hooks): a fused path that
    reads its parameters without calling it would skip what they do to the output or to the gradients."""
    return any(getattr(module, attr, None) for attr in _HOOK_ATTRS)


def unmodified(module) -> bool:
    """``module`` has no forward or backward hooks and no forward set on the instance, so a fused path that reads its
    parameters without calling it computes what calling it would, gradients included."""
    return not (has_hooks(module) or "forward" in getattr(module, "__dict__", {}))


def down_projection_ok(block) -> bool:
    """The block's FFN is the stock ``FeedForward`` shape the op re-implements, on plain bf16 tensors. The fused
    forward calls ``net[0]`` and ``net[1]`` but not ``ffn``, ``ffn.net`` or the down-projection, so those three must
    be unmodified."""
    import torch
    import torch.nn as nn
    from diffusers.models.attention import FeedForward

    ffn = getattr(block, "ffn", None)
    # the fused forward re-implements diffusers' FeedForward over a ModuleList; a subclass of either may compute
    # something else in the forward it would skip
    if type(ffn) is not FeedForward or type(getattr(ffn, "net", None)) is not nn.ModuleList:
        return False
    net = ffn.net
    if len(net) != 3:
        return False
    dropout, down = net[1], net[2]
    identity_dropout = type(dropout) is nn.Identity or (type(dropout) is nn.Dropout and dropout.p == 0)
    return (
        identity_dropout
        and type(down) is nn.Linear
        and down.weight.dtype == torch.bfloat16
        and not is_dtensor(down.weight)
        and unmodified(block.ffn)
        and unmodified(net)
        and unmodified(down)
    )


def _eligible(block, hidden_states, temb) -> bool:
    import torch

    return temb.ndim == 3 and hidden_states.dtype == torch.bfloat16 and down_projection_ok(block)


def matches_stock(fn, log_prefix: str) -> bool:
    """``fn`` is diffusers' ``WanTransformerBlock.forward`` as pinned; logs a warning when not."""
    if pinned_source.digest(fn) == BLOCK_FORWARD_DIGEST:
        return True
    logger.warning(
        "%s WanTransformerBlock.forward is not the diffusers code this re-implements (another release, or another "
        "patch replaced it); the stock forward is kept.",
        log_prefix,
    )
    return False


def reset() -> None:
    """Forget the decision: called by the Wan parallelizer for each model, before it decides again, so a model whose
    configuration ignores or disables the option does not inherit an earlier model's fused path."""
    _state["in_use"] = False


def ensure() -> bool:
    """Decide to use the op and make the block forward call it; True when it does (what the checkpoint keep list needs).

    Called by the Wan parallelizer before it applies activation checkpointing. Returns False, with a warning, when the
    installed Primus-Turbo has no ``ffn_down_gated_residual`` or the block forward is not the pinned diffusers code.
    """
    from diffusers.models.transformers.transformer_wan import WanTransformerBlock

    if _state["in_use"]:
        return True
    ops = turbo_ops(_TURBO_TAG, "ffn_down_gated_residual")
    if ops is None:
        return False
    current = WanTransformerBlock.forward
    if getattr(current, PROVIDED_MARKER, False):
        logger.info("%s the fused_adaln_ln_bwd block forward calls the op; kept as is", _LOG_PREFIX)
    elif not getattr(current, _MARKER, False) and not _install(WanTransformerBlock, current):
        return False
    _state["op"] = ops.ffn_down_gated_residual
    _state["in_use"] = True
    return True


def _install(block_cls, original_forward) -> bool:
    if not matches_stock(original_forward, _LOG_PREFIX):
        return False
    block_cls.forward = make_forward(original_forward)
    logger.info(
        "%s WanTransformerBlock FFN down-projection + gated residual run as primus_turbo::ffn_down_gated_residual",
        _LOG_PREFIX,
    )
    return True


def make_forward(original_forward):
    """The block forward that calls the op while ``in_use()`` and the call is eligible, and ``original_forward``
    otherwise (also the fallback of the fused_adaln_ln_bwd forward when that option is off for a call)."""

    def forward(self, hidden_states, encoder_hidden_states, temb, rotary_emb):
        if not (_state["in_use"] and _eligible(self, hidden_states, temb)):
            return original_forward(self, hidden_states, encoder_hidden_states, temb, rotary_emb)
        shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
            self.scale_shift_table + temb.float()
        ).chunk(6, dim=1)

        norm_hidden_states = (self.norm1(hidden_states.float()) * (1 + scale_msa) + shift_msa).type_as(
            hidden_states
        )
        attn_output = self.attn1(norm_hidden_states, None, None, rotary_emb)
        hidden_states = (hidden_states.float() + attn_output * gate_msa).type_as(hidden_states)

        norm_hidden_states = self.norm2(hidden_states.float()).type_as(hidden_states)
        attn_output = self.attn2(norm_hidden_states, encoder_hidden_states, None, None)
        hidden_states = hidden_states + attn_output

        norm_hidden_states = (self.norm3(hidden_states.float()) * (1 + c_scale_msa) + c_shift_msa).type_as(
            hidden_states
        )
        net = self.ffn.net
        activated = net[1](net[0](norm_hidden_states))
        return _state["op"](activated, net[2].weight, net[2].bias, hidden_states, c_gate_msa)

    setattr(forward, _MARKER, True)
    setattr(forward, STOCK_FORWARD_ATTR, original_forward)
    return forward
