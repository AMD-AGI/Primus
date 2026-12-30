###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Single-pass backward of the three Wan block LayerNorms (``primus_perf.wan_fused_adaln_ln_bwd``).

WHY:
  Inductor compiles each LayerNorm-modulate backward of a Wan block into two passes over the activations (per-row dx
  and per-batch column sums do not mix-order-fuse), and the norm2 + gated-residual chain writes two activation-sized
  fp32 intermediates.

WHAT (NO diffusers fork, no kernel in Primus):
  Replaces ``WanTransformerBlock.forward`` with the stock math in which norm1, norm3 and norm2 + the self-attention gated
  residual go through Primus-Turbo's ``adaln_modulate_bsh`` / ``adaln_modulate_bsh_alias`` / ``ln_gated_residual_bsh``
  (forward = the same torch expression Inductor already fuses; backward = one Triton pass). Only the stock bf16 path qualifies (``temb`` of
  rank 3, bf16 CUDA hidden states, diffusers' ``FP32LayerNorm`` norms: no affine for norm1 / norm3, affine or ``nn.Identity`` for
  norm2, no DTensor weights, and, since the fused forward does not call the three norms, none with forward hooks or a
  forward set on the instance); every other call keeps the forward it replaced. When
  ``primus_perf.wan_ac_keep_ffn_down_fused`` is in use (``ffn_down_fused.in_use()``, decided by the Wan parallelizer),
  the last step calls that op (``run``: the FP8 one for a traceable FP8 down-projection), so the two compose in either
  install order.

  Declines with a warning when the installed Primus-Turbo lacks one of the ops, or when the block forward is not the
  diffusers code this re-implements (another release, or another patch already replaced it).

Settings (module config, ``primus_perf:`` section):
  wan_fused_adaln_ln_bwd: false   (default off)
"""
from __future__ import annotations

import logging

from primus.backends.automodel import options
from primus.backends.automodel.models.wan import ffn_down_fused
from primus.backends.automodel.turbo_ops import turbo_ops

logger = logging.getLogger(__name__)

_LOG_PREFIX = "[PrimusWan-FusedAdaLNLNBwd]"
_TURBO_TAG = "PrimusWan-FusedAdaLNLNBwd"
_MARKER = "_primus_fused_adaln_ln_bwd"
_MAX_HIDDEN = 8192  # the widest hidden size the Turbo backward kernels take


def is_enabled() -> bool:
    return options.flag("primus_perf.wan_fused_adaln_ln_bwd")


def _eligible(block, hidden_states, temb) -> bool:
    import torch
    import torch.nn as nn
    from diffusers.models.normalization import FP32LayerNorm

    # the Turbo ops compute diffusers' FP32LayerNorm (the Wan block's norms); a subclass with its own forward does not
    def plain_ln(m):
        return type(m) is FP32LayerNorm and m.weight is None and m.bias is None

    n2 = block.norm2
    n2_ok = type(n2) is nn.Identity or (
        type(n2) is FP32LayerNorm
        and n2.weight is not None
        and n2.bias is not None
        and not ffn_down_fused.is_dtensor(n2.weight)
    )
    return (
        temb.ndim == 3
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.is_cuda
        and hidden_states.dim() == 3
        and hidden_states.is_contiguous()
        and 0 < hidden_states.shape[-1] <= _MAX_HIDDEN  # the Turbo kernels hold a whole row in registers
        and plain_ln(block.norm1)
        and plain_ln(block.norm3)
        and n2_ok
        and block.norm1.eps == block.norm3.eps
        # the fused forward reads the norms' parameters and never calls the modules
        and all(ffn_down_fused.unmodified(m) for m in (block.norm1, n2, block.norm3))
    )


def install() -> bool:
    """Replace ``WanTransformerBlock.forward``. Idempotent; returns False when already installed or declined."""
    import torch.nn as nn
    from diffusers.models.transformers.transformer_wan import WanTransformerBlock

    current = WanTransformerBlock.forward
    if getattr(current, _MARKER, False):
        return False
    ops = turbo_ops(_TURBO_TAG, "adaln_modulate_bsh", "adaln_modulate_bsh_alias", "ln_gated_residual_bsh")
    if ops is None:
        return False
    # over the ffn_down_fused forward: check the stock forward it stands in for, and fall back to it (it calls the op)
    stock = getattr(current, ffn_down_fused.STOCK_FORWARD_ATTR, current)
    if not ffn_down_fused.matches_stock(stock, _LOG_PREFIX):
        return False
    # the forward for calls this one does not take (ineligible, or the option off for a later job): the
    # ffn_down_fused forward, which runs the stock forward unless that option is in use for the model
    fallback = (
        current if getattr(current, ffn_down_fused.MARKER, False) else ffn_down_fused.make_forward(current)
    )
    adaln_modulate_bsh = ops.adaln_modulate_bsh
    adaln_modulate_bsh_alias = ops.adaln_modulate_bsh_alias
    ln_gated_residual_bsh = ops.ln_gated_residual_bsh

    def forward(self, hidden_states, encoder_hidden_states, temb, rotary_emb):
        # the option is read per call, so a later job in the same process that turns it off gets the replaced forward
        if not (is_enabled() and _eligible(self, hidden_states, temb)):
            return fallback(self, hidden_states, encoder_hidden_states, temb, rotary_emb)
        eps = self.norm1.eps
        shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
            self.scale_shift_table + temb.float()
        ).chunk(6, dim=1)

        norm_hidden_states = adaln_modulate_bsh(hidden_states, 1 + scale_msa, shift_msa, eps)
        attn_output = self.attn1(norm_hidden_states, None, None, rotary_emb)
        if type(self.norm2) is nn.Identity:
            hidden_states = (hidden_states.float() + attn_output * gate_msa).type_as(hidden_states)
            norm_hidden_states = hidden_states
        else:
            hidden_states, norm_hidden_states = ln_gated_residual_bsh(
                hidden_states, attn_output, gate_msa, self.norm2.weight, self.norm2.bias, self.norm2.eps
            )
        attn_output = self.attn2(norm_hidden_states, encoder_hidden_states, None, None)
        hidden_states = hidden_states + attn_output

        norm_hidden_states, residual = adaln_modulate_bsh_alias(
            hidden_states, 1 + c_scale_msa, c_shift_msa, eps
        )
        if ffn_down_fused.in_use() and ffn_down_fused.down_projection_ok(self):
            net = self.ffn.net
            activated = net[1](net[0](norm_hidden_states))
            return ffn_down_fused.run(net[2], activated, residual, c_gate_msa)
        ff_output = self.ffn(norm_hidden_states)
        return (residual.float() + ff_output.float() * c_gate_msa).type_as(residual)

    setattr(forward, _MARKER, True)
    # this forward calls the FFN-down op (ffn_down_fused.run) whenever ffn_down_fused.in_use(): ensure() keeps it
    setattr(forward, ffn_down_fused.PROVIDED_MARKER, True)
    setattr(forward, ffn_down_fused.STOCK_FORWARD_ATTR, stock)
    WanTransformerBlock.forward = forward
    logger.info(
        "%s WanTransformerBlock norm1 / norm2 + gate / norm3 backward runs as single-pass Turbo operators",
        _LOG_PREFIX,
    )
    return True
