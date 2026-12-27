###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

# Adapted from Hugging Face diffusers (src/diffusers/models/transformers/transformer_wan.py)
# (Apache License 2.0), https://github.com/huggingface/diffusers
# Modified by Advanced Micro Devices, Inc.
#
# Copyright 2025 The Wan Team and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Wan block forward whose FFN down-projection and gated residual are one Primus-Turbo op (``primus_diffusion_wan.ffn_down_fused``).

Stock diffusers ends a ``WanTransformerBlock`` with ``hidden_states = (hidden_states.float() + ff_output.float() *
c_gate_msa).type_as(hidden_states)`` where ``ff_output`` is the FFN down-projection. Here that tail is
``primus_turbo.pytorch.ops.ffn_down_gated_residual(h, W, b, hidden_states, c_gate_msa)``: its output is the block
output, i.e. the next block's checkpoint input (same storage), so the selective-AC policy keeps it for free and the
recompute skips the down-projection GEMM (see ``distributed/selective_ac.py``). The kernel lives in Primus-Turbo; this
module only calls it. The op needs Primus-Turbo >= v0.8.0; its ``wgrad_dtype`` stays at its fp32 default (not an option).

The forward below is a copy of diffusers' for the ``[B, 6, D]`` timestep embedding (Wan 2.1 / 2.2 A14B) up to the tail;
a test compares it with the installed diffusers block, and setup refuses a diffusers whose ``WanTransformerBlock.forward``
is not the code the copy was taken from (:data:`BLOCK_FORWARD_DIGEST`, see ``models/pinned_source.py``). The per-token
``[B, S, 6, D]`` embedding (Wan 2.2 TI2V 5B) has a per-token gate the op does not take: it is refused.
"""

from __future__ import annotations

import types
from typing import Any, List

import torch

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.models import pinned_source

#: digest of diffusers' ``WanTransformerBlock.forward`` that :func:`fused_block_forward` copies (the same in diffusers
#: 0.39.0, 0.40.0 and 0.43.0, the versions checked)
BLOCK_FORWARD_DIGEST = "a093a1899b5854b6133a0295e5d388721d69a4dafafc928c3e6ac8e58f28584e"

# declared here, next to the Wan option's code, not in distributed/fsdp.py
options.declare(
    "primus_diffusion_wan", "ffn_down_fused"
)  # fused FFN down + gated residual, output kept (false)


def check_blocks(blocks: List[Any]) -> None:
    """Refuse, at build time, what the fused op cannot do: a diffusers block forward that is not the copied one, a
    non-plain or DTensor (tensor-parallel) FFN-down weight, a frozen one (LoRA: the op's backward computes the weight
    gradient and its products regardless of ``needs_input_grad``), an FFN with dropout or another layout than
    ``Linear -> activation -> Dropout -> Linear``.
    The parameter dtype is not checked here: the trainer loads fp32 masters and :func:`fused_block_forward` casts them
    to bf16 under bf16 autocast, like the stock ``F.linear``."""
    if not blocks:
        raise ValueError("primus_diffusion_wan.ffn_down_fused: the model has no blocks")
    pinned_source.require(
        "primus_diffusion_wan.ffn_down_fused",
        "WanTransformerBlock.forward",
        type(blocks[0]).forward,
        BLOCK_FORWARD_DIGEST,
        "0.39.0 to 0.43.0",
    )
    for i, block in enumerate(blocks):
        if "forward" in vars(block) and not getattr(block, "_primus_ffn_down_fused", False):
            raise ValueError(
                f"primus_diffusion_wan.ffn_down_fused: block {i} already has an instance forward (a diffusers hook, "
                "for example the context-parallel input split of the first block); replacing it would drop that "
                "hook. ffn_down_fused is not supported with context parallelism (parallelism.sp_size > 1)"
            )
        net = block.ffn.net
        if len(net) != 3:
            raise ValueError(
                f"primus_diffusion_wan.ffn_down_fused: block {i} FFN has {len(net)} stages; the fused op needs "
                "Linear -> activation -> Dropout -> Linear (diffusers' final_dropout adds a fourth)"
            )
        down = net[2]
        if type(down) is not torch.nn.Linear:
            raise ValueError(
                f"primus_diffusion_wan.ffn_down_fused: block {i} FFN down-projection is {type(down).__name__}, "
                "not a plain nn.Linear (quantized / LoRA-wrapped layers are not fused)"
            )
        if _is_dtensor(down.weight):
            raise ValueError(
                f"primus_diffusion_wan.ffn_down_fused: block {i} FFN down-projection weight is a DTensor; the fused "
                "op is not supported with tensor parallelism"
            )
        if not down.weight.requires_grad:
            raise ValueError(
                f"primus_diffusion_wan.ffn_down_fused: block {i} FFN down-projection weight is frozen (LoRA / "
                "partial fine-tune): the fused op's backward always computes the weight gradient and its products "
                "(no needs_input_grad support in Primus-Turbo yet), which makes it slower than the stock block. "
                "Turn ffn_down_fused off for this run"
            )
        if getattr(net[1], "p", 0.0):
            raise ValueError(f"primus_diffusion_wan.ffn_down_fused: block {i} FFN has dropout p={net[1].p}")


def _is_dtensor(t: Any) -> bool:
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        return False
    return isinstance(t, DTensor)


def _down_parameters(down):
    """The FFN-down weight and bias as bf16, the way autocast hands them to the stock ``F.linear``. bf16 parameters
    (``bf16_all_gather``, or a bf16 model) pass through (``.to`` is a no-op). fp32 masters need bf16 autocast: the cast
    is differentiable, so the gradient returns to the fp32 master. Without autocast the fused op would run on weights
    the stock block would use in fp32: refused."""
    weight, bias = down.weight, down.bias
    if weight.dtype != torch.bfloat16 or (bias is not None and bias.dtype != torch.bfloat16):
        device_type = weight.device.type
        autocast_bf16 = (
            torch.is_autocast_enabled(device_type) and torch.get_autocast_dtype(device_type) == torch.bfloat16
        )
        if not autocast_bf16:
            raise ValueError(
                f"primus_diffusion_wan.ffn_down_fused: the FFN down-projection parameters are {weight.dtype} and bf16 "
                "autocast is not active; the fused op needs bf16 parameters (load the model in bfloat16) or an fp32 "
                "model run under bf16 autocast (the trainer's path)"
            )
        weight = weight.to(torch.bfloat16)
        bias = None if bias is None else bias.to(torch.bfloat16)
    return weight, bias


def fused_block_forward(block, hidden_states, encoder_hidden_states, temb, rotary_emb):
    op = getattr(block, "_primus_ffn_down_op", None)  # bound once at enable() time
    if op is None:
        from primus_turbo.pytorch.ops import ffn_down_gated_residual as op

    if temb.ndim == 4:
        raise ValueError(
            "primus_diffusion_wan.ffn_down_fused: the timestep embedding is per token ([B, S, 6, D], Wan 2.2 TI2V); "
            "the fused op takes one gate per sample ([B, 1, D])"
        )
    shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
        block.scale_shift_table + temb.float()
    ).chunk(6, dim=1)

    # 1. Self-attention
    norm_hidden_states = (block.norm1(hidden_states.float()) * (1 + scale_msa) + shift_msa).type_as(
        hidden_states
    )
    attn_output = block.attn1(norm_hidden_states, None, None, rotary_emb)
    hidden_states = (hidden_states.float() + attn_output * gate_msa).type_as(hidden_states)

    # 2. Cross-attention
    norm_hidden_states = block.norm2(hidden_states.float()).type_as(hidden_states)
    attn_output = block.attn2(norm_hidden_states, encoder_hidden_states, None, None)
    hidden_states = hidden_states + attn_output

    # 3. Feed-forward: up-projection + GELU as stock, then down-projection + gated residual as one op
    norm_hidden_states = (block.norm3(hidden_states.float()) * (1 + c_scale_msa) + c_shift_msa).type_as(
        hidden_states
    )
    net = block.ffn.net
    inner = net[1](net[0](norm_hidden_states))
    weight, bias = _down_parameters(net[2])
    return op(inner, weight, bias, hidden_states, c_gate_msa)  # the gate stays fp32


def enable(blocks: List[Any]) -> int:
    """Switch every block to :func:`fused_block_forward` (an instance ``forward``, no change to diffusers); returns how
    many blocks were switched."""
    check_blocks(blocks)  # also refuses a block whose forward a diffusers hook (context parallelism) replaced
    from primus_turbo.pytorch.ops import ffn_down_gated_residual

    for block in blocks:
        if getattr(block, "_primus_ffn_down_fused", False):
            continue
        # a module-level function: deepcopy shares it, it has no state
        block._primus_ffn_down_op = ffn_down_gated_residual
        # bound: a deepcopy rebinds to the copy's own weights
        block.forward = types.MethodType(_fused_forward, block)
        block._primus_ffn_down_fused = True
    return len(blocks)


def _fused_forward(self, hidden_states, encoder_hidden_states, temb, rotary_emb):
    return fused_block_forward(self, hidden_states, encoder_hidden_states, temb, rotary_emb)
