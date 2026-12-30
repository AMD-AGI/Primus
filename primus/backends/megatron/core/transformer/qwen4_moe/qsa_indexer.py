###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Qwen4 QSA indexer (HF ``Qwen4MoeTextQSAIndexer``), on packed THD sequences.

For one full-attention layer it picks, per query, the ``indexer_budget`` key tokens the sparse
attention reads: index keys are mean-compressed over runs of ``compress_ratio`` tokens inside
each sequence, normed, and rotated at their block's first-token position; blocks are scored by
``sum_h relu(q_h . k) / sqrt(d)`` and only complete causal blocks are candidates. The unfinished
tail block is added by the caller, outside the budget, as HF ``include_tail=True`` does.

The indexer is frozen (``indexer_trainable=False``) and always runs under ``no_grad`` on the
full (SP-gathered) sequence, replicated over TP.

Ported from miles' ``qwen3_8_next/ops/qsa_indexer.py``.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
from megatron.core.transformer.module import MegatronModule
from torch import Tensor

from primus.backends.megatron.core.transformer.qwen4_moe.rope import apply_partial_neox_rope

__all__ = ["PackedBlockLayout", "Qwen4QSAIndexer", "packed_positions"]


def packed_positions(cu_seqlens: Optional[Tensor], total: int, device) -> Tensor:
    """Positions restarting at 0 for each sequence of a packed batch."""
    idx = torch.arange(total, device=device)
    if cu_seqlens is None or cu_seqlens.numel() <= 2:
        return idx
    cu = cu_seqlens.to(device=device, dtype=torch.long)
    seg = torch.zeros(total, dtype=torch.long, device=device)
    starts = cu[1:-1]
    seg[starts[starts < total]] = 1
    seg = seg.cumsum(0)
    return idx - cu[:-1][seg]


def _zc_rmsnorm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + weight.float())
    return out.to(x.dtype)


class PackedBlockLayout:
    """Per-sequence compressed-block grid of a packed batch (each sequence's grid starts at its
    own first token, as the rollout engine scores one request at a time)."""

    def __init__(self, cu_seqlens: Tensor, positions: Tensor, compress_ratio: int):
        device = positions.device
        cu = cu_seqlens.to(device=device, dtype=torch.long)
        lengths = cu[1:] - cu[:-1]
        blocks_per_seq = -(-lengths // compress_ratio)
        self.num_blocks = int(blocks_per_seq.sum())
        seq_block_start = torch.cat([blocks_per_seq.new_zeros(1), blocks_per_seq.cumsum(0)[:-1]])
        seq_token_start = cu[:-1]
        total = positions.numel()
        seg = torch.zeros(total, dtype=torch.long, device=device)
        seg[seq_token_start[1:]] = 1
        seg = seg.cumsum(0)
        self.token_block = seq_block_start[seg] + positions // compress_ratio
        self.token_block_start = seq_block_start[seg]
        self.token_start = seq_token_start[seg]
        self.block_seq = torch.repeat_interleave(torch.arange(blocks_per_seq.numel(), device=device), blocks_per_seq)
        self.block_local = torch.arange(self.num_blocks, device=device) - seq_block_start[self.block_seq]
        self.block_first_token = seq_token_start[self.block_seq] + self.block_local * compress_ratio
        self.block_last_token = torch.minimum(self.block_first_token + compress_ratio, cu[1:][self.block_seq]) - 1


class Qwen4QSAIndexer(MegatronModule):
    def __init__(self, config, layer_number: int) -> None:
        super().__init__(config=config)
        self.layer_number = layer_number
        self.n_heads = int(config.indexer_n_heads)
        self.kv_heads = int(config.indexer_kv_heads)
        if self.kv_heads != 1:
            raise NotImplementedError(f"QSA indexer supports indexer_kv_heads=1, got {self.kv_heads}")
        self.head_dim = int(config.indexer_head_dim)
        self.token_topk = int(config.indexer_budget)
        self.compress_ratio = int(config.indexer_compress_ratio)
        self.block_topk = self.token_topk // self.compress_ratio
        self.eps = float(config.layernorm_epsilon)
        device = torch.cuda.current_device() if torch.cuda.is_available() else None
        dtype = config.params_dtype
        self.index_qk_proj = torch.nn.Linear(
            config.hidden_size, (self.n_heads + self.kv_heads) * self.head_dim, bias=False, device=device, dtype=dtype
        )
        self.q_layernorm_weight = torch.nn.Parameter(torch.zeros(self.head_dim, device=device, dtype=dtype))
        self.k_layernorm_weight = torch.nn.Parameter(torch.zeros(self.head_dim, device=device, dtype=dtype))
        if not getattr(config, "indexer_trainable", False):
            for p in self.parameters():
                p.requires_grad_(False)

    @torch.no_grad()
    def forward(
        self,
        hidden_states: Tensor,
        positions: Tensor,
        inv_freq: Tensor,
        cu_seqlens: Optional[Tensor],
        cp_group=None,
        q_offset: int = 0,
    ) -> Tensor:
        """``[T, hidden] -> [T, token_topk]`` int32 packed-buffer token indices (``-1`` unused).

        Under all-gather CP, ``hidden_states`` and ``positions`` are this rank's contiguous slice
        starting at global row ``q_offset``; the compressed keys cover the CP-gathered stream and
        the returned indices are global packed rows.
        """
        T = hidden_states.shape[0]
        qk = self.index_qk_proj(hidden_states)
        split = self.n_heads * self.head_dim
        q = _zc_rmsnorm(qk[..., :split].reshape(T, self.n_heads, self.head_dim), self.q_layernorm_weight, self.eps)
        token_k = qk[..., split:].reshape(T, self.head_dim)
        all_positions = positions
        if cp_group is not None:
            from primus.backends.megatron.core.transformer.qwen4_moe.context_parallel import gather_sequence

            token_k = gather_sequence(token_k, cp_group, grad=False)
            all_positions = packed_positions(cu_seqlens, token_k.shape[0], positions.device)
        total = token_k.shape[0]
        if cu_seqlens is None or cu_seqlens.numel() < 2:
            cu_seqlens = torch.tensor([0, total], device=hidden_states.device)
        layout = PackedBlockLayout(cu_seqlens, all_positions, self.compress_ratio)
        rows = slice(q_offset, q_offset + T)
        token_block_start = layout.token_block_start[rows]
        token_start = layout.token_start[rows]

        acc = torch.float32
        summed = torch.zeros(layout.num_blocks, self.head_dim, dtype=acc, device=token_k.device)
        summed.index_add_(0, layout.token_block, token_k.to(acc))
        counts = torch.zeros(layout.num_blocks, 1, dtype=acc, device=token_k.device)
        counts.index_add_(0, layout.token_block, torch.ones(total, 1, dtype=acc, device=token_k.device))
        block_k = (summed / counts.clamp_min(1)).to(token_k.dtype)
        block_k = _zc_rmsnorm(block_k, self.k_layernorm_weight, self.eps)

        q = apply_partial_neox_rope(q, positions, inv_freq)
        block_k = apply_partial_neox_rope(
            block_k.unsqueeze(1), layout.block_local * self.compress_ratio, inv_freq
        ).squeeze(1)

        k = min(self.block_topk, layout.num_blocks)
        blocks = torch.arange(layout.num_blocks, device=positions.device).unsqueeze(0)
        block_k = block_k.float()
        block_idx = torch.empty(T, k, dtype=torch.long, device=positions.device)
        # [chunk, num_blocks, heads] fp32 scores; chunk the queries to bound it on long CP streams.
        chunk = max(1, (1 << 28) // max(1, layout.num_blocks * self.n_heads))
        for c0 in range(0, T, chunk):
            c1 = min(T, c0 + chunk)
            scores = torch.einsum("mhd,nd->mnh", q[c0:c1].float(), block_k)
            logits = torch.relu(scores).sum(dim=-1) / math.sqrt(self.head_dim)
            lo = token_block_start[c0:c1].unsqueeze(1)
            first_invalid = lo + ((positions[c0:c1] + 1) // self.compress_ratio).unsqueeze(1)
            logits = logits.masked_fill(~((blocks >= lo) & (blocks < first_invalid)), float("-inf"))
            block_scores, idx = torch.topk(logits, k, dim=-1)
            block_idx[c0:c1] = idx.masked_fill(block_scores == float("-inf"), -1)
        offsets = torch.arange(self.compress_ratio, device=block_idx.device)
        block_local = block_idx - token_block_start.unsqueeze(-1)
        tokens = token_start.unsqueeze(-1).unsqueeze(-1) + (block_local.unsqueeze(-1) * self.compress_ratio + offsets)
        tokens = tokens.masked_fill(block_idx.unsqueeze(-1) < 0, -1).flatten(-2)
        tokens = tokens.masked_fill(tokens > (token_start + positions).unsqueeze(-1), -1)
        tokens = tokens.masked_fill(tokens < token_start.unsqueeze(-1), -1)
        return tokens[..., : self.token_topk].to(torch.int32)
