###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Qwen4 n-gram per-layer embedding (HF ``Qwen4MoeTextPLELayer``).

For every token, ``(ngram_size - 1) * heads_per_ngram`` hashed 2..n-gram ids (EOS-aware, never
crossing a packed-sequence boundary) index a ~41 GB frozen table. The concatenated rows give a
shared value and one key per hyper-connection stream; the normed streams gate the value, and a
dilated causal depthwise conv adds local context. The result is added to the residual streams.

The table stays on the host (pinned, bf16), row-sharded over TP by whole HF shards and read
straight from the safetensors bytes. It is not a parameter and never enters a Megatron
checkpoint or the weight sync. The n-gram ids are computed here from the micro-batch
``input_ids``, so full recompute replays them without any side channel.

Sequence parallelism: the conv looks ``(kernel - 1) * ngram_size`` tokens back, so the module
gathers the full sequence, computes the increment redundantly on every TP rank, and keeps its
own shard. Its parameters therefore see identical full gradients on every rank and are not
TP-reduced.

Context parallelism (all-gather layout): the ids are computed on the CP-gathered ``input_ids``,
and the conv's look-back rows come from the previous rank as a halo (``_forward_cp``).

Ported from miles' ``qwen3_8_next/ops/ple.py``.
"""

from __future__ import annotations

import json
import struct
from typing import Optional

import torch
from megatron.core import tensor_parallel
from megatron.core.transformer.module import MegatronModule
from torch import Tensor

from primus.backends.megatron.core.transformer.qwen4_moe.context_parallel import (
    check_contiguous_shard,
    cp_state,
    gather_sequence,
    halo_from_previous_rank,
)
from primus.backends.megatron.core.transformer.qwen4_moe.kernels.ple_gather import gather_ple_rows
from primus.backends.megatron.core.transformer.qwen4_moe.kernels.ple_triton import ple_gate_conv_triton

__all__ = ["Qwen4FrozenNGramEmbedding", "Qwen4PLE", "build_ngram_contexts_packed", "ngram_hash_ids"]

HF_TEXT_PREFIX = "model.language_model."


def shift_right_ignore_eos(tokens: Tensor, n: int, eos_token_id: int) -> Tensor:
    if n == 0:
        return tokens
    batch_size, seq_len = tokens.shape
    idx = torch.arange(seq_len, device=tokens.device, dtype=torch.long)
    eos_pos = torch.where(tokens == eos_token_id, idx, torch.full_like(idx, -1))
    prev_eos_inclusive = torch.cummax(eos_pos, dim=1).values
    prev_eos = torch.cat([eos_pos.new_full((batch_size, 1), -1), prev_eos_inclusive[:, :-1]], dim=1)
    pos_in_segment = idx.unsqueeze(0) - (prev_eos + 1)
    src_idx = idx - n
    gathered = tokens.gather(dim=1, index=torch.clamp(src_idx, min=0).unsqueeze(0).expand(batch_size, -1))
    valid = (pos_in_segment >= n) & (src_idx.unsqueeze(0) >= 0)
    return torch.where(valid, gathered, tokens.new_full((), eos_token_id))


def ngram_hash_ids(contexts, layer_multipliers, head_vocab_sizes, head_offsets, ngram_size, heads_per_ngram, eos_token_id):
    """``[T, ngram_size]`` sliding windows -> ``[T, heads]`` row ids into the flat table."""
    shifted = [contexts]
    for shift in range(1, ngram_size):
        shifted.append(shift_right_ignore_eos(contexts, shift, eos_token_id))
    blocks = []
    for ngram in range(2, ngram_size + 1):
        start = (ngram - 2) * heads_per_ngram
        end = start + heads_per_ngram
        mix = shifted[0] * layer_multipliers[0]
        for pos in range(1, ngram):
            mix = torch.bitwise_xor(mix, shifted[pos] * layer_multipliers[pos])
        ids = torch.remainder(mix[:, -1:].unsqueeze(-1), head_vocab_sizes[start:end].view(1, 1, -1))
        blocks.append((ids + head_offsets[start:end].view(1, 1, -1))[:, 0])
    return torch.cat(blocks, dim=-1)


def build_ngram_contexts(tokens: Tensor, ngram_size: int, eos_token_id: int) -> Tensor:
    pad = tokens.new_full((ngram_size - 1,), eos_token_id)
    return torch.cat([pad, tokens]).unfold(0, ngram_size, 1)


def build_ngram_contexts_packed(tokens: Tensor, cu_seqlens: Optional[Tensor], ngram_size: int, eos_token_id: int):
    """``[T]`` packed token ids -> ``[T, ngram_size]``; each sequence starts from EOS context.

    Tokens past ``cu_seqlens[-1]`` (packing pad) get their own segment."""
    tokens = tokens.long()
    if cu_seqlens is None:
        return build_ngram_contexts(tokens, ngram_size, eos_token_id)
    bounds = [int(x) for x in cu_seqlens.tolist()]
    if bounds[-1] < tokens.numel():
        bounds.append(tokens.numel())
    parts = [
        build_ngram_contexts(tokens[lo:hi], ngram_size, eos_token_id)
        for lo, hi in zip(bounds[:-1], bounds[1:])
        if hi > lo
    ]
    return torch.cat(parts, dim=0)


_WEIGHT_MAP_CACHE: dict = {}


def _weight_map(hf_checkpoint: str) -> dict:
    if hf_checkpoint not in _WEIGHT_MAP_CACHE:
        with open(f"{hf_checkpoint}/model.safetensors.index.json") as f:
            _WEIGHT_MAP_CACHE[hf_checkpoint] = json.load(f)["weight_map"]
    return _WEIGHT_MAP_CACHE[hf_checkpoint]


def _safetensors_slice(path: str, name: str, header_cache: dict):
    if path not in header_cache:
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header_cache[path] = (json.loads(f.read(n)), 8 + n)
    header, base = header_cache[path]
    meta = header[name]
    start, end = meta["data_offsets"]
    return base + start, base + end, meta["shape"]


class Qwen4FrozenNGramEmbedding(MegatronModule):
    """Frozen host-resident n-gram table, row-sharded over TP by whole HF shards."""

    def __init__(self, config, layer_idx: int, tp_group=None) -> None:
        super().__init__(config=config)
        self.layer_idx = layer_idx
        self.ngram_size = int(config.ngram_size)
        self.heads_per_ngram = int(config.heads_per_ngram)
        heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.embedding_dim = int(config.ple_embed_dim) // heads
        self.num_shards = int(config.split_ngram_parts)
        self.eos_token_id = int(config.ngram_eos_token_id)
        self.gather_backend = getattr(config, "ple_gather_backend", "triton")
        self.tp_group = tp_group
        self.hf_checkpoint = config.ple_hf_checkpoint
        if not self.hf_checkpoint:
            raise ValueError("Qwen4 PLE needs ple_hf_checkpoint: the n-gram table is read from the HF safetensors")

        tp_size = tp_group.size() if tp_group is not None else 1
        tp_rank = tp_group.rank() if tp_group is not None else 0
        if self.num_shards % tp_size:
            raise ValueError(f"split_ngram_parts={self.num_shards} must be divisible by TP={tp_size}")
        per_rank = self.num_shards // tp_size
        self.shard_ids = list(range(tp_rank * per_rank, (tp_rank + 1) * per_rank))
        self._prefix = f"{HF_TEXT_PREFIX}layers.{layer_idx}.ple.ple_embedding"
        name = f"{self._prefix}.ngram_embedding.shard_0.weight"
        index = _weight_map(self.hf_checkpoint)
        _, _, shape = _safetensors_slice(f"{self.hf_checkpoint}/{index[name]}", name, {})
        self.rows_per_shard = int(shape[0])
        if int(shape[1]) != self.embedding_dim:
            raise ValueError(f"{name}: width {shape[1]} != ple_embed_dim / heads = {self.embedding_dim}")
        self.row_start = self.shard_ids[0] * self.rows_per_shard
        self.row_end = (self.shard_ids[-1] + 1) * self.rows_per_shard
        self.table = None

        self.register_buffer("layer_multipliers", torch.zeros(self.ngram_size, dtype=torch.long), persistent=False)
        self.register_buffer("ngram_heads_vocab_sizes", torch.zeros(heads, dtype=torch.long), persistent=False)
        self.register_buffer("ngram_heads_offsets", torch.zeros(heads, dtype=torch.long), persistent=False)
        self._load_hash_metadata()

    def _read(self, name: str, cache: dict):
        index = _weight_map(self.hf_checkpoint)
        path = f"{self.hf_checkpoint}/{index[name]}"
        start, end, shape = _safetensors_slice(path, name, cache)
        return path, start, end, shape

    def _load_hash_metadata(self) -> None:
        cache: dict = {}
        for buf_name in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
            path, start, end, shape = self._read(f"{self._prefix}.{buf_name}", cache)
            with open(path, "rb") as f:
                f.seek(start)
                raw = f.read(end - start)
            vals = torch.frombuffer(bytearray(raw), dtype=torch.int64).clone().reshape(shape)
            getattr(self, buf_name).copy_(vals)

    def load_table(self) -> None:
        if self.table is not None:
            return
        table = torch.empty(
            (self.row_end - self.row_start, self.embedding_dim), dtype=torch.bfloat16, device="cpu", pin_memory=True
        )
        cache: dict = {}
        for i, shard_id in enumerate(self.shard_ids):
            path, start, end, shape = self._read(f"{self._prefix}.ngram_embedding.shard_{shard_id}.weight", cache)
            dst = table[i * self.rows_per_shard : i * self.rows_per_shard + shape[0]]
            if tuple(dst.shape) != tuple(shape):
                raise ValueError(f"PLE shard {shard_id}: {tuple(dst.shape)} vs {shape}")
            with open(path, "rb") as f:
                f.seek(start)
                f.readinto(memoryview(dst.view(torch.uint8).reshape(-1).numpy()))
        self.table = table

    def compute_ngram_ids(self, tokens: Tensor, cu_seqlens: Optional[Tensor]) -> Tensor:
        contexts = build_ngram_contexts_packed(tokens, cu_seqlens, self.ngram_size, self.eos_token_id)
        return ngram_hash_ids(
            contexts,
            self.layer_multipliers,
            self.ngram_heads_vocab_sizes,
            self.ngram_heads_offsets,
            self.ngram_size,
            self.heads_per_ngram,
            self.eos_token_id,
        )

    def forward(self, ids: Tensor) -> Tensor:
        """``[T, heads]`` int64 -> ``[T, heads * embedding_dim]`` bf16 on the ids' device."""
        self.load_table()
        if self.gather_backend == "triton":
            rows = gather_ple_rows(self.table, ids, self.row_start, self.row_end)
        else:
            local = ids.cpu() - self.row_start
            hit = (local >= 0) & (local < self.table.shape[0])
            rows = self.table[local.clamp(0, self.table.shape[0] - 1).reshape(-1)].reshape(*ids.shape, -1)
            rows = rows.masked_fill(~hit.unsqueeze(-1), 0).to(ids.device, non_blocking=True)
        out = rows.flatten(start_dim=-2)
        if self.tp_group is not None and self.tp_group.size() > 1:
            torch.distributed.all_reduce(out, group=self.tp_group)
        return out


class Qwen4PLE(MegatronModule):
    """PLE increment for the hyper-connection state."""

    def __init__(self, config, layer_idx: int, tp_group=None) -> None:
        super().__init__(config=config)
        self.layer_idx = layer_idx
        self.n = int(config.hc_count)
        self.hidden_size = int(config.hidden_size)
        self.eps = float(config.layernorm_epsilon)
        self.conv_dilation = int(config.ngram_size)
        self.tp_group = tp_group
        embed_dim = int(config.ple_embed_dim)
        wide = self.n * self.hidden_size
        device = torch.cuda.current_device() if torch.cuda.is_available() else None
        dtype = config.params_dtype

        self.ple_embedding = Qwen4FrozenNGramEmbedding(config, layer_idx, tp_group=tp_group)
        self.key_proj = torch.nn.Linear(embed_dim, wide, bias=False, device=device, dtype=dtype)
        self.value_proj = torch.nn.Linear(embed_dim, self.hidden_size, bias=False, device=device, dtype=dtype)
        self.norm_key_weight = torch.nn.Parameter(torch.zeros(wide, device=device, dtype=dtype))
        self.norm_query_weight = torch.nn.Parameter(torch.zeros(wide, device=device, dtype=dtype))
        self.norm_conv_weight = torch.nn.Parameter(torch.zeros(wide, device=device, dtype=dtype))
        self.conv1d_weight = torch.nn.Parameter(
            torch.zeros(wide, 1, int(config.ple_conv_kernel_size), device=device, dtype=dtype)
        )

    def _increment(self, streams: Tensor, ids: Tensor, segments: Tensor) -> Tensor:
        with torch.no_grad():
            emb = self.ple_embedding(ids)
        return ple_gate_conv_triton(
            streams,
            self.key_proj(emb),
            self.value_proj(emb),
            self.norm_key_weight,
            self.norm_query_weight,
            self.norm_conv_weight,
            self.conv1d_weight,
            self.n,
            self.eps,
            self.conv_dilation,
            segments,
        )

    def _forward_cp(self, streams, input_ids, cu_seqlens, cu_seqlens_host, cp_group, cp_rank) -> Tensor:
        """All-gather CP: ``streams`` ``[s, n*C]`` and ``input_ids`` ``[s]`` are this rank's slice.

        The n-gram ids come from the gathered ``input_ids``. The conv reaches ``halo`` tokens back,
        so every rank runs on ``[halo | local]`` with the previous rank's last stream rows as the
        halo; rank 0's (zero) halo is cut off by the boundary at global row 0.
        """
        s = streams.shape[0]
        halo = (int(self.conv1d_weight.shape[-1]) - 1) * self.conv_dilation
        start = s * cp_rank
        win_start = start - halo
        with torch.no_grad():
            all_ids = self.ple_embedding.compute_ngram_ids(gather_sequence(input_ids, cp_group, grad=False), cu_seqlens)
            rows = torch.arange(win_start, start + s, device=all_ids.device).clamp_min(0)
            ids = all_ids.index_select(0, rows)
        window = torch.cat([halo_from_previous_rank(streams, halo, cp_group), streams], dim=0)
        bounds = cu_seqlens_host if cu_seqlens_host is not None else cu_seqlens.tolist()
        width = halo + s
        cuts = sorted({0, width} | {int(c) - win_start for c in bounds if win_start < int(c) < start + s})
        segments = torch.tensor(cuts, dtype=torch.int32, device=streams.device)
        return self._increment(window, ids, segments)[halo:]

    def forward(
        self, streams: Tensor, input_ids: Tensor, cu_seqlens: Optional[Tensor], cu_seqlens_host=None
    ) -> Tensor:
        """``streams`` ``[s(/tp), b, n*C]``, ``input_ids`` ``[b, s]`` -> increment ``[s(/tp), b, n*C]``."""
        sp = bool(self.config.sequence_parallel) and self.tp_group is not None and self.tp_group.size() > 1
        full = streams
        if sp:
            full = tensor_parallel.gather_from_sequence_parallel_region(
                streams, tensor_parallel_output_grad=False, group=self.tp_group
            )
        s, b = full.shape[:2]
        if cu_seqlens is not None and b != 1:
            raise ValueError("packed Qwen4 PLE expects micro-batch dim 1")
        cp_size, cp_rank, cp_group = cp_state()
        if cp_group is not None:
            check_contiguous_shard(cu_seqlens, s, cp_size, cu_seqlens_host)
            out = self._forward_cp(full[:, 0], input_ids[0, :s], cu_seqlens, cu_seqlens_host, cp_group, cp_rank)
            out = out.unsqueeze(1)
            if sp:
                out = tensor_parallel.scatter_to_sequence_parallel_region(out, group=self.tp_group)
            return out
        outs = []
        for i in range(b):
            with torch.no_grad():
                ids = self.ple_embedding.compute_ngram_ids(input_ids[i, :s], cu_seqlens)
                emb = self.ple_embedding(ids)
            key = self.key_proj(emb)
            value = self.value_proj(emb)
            seg = cu_seqlens
            if seg is not None and int(seg[-1]) < s:
                seg = torch.cat([seg, seg.new_tensor([s])])
            outs.append(
                ple_gate_conv_triton(
                    full[:, i],
                    key,
                    value,
                    self.norm_key_weight,
                    self.norm_query_weight,
                    self.norm_conv_weight,
                    self.conv1d_weight,
                    self.n,
                    self.eps,
                    self.conv_dilation,
                    seg,
                )
            )
        out = torch.stack(outs, dim=1)
        if sp:
            out = tensor_parallel.scatter_to_sequence_parallel_region(out, group=self.tp_group)
        return out
