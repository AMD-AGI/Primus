###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Ergo self-attention: weighted QK RMSNorm, then interleaved (GPT-J) RoPE in fp32.

HF ``ErgoAttention`` splits the fused ``qkv_proj``, applies ``q_norm`` / ``k_norm`` (fp32 math,
rounded to the branch dtype), then rotates q and k in fp32 with cos / sin from float64 angles
(``position_ids.double() * inv_freq``) and rounds back. Global layers (every 4th) get no RoPE.

Megatron's unfused RoPE rounds cos / sin to the input dtype (bf16 in training) and multiplies in
that dtype. Here the forward takes the rotary frequencies away from Megatron (``rotary_pos_emb=None``)
and :meth:`get_query_key_value_tensors` applies them after the norms, upcast to fp32, as HF does.
The frequencies come from :class:`ErgoRotaryEmbedding` (float64 angles).
"""

import torch
from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
from megatron.core.transformer.attention import SelfAttention

__all__ = ["ErgoRotaryEmbedding", "ErgoSelfAttention", "apply_interleaved_rope"]


class ErgoRotaryEmbedding(RotaryEmbedding):
    """``RotaryEmbedding`` with float64 angles (``positions.double() * inv_freq.double()``),
    as HF ``ErgoRotaryEmbedding``; ``inv_freq`` itself is fp32 in both."""

    def get_freqs_non_repeated(self, max_seq_len: int, offset: int = 0):
        inv = self.inv_freq.to(torch.float64)
        seq = torch.arange(max_seq_len, device=inv.device, dtype=torch.float64) + offset
        if self.seq_len_interpolation_factor is not None:
            seq = seq * (1 / self.seq_len_interpolation_factor)
        return torch.outer(seq, inv)


def _rotate_interleaved(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_interleaved_rope(t: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """HF ``apply_rotary_pos_emb``: ``t`` [s, b, h, d] upcast to fp32, rotated with fp32 cos / sin of
    ``freqs`` [s, 1, 1, d] (interleaved layout, any float dtype), rounded back to ``t.dtype``."""
    freqs = freqs[: t.shape[0]].to(device=t.device)
    cos = torch.cos(freqs).to(torch.float32)
    sin = torch.sin(freqs).to(torch.float32)
    tf = t.float()
    return (tf * cos + _rotate_interleaved(tf) * sin).to(t.dtype)


class ErgoSelfAttention(SelfAttention):
    """SelfAttention whose RoPE runs after the QK norms in fp32 (none on NoPE layers)."""

    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        self._ergo_freqs = None

    def forward(self, hidden_states, attention_mask, *args, **kwargs):
        freqs = kwargs.get("rotary_pos_emb")
        packed = kwargs.get("packed_seq_params")
        if packed is not None and getattr(packed, "qkv_format", None) == "thd":
            raise NotImplementedError("Ergo attention does not support packed (thd) sequences")
        if kwargs.get("inference_context") is not None or kwargs.get("inference_params") is not None:
            raise NotImplementedError("Ergo attention does not support Megatron inference contexts")
        if isinstance(freqs, tuple):
            freqs = freqs[0]
        cfg = self.config
        if cfg.no_rope_freq and cfg.no_rope_freq[self.layer_number - 1]:
            freqs = None
        kwargs["rotary_pos_emb"] = None
        self._ergo_freqs = freqs
        try:
            return super().forward(hidden_states, attention_mask, *args, **kwargs)
        finally:
            self._ergo_freqs = None

    def get_query_key_value_tensors(
        self, hidden_states, key_value_states=None, output_gate=False, split_qkv=True
    ):
        out = super().get_query_key_value_tensors(
            hidden_states, key_value_states, output_gate=output_gate, split_qkv=split_qkv
        )
        freqs = self._ergo_freqs
        if freqs is None:
            return out
        if not split_qkv or output_gate:
            raise RuntimeError("Ergo attention needs split q / k / v and no output gate")
        query, key, value = out
        return apply_interleaved_rope(query, freqs), apply_interleaved_rope(key, freqs), value
