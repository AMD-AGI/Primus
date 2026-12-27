###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Data-side packing for variable-length batches: host-built ``cu_seqlens`` and the text padding description.

A batch is padded to its longest text (``[B, L, D]``), the padding is *not* part of the sample. What the model needs
to ignore it is the per-sample real length. :class:`TextPacking` holds those lengths on the host (python ints) and
derives everything a variable-length attention call reads from them: ``cu_seqlens`` (int32, the contract of the flash
varlen kernels), the key-padding mask for a masked-SDPA reference, and the gather index that picks the real key rows
out of the flattened ``[B * kv_len]`` sequence. Building these from host integers costs one host-to-device copy and
no device-to-host read, which is the property that keeps the step free of syncs (the same design reason as the
AutoModel ``cu_seqlens`` helper this module re-implements for the diffusers path, which was read, not imported).

The key layout of one attention call is ``[text region of width T | extra tokens]``:

* cross-attention (Wan): the keys are the text only, ``extra = 0`` and ``T`` is the width of the context the block
  receives (Wan pads the text to 512 after the mask was made, so ``T`` may be wider than the mask);
* joint attention (Flux, Qwen-Image): the keys are ``[text | image]``, ``T`` the text width and ``extra`` the image
  tokens, which are always valid.

Sample ``b`` therefore contributes ``lengths[b] + extra`` real keys; padding is only ever at the tail of the text
region (a left-padded or non-contiguous text mask is refused by :func:`lengths_from_mask`).

Also here: :func:`pack_flat` / :func:`unpack_flat` for the flat ``[sum(lengths), D]`` layout.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Sequence, Tuple

import torch

#: key of the packing dict inside the batch's ``conditioning``
CONDITIONING_KEY = "text_packing"


def lengths_from_mask(mask: torch.Tensor, names: Optional[Sequence[str]] = None) -> Tuple[int, ...]:
    """Per-row real lengths of a right-padded boolean ``[B, L]`` mask (a host read; call it in the data thread).

    Raises ``ValueError`` for a row with no valid token (a zero-length segment is not representable for the varlen
    kernels) and for a mask whose valid tokens are not a prefix (left padding or holes would need a different
    layout than ``[text region | extra]``). ``names`` (one per row: sample path or prompt) are quoted in the error.
    """
    if mask.dim() != 2:
        raise ValueError(f"expected a [B, L] text mask, got shape {tuple(mask.shape)}")
    m = mask.detach().to("cpu")
    if m.dtype != torch.bool:
        m = m.ne(0)
    lengths = m.sum(dim=1)
    prefix = torch.arange(m.shape[1]).unsqueeze(0) < lengths.unsqueeze(1)
    if not torch.equal(prefix, m):
        raise ValueError(
            "the text mask is not right-padded (its valid tokens are not a prefix of each row): variable-length "
            "batches support right padding only"
        )
    out = tuple(int(x) for x in lengths.tolist())
    empty = [i for i, n in enumerate(out) if n < 1]
    if empty:
        who = "; samples: " + ", ".join(repr(str(names[i])) for i in empty if i < len(names)) if names else ""
        raise ValueError(
            f"rows {empty} of the text mask have no valid token (an all-zero cached text embedding?): a "
            f"zero-length text cannot be packed{who}"
        )
    return out


def cu_seqlens_from_lengths(lengths: Sequence[int], device: Optional[torch.device] = None) -> torch.Tensor:
    """``int32 [n + 1]`` cumulative segment starts (the varlen kernels reject int64 boundaries)."""
    if len(lengths) == 0:
        raise ValueError("lengths is empty: there is nothing to pack")
    if any(int(n) < 1 for n in lengths):
        raise ValueError(f"every segment needs at least one token, got lengths {list(map(int, lengths))}")
    starts = [0]
    for n in lengths:
        starts.append(starts[-1] + int(n))
    return torch.tensor(starts, dtype=torch.int32, device=device)


@dataclass(frozen=True)
class KeyLayout:
    """The key sequence of one attention call, ``[text region of width text_width | extra tokens]``."""

    text_width: int
    extra: int = 0

    @property
    def kv_len(self) -> int:
        return self.text_width + self.extra


class TextPacking:
    """Real text lengths of one batch (host ints) and the tensors derived from them."""

    def __init__(self, lengths: Sequence[int], text_len: int):
        self.lengths: Tuple[int, ...] = tuple(int(n) for n in lengths)
        self.text_len = int(text_len)
        if not self.lengths:
            raise ValueError("a batch needs at least one sample")
        if min(self.lengths) < 1:
            raise ValueError(f"every sample needs at least one text token, got lengths {list(self.lengths)}")
        if max(self.lengths) > self.text_len:
            raise ValueError(
                f"a text of {max(self.lengths)} tokens does not fit the padded width {self.text_len}"
            )

    # ---- construction ---------------------------------------------------------------------------
    @classmethod
    def from_mask(cls, mask: torch.Tensor) -> "TextPacking":
        return cls(lengths_from_mask(mask), mask.shape[1])

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "TextPacking":
        return cls(d["lengths"], d["text_len"])

    def as_dict(self) -> dict:
        """The form carried in the batch dict: tensors the engine moves to the device (``mask`` ``[B, text_len]`` bool,
        ``cu_seqlens`` int32 ``[B + 1]`` over the text only; the attention layers derive their per-layout tensors from
        these on the device, see :meth:`key_tensors_on_device`) and the host ints ``lengths`` / ``text_len`` /
        ``max_seqlen`` that it leaves alone."""
        return {
            "lengths": self.lengths,
            "text_len": self.text_len,
            "max_seqlen": max(self.lengths),
            "mask": self.key_mask(KeyLayout(self.text_len)),
            "cu_seqlens": self.cu_seqlens(KeyLayout(self.text_len)),
        }

    # ---- derived tensors -------------------------------------------------------------------------
    @property
    def batch(self) -> int:
        return len(self.lengths)

    def _check(self, layout: KeyLayout) -> None:
        if layout.extra < 0:
            raise ValueError(f"negative number of extra key tokens: {layout.extra}")
        if max(self.lengths) > layout.text_width:
            raise ValueError(
                f"a text of {max(self.lengths)} tokens does not fit the key layout's text width {layout.text_width}"
            )

    def cu_seqlens(self, layout: KeyLayout, device: Optional[torch.device] = None) -> torch.Tensor:
        """``int32 [B + 1]``: cumulative real key counts (``lengths[b] + extra`` each)."""
        self._check(layout)
        return cu_seqlens_from_lengths([n + layout.extra for n in self.lengths], device)

    def max_seqlen(self, layout: KeyLayout) -> int:
        self._check(layout)
        return max(self.lengths) + layout.extra

    def key_mask(self, layout: KeyLayout, device: Optional[torch.device] = None) -> torch.Tensor:
        """Bool ``[B, kv_len]``, True on real keys (the masked-SDPA reference and the fallback)."""
        self._check(layout)
        lens = torch.tensor(self.lengths, dtype=torch.long, device=device).unsqueeze(1)
        pos = torch.arange(layout.kv_len, device=device).unsqueeze(0)
        return (pos < lens) | (pos >= layout.text_width)

    def gather_index(self, layout: KeyLayout, device: Optional[torch.device] = None) -> torch.Tensor:
        """Int64 indices of the real keys in the flattened ``[B * kv_len]`` sequence, in sample order."""
        self._check(layout)
        idx: List[torch.Tensor] = []
        for b, n in enumerate(self.lengths):
            base = b * layout.kv_len
            idx.append(torch.arange(base, base + n))
            if layout.extra:
                idx.append(torch.arange(base + layout.text_width, base + layout.kv_len))
        return torch.cat(idx).to(device) if device is not None else torch.cat(idx)

    def key_tensors_on_device(
        self, layout: KeyLayout, text_mask: torch.Tensor, cu_text: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(key_mask [B, kv_len], cu_seqlens_k int32 [B + 1], gather_index int64)`` of ``layout`` derived from the
        device tensors of :meth:`as_dict` (``text_mask`` ``[B, text_len]`` bool, ``cu_text`` int32 ``[B + 1]``).
        Only device arithmetic: no host-to-device copy, no device-to-host read. The gather index has the host-known
        length ``sum(lengths) + B * extra``, so no ``nonzero`` is needed. Equal to the host-built tensors of
        :meth:`key_mask`, :meth:`cu_seqlens` and :meth:`gather_index`."""
        self._check(layout)
        dev, b, tw = cu_text.device, self.batch, layout.text_width
        m = text_mask[:, :tw]
        if m.shape[1] < tw:  # Wan pads the text after the mask was made
            m = torch.cat([m, m.new_zeros(b, tw - m.shape[1])], dim=1)
        if layout.extra:
            m = torch.cat([m, m.new_ones(b, layout.extra)], dim=1)
        cu_k = cu_text + torch.arange(b + 1, device=dev, dtype=torch.int32) * layout.extra
        cu64 = cu_k.to(torch.int64)
        total = sum(self.lengths) + b * layout.extra  # host-known: no device read
        j = torch.arange(total, device=dev, dtype=torch.int64)
        seq = torch.searchsorted(cu64[1:], j, right=True)
        pos = j - cu64[seq]
        text_n = (cu_text[1:] - cu_text[:-1]).to(torch.int64)[seq]
        index = seq * layout.kv_len + torch.where(pos < text_n, pos, tw + pos - text_n)
        return m, cu_k, index


def pack_flat(padded: torch.Tensor, packing: TextPacking) -> torch.Tensor:
    """``[B, L, ...]`` (right padded) -> ``[sum(lengths), ...]`` with the samples back to back."""
    if padded.shape[0] != packing.batch:
        raise ValueError(f"batch {padded.shape[0]} != packing batch {packing.batch}")
    return torch.cat([padded[b, :n] for b, n in enumerate(packing.lengths)], dim=0)


def unpack_flat(flat: torch.Tensor, packing: TextPacking, length: Optional[int] = None) -> torch.Tensor:
    """Inverse of :func:`pack_flat`: zero-pad to ``length`` (default ``packing.text_len``)."""
    length = packing.text_len if length is None else length
    out = flat.new_zeros((packing.batch, length) + tuple(flat.shape[1:]))
    start = 0
    for b, n in enumerate(packing.lengths):
        out[b, :n] = flat[start : start + n]
        start += n
    return out


class VarlenAdapter:
    """Wraps a model's conditioning adapter: after ``adapt`` it adds ``conditioning["text_packing"]`` built from the
    batch's text mask (``text_mask``, or its Qwen-Image alias ``prompt_embeds_mask``). Runs where the adapter runs (the
    data thread, CPU tensors), so the lengths are read once on the host and never again."""

    NAME_KEYS = ("sample_paths", "video_paths", "prompts")  #: per-row names quoted in an empty-text error
    MASK_KEYS = (
        "prompt_embeds_mask",
        "text_mask",
    )  # the Qwen-Image adapter's order; identical in the latents source

    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, name):  # the wrapped adapter's own attributes (text_len, ...)
        if name == "inner":  # not set yet (copy / pickle build the object without __init__)
            raise AttributeError(name)
        return getattr(self.inner, name)

    def adapt(self, batch: Mapping[str, Any]):
        latents, conditioning = self.inner.adapt(batch)
        mask = next((batch[k] for k in self.MASK_KEYS if batch.get(k) is not None), None)
        if mask is None:
            raise ValueError(
                "primus_diffusion_varlen.enable needs a text mask in the batch (text_mask / prompt_embeds_mask); "
                "this data source did not provide one"
            )
        conditioning = dict(conditioning)
        names = next((batch[k] for k in self.NAME_KEYS if batch.get(k)), None)
        conditioning[CONDITIONING_KEY] = TextPacking(lengths_from_mask(mask, names), mask.shape[1]).as_dict()
        return latents, conditioning
