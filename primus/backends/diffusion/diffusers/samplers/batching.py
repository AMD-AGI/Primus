###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Batching of conditioning: classifier-free guidance runs both branches in one batch.

``concat_conditioning(a, b)`` stacks two conditionings along the batch axis. Per key: tensors are concatenated on
dim 0 (when only dim 1 differs, the shorter one is zero-padded and the ``<key>_mask`` of the dict is rebuilt with 1 for
valid and 0 for padded rows, None counting as all valid; padding without a mask key raises; 0-dim tensors must be
equal); lists and tuples are concatenated (Qwen ``img_shapes`` has one entry per sample); equal scalars/None pass through.
Flux position ids (``img_ids``, ``txt_ids``) in the 2-D form ``[N, 3]`` belong to the whole batch, not to a sample: they
are kept once (and must be equal on both sides), not stacked. Anything else raises, so a model whose conditioning does
not batch fails loudly instead of being guessed.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch

#: conditioning keys that hold a position id table the whole batch shares when it is 2-D (diffusers' ``FluxPipeline``
#: form, and what ``flux_ids`` returns): stacking it would give the transformer ids for twice the tokens
_SHARED_IDS = ("img_ids", "txt_ids")


def _is_mask(key: str) -> bool:
    return key.endswith("mask")


def _mask_owner(key: str) -> str:
    """``x_mask`` -> ``x`` (the tensor the mask belongs to)."""
    return key[: -len("mask")].rstrip("_")


def _pad_dim1(t: torch.Tensor, length: int) -> torch.Tensor:
    if t.shape[1] == length:
        return t
    pad = torch.zeros(t.shape[0], length - t.shape[1], *t.shape[2:], dtype=t.dtype, device=t.device)
    return torch.cat([t, pad], dim=1)


def _padded_length(key: str, a: torch.Tensor, b: torch.Tensor) -> int:
    """The common dim-1 length of two tensors that differ only there (raises when they differ elsewhere)."""
    if a.dim() != b.dim():
        raise ValueError(f"conditioning {key!r}: ranks {a.dim()} and {b.dim()} differ")
    if a.dim() == 0:
        return 0
    if a.shape[1:] == b.shape[1:]:
        return a.shape[1] if a.dim() > 1 else 0
    if a.dim() >= 2 and a.shape[2:] == b.shape[2:]:
        return max(a.shape[1], b.shape[1])
    raise ValueError(f"conditioning {key!r}: cannot batch shapes {tuple(a.shape)} and {tuple(b.shape)}")


def concat_conditioning(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict:
    """``a`` then ``b`` along the batch axis (see the module docstring for the per-key rules).

    When a tensor ``x`` has to be zero-padded (its dim-1 lengths differ), the conditioning must carry ``x_mask``:
    both sides get an explicit mask (``1`` for the valid rows, ``0`` for padding; an absent/None mask means all
    rows valid), so the padding is never attended. Without a mask key, padding raises.
    """
    if set(a) != set(b):
        raise ValueError(f"conditionings differ in keys: {sorted(set(a) ^ set(b))}")
    lengths = {
        k: _padded_length(k, a[k], b[k])
        for k in a
        if torch.is_tensor(a[k]) and torch.is_tensor(b[k]) and not _is_mask(k)
    }
    padded = {k for k in lengths if a[k].dim() >= 2 and a[k].shape[1] != b[k].shape[1]}
    out: dict = {}
    for key in a:
        va, vb = a[key], b[key]
        owner = _mask_owner(key) if _is_mask(key) else None
        if owner is not None and owner in padded:
            length = lengths[owner]
            ref = va if torch.is_tensor(va) else vb
            dtype = ref.dtype if torch.is_tensor(ref) else torch.long
            dev = a[owner].device
            sides = []
            for mask, x in ((va, a[owner]), (vb, b[owner])):
                if mask is None:
                    mask = torch.ones(x.shape[0], x.shape[1], dtype=dtype, device=dev)
                sides.append(_pad_dim1(mask.to(dtype), length))
            out[key] = torch.cat(sides, dim=0)
        elif torch.is_tensor(va) and torch.is_tensor(vb):
            if va.dim() == 0:
                if not torch.equal(va, vb):
                    raise ValueError(f"conditioning {key!r}: 0-dim tensors differ and cannot be batched")
                out[key] = va
                continue
            if key in _SHARED_IDS and va.dim() == 2:
                if va.shape != vb.shape or not torch.equal(va, vb):
                    raise ValueError(
                        f"conditioning {key!r}: 2-D position ids are shared by the whole batch and must be equal on "
                        f"both sides, got shapes {tuple(va.shape)} and {tuple(vb.shape)} (a per-sample table is 3-D)"
                    )
                out[key] = va
                continue
            length = _padded_length(key, va, vb)
            if key in padded:
                if f"{key}_mask" not in a:
                    raise ValueError(
                        f"conditioning {key!r} needs padding ({va.shape[1]} vs {vb.shape[1]}) but has no "
                        f"{key}_mask key: padding without a mask would be attended"
                    )
                va, vb = _pad_dim1(va, length), _pad_dim1(vb, length)
            out[key] = torch.cat([va, vb], dim=0)
        elif va is None and vb is None:
            out[key] = None
        elif owner is not None and (va is None) != (vb is None) and torch.is_tensor(a.get(owner)):
            ref = va if va is not None else vb  # same length on both sides here: a missing mask is all ones
            full = [m if m is not None else torch.ones_like(ref) for m in (va, vb)]
            out[key] = torch.cat(full, dim=0)
        elif isinstance(va, (list, tuple)) and isinstance(vb, (list, tuple)):
            out[key] = type(va)(list(va) + list(vb))
        elif va is not None and vb is not None and not torch.is_tensor(va) and va == vb:
            out[key] = va
        else:
            raise ValueError(f"conditioning {key!r} of type {type(va).__name__} cannot be batched")
    return out


def repeat_conditioning(cond: Mapping[str, Any], times: int) -> dict:
    """``cond`` stacked ``times`` times along the batch axis."""
    out = dict(cond)
    for _ in range(times - 1):
        out = concat_conditioning(out, cond)
    return out
