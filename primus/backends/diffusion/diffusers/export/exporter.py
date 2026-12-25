###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Weight export with diffusers names, one full tensor at a time.

``export_tensors(model)`` yields ``(name, tensor)`` where ``tensor`` is the complete (unsharded) parameter. Sharded
(DTensor) weights are gathered with ``full_tensor()`` one tensor at a time, so the peak extra memory is the largest
tensor, never the model; the shards are read lazily from ``state_dict()`` (no communication until a tensor is
reached). Gathering is a collective: **every rank must iterate the generator in step** (consume each tensor, then
ask for the next); every rank receives the full tensors unless ``rank0_only`` is set (the others drain it empty). The consumer drops each tensor before the next
arrives.

Names:
* full weights: the module's own state-dict names (diffusers names; ``model.export_map()`` renames when a model
  deviates), wrapper prefixes (``_checkpoint_wrapped_module.``) removed. PEFT models yield the *base* weights with
  ``base_layer.`` removed, **not merged** with the adapter. A model whose live parameters are concatenations of diffusers
  tensors (``export_splits()``: fused q/k/v) yields the stock pieces; one whose diffusers tensors are concatenations of
  live parameters (``export_merges()``: a split ``proj_out``) yields the stock tensor once all its parts have been gathered
  (a part is held back until its siblings are gathered);
* LoRA only: diffusers LoRA layout ``transformer.<module>.lora_A.weight`` / ``lora_B.weight``, loadable by
  ``load_lora_adapter(..., prefix="transformer")`` of a stock diffusers model.
"""

from __future__ import annotations

from typing import Iterator, Mapping, Optional, Sequence, Tuple

import torch

from primus.backends.diffusion.diffusers.export.names import (
    base_weight_name,
    clean_name,
    diffusers_lora_names,
)
from primus.backends.diffusion.diffusers.interface import PrimusDiffusionModel


def is_peft(model: torch.nn.Module) -> bool:
    return hasattr(model, "peft_config") and hasattr(model, "get_base_model")


def _materialize(t: torch.Tensor, dtype: Optional[torch.dtype], to_cpu: bool) -> torch.Tensor:
    if dtype is not None and t.is_floating_point():
        t = t.to(dtype)  # on the shard for a DTensor: the gather moves the smaller type
    if hasattr(t, "full_tensor"):
        t = t.full_tensor()
    t = t.detach()
    return t.cpu() if to_cpu else t


def named_state(model: torch.nn.Module) -> dict:
    """``state_dict()`` with wrapper prefixes removed; sharded weights stay DTensors (nothing is gathered)."""
    return {clean_name(k): v for k, v in model.state_dict().items()}


def merge_pieces(
    parts: Mapping[str, torch.Tensor], dim: int, pieces: Sequence[Tuple[str, int, int]]
) -> torch.Tensor:
    """The stock tensor of ``pieces`` (``(live name, offset, size)``): ``parts[name]`` concatenated along ``dim``. A new
    tensor (safetensors refuses tensors that share storage) unless there is one piece, which is a rename and returned
    as given. Raises ``ValueError`` for a missing part or a part of the wrong size."""
    ordered = []
    for name, _, size in pieces:
        if name not in parts:
            raise ValueError(f"cannot merge {', '.join(n for n, _, _ in pieces)}: {name} is missing")
        part = parts[name]
        if part.shape[dim] != size:
            raise ValueError(f"{name} has {part.shape[dim]} along dim {dim}, expected {size}")
        ordered.append(part)
    return ordered[0] if len(ordered) == 1 else torch.cat(ordered, dim=dim)


def _lora_rename(name: str, rename: Mapping[str, str]) -> str:
    """Apply ``export_map`` (parameter names) to the module part of ``transformer.<module>.lora_A.weight``."""
    prefix = "transformer."
    body = name[len(prefix) :] if name.startswith(prefix) else name
    module, sep, tail = body.partition(".lora_")
    mapped = rename.get(f"{module}.weight")
    if mapped is None or not mapped.endswith(".weight"):
        return name
    return f"{prefix}{mapped[: -len('.weight')]}{sep}{tail}"


#: buffers that stay fp32 in an export whatever ``dtype`` is (the router selection bias of a token-choice MoE: a bf16 rounding would change the routing)
KEEP_FP32_SUFFIXES = ("e_score_correction_bias",)


def keeps_fp32(name: str) -> bool:
    return name.endswith(KEEP_FP32_SUFFIXES)


def export_tensors(
    model: torch.nn.Module,
    *,
    lora_only: Optional[bool] = None,
    dtype: Optional[torch.dtype] = None,
    to_cpu: bool = False,
    rank0_only: bool = False,
) -> Iterator[Tuple[str, torch.Tensor]]:
    """``(diffusers name, full tensor)`` pairs, one tensor at a time.

    ``lora_only=None`` means the adapter for a PEFT model and the full weights otherwise (one default, shared by the
    engine and the exporter). ``rank0_only`` still gathers every tensor on every rank (the gather is a collective)
    but yields only on rank 0, so the other ranks drain the generator without keeping anything.

    Not supported: PEFT ``modules_to_save`` (trained copies of whole modules) and tied weights (a tied tensor is
    exported under each of its names).
    """
    from primus.backends.diffusion.diffusers.distributed.flat_buckets import flat_of

    flat = flat_of(model)
    if flat is not None:
        # sharding zero1_flat: the weights are views of the flat buckets and the last step's all-gathers are waited by
        # the next forward's pre-hooks; no forward runs before an export, so wait here (before the first read). With the
        # pre-quantized weight gather the weights have no resident bf16 copy: this also refreshes it from the masters.
        flat.prepare_export()
    peft = is_peft(model)
    if lora_only is None:
        lora_only = peft
    state = named_state(model)
    base = model.get_base_model() if peft else model
    rename: Mapping[str, str] = (base.export_map() or {}) if hasattr(base, "export_map") else {}
    splits: Mapping[str, list] = (
        (base.export_splits() or {}) if hasattr(base, "export_splits") and not lora_only else {}
    )
    merges: Mapping[str, tuple] = (
        (base.export_merges() or {}) if hasattr(base, "export_merges") and not lora_only else {}
    )
    merge_of = {live: stock for stock, (_, pieces) in merges.items() for live, _, _ in pieces}
    if lora_only:
        if not peft:
            raise ValueError("lora_only export needs a LoRA model")
        from peft import get_peft_model_state_dict

        if any(getattr(c, "modules_to_save", None) for c in model.peft_config.values()):
            raise NotImplementedError("PEFT modules_to_save are not exported")
        selected = diffusers_lora_names(get_peft_model_state_dict(model, state_dict=state))
        selected = {_lora_rename(k, rename): v for k, v in selected.items()}
    else:
        if peft:
            selected = {
                base_weight_name(k): v
                for k, v in state.items()
                if "lora_" not in k and "modules_to_save" not in k
            }
        else:
            selected = state
        # a fused parameter (model.export_splits()) keeps its own name here and is split after it is gathered; the
        # pieces get the export_map rename. The same for a part of a merged tensor (model.export_merges()), which is
        # merged once its parts are gathered
        selected = {(k if k in splits or k in merge_of else rename.get(k, k)): v for k, v in selected.items()}
    emit = True
    if rank0_only and torch.distributed.is_available() and torch.distributed.is_initialized():
        emit = torch.distributed.get_rank() == 0
    held = {}  # stock name -> {live name: gathered part} of the merged tensors still waiting for a part
    for name, tensor in selected.items():
        full = _materialize(
            tensor, None if keeps_fp32(name) else dtype, to_cpu and emit
        )  # a rank that drops the tensor skips the host copy
        if emit:
            pieces = splits.get(name)
            if name in merge_of:  # a part of a stock tensor: yielded when the last part has been gathered
                stock = merge_of[name]
                dim, parts = merges[stock]
                held.setdefault(stock, {})[name] = full
                if len(held[stock]) == len(parts):
                    yield rename.get(stock, stock), merge_pieces(held.pop(stock), dim, parts)
            elif pieces is None:
                yield name, full
            else:  # rows of a fused tensor -> stock names; cloned, safetensors refuses shared storage
                for stock, off, rows in pieces:
                    yield rename.get(stock, stock), full.narrow(0, off, rows).clone()
        del full
    if held:
        raise ValueError(f"cannot export {sorted(held)}: a part of each is not in the model's state")


class DiffusersWeightExporter:
    """``protocols.WeightExporter`` over ``export_tensors``."""

    def __init__(self, dtype: Optional[torch.dtype] = None, to_cpu: bool = False, rank0_only: bool = False):
        self.dtype = dtype
        self.to_cpu = to_cpu
        self.rank0_only = rank0_only

    def export(
        self, model: PrimusDiffusionModel, *, lora_only: Optional[bool] = None
    ) -> Iterator[Tuple[str, torch.Tensor]]:
        """``lora_only=None``: the adapter for a LoRA model, all weights otherwise (as ``engine.get_per_tensor_param``)."""
        return export_tensors(
            model, lora_only=lora_only, dtype=self.dtype, to_cpu=self.to_cpu, rank0_only=self.rank0_only
        )
