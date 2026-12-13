###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Fused Wan attention projections (``primus_diffusion_wan.fused_qkv``).

Self-attention ``to_q`` / ``to_k`` / ``to_v`` become one ``to_qkv`` linear and cross-attention ``to_k`` / ``to_v`` one
``to_kv`` linear; the originals are deleted (no dead parameters for FSDP2 to gather or the optimizer to hold). Setting
``attn.fused_projections = True`` makes the stock diffusers ``WanAttnProcessor`` take its packed path
(``to_qkv(h).chunk(3)`` / ``to_kv(ctx).chunk(2)``), so no processor patch is needed.

diffusers' own ``fuse_projections`` keeps the originals registered and its ``unfuse_projections`` drops the fused module
without copying the trained weights back, so neither is used here. Checkpoints written for diffusers (``save_pretrained``,
the weight export) are split back to the stock names by :func:`split_rows`; a DCP resume checkpoint keeps the fused names
and must be resumed with the same setting (``PrimusWanTransformer.check_resume_state``).

Numerics: the weights round-trip bitwise; the GEMM regrouping changes accumulation order only (MX block scales run along
K, so quantized operands are unchanged; FP8 *tensorwise* scaling shares one weight amax over q/k/v, which is a real
change).
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from typing import Any, Dict, List, Sequence, Tuple

import torch
from torch import nn

from primus.backends.diffusion.diffusers import options

_LOG = logging.getLogger(__name__)
KEY = "primus_diffusion_wan.fused_qkv"
options.declare(
    "primus_diffusion_wan", "fused_qkv"
)  # fuse self-attention q/k/v and cross-attention k/v (false)

SELF_PARTS = ("to_q", "to_k", "to_v")
CROSS_PARTS = ("to_k", "to_v")
SELF_FUSED, CROSS_FUSED = "to_qkv", "to_kv"


def log(message: str) -> None:
    """Rank-0 log line (never fails the run)."""
    _LOG.info(message)
    try:
        from primus.core.utils.module_utils import log_rank_0

        log_rank_0(f"[Primus:Diffusion] {message}")
    except Exception:  # logging must never fail the build
        _LOG.debug("rank-0 log line not written", exc_info=True)


def option() -> bool:
    return options.flag(KEY, False)


def _is_dtensor(t: Any) -> bool:
    return hasattr(t, "full_tensor") or type(t).__name__ == "DTensor"


def is_fused(attn: nn.Module) -> bool:
    return bool(getattr(attn, "_primus_fused_sizes", None))


def fused_name(attn: nn.Module) -> str:
    return CROSS_FUSED if attn.is_cross_attention else SELF_FUSED


def _check(attn: nn.Module, parts: Sequence[str], where: str) -> List[nn.Linear]:
    if getattr(attn, "add_k_proj", None) is not None or getattr(attn, "added_kv_proj_dim", None) is not None:
        raise ValueError(
            f"{KEY}: {where} has an image key/value projection (added_kv_proj_dim, I2V); fusing it is not supported"
        )
    if getattr(attn, "fused_projections", False):
        raise ValueError(
            f"{KEY}: {where} is already fused (diffusers fuse_projections?); its original projections are kept"
        )
    mods = []
    for name in parts:
        mod = attn._modules.get(name)
        if mod is None:
            raise ValueError(
                f"{KEY}: {where} has no {name} (already fused or removed, or another structure than stock diffusers)"
            )
        mods.append(mod)
    for name, mod in zip(parts, mods):
        if type(mod) is not nn.Linear:
            raise ValueError(
                f"{KEY}: {where}.{name} is {type(mod).__name__}, not a plain nn.Linear (quantized / LoRA / wrapped "
                "projections cannot be fused; fuse before the quantization and LoRA hooks)"
            )
        if _is_dtensor(mod.weight) or (mod.bias is not None and _is_dtensor(mod.bias)):
            raise ValueError(
                f"{KEY}: {where}.{name} is a DTensor (tensor parallelism); fusing packs q|k|v rows, which a "
                "column-parallel split would hand to ranks as row blocks, not as heads"
            )
    first = mods[0]
    for name, mod in zip(parts, mods):
        if (mod.bias is None) != (first.bias is None):
            raise ValueError(f"{KEY}: {where}: {name} and {parts[0]} differ in having a bias")
        if (
            mod.in_features != first.in_features
            or mod.weight.dtype != first.weight.dtype
            or mod.weight.device != first.weight.device
            or mod.weight.requires_grad != first.weight.requires_grad
        ):
            raise ValueError(
                f"{KEY}: {where}: {name} and {parts[0]} differ in in_features, dtype, device or requires_grad"
            )
        if mod.bias is not None and mod.bias.requires_grad != mod.weight.requires_grad:
            raise ValueError(f"{KEY}: {where}.{name}: bias and weight differ in requires_grad")
    return mods


@torch.no_grad()
def fuse_attention(attn: nn.Module, where: str = "attention") -> str:
    """Fuse one ``WanAttention`` in place; returns the fused module's name. Refuses (``ValueError`` naming ``where``)
    what cannot be fused exactly; never half-fuses."""
    if is_fused(attn) or getattr(attn, "fused_projections", False):
        raise ValueError(f"{KEY}: {where} is already fused")
    cross = bool(attn.is_cross_attention)
    parts = CROSS_PARTS if cross else SELF_PARTS
    target = CROSS_FUSED if cross else SELF_FUSED
    mods = _check(attn, parts, where)
    first = mods[0]
    sizes = tuple(m.out_features for m in mods)
    has_bias = first.bias is not None
    requires_grad = first.weight.requires_grad
    with torch.device("meta"):
        fused = nn.Linear(first.in_features, sum(sizes), bias=has_bias)
    fused.weight = nn.Parameter(torch.cat([m.weight.detach() for m in mods], 0), requires_grad=requires_grad)
    if has_bias:
        fused.bias = nn.Parameter(torch.cat([m.bias.detach() for m in mods], 0), requires_grad=requires_grad)
    # the fused module takes the first original's slot: parameter order stays "same place, fewer tensors"
    rebuilt: "OrderedDict[str, nn.Module]" = OrderedDict()
    for name, mod in attn._modules.items():
        if name == parts[0]:
            rebuilt[target] = fused
        elif name in parts:
            continue
        else:
            rebuilt[name] = mod
    attn._modules = rebuilt
    attn.fused_projections = True
    attn._primus_fused_sizes = sizes
    return target


def fuse_blocks(blocks: Sequence[nn.Module]) -> Tuple[int, int]:
    """Fuse ``attn1`` (self) and ``attn2`` (cross) of every block. Returns ``(self_count, cross_count)``. Refuses a
    partially fused model."""
    blocks = list(blocks)
    if not blocks:
        raise ValueError(f"{KEY}: the model has no blocks")
    state = [(is_fused(b.attn1), is_fused(b.attn2)) for b in blocks]
    if all(a and c for a, c in state):
        return len(blocks), len(blocks)  # idempotent
    if any(a or c for a, c in state):
        raise ValueError(f"{KEY}: the model is partially fused; refusing to fuse the rest")
    for i, block in enumerate(blocks):  # check everything before touching anything
        _check(block.attn1, SELF_PARTS, f"block {i} attn1")
        _check(block.attn2, CROSS_PARTS, f"block {i} attn2")
    for i, block in enumerate(blocks):
        fuse_attention(block.attn1, f"block {i} attn1")
        fuse_attention(block.attn2, f"block {i} attn2")
    return len(blocks), len(blocks)


def split_table(model: nn.Module) -> Dict[str, List[Tuple[str, int, int]]]:
    """``{fused parameter name: [(stock name, row offset, rows), ...]}`` for every fused attention of ``model`` (names
    without wrapper prefixes, ``.weight`` and ``.bias``). Empty when nothing is fused."""
    from primus.backends.diffusion.diffusers.export.names import clean_name

    table: Dict[str, List[Tuple[str, int, int]]] = {}
    for module_name, attn in model.named_modules():
        sizes = getattr(attn, "_primus_fused_sizes", None)
        if not sizes:
            continue
        base = clean_name(module_name)
        cross = bool(attn.is_cross_attention)
        parts = CROSS_PARTS if cross else SELF_PARTS
        fused = attn._modules[CROSS_FUSED if cross else SELF_FUSED]
        for kind in ("weight", "bias"):
            if getattr(fused, kind, None) is None:
                continue
            offset, pieces = 0, []
            for part, rows in zip(parts, sizes):
                pieces.append((f"{base}.{part}.{kind}", offset, rows))
                offset += rows
            table[f"{base}.{fused_name(attn)}.{kind}"] = pieces
    return table


def split_rows(full: torch.Tensor, pieces: Sequence[Tuple[str, int, int]]) -> List[Tuple[str, torch.Tensor]]:
    """The stock-named row blocks of a fused tensor. Each piece is cloned: safetensors refuses tensors that share
    storage, and a view of the fused tensor would keep the whole thing alive."""
    return [(name, full.narrow(0, off, rows).clone()) for name, off, rows in pieces]
