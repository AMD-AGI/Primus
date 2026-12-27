###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Fused Flux attention projections (``primus_diffusion_flux.fused_qkv``).

Every attention's ``to_q`` / ``to_k`` / ``to_v`` becomes one ``to_qkv`` linear, and a double block's text stream
``add_q_proj`` / ``add_k_proj`` / ``add_v_proj`` one ``to_added_qkv`` linear (the single-stream blocks have no text
projections). The originals are deleted: no dead parameters for FSDP2 to gather or the optimizer to hold. This is the
layout diffusers' own ``fuse_qkv_projections`` produces plus AutoModel's ``compact_fused_qkv_projections`` (which removes
the originals); setting ``attn.fused_projections = True`` makes the stock ``FluxAttnProcessor`` take its packed path
(``to_qkv(h).chunk(3)``, ``to_added_qkv(ctx).chunk(3)``), so no processor patch is needed.

diffusers' ``unfuse_projections`` drops the fused module without copying the trained weights back, so it is not used.
Checkpoints written for diffusers (``save_pretrained``, the weight export) are split back to the stock names by
:func:`split_rows`; a DCP resume checkpoint keeps the fused names and must be resumed with the same setting
(``PrimusFluxTransformer.check_resume_state``).

Numerics: the weights round-trip bitwise; the GEMM regrouping changes accumulation order only (the three outputs of a
row-block GEMM are the per-row dot products the three separate GEMMs compute).
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from typing import Any, Dict, List, Sequence, Tuple

import torch
from torch import nn

from primus.backends.diffusion.diffusers import options

_LOG = logging.getLogger(__name__)
KEY = "primus_diffusion_flux.fused_qkv"
options.declare("primus_diffusion_flux", "fused_qkv")  # fuse the q/k/v projections of every attention (false)

#: ``(fused module name, stock parts)`` of the image / joint stream and of the text stream of a double block
IMAGE_STREAM = ("to_qkv", ("to_q", "to_k", "to_v"))
TEXT_STREAM = ("to_added_qkv", ("add_q_proj", "add_k_proj", "add_v_proj"))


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


def streams(attn: nn.Module) -> List[Tuple[str, Tuple[str, ...]]]:
    """The projection groups of ``attn`` that exist: the image stream always, the text stream of a double block."""
    out = [IMAGE_STREAM]
    if getattr(attn, "added_kv_proj_dim", None) is not None:
        out.append(TEXT_STREAM)
    return out


def _check(attn: nn.Module, target: str, parts: Sequence[str], where: str) -> List[nn.Linear]:
    if getattr(attn, "fused_projections", False):
        raise ValueError(
            f"{KEY}: {where} is already fused (diffusers fuse_qkv_projections?); its original projections are kept"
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
        if mod.out_features != first.out_features:
            raise ValueError(
                f"{KEY}: {where}: {name} and {parts[0]} differ in out_features; the processor splits the fused output "
                "into three equal chunks"
            )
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


def _processor_check(attn: nn.Module, where: str) -> None:
    from diffusers.models.transformers.transformer_flux import FluxAttnProcessor

    if type(getattr(attn, "processor", None)) is not FluxAttnProcessor:
        raise ValueError(
            f"{KEY}: {where} has the attention processor {type(getattr(attn, 'processor', None)).__name__}, not "
            "diffusers' FluxAttnProcessor, which is the one that reads the packed projections"
        )


@torch.no_grad()
def fuse_attention(attn: nn.Module, where: str = "attention") -> List[str]:
    """Fuse one ``FluxAttention`` in place; returns the fused modules' names. Refuses (``ValueError`` naming ``where``)
    what cannot be fused exactly; never half-fuses."""
    if is_fused(attn) or getattr(attn, "fused_projections", False):
        raise ValueError(f"{KEY}: {where} is already fused")
    _processor_check(attn, where)
    plan = [(target, parts, _check(attn, target, parts, where)) for target, parts in streams(attn)]
    sizes: Dict[str, Tuple[int, ...]] = {}
    fused_modules: Dict[str, nn.Linear] = {}
    for target, parts, mods in plan:
        first = mods[0]
        has_bias = first.bias is not None
        requires_grad = first.weight.requires_grad
        with torch.device("meta"):
            fused = nn.Linear(first.in_features, sum(m.out_features for m in mods), bias=has_bias)
        fused.weight = nn.Parameter(
            torch.cat([m.weight.detach() for m in mods], 0), requires_grad=requires_grad
        )
        if has_bias:
            fused.bias = nn.Parameter(
                torch.cat([m.bias.detach() for m in mods], 0), requires_grad=requires_grad
            )
        fused_modules[target] = fused
        sizes[target] = tuple(m.out_features for m in mods)
    # each fused module takes the first original's slot: parameter order stays "same place, fewer tensors"
    first_of = {parts[0]: target for target, parts, _ in plan}
    dropped = {name for _, parts, _ in plan for name in parts}
    rebuilt: "OrderedDict[str, nn.Module]" = OrderedDict()
    for name, mod in attn._modules.items():
        if name in first_of:
            rebuilt[first_of[name]] = fused_modules[first_of[name]]
        elif name in dropped:
            continue
        else:
            rebuilt[name] = mod
    attn._modules = rebuilt
    attn.fused_projections = True
    attn._primus_fused_sizes = sizes
    return list(fused_modules)


def attentions(model: nn.Module) -> List[Tuple[str, nn.Module]]:
    """``(where, attention)`` for every block of a Flux transformer, double blocks first."""
    out = []
    for i, block in enumerate(model.transformer_blocks):
        out.append((f"transformer_blocks[{i}].attn", block.attn))
    for i, block in enumerate(model.single_transformer_blocks):
        out.append((f"single_transformer_blocks[{i}].attn", block.attn))
    return out


def fuse_model(model: nn.Module) -> int:
    """Fuse every attention of ``model``. Returns how many were fused. Idempotent; refuses a partially fused model,
    and checks everything before touching anything."""
    attns = attentions(model)
    if not attns:
        raise ValueError(f"{KEY}: the model has no blocks")
    state = [is_fused(a) for _, a in attns]
    if all(state):
        return len(attns)
    if any(state):
        raise ValueError(f"{KEY}: the model is partially fused; refusing to fuse the rest")
    for where, attn in attns:
        _processor_check(attn, where)
        for target, parts in streams(attn):
            _check(attn, target, parts, where)
    for where, attn in attns:
        fuse_attention(attn, where)
    return len(attns)


def split_table(model: nn.Module) -> Dict[str, List[Tuple[str, int, int]]]:
    """``{fused parameter name: [(stock name, row offset, rows), ...]}`` for every fused attention of ``model`` (names
    without wrapper prefixes, ``.weight`` and ``.bias``). Empty when nothing is fused. A projection that is no longer a module
    of its attention (``fused_linear1`` folded a single block's ``to_qkv`` into its ``linear1``) has no entry here.
    """
    from primus.backends.diffusion.diffusers.export.names import clean_name

    table: Dict[str, List[Tuple[str, int, int]]] = {}
    for module_name, attn in model.named_modules():
        sizes = getattr(attn, "_primus_fused_sizes", None)
        if not sizes:
            continue
        base = clean_name(module_name)
        for target, parts in streams(attn):
            fused = attn._modules.get(target)
            if (
                fused is None
            ):  # a single block's to_qkv that ``fused_linear1`` folded into its ``linear1`` (that table has the rows)
                continue
            for kind in ("weight", "bias"):
                if getattr(fused, kind, None) is None:
                    continue
                offset, pieces = 0, []
                for part, rows in zip(parts, sizes[target]):
                    pieces.append((f"{base}.{part}.{kind}", offset, rows))
                    offset += rows
                table[f"{base}.{target}.{kind}"] = pieces
    return table


def split_rows(full: torch.Tensor, pieces: Sequence[Tuple[str, int, int]]) -> List[Tuple[str, torch.Tensor]]:
    """The stock-named row blocks of a fused tensor. Each piece is cloned: safetensors refuses tensors that share
    storage, and a view of the fused tensor would keep the whole thing alive."""
    return [(name, full.narrow(0, off, rows).clone()) for name, off, rows in pieces]
