###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""A Flux single block's ``proj_out`` as two parameters (``primus_diffusion_flux.fused_single_mlp``): the reverse of ``fused_qkv``.

``proj_out`` contracts over ``[attention output | MLP activation]``, so its weight ``[H, Ko + F]`` is two column blocks:
``proj_out(cat([attn, act])) = attn @ W[:, :Ko].T + act @ W[:, Ko:].T + b``. Turbo's ``mlp_proj_fp6`` computes it as two
MXFP6 GEMMs, and its packers read a contiguous row-major operand, so a column slice of one ``[H, Ko + F]`` parameter would
have to be copied to two contiguous tensors every forward, and the two weight gradients concatenated every backward. Holding
the weight as two parameters from the start needs neither (Megatron's local MXFP6 single block does the same). At build, each
``proj_out`` (a ``Float6Linear``) becomes

* ``proj_out_attn``: a ``Float6Linear`` over the attention output, ``weight [H, Ko]``, carrying ``proj_out``'s bias;
* ``proj_out_mlp``: a ``Float6Linear`` over the activation, ``weight [H, F]``, no bias;

in ``proj_out``'s slot of the block (so the parameter order is "same place, one more tensor"); the original is deleted. The two
halves are exact copies of the columns, so the build is bitwise. Both stay ``Float6Linear``s of ``proj_out``'s config, so the
stock expression (the per-call fallback) is ``proj_out_attn(attn) + proj_out_mlp(act)``, FLOPs counting walks them as it
walked ``proj_out`` (``2 * (Ko + F) * H`` per token in all), and the precision census, which is logged by the quantization hook
before this one, still says what the swap converted (the live ``Float6Linear`` count is one per single block higher).

Checkpoints: weight exports and diffusers checkpoints (``save_pretrained``) write the stock ``proj_out.weight`` /
``proj_out.bias`` back, the halves concatenated along the columns (:func:`merge_table`, applied by ``export_tensors`` and
``PrimusFluxTransformer.stock_state_dict``); a DCP resume checkpoint keeps the split names and must be resumed with the same
layout (``PrimusFluxTransformer.check_resume_state``), as for ``fused_qkv``.

Only the MXFP6 (A6W6) forward splits. The A6W4 forward (``primus_diffusion_precision.mxfp6_fprop_weight: mxfp4``) contracts
``proj_out`` in one GEMM over ``[attention | MLP]``, so ``fused_single_mlp`` leaves ``proj_out`` whole there and never calls
:func:`split_block`: the block, the model's ``_primus_split_proj_out`` flag, the exports and the resume record stay the stock ones.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn

#: the two modules that replace a single block's ``proj_out``
ATTN = "proj_out_attn"
MLP = "proj_out_mlp"
#: the stock module they are merged back into on export
STOCK = "proj_out"
#: set on a split block: ``(Ko, F)``, the column widths of the attention and MLP halves
_SIZES = "_primus_split_proj_out_sizes"

#: ``{stock name: (dim, [(split name, offset, size), ...])}``: the stock tensor is the split tensors concatenated along ``dim``
MergeTable = Dict[str, Tuple[int, List[Tuple[str, int, int]]]]


def _sizes(block: nn.Module) -> Optional[Tuple[int, int]]:
    """``(Ko, F)`` of a split block, else ``None``. Read from the instance only: an activation-checkpoint wrapper forwards
    unknown attributes to the block it wraps and would answer for it."""
    return vars(block).get(_SIZES)


def is_split(block: nn.Module) -> bool:
    return bool(_sizes(block))


def linear_like(old: nn.Linear, weight: torch.Tensor, bias: Optional[torch.Tensor]) -> nn.Linear:
    """A linear of ``old``'s class and settings (a ``Float6Linear``: config, ``eval_bf16``, ``min_tokens``, mode) holding ``weight``
    and ``bias`` as its own parameters (``fused_linear1`` builds its fused first linear with it as well)."""
    with torch.device("meta"):
        new = nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None)
    new.weight = nn.Parameter(weight, requires_grad=old.weight.requires_grad)
    if bias is not None:
        new.bias = nn.Parameter(bias, requires_grad=old.bias.requires_grad)
    extra = {k: v for k, v in vars(old).items() if k not in vars(new)}  # what the swap set on the instance
    new.__class__ = type(old)
    for name, value in extra.items():
        setattr(new, name, value)
    new.training = old.training
    return new


@torch.no_grad()
def split_block(block: nn.Module, features: int) -> Tuple[int, int]:
    """Replace ``block.proj_out`` by ``proj_out_attn`` / ``proj_out_mlp``; ``features`` is the width of the activation half
    (``proj_mlp.out_features``). Returns ``(Ko, F)``. The caller has checked the block (``fused_single_mlp.check_block``);
    this never half-splits (everything is built before the block is touched)."""
    proj_out = block.proj_out
    ko = proj_out.in_features - features
    weight = proj_out.weight.detach()
    bias = None if proj_out.bias is None else proj_out.bias.detach().clone()
    attn = linear_like(proj_out, weight[:, :ko].contiguous(), bias)
    mlp = linear_like(proj_out, weight[:, ko:].contiguous(), None)
    rebuilt: "OrderedDict[str, nn.Module]" = OrderedDict()
    for name, mod in block._modules.items():
        if name == STOCK:
            rebuilt[ATTN], rebuilt[MLP] = attn, mlp
        else:
            rebuilt[name] = mod
    block._modules = rebuilt
    setattr(block, _SIZES, (ko, features))
    return ko, features


def merge_table(model: nn.Module) -> MergeTable:
    """``{stock name: (dim, [(split name, offset, size), ...])}`` for every split single block of ``model`` (names without
    wrapper prefixes): ``proj_out.weight`` is ``proj_out_attn.weight`` and ``proj_out_mlp.weight`` side by side (dim 1),
    ``proj_out.bias`` is ``proj_out_attn.bias`` (one piece: a rename). Empty when nothing is split."""
    from primus.backends.diffusion.diffusers.export.names import clean_name

    table: MergeTable = {}
    for module_name, block in model.named_modules():
        sizes = _sizes(block)
        if not sizes:
            continue
        # clean the whole path: the block itself may be the wrapped module (``....<i>._checkpoint_wrapped_module``)
        base = clean_name(f"{module_name}.")[:-1]
        ko, features = sizes
        table[f"{base}.{STOCK}.weight"] = (
            1,
            [(f"{base}.{ATTN}.weight", 0, ko), (f"{base}.{MLP}.weight", ko, features)],
        )
        attn = block._modules[ATTN]
        if attn.bias is not None:
            table[f"{base}.{STOCK}.bias"] = (0, [(f"{base}.{ATTN}.bias", 0, attn.out_features)])
    return table
