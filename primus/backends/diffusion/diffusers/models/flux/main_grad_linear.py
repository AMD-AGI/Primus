###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The Flux adaLN modulation linears as ``MainGradLinear`` (``primus_diffusion_parallel.flat_fused_wgrad``).

Flux has 76 bf16 linears that no MXFP6 recipe takes (M = 32 rows, ``quant_filters`` excludes everything named ``*norm*``): the
modulation linear of each double block's two streams (``transformer_blocks.*.norm1.linear``, ``.norm1_context.linear``) and of
each single block (``single_transformer_blocks.*.norm.linear``). Their weight gradients are copied every step into the
flat gradient buffer of ``sharding: zero1_flat``. With ``flat_fused_wgrad`` on this hook turns each of them into a
:class:`~primus.backends.diffusion.diffusers.quantization.turbo.MainGradLinear` by ``__class__`` assignment (parameters, names and
``state_dict`` keys are untouched): until ``zero1_flat`` has wired it (``distributed/flat_wgrad.py``) it is the stock
``nn.Linear``, and once it has, its weight gradient is written into the flat buffer by Turbo's ``linear_main_grad``.

Safe next to the other Flux hooks: ``is_adaln_zero`` / ``is_adaln_zero_single`` look at the norm's type and its hooks, and
``has_no_hooks`` is not recursive; ``is_plain_linear`` (``type(m) is nn.Linear``) serves only the feed-forward's ``linear_gelu``,
which an MXFP6 precision refuses. The hook runs at order 280: after the fused ops (160), the quantization swap (200), the fused
MLPs (210, 215) and the joint single stream (216), which is where the linears it must not take (quantized ones) are known, and
before the compile preparation (290) and the flat buckets (400).
"""

from __future__ import annotations

import logging
from typing import Any, List

import torch.nn as nn

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.quantization.turbo import MainGradLinear

_LOG = logging.getLogger(__name__)

KEY = "primus_diffusion_parallel.flat_fused_wgrad"
MAIN_GRAD_LINEAR_HOOK_ORDER = 280


def modulation_linears(model: Any) -> List[tuple]:
    """``(name, linear)`` of every stock ``nn.Linear`` (with a trainable weight) that is a block's adaLN modulation linear:
    ``norm1.linear`` and ``norm1_context.linear`` of the double blocks, ``norm.linear`` of the single blocks. A linear that an
    earlier hook already turned into something else (an MXFP6 linear) is not one."""
    found = []
    blocks = (
        ("transformer_blocks", ("norm1", "norm1_context")),
        ("single_transformer_blocks", ("norm",)),
    )
    for attr, norms in blocks:
        for i, block in enumerate(getattr(model, attr, None) or ()):
            block = getattr(block, "_checkpoint_wrapped_module", block)
            for norm_name in norms:
                linear = getattr(getattr(block, norm_name, None), "linear", None)
                if type(linear) is nn.Linear and linear.weight.requires_grad and linear.bias is not None:
                    found.append((f"{attr}.{i}.{norm_name}.linear", linear))
    return found


def swap(model: Any) -> int:
    """Turn every modulation linear into a ``MainGradLinear``; returns how many."""
    linears = modulation_linears(model)
    for _name, linear in linears:
        linear.__class__ = MainGradLinear
    return len(linears)


class MainGradLinearBuildHook:
    name = "flux_main_grad_linear"
    order = MAIN_GRAD_LINEAR_HOOK_ORDER

    def applies(self, model: Any, config: Any) -> bool:
        return options.flag(KEY, False)

    def apply(self, model: Any, config: Any) -> Any:
        count = swap(model)
        _LOG.info("[diffusers] %s: %d adaLN modulation linears are MainGradLinear", KEY, count)
        return model
