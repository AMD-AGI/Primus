###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Opt-in: the MoE layer of a Nucleus-Image block returns the dtype the dense FFN of the same model returns
(``primus_diffusion_moe.output_dtype: compute``), so a MoE block keeps the residual stream in the dtype of a dense block's.

Under ``torch.autocast`` (bf16) the block's ``pre_mlp_norm`` is a ``LayerNorm``, which autocast runs in fp32, so the MoE layer is called
with fp32 inputs and returns fp32 (the token-choice layer: ``type_as`` of its fp32 input; the stock expert-choice layer: its routed output
is cast to the fp32 input dtype and ``scatter_add`` promotes to fp32). The dense FFN is built of ``Linear`` layers, which autocast runs in
bf16, so it returns bf16. Left alone (``output_dtype: stock``, the default), ``hidden_states + gate2.tanh() * img_mlp_output`` turns the
residual stream fp32 from the first MoE block on: twice the activation bytes and twice the pipeline-stage send bytes, and one more compile
cache entry per block code object. ``to_compute_dtype`` rounds the layer's output to the autocast compute dtype before the residual add,
which is what the dense FFN's last ``Linear`` does; without autocast it is the identity (a bf16 or fp32 model already keeps one dtype
through the block).

With ``output_dtype: compute`` the token-choice layer (``token_choice.py``) calls ``to_compute_dtype`` itself (its ``cast_output`` flag,
set when ``to_token_choice`` swaps it). The stock expert-choice layer (diffusers' ``NucleusMoELayer``) is swapped in place to
``NucleusExpertChoiceMoE``, a subclass whose ``forward`` is the stock one plus the cast (same parameters, names and checkpoint keys;
``PrimusNucleusMoEImageTransformer.load`` does the swap). With the default nothing is swapped: the layers are the stock ones. The cast
sits inside the layer's own ``forward``, which a compiled model runs eagerly (``compile/hook.py``: ``run_eagerly``), so it changes no
compiled graph.
"""

from __future__ import annotations

from typing import Optional

import torch
from diffusers.models.transformers.transformer_nucleusmoe_image import NucleusMoELayer
from torch import nn

from primus.backends.diffusion.diffusers.distributed.ep_token_choice import (
    autocast_dtype,
)


def output_dtype_is_compute() -> bool:
    """Whether ``primus_diffusion_moe.output_dtype`` is ``compute`` (default ``stock``); validated as the other keys of the section."""
    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.distributed.ep import (
        OUTPUT_DTYPES,
        SECTION,
    )

    value = options.string(f"{SECTION}.output_dtype", "stock").lower()
    if value not in OUTPUT_DTYPES:
        raise ValueError(f"{SECTION}.output_dtype must be one of {OUTPUT_DTYPES}, got {value!r}")
    return value == "compute"


def to_compute_dtype(out: torch.Tensor) -> torch.Tensor:
    """``out`` in the autocast compute dtype of its device when autocast is enabled (what a ``Linear`` returns), else unchanged."""
    dtype = autocast_dtype(out.device)
    return out if dtype is None or out.dtype == dtype else out.to(dtype)


class NucleusExpertChoiceMoE(NucleusMoELayer):
    """The stock expert-choice layer with its output in the compute dtype (see the module docstring)."""

    def forward(
        self,
        hidden_states: torch.Tensor,
        hidden_states_unmodulated: torch.Tensor,
        timestep: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return to_compute_dtype(super().forward(hidden_states, hidden_states_unmodulated, timestep))


def swap_expert_choice_layers(model: nn.Module) -> int:
    """Swap every stock ``NucleusMoELayer`` of ``model`` to ``NucleusExpertChoiceMoE`` in place (a layer that is already swapped, or that is
    token choice, is left alone). Returns the number of layers swapped."""
    count = 0
    for module in model.modules():
        if type(module) is NucleusMoELayer:
            module.__class__ = NucleusExpertChoiceMoE
            count += 1
    return count
