###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Token-choice MoE for Nucleus-Image: a layer swap of ``NucleusMoELayer`` (expert choice) in place.

``primus_diffusion_moe.router: token_choice`` makes the model's ``to_token_choice`` swap every MoE layer to
``NucleusTokenChoiceMoE``, a ``TokenChoiceMoE`` (``distributed/ep_token_choice.py``: router, aux-loss injection, bias update,
variable-split all-to-all) with the layer's own parameters: the packed experts keep their ``gate_up_proj`` / ``down_proj`` objects and
names, the router weight (``gate.weight``, ``[E, 2H]``: the timestep embedding concatenated with the unmodulated hidden state, as the
stock router reads it) keeps its name, and the shared expert is the layer's own ``FeedForward``. The only new state is the fp32
selection-bias buffer ``gate.e_score_correction_bias``.

**Preset (DeepSeek-V3 style).** sigmoid scores (forced: the layer's own ``use_sigmoid`` is not read), ``top_k`` 8 experts per token, the selected scores renormalised to sum to one, scaled by
the layer's ``route_scale`` (2.5 in the stock config), an aux-loss-free selection bias (``bias_update_factor`` 1e-3 unless the YAML sets
``primus_diffusion_moe.bias_update_factor``) and no aux loss (``aux_loss_coeff`` 0 unless set), and the shared expert kept.
``top_k`` is the same for every layer (a per-layer ``capacity_factors`` list of the expert-choice model has no counterpart, so the FLOPs of the
layers no longer match the expert-choice model's). ``primus_diffusion_moe.top_k`` and ``primus_diffusion_moe.shared_expert`` override two of them. The YAML values win over the preset
(``TokenChoiceBackendHook``). Routing is dropless: every token reaches ``top_k`` experts, no capacity.

The block calls ``img_mlp(img_modulated, img_normed, timestep=temb)`` and takes one tensor back, which this layer returns (the aux loss
joins the backward pass through ``AuxLossAutoScaler`` and is not a return value). With ``primus_diffusion_moe.output_dtype: compute`` the tensor
is in the autocast compute dtype, as the dense FFN's (``moe_dtype.py``), so the residual stream of a MoE block keeps the dtype of a dense
block's; with the default (``stock``) it is the dtype of the layer's input, fp32 under GPU bf16 autocast.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from primus.backends.diffusion.diffusers.distributed.ep_token_choice import (
    TokenChoiceConfig,
    TokenChoiceExperts,
    TokenChoiceGate,
    TokenChoiceMoE,
)
from primus.backends.diffusion.diffusers.models.nucleus_image.moe_dtype import (
    to_compute_dtype,
)

#: the DeepSeek-V3-style router preset (everything the YAML does not set)
PRESET = dict(score_func="sigmoid", top_k=8, norm_topk_prob=True, aux_loss_coeff=0.0, bias_update_factor=1e-3)


class NucleusTokenChoiceMoE(TokenChoiceMoE):
    """``forward(hidden_states [B, S, H], hidden_states_unmodulated [B, S, H], timestep [B, H] | None) -> [B, S, H]``: the call
    signature of the stock ``NucleusMoELayer``. The router reads ``cat([timestep, unmodulated])``; the experts and the shared expert read the
    modulated hidden state. Built only by ``to_token_choice`` (a class swap of a stock layer)."""

    #: round the output to the autocast compute dtype (``primus_diffusion_moe.output_dtype: compute``); set by ``swap_layer`` / ``retarget_layer``
    cast_output = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        hidden_states_unmodulated: torch.Tensor,
        timestep: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bs, slen, dim = hidden_states.shape
        if timestep is not None:
            router_input = torch.cat(
                [timestep.unsqueeze(1).expand(-1, slen, -1), hidden_states_unmodulated], dim=-1
            )
        else:
            router_input = hidden_states_unmodulated
        weights, indices, _aux = self.gate(router_input.reshape(bs * slen, -1))
        out = self.experts(hidden_states.reshape(bs * slen, dim), weights, indices)
        if self.shared_expert is not None:
            out = out + self.shared_expert(hidden_states).reshape(bs * slen, dim)
        if (
            self.cast_output
        ):  # under autocast ``out`` is fp32 (the fp32 pre-MLP LayerNorm): the dtype the dense FFN returns (moe_dtype.py)
            out = to_compute_dtype(out)
        return out.reshape(bs, slen, dim)


def retarget_layer(
    layer: nn.Module, top_k: Optional[int], shared_expert: Optional[bool], cast_output: bool = False
) -> None:
    """A layer that is already token-choice (a token-choice checkpoint loaded by ``load``): a given ``top_k`` replaces its own (the YAML wins,
    as for the other gate options), a given ``shared_expert`` that disagrees with the layer is refused (the weights are not there, or would
    be dropped), and ``cast_output`` (``primus_diffusion_moe.output_dtype: compute``) is set as the YAML says.
    """
    import dataclasses

    layer.cast_output = cast_output
    if shared_expert is not None and shared_expert != (layer.shared_expert is not None):
        raise ValueError(
            f"primus_diffusion_moe.shared_expert: {str(shared_expert).lower()} disagrees with the token-choice checkpoint "
            f"(its layers {'have' if layer.shared_expert is not None else 'have no'} shared expert); remove the key"
        )
    if top_k is not None and int(top_k) != layer.gate.cfg.top_k:
        k = int(top_k)
        if not 1 <= k <= layer.gate.cfg.num_experts:
            raise ValueError(
                f"primus_diffusion_moe.top_k {k} must be in [1, num_experts {layer.gate.cfg.num_experts}]"
            )
        layer.cfg = layer.gate.cfg = dataclasses.replace(layer.gate.cfg, top_k=k)


def swap_layer(
    layer: nn.Module, top_k: Optional[int], shared_expert: bool, cast_output: bool = False
) -> None:
    """Swap one stock ``NucleusMoELayer`` to ``NucleusTokenChoiceMoE`` in place (``cast_output``: see the class). Parameters are moved, not copied, so a layer on the meta
    device stays on it (the bias buffer is created on the router weight's device)."""
    experts, old_gate = layer.experts, layer.gate
    num_experts = int(experts.num_experts)
    k = PRESET["top_k"] if top_k is None else int(top_k)
    if not 1 <= k <= num_experts:
        raise ValueError(
            f"primus_diffusion_moe.top_k {k} must be in [1, num_experts {num_experts}] (the number of experts of the model)"
        )
    cfg = TokenChoiceConfig(
        num_experts=num_experts,
        top_k=k,
        score_func=PRESET["score_func"],
        norm_topk_prob=PRESET["norm_topk_prob"],
        route_scale=float(layer.route_scale),
        aux_loss_coeff=PRESET["aux_loss_coeff"],
        bias_update_factor=PRESET["bias_update_factor"],
    )
    with torch.device("meta"):
        gate = TokenChoiceGate(old_gate.weight.shape[1], cfg)
    gate.weight = old_gate.weight
    gate.e_score_correction_bias = torch.zeros(
        num_experts, dtype=torch.float32, device=old_gate.weight.device
    )
    experts.__class__ = TokenChoiceExperts
    experts.backend = "loop"
    experts._ep_group = None
    experts._ep_size = 1
    layer.gate = gate
    layer.cfg = cfg
    if not shared_expert:
        layer.shared_expert = None
    layer.__class__ = NucleusTokenChoiceMoE
    layer.cast_output = cast_output
