###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What a token dispatcher does for dynamic expert replication, whatever moves its tokens.

A dispatcher that replicates is built for the ``R * (L + B)`` physical experts (every rank's ``L`` own experts, then
its ``B`` replica slots) instead of the ``E`` logical ones, and turns each micro-batch's logical routes into physical
ones before it moves the tokens. The experts then get ``L + B`` groups (``ReplicaSlots.weight_segments``). How the
tokens move does not change: the dispatcher's own communication runs on the physical routes.

The dispatcher holds a ``ReplicaRouter`` (None without replication) and keeps its scheduler as ``replica``, where
``attach`` finds it. ``replica_dispatcher`` names the dispatchers that do this.
"""

from typing import Optional

import torch

from .scheduler import ReplicaConfig, ReplicaScheduler


def replica_dispatcher(args) -> Optional[str]:
    """The replica-aware token dispatcher Megatron's MoE layers are built with for ``args``: ``"alltoall"``
    (``PrimusReplicaAlltoAllTokenDispatcher``, installed by the megatron.moe.replica_alltoall patch),
    ``"turbo_deepep"`` (``PrimusTurboDeepEPTokenDispatcher``), ``"turbo_zero_ep"``
    (``PrimusTurboZeroEPTokenDispatcher``), or None when none replicates. The argument validation and the
    alltoall patch both decide with it; a new dispatcher is added here. The ZeroEP patch sets the dispatcher type to
    flex whatever the model's yaml says, so ZeroEP is picked before alltoall."""
    if getattr(args, "use_turbo_zero_ep", False) and not getattr(args, "use_turbo_deepep", False):
        return "turbo_zero_ep"
    if getattr(args, "moe_token_dispatcher_type", None) == "alltoall":
        return "alltoall"
    if getattr(args, "use_turbo_deepep", False):
        return "turbo_deepep"
    return None


class ReplicaRouter:
    """The replica scheduler of one MoE layer's dispatcher and the routes it hands to the dispatcher."""

    def __init__(self, cfg: ReplicaConfig, ep_group, num_experts: int):
        self.scheduler = ReplicaScheduler(cfg, ep_group, num_experts)
        # how many experts the dispatcher's communication is built for
        self.num_physical = self.scheduler.num_physical

    @classmethod
    def from_args(cls, args, num_experts: int, ep_group, tp_size: int) -> Optional["ReplicaRouter"]:
        """None when ``moe_replica_planner`` is unset (replication off)."""
        cfg = ReplicaConfig.from_args(args)
        if cfg is None:
            return None
        assert tp_size == 1, "moe replica needs expert tensor parallel size 1"
        return cls(cfg, ep_group, num_experts)

    def routes(self, hidden_states, routing_map, probs, token_indices, topk: int):
        """Logical routes -> physical ones (``ReplicaScheduler.to_physical_routes``), and the input tokens through
        ``end_step_after_backward``. Returns ``(hidden_states, None, probs, token_indices)``: ``probs`` per
        physical expert ``[S, R * (L + B)]``, each token's physical experts ``[S, topk]``; a dispatcher that takes a
        routing map builds it with ``phys_routing_map``. Collective over the EP group."""
        routing_map, probs, token_indices = self.scheduler.to_physical_routes(
            routing_map, probs, token_indices, topk
        )
        hidden_states = self.scheduler.end_step_after_backward(hidden_states)
        return hidden_states, routing_map, probs, token_indices

    def phys_routing_map(self, token_indices: torch.Tensor) -> torch.Tensor:
        """bool ``[S, R * (L + B)]``: the physical routes ``token_indices`` of ``routes`` as a routing map, for the
        dispatchers that take one (Megatron's alltoall). A token's physical experts are distinct, so every route
        is kept."""
        rmap = torch.zeros(
            token_indices.shape[0], self.num_physical, dtype=torch.bool, device=token_indices.device
        )
        return rmap.scatter_(1, token_indices, True)
