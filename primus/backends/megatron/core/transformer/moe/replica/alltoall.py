###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Megatron's alltoall token dispatcher with dynamic expert replication.

The ``megatron.moe.replica_alltoall`` patch builds MoE layers with this dispatcher when ``moe_replica_planner``
is set and ``moe_token_dispatcher_type`` is ``alltoall``. Megatron's dispatcher takes any expert count with contiguous
local experts, so it is built for the ``R * (L + B)`` physical experts and its permutes and all-to-alls run
unchanged on the physical routes.
"""

import copy
from typing import List, Optional

from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher
from megatron.core.utils import get_pg_size
from megatron.training.global_vars import get_args

from .routing import ReplicaRouter


class PrimusReplicaAlltoAllTokenDispatcher(MoEAlltoAllTokenDispatcher):
    """``MoEAlltoAllTokenDispatcher`` over the physical experts: every rank's ``L`` own experts and ``B`` replica
    slots are its ``L + B`` local experts. Without replication it is Megatron's dispatcher."""

    def __init__(
        self,
        num_local_experts: int,
        local_expert_indices: List[int],
        config,
        pg_collection: Optional[object] = None,
    ) -> None:
        assert (
            pg_collection is not None
        ), "the replica alltoall dispatcher needs the MoE layer's pg_collection"
        self.router = ReplicaRouter.from_args(
            get_args(), config.num_moe_experts, pg_collection.ep, get_pg_size(pg_collection.expt_tp)
        )
        self.replica = self.router.scheduler if self.router is not None else None
        if self.router is not None:
            sched = self.router.scheduler
            num_local_experts = sched.L + sched.B
            first = sched.rank * num_local_experts
            local_expert_indices = list(range(first, first + num_local_experts))
            # the dispatcher's own copy: the router, the aux loss and the experts keep the logical expert count
            config = copy.copy(config)
            config.num_moe_experts = self.router.num_physical
        super().__init__(num_local_experts, local_expert_indices, config=config, pg_collection=pg_collection)

    def dispatch_preprocess(self, hidden_states, routing_map, probs, *args, **kwargs):
        if self.router is not None:
            hidden_states, _, probs, token_indices = self.router.routes(
                hidden_states, routing_map, probs, None, self.config.moe_router_topk
            )
            routing_map = self.router.phys_routing_map(token_indices)
        return super().dispatch_preprocess(hidden_states, routing_map, probs, *args, **kwargs)
