###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Dynamic redundant experts: hot experts are copied to underloaded EP ranks for the current routing, their rows are
computed there, and the copies' weight gradients are added back on the owner. Replicas carry no optimizer state."""

from .planner import (
    PlanInputs,
    PlanPolicy,
    ReplicaPlan,
    alloc_fractions,
    check_policy,
    make_plan,
    needs_nodes,
    owner_alloc,
    plan_fixed,
    plan_moonep,
    plan_ultraep,
    prepare,
    replica_costs,
    resplit_alloc,
    resplit_if_balanced,
    slots_from_alloc,
)
from .remap import physical_counts, remap_topk, slot_lookup
from .scheduler import ReplicaConfig, ReplicaScheduler, ReplicaSlots, attach
from .storage import LayerwiseStorage, SlotStorage
from .transport import NcclTransport, Pending, SlotTransport

__all__ = [
    "PlanInputs",
    "PlanPolicy",
    "ReplicaPlan",
    "alloc_fractions",
    "check_policy",
    "make_plan",
    "needs_nodes",
    "owner_alloc",
    "plan_fixed",
    "plan_moonep",
    "plan_ultraep",
    "prepare",
    "replica_costs",
    "resplit_alloc",
    "resplit_if_balanced",
    "slots_from_alloc",
    "physical_counts",
    "remap_topk",
    "slot_lookup",
    "ReplicaConfig",
    "ReplicaScheduler",
    "ReplicaSlots",
    "attach",
    "LayerwiseStorage",
    "SlotStorage",
    "NcclTransport",
    "Pending",
    "SlotTransport",
]
