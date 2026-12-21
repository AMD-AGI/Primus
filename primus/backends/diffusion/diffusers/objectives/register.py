###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Registers the objectives (imported by ``components.load_all``): ``flow_matching``."""

from __future__ import annotations

from typing import Any

from primus.backends.diffusion.diffusers.objectives.factory import register_objective
from primus.backends.diffusion.diffusers.objectives.flow_matching import (
    FlowMatchingObjective,
)


def build_flow_matching(
    sampler: Any = None,
    weighting: str = "none",
    noise_dtype: str = "latent",
    sigma_first: bool = False,
    weight_grid: Any = None,
    **_unused: Any,
) -> FlowMatchingObjective:
    return FlowMatchingObjective(
        sampler,
        weighting=weighting,
        noise_dtype=noise_dtype,
        sigma_first=sigma_first,
        weight_grid=weight_grid,
    )


register_objective("flow_matching", build_flow_matching, stages=("pretrain", "sft", "posttrain"))
