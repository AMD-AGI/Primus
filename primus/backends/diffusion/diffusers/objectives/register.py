###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Registers the objectives (imported by ``components.load_all``): ``flow_matching`` and ``dpo`` (which also
declares the ``primus_diffusion_dpo`` options). ``build_objective("dpo", engine=engine)`` wires it to an engine."""

from __future__ import annotations

from typing import Any

from primus.backends.diffusion.diffusers.objectives.dpo import DPOObjective
from primus.backends.diffusion.diffusers.objectives.factory import register_objective
from primus.backends.diffusion.diffusers.objectives.flow_matching import (
    FlowMatchingObjective,
)


def build_dpo(
    engine: Any,
    sampler: Any = None,
    weighting: Any = None,
    noise_dtype: Any = None,
    sigma_first: Any = None,
    weight_grid: Any = None,
    **kwargs: Any,
) -> DPOObjective:
    """``weighting`` and the profile settings (``noise_dtype``, ``sigma_first``, ``weight_grid``) belong to flow matching
    and are ignored; ``beta``, ``reference``, ``reference_role`` and
    ``label_smoothing`` go to ``DPOObjective.from_engine`` (unset: from ``primus_diffusion_dpo``)."""
    return DPOObjective.from_engine(engine, sampler=sampler, **kwargs)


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
register_objective("dpo", build_dpo)
