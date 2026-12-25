###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Registry of objective factories; the trainer builds the objective named by ``primus_diffusion_objective.name``
(``flow_matching``, ``dpo``). A factory takes keyword arguments (``engine``, ``sampler``, ...) and ignores the ones
it does not use."""

from __future__ import annotations

from typing import Any, Callable, Dict, Tuple

from primus.backends.diffusion.diffusers.protocols import Objective

_OBJECTIVES: Dict[str, Callable[..., Objective]] = {}
_STAGES: Dict[str, Tuple[str, ...]] = {}
#: the stages an objective runs in unless it declares otherwise (the trainer's ``stage``: ``pretrain`` | ``sft`` |
#: ``posttrain``); a non-default objective was ``posttrain`` only before objectives could declare their stages
DEFAULT_STAGES = ("posttrain",)


def register_objective(
    name: str, factory: Callable[..., Objective], stages: Tuple[str, ...] = DEFAULT_STAGES
) -> None:
    """``stages``: the trainer stages this objective may run in (a registered pretrain-capable objective, such as
    ``flux_mlperf``, lists ``pretrain``)."""
    if name in _OBJECTIVES and _OBJECTIVES[name] is not factory:
        raise ValueError(f"objective {name!r} is already registered")
    if name in _STAGES and _STAGES[name] != tuple(stages):
        raise ValueError(f"objective {name!r} is already registered with stages {_STAGES[name]}")
    _OBJECTIVES[name] = factory
    _STAGES[name] = tuple(stages)


def objective_stages(name: str) -> Tuple[str, ...]:
    return _STAGES.get(name, DEFAULT_STAGES)


def build_objective(name: str, **kwargs: Any) -> Objective:
    factory = _OBJECTIVES.get(name)
    if factory is None:
        raise ValueError(f"unknown objective {name!r}; registered: {sorted(_OBJECTIVES)}")
    return factory(**kwargs)


def objective_names() -> list:
    return sorted(_OBJECTIVES)
