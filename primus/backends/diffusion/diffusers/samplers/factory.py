###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Registry of sampler factories: a sampler joins by registering, the trainer/engine builds by name."""

from __future__ import annotations

from typing import Any, Callable, Dict

from primus.backends.diffusion.diffusers.protocols import Sampler

_SAMPLERS: Dict[str, Callable[..., Sampler]] = {}


def register_sampler(name: str, factory: Callable[..., Sampler]) -> None:
    if name in _SAMPLERS and _SAMPLERS[name] is not factory:
        raise ValueError(f"sampler {name!r} is already registered")
    _SAMPLERS[name] = factory


def build_sampler(name: str = "flow_match", **kwargs: Any) -> Sampler:
    factory = _SAMPLERS.get(name)
    if factory is None:
        raise ValueError(f"unknown sampler {name!r}; registered: {sorted(_SAMPLERS)}")
    return factory(**kwargs)
