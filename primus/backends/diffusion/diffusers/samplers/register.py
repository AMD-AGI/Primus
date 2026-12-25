###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Registers the flow-matching sampler (imported by ``components.load_all``); its options are declared by
``samplers/config.py``. ``build_sampler("flow_match")`` reads ``primus_diffusion_sampler``."""

from __future__ import annotations

from typing import Any, Mapping, Optional

from primus.backends.diffusion.diffusers.samplers.config import SamplerConfig
from primus.backends.diffusion.diffusers.samplers.factory import register_sampler


def build_flow_match(
    config: Optional[SamplerConfig] = None,
    scheduler_config: Optional[Mapping[str, Any]] = None,
    mu: Optional[float] = None,
):
    from primus.backends.diffusion.diffusers.samplers.flow_match import FlowMatchSampler

    return FlowMatchSampler(config or SamplerConfig.from_options(), scheduler_config, mu)


register_sampler("flow_match", build_flow_match)
