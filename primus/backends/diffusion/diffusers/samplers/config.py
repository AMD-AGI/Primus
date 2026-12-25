###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Options of the samplers (section ``primus_diffusion_sampler``).

Imported by ``samplers/register.py`` (loaded by ``components.load_all``) so the keys are declared before
``options.validate()``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from primus.backends.diffusion.diffusers import options

SECTION = "primus_diffusion_sampler"

options.declare(
    SECTION,
    "kind",  # "ode" (deterministic Euler) or "sde" (stochastic, with per-step log-probabilities)
    "shift",  # flow shift of the sigma schedule (1.0 = none); ignored when a pipeline scheduler config is given
    "sigma_schedule",  # "scheduler": the diffusers scheduler's own spacing (Wan); "linspace": 1..1/N (Qwen-Image, Flux)
    "noise_level",  # SDE: noise scale (Flow-GRPO "a", 0.7 there)
    "sde_type",  # SDE: "sde" (Flow-GRPO) or "cps" (coefficients-preserving)
    "logprob_normalizer",  # SDE: include the Gaussian normalizer constants in the log-probability
    "logprob_reduction",  # "mean" (Flow-GRPO, VeRL-Omni) or "sum" over the non-batch dims
    "guidance_scale",  # classifier-free guidance scale (null or <= 1: off)
    "cfg_renorm",  # rescale the guided velocity to the norm of the conditional one over the last axis (packed [B, N, C] latents: Qwen-Image true-CFG)
)

KINDS = ("ode", "sde")
SDE_TYPES = ("sde", "cps")
SCHEDULES = ("scheduler", "linspace")
REDUCTIONS = ("mean", "sum")


@dataclass(frozen=True)
class SamplerConfig:
    kind: str = "ode"
    shift: float = 1.0
    sigma_schedule: str = "scheduler"
    noise_level: float = 0.7
    sde_type: str = "sde"
    logprob_normalizer: bool = True
    logprob_reduction: str = "mean"
    guidance_scale: Optional[float] = None
    cfg_renorm: bool = False

    def __post_init__(self) -> None:
        for name, value, allowed in (
            ("kind", self.kind, KINDS),
            ("sde_type", self.sde_type, SDE_TYPES),
            ("sigma_schedule", self.sigma_schedule, SCHEDULES),
            ("logprob_reduction", self.logprob_reduction, REDUCTIONS),
        ):
            if value not in allowed:
                raise ValueError(f"{SECTION}.{name} must be one of {allowed}, got {value!r}")
        if self.shift <= 0:
            raise ValueError(f"{SECTION}.shift must be positive")
        if self.noise_level < 0:
            raise ValueError(f"{SECTION}.noise_level must be >= 0")
        if self.kind == "sde" and self.sde_type == "sde" and self.noise_level <= 0:
            raise ValueError(
                f"{SECTION}.noise_level must be > 0 for sde_type sde (use kind ode for no noise)"
            )
        if self.sde_type == "cps" and self.noise_level > 1:
            raise ValueError(f"{SECTION}.noise_level must be in [0, 1] for sde_type cps")

    @classmethod
    def from_options(cls) -> "SamplerConfig":
        d = cls()
        return cls(
            kind=options.string(f"{SECTION}.kind", d.kind),
            shift=options.number(f"{SECTION}.shift", d.shift),
            sigma_schedule=options.string(f"{SECTION}.sigma_schedule", d.sigma_schedule),
            noise_level=options.number(f"{SECTION}.noise_level", d.noise_level),
            sde_type=options.string(f"{SECTION}.sde_type", d.sde_type),
            logprob_normalizer=options.flag(f"{SECTION}.logprob_normalizer", d.logprob_normalizer),
            logprob_reduction=options.string(f"{SECTION}.logprob_reduction", d.logprob_reduction),
            guidance_scale=options.number(f"{SECTION}.guidance_scale", d.guidance_scale),
            cfg_renorm=options.flag(f"{SECTION}.cfg_renorm", d.cfg_renorm),
        )
