###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

# Adapted from VeRL-Omni
# (Apache License 2.0), https://github.com/verl-project/verl-omni
# Modified by Advanced Micro Devices, Inc.
#
# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Flow-matching samplers: deterministic Euler (ODE) and stochastic (SDE) with per-step log-probabilities.

Convention (the ``predict`` contract of ``interface.py``): sigma in [0, 1], 1 = pure noise, the model returns the
velocity ``noise - x0``, and a step is ``x_prev = x + (sigma_prev - sigma) * v`` (ODE). The sigma schedule is
computed by diffusers' ``FlowMatchEulerDiscreteScheduler``, so shifting and dynamic shifting match the pipelines that
use that scheduler (Qwen-Image, Flux). Wan 2.1's released pipeline uses UniPC; here it is substituted by Euler with the
same shift, which is a different solver and step spacing, not a match to the released configuration.

The SDE step and its log-probability follow Flow-GRPO (arXiv:2505.05470) as implemented in VeRL-Omni
``verl_omni/pipelines/schedulers/flow_match_sde.py`` (Apache 2.0, (c) 2026 Bytedance Ltd. and/or its affiliates;
adapted: pure functions over a precomputed schedule, no scheduler state). The ``sde`` and ``cps`` variants are
ported; DanceGRPO's ``dance_sde`` is not.

The running state is kept in float32 (as the diffusers scheduler does inside ``step``) and cast to the dtype of
the noise for ``predict``; unlike a pipeline running a bf16 model, the state is therefore not rounded to bf16 between
steps. Recorded trajectories hold the float32 states, so a replay sees exactly what sampling saw.

Classifier-free guidance evaluates the conditional and the negative branch in one batch (``batching.py``).
``cfg_renorm`` takes the norm over the last axis, which is the channel axis of packed token latents ``[B, N, C]``
(Qwen-Image, Flux); it is meant for that layout only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional

import torch

from primus.backends.diffusion.diffusers.interface import Conditioning
from primus.backends.diffusion.diffusers.protocols import (
    PredictFn,
    SamplerOutput,
    Trajectory,
)
from primus.backends.diffusion.diffusers.samplers.batching import concat_conditioning
from primus.backends.diffusion.diffusers.samplers.config import SamplerConfig


@dataclass
class StepResult:
    prev_sample: torch.Tensor
    prev_sample_mean: torch.Tensor
    std_dev: torch.Tensor  #: the SDE noise scale before the sqrt(dt) factor; 0 for the ODE
    log_prob: Optional[torch.Tensor]  #: [B] (reduced over the non-batch dims), None for the ODE


def _bview(t: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    return t.view(-1, *([1] * (like.dim() - 1))) if t.dim() else t


def ode_step(sample: torch.Tensor, velocity: torch.Tensor, sigma, sigma_prev) -> StepResult:
    mean = sample + (sigma_prev - sigma) * velocity
    return StepResult(mean, mean, torch.zeros((), device=sample.device), None)


def sde_step(
    sample: torch.Tensor,
    velocity: torch.Tensor,
    sigma: torch.Tensor,
    sigma_prev: torch.Tensor,
    sigma_max: torch.Tensor,
    *,
    noise_level: float = 0.7,
    sde_type: str = "sde",
    noise: Optional[torch.Tensor] = None,
    prev_sample: Optional[torch.Tensor] = None,
    normalizer: bool = True,
    reduction: str = "mean",
) -> StepResult:
    """One stochastic reverse step (float32 in, float32 out).

    Draw ``prev_sample`` from ``N(mean, (std*sqrt(-dt))^2)`` with ``noise`` (sampling), or score a given
    ``prev_sample`` (replay). ``sigma_max`` is the schedule's second sigma (the first, 1.0, would divide by zero).
    The log-probability gradient flows through the mean only (``prev_sample`` is detached), as in Flow-GRPO.
    """
    if sample.dtype != torch.float32 or velocity.dtype != torch.float32:
        raise ValueError("sde_step works in float32")
    dt = sigma_prev - sigma
    if sde_type == "sde":
        if noise_level <= 0:
            raise ValueError(
                "sde_type 'sde' needs noise_level > 0 (zero noise has no density; use kind 'ode')"
            )
        std = torch.sqrt(sigma / (1 - torch.where(sigma == 1, sigma_max, sigma))) * noise_level
        mean = (
            sample * (1 + std**2 / (2 * sigma) * dt)
            + velocity * (1 + std**2 * (1 - sigma) / (2 * sigma)) * dt
        )
        scale = std * torch.sqrt(-dt)
    elif sde_type == "cps":
        std = sigma_prev * math.sin(noise_level * math.pi / 2)
        x0_pred = sample - sigma * velocity
        noise_est = sample + velocity * (1 - sigma)
        mean = x0_pred * (1 - sigma_prev) + noise_est * torch.sqrt(sigma_prev**2 - std**2)
        scale = std
    else:
        raise ValueError(f"unknown sde_type {sde_type!r}")
    if prev_sample is None:
        if noise is None:
            raise ValueError("sde_step needs noise (sampling) or prev_sample (replay)")
        prev_sample = mean + scale * noise
    diff2 = (prev_sample.detach() - mean) ** 2
    if sde_type == "sde":
        log_prob = -diff2 / (2 * scale**2)
        if normalizer:
            log_prob = log_prob - torch.log(scale) - 0.5 * math.log(2 * math.pi)
    else:  # cps: Flow-GRPO scores it as the plain squared error
        log_prob = -diff2
    dims = tuple(range(1, log_prob.dim()))
    log_prob = log_prob.mean(dim=dims) if reduction == "mean" else log_prob.sum(dim=dims)
    return StepResult(prev_sample, mean, std, log_prob)


def make_sigmas(
    num_steps: int,
    config: SamplerConfig,
    scheduler_config: Optional[Mapping[str, Any]] = None,
    mu: Optional[float] = None,
) -> torch.Tensor:
    """The schedule ``[num_steps + 1]`` (float32, ends with 0) a diffusers pipeline would use.

    ``scheduler_config`` is a pipeline's ``scheduler.config`` (dynamic shifting, terminal stretch, ...); without
    it a ``FlowMatchEulerDiscreteScheduler(shift=config.shift)`` is used. Configs of other scheduler classes are
    rejected (their spacing differs; this is the Euler schedule, not UniPC's). ``mu`` is the dynamic-shift value the
    pipeline computes from the image sequence length.
    """
    import numpy as np
    from diffusers import FlowMatchEulerDiscreteScheduler

    if scheduler_config is not None:
        cls_name = scheduler_config.get("_class_name")
        if cls_name is not None and cls_name != "FlowMatchEulerDiscreteScheduler":
            raise ValueError(
                f"scheduler config is for {cls_name}; this sampler is Euler on the FlowMatchEulerDiscreteScheduler "
                "schedule. A pipeline that ships another scheduler (Wan 2.1 ships UniPC with flow_shift) has a "
                "different step spacing: pass a FlowMatchEulerDiscreteScheduler config (e.g. shift=flow_shift)."
            )
        scheduler = FlowMatchEulerDiscreteScheduler.from_config(dict(scheduler_config))
    else:
        scheduler = FlowMatchEulerDiscreteScheduler(shift=config.shift)
    kwargs: dict = {}
    if config.sigma_schedule == "linspace":
        kwargs["sigmas"] = np.linspace(1.0, 1.0 / num_steps, num_steps)
    if mu is not None:
        kwargs["mu"] = mu
    scheduler.set_timesteps(num_steps, device="cpu", **kwargs)
    return scheduler.sigmas.detach().float().cpu()


class FlowMatchSampler:
    """``protocols.Sampler`` for flow-matching models; ``kind`` selects ODE or SDE."""

    def __init__(
        self,
        config: Optional[SamplerConfig] = None,
        scheduler_config: Optional[Mapping[str, Any]] = None,
        mu: Optional[float] = None,
    ):
        self.config = config or SamplerConfig()
        self.scheduler_config = scheduler_config
        self.mu = mu

    # ------------------------------------------------------------------ schedule / guidance
    def sigmas(self, num_steps: int) -> torch.Tensor:
        return make_sigmas(num_steps, self.config, self.scheduler_config, self.mu)

    def _cfg_scale(self, guidance_scale: Optional[float]) -> Optional[float]:
        scale = guidance_scale if guidance_scale is not None else self.config.guidance_scale
        return scale if scale is not None and scale > 1.0 else None

    def _velocity(
        self,
        predict: PredictFn,
        x: torch.Tensor,
        sigma: torch.Tensor,
        conditioning: Conditioning,
        negative: Optional[Conditioning],
        scale: Optional[float],
        dtype: torch.dtype,
        renorm: bool = False,
    ) -> torch.Tensor:
        """The (guided) velocity in float32. x is the float32 state; the model sees dtype."""
        batch = x.shape[0]
        t = sigma.to(x.device, torch.float32).expand(batch)
        if scale is None:
            return predict(x.to(dtype), t, conditioning).float()
        if negative is None:
            raise ValueError("guidance_scale > 1 needs negative_conditioning")
        xin = torch.cat([x, x], dim=0).to(dtype)
        out = predict(xin, torch.cat([t, t], dim=0), concat_conditioning(conditioning, negative)).float()
        cond, uncond = out.chunk(2, dim=0)
        guided = uncond + scale * (cond - uncond)
        if renorm:
            guided = guided * (cond.norm(dim=-1, keepdim=True) / guided.norm(dim=-1, keepdim=True))
        return guided

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def sample(
        self,
        predict: PredictFn,
        noise: torch.Tensor,
        conditioning: Conditioning,
        *,
        num_steps: int,
        negative_conditioning: Optional[Conditioning] = None,
        guidance_scale: Optional[float] = None,
        generator: Optional[torch.Generator] = None,
        record_trajectory: bool = False,
    ) -> SamplerOutput:
        """Sample (no gradients: recorded states are detached; use ``replay_*`` for a differentiable log-prob)."""
        cfg = self.config
        scale = self._cfg_scale(guidance_scale)
        sigmas = self.sigmas(num_steps).to(noise.device)
        sigma_max = sigmas[1] if len(sigmas) > 1 else sigmas[0]
        x = noise.detach().float()
        stochastic = cfg.kind == "sde"
        latents, timesteps, log_probs = [x], [], []
        for i in range(num_steps):
            sigma, sigma_prev = sigmas[i], sigmas[i + 1]
            v = self._velocity(
                predict, x, sigma, conditioning, negative_conditioning, scale, noise.dtype, cfg.cfg_renorm
            )
            if stochastic:
                gdev = generator.device if generator is not None else torch.device("cpu")
                eps = torch.randn(x.shape, generator=generator, device=gdev, dtype=torch.float32).to(x.device)
                res = sde_step(
                    x, v, sigma, sigma_prev, sigma_max,
                    noise_level=cfg.noise_level, sde_type=cfg.sde_type, noise=eps,
                    normalizer=cfg.logprob_normalizer, reduction=cfg.logprob_reduction,
                )  # fmt: skip
                log_probs.append(res.log_prob)
            else:
                res = ode_step(x, v, sigma, sigma_prev)
            x = res.prev_sample
            if record_trajectory:
                latents.append(x)
                timesteps.append(sigma.expand(x.shape[0]).clone())
        out = x.to(noise.dtype)
        if not record_trajectory:
            return SamplerOutput(latents=out)
        extras = {
            "sigmas": sigmas.detach().cpu(),
            "kind": cfg.kind,
            "sde_type": cfg.sde_type,
            "noise_level": cfg.noise_level,
            "model_dtype": noise.dtype,
            "logprob_normalizer": cfg.logprob_normalizer,
            "logprob_reduction": cfg.logprob_reduction,
            "guidance_scale": scale,
            "cfg_renorm": cfg.cfg_renorm,
        }
        return SamplerOutput(
            latents=out,
            trajectory=Trajectory(
                latents=latents,
                timesteps=timesteps,
                log_probs=log_probs if stochastic else None,
                extras=extras,
            ),
        )

    # ------------------------------------------------------------------ replay
    def replay_step(
        self,
        predict: PredictFn,
        trajectory: Trajectory,
        step: int,
        conditioning: Conditioning,
        *,
        negative_conditioning: Optional[Conditioning] = None,
        guidance_scale: Optional[float] = None,
    ) -> StepResult:
        """Score step ``step`` of a recorded SDE trajectory under ``predict`` (the policy being trained).

        Gradients flow if the caller has them enabled; ``predict`` may be a different (updated) model than the
        one that sampled the trajectory, which is what an RL ratio needs. The SDE and guidance settings come from the
        trajectory (a conflicting ``guidance_scale`` raises); ``negative_conditioning`` is still needed when guided.

        For RL at scale use this per step: a minibatch of timesteps keeps one forward's activations alive, whereas
        ``replay_log_probs`` keeps the graph of every step until backward.
        """
        ex = trajectory.extras
        if ex.get("kind") != "sde":
            raise ValueError("log-probabilities need a trajectory recorded by the SDE sampler")
        cfg = self.config
        recorded = ex.get("guidance_scale")
        if guidance_scale is not None and self._cfg_scale(guidance_scale) != recorded:
            raise ValueError(
                f"guidance_scale {guidance_scale} differs from the {recorded} the trajectory was recorded with"
            )
        scale = recorded  # the recorded guidance is part of the policy that produced the states
        x, x_next = trajectory.latents[step], trajectory.latents[step + 1]
        sigmas = ex["sigmas"].to(x.device)
        v = self._velocity(
            predict, x, sigmas[step], conditioning, negative_conditioning, scale,
            ex.get("model_dtype", x.dtype), ex.get("cfg_renorm", cfg.cfg_renorm),
        )  # fmt: skip
        return sde_step(
            x, v, sigmas[step], sigmas[step + 1], sigmas[1],
            noise_level=ex["noise_level"], sde_type=ex["sde_type"], prev_sample=x_next,
            normalizer=ex.get("logprob_normalizer", cfg.logprob_normalizer),
            reduction=ex.get("logprob_reduction", cfg.logprob_reduction),
        )  # fmt: skip

    def replay_log_probs(
        self,
        predict: PredictFn,
        trajectory: Trajectory,
        conditioning: Conditioning,
        *,
        negative_conditioning: Optional[Conditioning] = None,
        guidance_scale: Optional[float] = None,
    ) -> torch.Tensor:
        """Log-probabilities of every step, ``[B, steps]``, recomputed under ``predict``.

        With gradients on, the graph of all steps is alive at once (memory grows with the step count); loop over
        ``replay_step`` and backward per step or per minibatch of steps when that matters."""
        steps = len(trajectory.latents) - 1
        cols = [
            self.replay_step(
                predict, trajectory, i, conditioning,
                negative_conditioning=negative_conditioning, guidance_scale=guidance_scale,
            ).log_prob
            for i in range(steps)
        ]  # fmt: skip
        return torch.stack(cols, dim=1)
