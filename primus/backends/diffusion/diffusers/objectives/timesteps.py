###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

# Adapted from NeMo AutoModel
# (Apache License 2.0), https://github.com/NVIDIA-NeMo/Automodel
# Modified by Advanced Micro Devices, Inc.
#
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
#
# The logit-normal and mode sampling formulas follow diffusers
# ``training_utils.compute_density_for_timestep_sampling`` (Apache License 2.0, Copyright The HuggingFace Team,
# https://github.com/huggingface/diffusers).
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

"""Timestep (sigma) sampling schemes for flow matching.

Ported from NeMo AutoModel ``components/flow_matching`` (``FlowMatchingPipeline.sample_timesteps`` and
``time_shift_utils``; Apache 2.0, (c) 2025 NVIDIA CORPORATION; the logit-normal and mode formulas are those of diffusers
``training_utils.compute_density_for_timestep_sampling``, Apache 2.0, The HuggingFace Team), reduced to the schemes:
``uniform``, ``logit_normal``, ``mode`` and ``shifted`` (uniform with the flow shift applied).

Sigma is in ``[0, 1]`` with 1 = pure noise, matching the ``predict`` contract in ``interface.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch

from primus.backends.diffusion.diffusers.objectives.h2d import to_device_async

SCHEMES = ("uniform", "logit_normal", "mode", "shifted")


@dataclass(frozen=True)
class TimestepSampler:
    scheme: str = "logit_normal"
    shift: float = 1.0  #: flow shift; sigma = shift * u / (1 + (shift - 1) * u). 1.0 = none
    logit_mean: float = 0.0
    logit_std: float = 1.0
    mode_scale: float = 1.29
    sigma_min: float = 0.0
    sigma_max: float = 1.0
    #: ``False``: draws outside ``[sigma_min, sigma_max]`` are clamped onto the bound (a point mass there).
    #: ``True``: sigma is drawn from the scheme's distribution conditioned on the window (inverse CDF; the same
    #: number of generator draws as an unwindowed sample). ``mode`` has no inverse CDF here and refuses.
    truncate: bool = False

    def __post_init__(self):
        if self.scheme not in SCHEMES:
            raise ValueError(f"unknown timestep scheme {self.scheme!r}; expected one of {SCHEMES}")
        if self.shift <= 0:
            raise ValueError("shift must be positive")
        if not 0.0 <= self.sigma_min < self.sigma_max <= 1.0:
            raise ValueError("need 0 <= sigma_min < sigma_max <= 1")
        if self.truncate and self.scheme == "mode" and (self.sigma_min > 0.0 or self.sigma_max < 1.0):
            raise ValueError(
                "truncate: the 'mode' scheme has no inverse CDF; use uniform, shifted or logit_normal"
            )

    def _u_of_sigma(self, sigma: float) -> float:
        """Inverse of the flow shift: the unshifted ``u`` that maps to ``sigma``."""
        return sigma / (self.shift - (self.shift - 1.0) * sigma)

    def sample(
        self,
        batch_size: int,
        generator: Optional[torch.Generator] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Sigma values ``[batch_size]``. Draws on the generator's device (CPU generators are the
        reproducible default) and moves the result to ``device``."""
        gdev = generator.device if generator is not None else torch.device("cpu")
        size = (batch_size,)
        windowed = self.truncate and (self.sigma_min > 0.0 or self.sigma_max < 1.0)
        if windowed:
            u_lo, u_hi = self._u_of_sigma(self.sigma_min), self._u_of_sigma(self.sigma_max)
        if self.scheme == "logit_normal" and windowed:
            # conditional draw: p uniform on [Phi(z_lo), Phi(z_hi)], z = Phi^-1(p), u = sigmoid(mean + std * z)
            def cdf(u: float) -> float:
                if u <= 0.0:
                    return 0.0
                if u >= 1.0:
                    return 1.0
                z = (math.log(u / (1.0 - u)) - self.logit_mean) / self.logit_std
                return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

            p_lo, p_hi = cdf(u_lo), cdf(u_hi)
            p = p_lo + (p_hi - p_lo) * torch.rand(size, generator=generator, device=gdev, dtype=torch.float64)
            z = torch.special.ndtri(p.clamp(1e-12, 1.0 - 1e-12))
            u = torch.sigmoid(z * self.logit_std + self.logit_mean).float()
        elif windowed:  # uniform / shifted: uniform u on the window's preimage
            u = u_lo + (u_hi - u_lo) * torch.rand(size, generator=generator, device=gdev)
        elif self.scheme == "logit_normal":
            u = torch.sigmoid(
                torch.randn(size, generator=generator, device=gdev) * self.logit_std + self.logit_mean
            )
        elif self.scheme == "mode":
            r = torch.rand(size, generator=generator, device=gdev)
            u = (1.0 - r - self.mode_scale * (torch.cos(math.pi * r / 2.0) ** 2 - 1.0 + r)).clamp(0.0, 1.0)
        else:  # uniform, shifted
            u = torch.rand(size, generator=generator, device=gdev)
        # shift = 1 is the identity; scheme "shifted" is uniform with a (usually > 1) shift
        sigma = self.shift * u / (1.0 + (self.shift - 1.0) * u)
        sigma = sigma.clamp(self.sigma_min, self.sigma_max).to(dtype)
        return to_device_async(sigma, device)
