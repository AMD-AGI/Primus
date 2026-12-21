###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

# Adapted from DiffSynth-Studio v1.1.8 (diffsynth/schedulers/flow_match.py: the time-shifted sigma grid and the
# timestep loss weighting) (Apache License 2.0), https://github.com/modelscope/DiffSynth-Studio
# Modified by Advanced Micro Devices, Inc.: re-expressed as a vendored sigma grid and sampler for the diffusers path.
#
# Copyright [2023] [Zhongjie Duan]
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

"""Objective profiles: ``primus_diffusion_objective.profile`` selects a bundle of the flow-matching training recipe
(timestep/sigma distribution, loss weighting, noise dtype, sigma-to-timestep scale fed to the model).

====================  =======================  ==========  ===============  ===========  ===========
profile               sigma / timestep draw    shift       loss weight      noise dtype  model t
====================  =======================  ==========  ===============  ===========  ===========
``generic``           the explicit options     options     options          latent       sigma*1000
                      (default logit_normal)   (default 1)  (default none)  dtype
``wan_reference``     uniform index on the     5           BSMNTW, mean 1   float32      sigma*1000
                      1000-step grid           (Wan authors' / DiffSynth recipe)
====================  =======================  ==========  ===============  ===========  ===========

``wan_reference`` reproduces the formulas of the native Wan trainer (``schedulers/flow_match.py``,
``models/wan/train_pipeline.py``), vendored here so the diffusers package does not import the native
backend; ``tests/.../objectives/test_profiles.py`` compares them to the native functions numerically.

``generic`` is the default for every model without its own profile; the Wan 2.1 presets set ``wan_reference``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch

from primus.backends.diffusion.diffusers.objectives.h2d import to_device_async
from primus.backends.diffusion.diffusers.objectives.timesteps import TimestepSampler

PROFILES = ("generic", "wan_reference")
#: old profile names; no aliases, but an old name gets a hint (native_amdb was removed, not renamed)
_RENAMED = {"hf_default": "generic", "native_t2v": "wan_reference"}
NUM_TRAIN_TIMESTEPS = 1000

#: options a native profile fixes; setting one next to it is an error (``shift`` may be overridden).
_FIXED_BY_NATIVE = ("timestep_scheme", "logit_mean", "logit_std", "weighting")


# --------------------------------------------------------------------------------------------- native grids
@dataclass(frozen=True, eq=False)
class SigmaGrid:
    """A discrete training grid: ``sigmas`` (descending), the model timesteps ``sigmas * N`` and, for ``wan_reference``,
    the BSMNTW loss weights (mean 1)."""

    sigmas: torch.Tensor
    timesteps: torch.Tensor
    weights: Optional[torch.Tensor] = None

    def __len__(self) -> int:
        return len(self.sigmas)

    def weights_at(self, index: torch.Tensor) -> torch.Tensor:
        """BSMNTW weights at grid indices (CPU long tensor), as the sampler drew them."""
        if self.weights is None:
            raise ValueError("this grid has no loss weights")
        return self.weights[index]


def wan_reference_grid(
    shift: float = 5.0, num_train_timesteps: int = NUM_TRAIN_TIMESTEPS, sigma_min: float = 0.0
) -> SigmaGrid:
    """Native T2V training grid. Vendored from ``schedulers/flow_match.py`` ``FlowMatchScheduler.set_timesteps(
    num_train_timesteps, training=True)`` as built by ``trainers/base.py`` (shift 5, sigma_min 0, extra_one_step):
    ``sigmas = shift(linspace(1, sigma_min, N+1)[:-1])``, ``timesteps = sigmas * N`` and
    ``w = (y - min y) * N / sum(y - min y)`` with ``y = exp(-2 ((t - N/2) / N)^2)`` (BSMNTW)."""
    n = num_train_timesteps
    sigmas = torch.linspace(1.0, sigma_min, n + 1)[:-1]
    sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
    timesteps = sigmas * n
    y = torch.exp(-2 * ((timesteps - n / 2) / n) ** 2)
    y_shifted = y - y.min()
    return SigmaGrid(sigmas, timesteps, y_shifted * (n / y_shifted.sum()))


class GridSampler:
    """Draws sigma from a :class:`SigmaGrid` with a uniform index, ``randint(0, N)`` (native T2V's
    ``_select_timestep``). Same call shape as :class:`TimestepSampler`. ``per_batch`` draws ONE index and repeats it
    for the batch (native T2V draws one timestep per micro-batch); otherwise one per sample. ``last_index`` holds
    the grid indices of the latest draw (CPU), so the loss weight needs no lookup."""

    def __init__(self, grid: SigmaGrid, shift: float, per_batch: bool = False):
        self.grid, self.shift, self.per_batch = grid, shift, per_batch
        self.last_index: Optional[torch.Tensor] = None

    def sample(
        self,
        batch_size: int,
        generator: Optional[torch.Generator] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        gdev = generator.device if generator is not None else torch.device("cpu")
        n = len(self.grid)
        draws = 1 if self.per_batch else batch_size
        idx = torch.randint(0, n, (draws,), generator=generator, device=gdev)
        idx = idx.cpu().expand(batch_size)
        self.last_index = idx
        sigma = self.grid.sigmas[idx].to(dtype)
        return to_device_async(sigma, device)


# --------------------------------------------------------------------------------------------- the profile
@dataclass(frozen=True, eq=False)
class ObjectiveProfile:
    name: str
    sampler: Any  #: TimestepSampler or GridSampler
    weighting: str  #: "none", "shift_linear" or "bsmntw"
    noise_dtype: str  #: "latent" (the latents' dtype) or "float32" (latents, noise, xt and target in fp32)
    timestep_scale: Optional[float]  #: model input = sigma * scale; None leaves the model's own convention
    sigma_first: bool  #: draw sigma before the noise (the native order on a shared generator)
    weight_grid: Optional[SigmaGrid] = None

    @property
    def native(self) -> bool:
        return self.name != "generic"


def check_profile_name(profile: str) -> None:
    """Raise ``ValueError`` for an unknown profile name; an old name gets a hint (renamed or removed)."""
    if profile in PROFILES:
        return
    hint = ""
    if profile in _RENAMED:
        hint = f" (renamed: did you mean {_RENAMED[profile]!r}?)"
    elif profile == "native_amdb":
        hint = " (native_amdb was removed)"
    raise ValueError(
        f"primus_diffusion_objective.profile {profile!r} is unknown{hint}; choose from {list(PROFILES)}"
    )


def resolve_profile(
    profile: str = "generic",
    *,
    scheme: Optional[str] = None,
    shift: Optional[float] = None,
    logit_mean: Optional[float] = None,
    logit_std: Optional[float] = None,
    weighting: Optional[str] = None,
    timestep_draw: Optional[str] = None,
) -> ObjectiveProfile:
    """Build the profile from the explicitly set options (``None`` = not set). Raises ``ValueError`` for an unknown
    profile, a native profile combined with an option it fixes, or ``weighting: bsmntw`` outside ``wan_reference``.
    """
    check_profile_name(profile)
    if timestep_draw is not None and timestep_draw not in ("per_batch", "per_sample"):
        raise ValueError(
            f"primus_diffusion_objective.timestep_draw {timestep_draw!r} must be per_batch or per_sample"
        )
    if timestep_draw == "per_batch" and profile != "wan_reference":
        raise ValueError(
            "primus_diffusion_objective.timestep_draw: per_batch is native T2V's draw (profile: wan_reference); "
            f"profile {profile!r} draws one timestep per sample"
        )
    if profile == "generic":
        if weighting == "bsmntw":
            raise ValueError(
                "primus_diffusion_objective.weighting: bsmntw needs the native T2V grid; "
                "use profile: wan_reference"
            )
        return ObjectiveProfile(
            "generic",
            TimestepSampler(
                scheme=scheme or "logit_normal",
                shift=1.0 if shift is None else shift,
                logit_mean=0.0 if logit_mean is None else logit_mean,
                logit_std=1.0 if logit_std is None else logit_std,
            ),
            weighting or "none",
            "latent",
            None,
            False,
        )
    fixed = {
        "timestep_scheme": scheme,
        "logit_mean": logit_mean,
        "logit_std": logit_std,
        "weighting": weighting,
    }
    clash = [k for k in _FIXED_BY_NATIVE if fixed[k] is not None]
    if clash:
        raise ValueError(
            f"primus_diffusion_objective.profile {profile!r} fixes {', '.join(clash)}; unset them "
            "(only shift may be overridden) or use profile: generic"
        )
    if shift is not None and shift <= 0:
        raise ValueError("primus_diffusion_objective.shift must be positive")
    if profile == "wan_reference":
        s = 5.0 if shift is None else shift
        grid = wan_reference_grid(shift=s)
        return ObjectiveProfile(
            profile,
            GridSampler(grid, s, per_batch=timestep_draw != "per_sample"),
            "bsmntw",
            "float32",
            1000.0,
            True,
            weight_grid=grid,
        )
