###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Flow-matching objective (linear path, velocity target).

``x_sigma = (1 - sigma) * x0 + sigma * noise``, target ``noise - x0``, MSE loss. Weighting
``"shift_linear"`` is NeMo AutoModel's ``1 + shift * sigma``; default ``"none"``.

The batch is ``{"latents": x0 (model space), "conditioning": ..., optional "loss_mask" (broadcastable to the latents), "guidance"}``,
as produced by the model's conditioning adapter.
"""

from __future__ import annotations

from typing import Optional

import torch

from primus.backends.diffusion.diffusers.interface import PrimusDiffusionModel
from primus.backends.diffusion.diffusers.objectives.h2d import to_device_async
from primus.backends.diffusion.diffusers.objectives.timesteps import TimestepSampler
from primus.backends.diffusion.diffusers.protocols import Batch, LossOutput
from primus.backends.diffusion.diffusers.sync_free.device_metrics import metric


def _bview(t: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    return t.view(-1, *([1] * (like.dim() - 1)))


class FlowMatchingObjective:
    def __init__(
        self,
        sampler: Optional[TimestepSampler] = None,
        weighting: str = "none",
        weight_shift: Optional[float] = None,
        noise_dtype: str = "latent",
        sigma_first: bool = False,
        weight_grid=None,
    ):
        """``noise_dtype``: ``"latent"`` (noise, xt and target in the latents' dtype) or ``"float32"`` (all fp32).
        ``sigma_first`` draws sigma before the noise (native order). ``weighting: "bsmntw"`` needs a ``weight_grid``
        (``weights`` and ``weights_at(index)``) and a sampler that records ``last_index``, the grid index of its
        latest draw; the stock ``TimestepSampler`` has none, so an objective profile supplies both. The defaults
        are the plain flow-matching behaviour."""
        if weighting not in ("none", "shift_linear", "bsmntw"):
            raise ValueError(f"unknown loss weighting {weighting!r}")
        if weighting == "bsmntw" and (weight_grid is None or weight_grid.weights is None):
            raise ValueError(
                "loss weighting 'bsmntw' needs a weight_grid with weights (profile wan_reference)"
            )
        if weighting == "bsmntw" and not hasattr(sampler, "last_index"):
            raise ValueError(
                "loss weighting 'bsmntw' needs a grid sampler (it weights by the drawn grid index)"
            )
        if noise_dtype not in ("latent", "float32"):
            raise ValueError(f"unknown noise_dtype {noise_dtype!r}; expected 'latent' or 'float32'")
        self.noise_dtype, self.sigma_first, self.weight_grid = noise_dtype, sigma_first, weight_grid
        self.sampler = sampler or TimestepSampler()
        self.weighting = weighting
        # NeMo uses the flow shift for both the sigma transform and the loss weight; follow the sampler
        self.weight_shift = weight_shift if weight_shift is not None else self.sampler.shift

    def noise_batch(self, batch: Batch, generator: Optional[torch.Generator] = None):
        """``(noisy_latents, sigma, target)`` for a batch; exposed so the engine/RL code can reuse it."""
        if batch.get("requires_posterior_sampling"):
            raise ValueError(
                "this batch's `latents` are the VAE posterior mean (source flux_precomputed); the flow_matching "
                "objective would train on means instead of posterior samples. Use an objective that samples "
                "`mean` / `logvar` from the batch (the Flux MLPerf objective)."
            )
        x0 = batch["latents"]
        if self.noise_dtype == "float32":
            x0 = x0.float()
        gdev = generator.device if generator is not None else torch.device("cpu")

        def draw_noise():
            return to_device_async(
                torch.randn(x0.shape, generator=generator, device=gdev, dtype=torch.float32),
                x0.device,
                x0.dtype,
            )

        # sigma stays fp32: bf16 would quantize it to ~0.004 (timestep steps of ~4 at 1000)
        def draw_sigma():
            return self.sampler.sample(x0.shape[0], generator, device=x0.device, dtype=torch.float32)

        if self.sigma_first:
            sigma = draw_sigma()
            noise = draw_noise()
        else:
            noise = draw_noise()
            sigma = draw_sigma()
        sb = _bview(sigma, x0)
        xt = ((1 - sb) * x0.float() + sb * noise.float()).to(x0.dtype)
        return xt, sigma, noise - x0

    def compute_loss(
        self, model: PrimusDiffusionModel, batch: Batch, *, generator: Optional[torch.Generator] = None
    ) -> LossOutput:
        xt, sigma, target = self.noise_batch(batch, generator)
        pred = model.predict(xt, sigma, batch["conditioning"], batch.get("guidance"))
        per_elem = torch.nn.functional.mse_loss(pred.float(), target.float(), reduction="none")
        weight = None
        if self.weighting == "shift_linear":
            weight = 1.0 + self.weight_shift * sigma.float()
        elif self.weighting == "bsmntw":
            weight = self.weight_grid.weights_at(self.sampler.last_index).to(sigma.device)
        if weight is not None:
            per_elem = per_elem * _bview(weight, per_elem)
        mask = batch.get("loss_mask")
        if mask is not None:
            # the mask must already broadcast against the latents (e.g. [B,1,F,H,W]); no guessing of axes
            try:
                mask = mask.to(per_elem.dtype).expand_as(per_elem)
            except RuntimeError as exc:
                raise ValueError(
                    f"loss_mask shape {tuple(mask.shape)} does not broadcast to latents {tuple(per_elem.shape)}"
                ) from exc
            loss = (per_elem * mask).sum() / mask.sum().clamp_min(1.0)
        else:
            loss = per_elem.mean()
        return LossOutput(
            loss=loss, metrics={"loss": metric(loss), "sigma_mean": metric(sigma.float().mean())}
        )
