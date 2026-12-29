###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``flux_mlperf``: the MLPerf Flux training and evaluation loss (registered objective).

Follows the native Flux flow-matching pipeline (the MLPerf reference recipe), step by step, in the compute dtype
(bfloat16) and in this order:

1. the posterior is sampled **here** from the batch's ``mean`` / ``logvar``: ``x0 = mean + exp(0.5 * logvar) * eps``
   with ``eps`` drawn like ``torch.randn_like(mean)`` (the batch's ``latents`` is the posterior mean and is ignored);
2. ``x0 = (x0 - 0.1159) * 0.3611`` (two roundings, in that order);
3. ``noise = randn_like(x0)``;
4. training: ``t = rand(B)`` drawn in float32 on the **CPU** and cast to the compute dtype; evaluation (the module is in
   ``eval()`` mode, as ``engine.eval_mode()`` leaves it): ``t = timestep_id / 8`` from the batch's ``timestep``;
5. ``x_t = (1 - t) * x0 + t * noise``, ``target = noise - x0``, both packed (2x2) by the model;
6. loss = ``mse(pred.float(), target.float(), sum) / numel``.

Random numbers: with a ``generator`` (the loop passes its per-rank CPU generator, which is checkpointed) the draws are
``eps``, ``noise``, ``t`` in this order from that generator, so a run is reproducible and resumable and every
data-parallel rank draws its own noise. With ``generator=None`` the global RNGs are used exactly as native does (the
device RNG for ``eps`` / ``noise``, the CPU RNG for ``t``). On CUDA the generator path draws on the CPU and moves the
tensors, so the stream differs from native's device stream (statistically the same, not bitwise). On CPU both paths make
the same calls in the same order as native, so they should be bitwise equal to native for equal seeds
(``test_flux_objective.py`` checks the generator use and the loss, not equality with the native model).

The timestep draw is fixed (``t ~ U(0, 1)``), so building the objective refuses the ``primus_diffusion_objective``
options that would select another one (``profile``, ``timestep_draw``, ``timestep_scheme``, ``shift``, ``logit_mean``,
``logit_std``, ``weighting``) instead of ignoring them.
"""

from __future__ import annotations

from typing import Any, Optional

import torch

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.models.flux.model import (
    AUTOENCODER_SCALE,
    AUTOENCODER_SHIFT,
)
from primus.backends.diffusion.diffusers.objectives.factory import register_objective
from primus.backends.diffusion.diffusers.objectives.h2d import to_device_async
from primus.backends.diffusion.diffusers.protocols import Batch, LossOutput

EVAL_TIMESTEP_LEVELS = 8  # evaluation timestep ids 0..7 give t = id / 8
#: options of ``primus_diffusion_objective`` this objective does not read (its timestep draw is fixed)
IGNORED_OBJECTIVE_KEYS = (
    "profile",
    "timestep_draw",
    "timestep_scheme",
    "shift",
    "logit_mean",
    "logit_std",
    "weighting",
)


def _randn_like(x: torch.Tensor, generator: Optional[torch.Generator]) -> torch.Tensor:
    if generator is None:
        return torch.randn_like(x)  # the global RNG of x's device, as native
    # pinned + non_blocking: a pageable copy would synchronize the compute stream (same values, see objectives/h2d.py)
    return to_device_async(
        torch.randn(x.shape, generator=generator, device=generator.device, dtype=x.dtype), x.device
    )


class FluxMLPerfObjective:
    def __init__(self, dtype: torch.dtype = torch.bfloat16):
        self.dtype = dtype

    # ------------------------------------------------------------------------------------------ pieces
    def sample_labels(
        self, mean: torch.Tensor, logvar: torch.Tensor, generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        """Posterior sample in model space, unpacked ``[B, C, H, W]``: steps 1 and 2 of the module docstring."""
        mean, logvar = mean.to(self.dtype), logvar.to(self.dtype)
        sample = mean + torch.exp(0.5 * logvar) * _randn_like(mean, generator)
        return (sample - AUTOENCODER_SHIFT) * AUTOENCODER_SCALE

    def timesteps(
        self, batch: Batch, like: torch.Tensor, training: bool, generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        """``t`` ``[B]`` in the compute dtype on ``like``'s device."""
        bsz = like.shape[0]
        if training:
            # native: float32 on the CPU generator, then cast and moved (not drawn in bf16 on the device)
            device = generator.device if generator is not None else "cpu"
            t = torch.rand((bsz,), generator=generator, device=device, dtype=torch.float32)
            return to_device_async(t, like.device, self.dtype)
        if "timestep" not in batch:
            raise ValueError("MLPerf FLUX evaluation requires per-sample integer `timestep` metadata.")
        raw = batch["timestep"].to(dtype=torch.int64).reshape(-1)
        bad_count = raw.shape[0] != bsz
        # The data source checks the range on the host, when it builds the batch. By the time the objective runs,
        # ``infer_batch`` has moved the batch to the device, where a value check is a blocking read on every evaluation
        # batch: the values are read only when they are still on the host (a batch that did not come from the source).
        out_of_range = raw.device.type == "cpu" and bool(((raw < 0) | (raw >= EVAL_TIMESTEP_LEVELS)).any())
        if bad_count or out_of_range:
            raise ValueError(
                "MLPerf FLUX evaluation timesteps must have one integer value in [0, 7] per sample."
            )
        ids = raw.to(device=like.device)
        return (ids.to(torch.float32) / float(EVAL_TIMESTEP_LEVELS)).to(dtype=self.dtype)

    # ------------------------------------------------------------------------------------------ loss
    def compute_loss(
        self, model: Any, batch: Batch, *, generator: Optional[torch.Generator] = None
    ) -> LossOutput:
        missing = [k for k in ("mean", "logvar") if k not in batch]
        if missing:
            raise ValueError(
                f"the flux_mlperf objective samples the posterior itself and needs `mean` and `logvar` in the "
                f"batch (data.source: flux_precomputed); missing {missing}"
            )
        labels = self.sample_labels(batch["mean"], batch["logvar"], generator)
        noise = _randn_like(labels, generator)
        t = self.timesteps(batch, labels, bool(model.training), generator)
        s = t.view(-1, 1, 1, 1)
        noisy = (1 - s) * labels + s * noise
        target = noise - labels
        cond = dict(batch["conditioning"])
        for key in ("encoder_hidden_states", "pooled_projections"):
            cond[key] = cond[key].to(self.dtype)
        pred = model.predict(model.pack_latents(noisy), t, cond, batch.get("guidance"))
        target = model.pack_latents(target)
        loss = torch.nn.functional.mse_loss(pred.float(), target.float(), reduction="sum") / target.numel()
        return LossOutput(loss=loss)


def check_objective_options() -> None:
    """Refuse the ``primus_diffusion_objective`` keys this objective would silently ignore (in any mode)."""
    stray = [k for k in IGNORED_OBJECTIVE_KEYS if options.explicit("primus_diffusion_objective." + k)]
    if stray:
        raise ValueError(
            f"primus_diffusion_objective.{', '.join(stray)} set, but the flux_mlperf objective draws t from the "
            "native uniform scheme and ignores them: remove them"
        )


def build_flux_mlperf(**_unused: Any) -> FluxMLPerfObjective:
    check_objective_options()
    return FluxMLPerfObjective()


register_objective("flux_mlperf", build_flux_mlperf, stages=("pretrain", "posttrain"))
