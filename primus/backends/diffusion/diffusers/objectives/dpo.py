###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

# Adapted from Hugging Face diffusers (examples/research_projects/diffusion_dpo/train_diffusion_dpo.py)
# (Apache License 2.0), https://github.com/huggingface/diffusers
# Modified by Advanced Micro Devices, Inc.
#
# Copyright 2025 bram-w, The HuggingFace Inc. team. All rights reserved.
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

"""Direct preference optimization for flow-matching models (Diffusion-DPO, Wallace et al. 2023).

For a (chosen, rejected) pair with the same prompt, one noise draw and one sigma are shared by both; the model's
flow-matching error (mean squared velocity error per sample) is compared with a reference model's::

    z = -beta * ((err_w - err_l) - (ref_w - ref_l)) = beta * (ref_diff - model_diff)
    loss = -logsigmoid(z)            # with label smoothing eps: -(1 - eps) logsigmoid(z) - eps logsigmoid(-z)

The mean (not sum) over elements, the ``beta * (ref_diff - model_diff)`` logits and the sigmoid loss are those of the
Hugging Face diffusers ``train_diffusion_dpo.py`` (default ``beta`` 2500 there, for SD 1.5 noise prediction at 1000
steps; the SDXL script scales by ``0.5 * beta``). The default ``beta`` here (2000) is **not calibrated for flow matching**:
the velocity error has another scale, so sweep it. The timestep distribution is the flow-matching one
(``TimestepSampler``), the target is ``noise - x0``.

Batch: ``{"latents": chosen x0, "rejected_latents": rejected x0, "conditioning": shared conditioning,
optional "rejected_conditioning", optional "loss_mask" (broadcastable to the latents)}``. Policy forward (grad) and
reference forward (no grad) each run once on the stacked [chosen; rejected] batch.

Reference: either a frozen model (``reference_model``, an engine frozen role) or "the same model with the adapter
off" (``reference_context``, the engine's ``disable_adapter``, for LoRA runs and for sharded runs where a
frozen copy would need a second sharded model). ``DPOObjective.from_engine`` picks between them.
"""

from __future__ import annotations

from typing import Any, Callable, ContextManager, Optional

import torch
import torch.nn.functional as F

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.interface import PrimusDiffusionModel
from primus.backends.diffusion.diffusers.objectives.h2d import to_device_async
from primus.backends.diffusion.diffusers.objectives.timesteps import TimestepSampler
from primus.backends.diffusion.diffusers.protocols import Batch, LossOutput
from primus.backends.diffusion.diffusers.samplers.batching import concat_conditioning
from primus.backends.diffusion.diffusers.sync_free.device_metrics import metric

SECTION = "primus_diffusion_dpo"
options.declare(
    SECTION,
    "beta",  # preference strength (the diffusers DPO script's beta_dpo; its 2500 is for SD 1.5, sweep for flow matching)
    "reference",  # "lora_off": the policy with the adapter disabled; "frozen": a frozen copy (engine role "reference")
    "label_smoothing",  # conservative DPO: probability the preference label is wrong
    "reference_role",  # name of the engine frozen role used when reference is "frozen"
)
REFERENCES = ("lora_off", "frozen")


def _per_sample_mse(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    err = (pred.float() - target.float()) ** 2
    dims = tuple(range(1, err.dim()))
    if mask is None:
        return err.mean(dim=dims)
    mask = mask.to(err.dtype).expand_as(err)
    return (err * mask).sum(dim=dims) / mask.sum(dim=dims).clamp_min(1.0)


class DPOObjective:
    def __init__(
        self,
        beta: float = 2000.0,
        sampler: Optional[TimestepSampler] = None,
        reference_model: Optional[PrimusDiffusionModel] = None,
        reference_context: Optional[Callable[[], ContextManager]] = None,
        label_smoothing: float = 0.0,
    ):
        if beta <= 0:
            raise ValueError("beta must be positive")
        if not 0.0 <= label_smoothing < 0.5:
            raise ValueError("label_smoothing must be in [0, 0.5)")
        if (reference_model is None) == (reference_context is None):
            raise ValueError(
                "give exactly one of reference_model (frozen copy) and reference_context (adapter off)"
            )
        self.beta = beta
        self.sampler = sampler or TimestepSampler()
        self.reference_model = reference_model
        self.reference_context = reference_context
        self.label_smoothing = label_smoothing

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_engine(
        cls,
        engine: Any,
        *,
        beta: Optional[float] = None,
        sampler: Optional[TimestepSampler] = None,
        reference: Optional[str] = None,
        reference_role: Optional[str] = None,
        label_smoothing: Optional[float] = None,
    ) -> "DPOObjective":
        """Objective wired to an engine. Unset arguments come from ``primus_diffusion_dpo``.

        ``reference="lora_off"`` needs a LoRA run; ``"frozen"`` uses the engine frozen role ``reference_role``
        (default ``"reference"``), which the caller adds with ``engine.add_frozen_role`` before training.
        """
        beta = beta if beta is not None else options.number(f"{SECTION}.beta", 2000.0)
        reference = reference or options.string(f"{SECTION}.reference", "lora_off")
        if reference not in REFERENCES:
            raise ValueError(f"{SECTION}.reference must be one of {REFERENCES}, got {reference!r}")
        ls = (
            label_smoothing
            if label_smoothing is not None
            else options.number(f"{SECTION}.label_smoothing", 0.0)
        )
        if reference == "lora_off":
            if not getattr(engine, "_peft", False):
                raise ValueError(
                    "reference 'lora_off' needs a LoRA run (primus_diffusion_lora.rank > 0); "
                    "use reference 'frozen' for full-weight training"
                )
            return cls(beta, sampler, reference_context=engine.disable_adapter, label_smoothing=ls)
        role = reference_role or options.string(f"{SECTION}.reference_role", "reference")
        if role not in engine.frozen_roles:
            raise ValueError(
                f"engine has no frozen role {role!r}; add it with engine.add_frozen_role before training"
            )
        return cls(beta, sampler, reference_model=engine.frozen_roles[role], label_smoothing=ls)

    # ------------------------------------------------------------------ loss
    def _reference_prediction(self, model, x, t, cond, guidance):
        with torch.no_grad():
            if self.reference_model is not None:
                return self.reference_model.predict(x, t, cond, guidance)
            with self.reference_context():
                return model.predict(x, t, cond, guidance)

    def compute_loss(
        self, model: PrimusDiffusionModel, batch: Batch, *, generator: Optional[torch.Generator] = None
    ) -> LossOutput:
        x_w, x_l = batch["latents"], batch["rejected_latents"]
        if x_w.shape != x_l.shape:
            raise ValueError(
                f"chosen {tuple(x_w.shape)} and rejected {tuple(x_l.shape)} latents differ in shape"
            )
        bsz = x_w.shape[0]
        gdev = generator.device if generator is not None else torch.device("cpu")
        noise = to_device_async(
            torch.randn(x_w.shape, generator=generator, device=gdev, dtype=torch.float32), x_w.device
        )
        sigma = self.sampler.sample(bsz, generator, device=x_w.device, dtype=torch.float32)
        sb = sigma.view(-1, *([1] * (x_w.dim() - 1)))
        # concatenate in fp32 and cast once: under CPU autocast a cat of fp16 tensors (a half-precision latent cache) raises
        xt = torch.cat([(1 - sb) * x.float() + sb * noise for x in (x_w, x_l)], dim=0).to(x_w.dtype)
        target = torch.cat([noise - x_w.float(), noise - x_l.float()], dim=0)
        cond = batch["conditioning"]
        cond_in = concat_conditioning(cond, batch.get("rejected_conditioning", cond))
        t_in = torch.cat([sigma, sigma], dim=0)
        guidance = batch.get("guidance")
        if torch.is_tensor(guidance) and guidance.dim() > 0 and guidance.shape[0] == bsz:
            guidance = torch.cat([guidance, guidance], dim=0)
        mask = batch.get("loss_mask")
        if mask is not None and mask.dim() > 0 and mask.shape[0] == bsz:
            mask = torch.cat([mask, mask], dim=0)

        pred = model.predict(xt, t_in, cond_in, guidance)
        ref_pred = self._reference_prediction(model, xt, t_in, cond_in, guidance)
        err_w, err_l = _per_sample_mse(pred, target, mask).chunk(2)
        ref_w, ref_l = _per_sample_mse(ref_pred, target, mask).chunk(2)
        model_diff = err_w - err_l
        ref_diff = ref_w - ref_l
        z = -self.beta * (model_diff - ref_diff)
        eps = self.label_smoothing
        loss = (-(1 - eps) * F.logsigmoid(z) - eps * F.logsigmoid(-z)).mean()
        d = metric  # a host float, or a device scalar while the loop is sync-free
        return LossOutput(
            loss=loss,
            metrics={
                "loss": d(loss),
                "implicit_acc": d((z > 0).float().mean()),
                "reward_margin": d(z.mean()),
                "model_diff": d(model_diff.mean()),
                "ref_diff": d(ref_diff.mean()),
                "sigma_mean": d(sigma.mean()),
            },
        )
