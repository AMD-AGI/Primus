###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from primus.backends.diffusion.models.flux.utils import (
    create_position_encoding_for_latents,
    generate_latent_from_mean_logvar,
    pack_latents,
)


@dataclass
class FluxFlowMatchTrainPipelineConfig:
    autoencoder_scale_factor: float = 0.3611
    autoencoder_shift_factor: float = 0.1159
    guidance: float | None = None
    # "uniform" matches the existing FLUX trainer. "amdb_logit_normal" matches
    # AMDiffusionBenchmark and is selected only by the benchmark builder.
    timestep_sampling: str = "uniform"
    shift: float = 3.0


class FluxFlowMatchTrainPipeline:
    """Flow-matching loss for FLUX using precomputed or online encodings."""

    def __init__(self, cfg: FluxFlowMatchTrainPipelineConfig | None = None):
        self.cfg = cfg or FluxFlowMatchTrainPipelineConfig()
        self._amdb_sigma_grid: torch.Tensor | None = None
        self._amdb_sigma_shift: float | None = None

    @staticmethod
    def _require_module(module: torch.nn.Module | None, name: str) -> torch.nn.Module:
        if module is None:
            raise ValueError(f"FLUX raw image-text training requires `{name}` to be configured.")
        return module

    @staticmethod
    def _align_module_dtype(module: torch.nn.Module, *, device: torch.device, dtype: torch.dtype) -> None:
        """Move a frozen encoder to the target device/dtype only when it differs.

        `nn.Module.to(dtype=...)` casts floating-point params/buffers only, leaving
        integer buffers (e.g. token position ids) untouched. We inspect the first
        floating-point parameter to avoid re-casting on every step.
        """
        current = next((p for p in module.parameters() if p.is_floating_point()), None)
        if current is None:
            module.to(device=device)
            return
        if current.dtype != dtype or current.device != device:
            module.to(device=device, dtype=dtype)

    def _prepare_precomputed(
        self,
        *,
        batch: dict[str, Any],
        device: torch.device,
        dtype: torch.dtype,
        model_config: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t5_encodings = batch["t5_encodings"].to(device=device, dtype=dtype, non_blocking=True)
        clip_encodings = batch["clip_encodings"].to(device=device, dtype=dtype, non_blocking=True)
        mean = batch["mean"].to(device=device, dtype=dtype, non_blocking=True)
        logvar = batch["logvar"].to(device=device, dtype=dtype, non_blocking=True)

        latents = generate_latent_from_mean_logvar(mean, logvar)
        scale = float(getattr(model_config, "autoencoder_scale_factor", self.cfg.autoencoder_scale_factor))
        shift = float(getattr(model_config, "autoencoder_shift_factor", self.cfg.autoencoder_shift_factor))
        labels = (latents - shift) * scale
        return labels, t5_encodings, clip_encodings

    def _prepare_raw(
        self,
        *,
        batch: dict[str, Any],
        autoencoder: torch.nn.Module | None,
        t5_encoder: torch.nn.Module | None,
        clip_encoder: torch.nn.Module | None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ae = self._require_module(autoencoder, "model.config.encoder.autoencoder")
        t5 = self._require_module(t5_encoder, "model.config.encoder.t5_encoder")
        clip = self._require_module(clip_encoder, "model.config.encoder.clip_encoder")
        image = batch["image"].to(device=device, dtype=dtype, non_blocking=True)
        prompts = batch.get("prompts")
        if not isinstance(prompts, list):
            raise ValueError("FLUX raw batch requires `prompts` as list[str].")

        # The frozen encoders are built in bf16 regardless of the training compute
        # dtype; align them with the DiT dtype so running them on `image`/inputs of
        # `dtype` does not raise a dtype-mismatch error (e.g. for fp32 runs).
        self._align_module_dtype(ae, device=device, dtype=dtype)
        self._align_module_dtype(t5, device=device, dtype=dtype)
        self._align_module_dtype(clip, device=device, dtype=dtype)
        ae.eval()
        t5.eval()
        clip.eval()
        with torch.no_grad():
            labels = ae.encode(image).to(device=device, dtype=dtype)
            t5_encodings = t5(prompts).to(device=device, dtype=dtype)
            clip_encodings = clip(prompts).to(device=device, dtype=dtype)
        return labels, t5_encodings, clip_encodings

    def encode_batch(
        self,
        *,
        batch: dict[str, Any],
        autoencoder: torch.nn.Module | None,
        t5_encoder: torch.nn.Module | None,
        clip_encoder: torch.nn.Module | None,
        device: torch.device,
        dtype: torch.dtype,
        model_config: Any = None,
    ) -> dict[str, torch.Tensor]:
        """Frozen encodings for one batch.

        Raw batches are encoded here. Precomputed mean/logvar batches and
        batches that already carry latents are returned without looking up
        an image tensor.
        """
        if isinstance(batch.get("latents"), torch.Tensor):
            return {
                "latents": batch["latents"],
                "t5_encodings": batch["t5_encodings"],
                "clip_encodings": batch["clip_encodings"],
            }
        if "image" not in batch:
            labels, t5_encodings, clip_encodings = self._prepare_precomputed(
                batch=batch,
                device=device,
                dtype=dtype,
                model_config=model_config,
            )
            return {
                "latents": labels,
                "t5_encodings": t5_encodings,
                "clip_encodings": clip_encodings,
            }
        labels, t5_encodings, clip_encodings = self._prepare_raw(
            batch=batch,
            autoencoder=autoencoder,
            t5_encoder=t5_encoder,
            clip_encoder=clip_encoder,
            device=device,
            dtype=dtype,
        )
        return {"latents": labels, "t5_encodings": t5_encodings, "clip_encodings": clip_encodings}

    def compute_loss(
        self,
        *,
        dit: torch.nn.Module,
        batch: dict[str, Any],
        model_config: Any,
        compute_dtype: torch.dtype | None = None,
        autoencoder: torch.nn.Module | None = None,
        t5_encoder: torch.nn.Module | None = None,
        clip_encoder: torch.nn.Module | None = None,
    ) -> dict[str, torch.Tensor]:
        if batch.get("sp_group") is not None:
            raise ValueError("FLUX diffusion training currently requires `parallelism.sp_size: 1`.")

        device = next(dit.parameters()).device
        dtype = compute_dtype or next(dit.parameters()).dtype
        if isinstance(batch.get("latents"), torch.Tensor):
            labels = batch["latents"].to(device=device, dtype=dtype, non_blocking=True)
            t5_encodings = batch["t5_encodings"].to(device=device, dtype=dtype, non_blocking=True)
            clip_encodings = batch["clip_encodings"].to(device=device, dtype=dtype, non_blocking=True)
        elif "image" in batch:
            labels, t5_encodings, clip_encodings = self._prepare_raw(
                batch=batch,
                autoencoder=autoencoder,
                t5_encoder=t5_encoder,
                clip_encoder=clip_encoder,
                device=device,
                dtype=dtype,
            )
        else:
            required = ("t5_encodings", "clip_encodings", "mean", "logvar")
            missing = [key for key in required if key not in batch]
            if missing:
                raise ValueError(f"FLUX precomputed batch is missing required keys: {missing}")
            labels, t5_encodings, clip_encodings = self._prepare_precomputed(
                batch=batch,
                device=device,
                dtype=dtype,
                model_config=model_config,
            )

        bsz = labels.shape[0]
        from primus.backends.diffusion import portable_rng as _prng

        noise = _prng.randn_like(labels, "noise") if _prng.noise_on() else torch.randn_like(labels)
        use_amdb_sigmas = dit.training and self.cfg.timestep_sampling == "amdb_logit_normal"
        if use_amdb_sigmas:
            from primus.backends.diffusion.utils.sampling import (
                amdb_flow_sigma_grid,
                sample_shifted_logit_normal_sigmas,
            )

            shift = float(self.cfg.shift)
            if self._amdb_sigma_grid is None or self._amdb_sigma_shift != shift:
                self._amdb_sigma_grid = amdb_flow_sigma_grid(shift=shift)
                self._amdb_sigma_shift = shift
            sigmas = sample_shifted_logit_normal_sigmas(
                bsz,
                device=device,
                sigma_grid=self._amdb_sigma_grid,
                shift=shift,
            )
            sigmas = sigmas.view(-1, 1, 1, 1)
            noisy_latents = (sigmas * noise + (1.0 - sigmas) * labels).to(labels.dtype)
            timesteps = sigmas.view(-1).to(dtype)
        elif dit.training:
            # Match the MLPerf TorchTitan reference exactly: draw FP32 timesteps
            # from the CPU generator, then cast/move them to the latent tensor.
            # Drawing BF16 values directly on the GPU changes both the values and
            # the CPU/CUDA RNG streams.
            if _prng.noise_on():
                timesteps = _prng.rand_timesteps(bsz)
                if os.getenv("FLUX_PERF_PIN_H2D", "0") == "1" and device.type == "cuda":
                    timesteps = timesteps.pin_memory().to(device=device, non_blocking=True).to(dtype)
                else:
                    timesteps = timesteps.to(device=device, dtype=dtype)
            elif os.getenv("FLUX_TIMESTEP_NOSYNC", "0") == "1":
                timesteps = torch.rand((bsz,), device="cpu", dtype=torch.float32).to(dtype)
                if device.type == "cuda":
                    timesteps = timesteps.pin_memory()
                timesteps = timesteps.to(device=device, non_blocking=True)
            else:
                timesteps = torch.rand((bsz,), device="cpu", dtype=torch.float32).to(
                    device=device, dtype=dtype
                )
        else:
            if "timestep" not in batch:
                raise ValueError("MLPerf FLUX evaluation requires per-sample integer `timestep` metadata.")
            timestep_ids = batch["timestep"].to(device=device, dtype=torch.int64).reshape(-1)
            if timestep_ids.shape[0] != bsz or bool(((timestep_ids < 0) | (timestep_ids > 7)).any()):
                raise ValueError(
                    "MLPerf FLUX evaluation timesteps must have one integer value in [0, 7] per sample."
                )
            timesteps = (timestep_ids.to(torch.float32) / 8.0).to(dtype=dtype)
        if not use_amdb_sigmas:
            sigmas = timesteps.view(-1, 1, 1, 1)
            noisy_latents = (1 - sigmas) * labels + sigmas * noise
        target = noise - labels

        _, _, latent_height, latent_width = noisy_latents.shape
        # TorchTitan creates FP32 position ids on CPU and casts them with
        # `.to(latents)` before RoPE. Constructing them directly in the compute
        # dtype is value-equivalent for this 256px recipe and preserves the
        # reference BF16 RoPE frequency calculation.
        img_ids = create_position_encoding_for_latents(
            bsz,
            latent_height,
            latent_width,
            position_dim=3,
            device=device,
            dtype=dtype,
        )
        txt_ids = torch.zeros(bsz, t5_encodings.shape[1], 3, device=device, dtype=dtype)
        noisy_latents = pack_latents(noisy_latents)
        target = pack_latents(target)

        guidance_value = getattr(model_config, "guidance", self.cfg.guidance)
        guidance = (
            None
            if guidance_value is None
            else torch.full((bsz,), float(guidance_value), device=device, dtype=dtype)
        )
        pred = dit(
            img=noisy_latents,
            img_ids=img_ids,
            txt=t5_encodings,
            txt_ids=txt_ids,
            y=clip_encodings,
            timesteps=timesteps,
            guidance=guidance,
        )
        loss = F.mse_loss(pred.float(), target.float(), reduction="sum") / target.numel()
        from primus.backends.diffusion import numbug_metrics as _nbm

        if _nbm.ACTIVE[0] is not None and dit.training:  # NUMBUG_METRICS step: read-only output statistics
            _nbm.ACTIVE[0].loss(pred, target, timesteps)
        return {"loss": loss, "log_metrics": {"mse": loss.detach()}}
