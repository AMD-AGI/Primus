###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Validation sampling during training: every ``every_n_steps`` the current policy (LoRA adapter active) samples
``num_samples`` outputs with the deterministic ODE sampler, so a run's progress can be looked at, not only its loss.

Every rank runs the sampling (a sharded forward is a collective: FSDP2, HSDP, DDP); only the first data-parallel
rank that holds the model outputs writes files. The noise of sample ``i`` is the same at every validation
(``seed + i``), so successive validations are comparable. The conditioning comes from ``conditioning_path`` (a
``torch.save`` of a list of conditioning dicts, or a dict ``{"conditioning": [...], "negative_conditioning": {...}}``,
holding plain tensors, dicts, lists, tuples, strings and numbers only: it is read with ``weights_only=True``)
or, when it is unset, from the latest training batch: sample ``i`` takes the prompt ``i`` of the batch, starting again at
the first when ``num_samples`` is larger than the batch (each data-parallel rank takes its own slice, so the ranks sample
different prompts; rank 0's are written; every rank samples ``num_samples`` times whatever its batch size). The latent
shape is that batch's. Files:
``<output_dir>/validation/step_<N>/sample_<i>_latents.pt`` always, and PNGs (frames for video) when ``decode`` names a
model family and ``pipeline_path`` a stock pipeline with a VAE; the VAE is loaded on the writing rank only.

The sigma schedule is ``primus_diffusion_sampler`` (``shift``, ``sigma_schedule``); unlike the generation CLI there is
no pipeline scheduler to read, so Flux wants ``sigma_schedule: linspace`` and a ``shift`` there. Not supported with
context parallelism or tensor parallelism, nor with a timestep-expert model (Wan 2.2 A14B: one expert per noise
range, which would denoise the whole schedule alone): all are refused.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, List, Mapping, Optional

import torch

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.protocols import BaseStepCallback

_LOG = logging.getLogger(__name__)

SECTION = "primus_diffusion_validation"

options.declare(
    SECTION,
    "every_n_steps",  # 0 / unset: off
    "num_samples",
    "num_steps",
    "seed",
    "conditioning_path",
    "guidance_scale",  # embedded guidance of a guidance-distilled model (Flux dev)
    "cfg_scale",  # classifier-free guidance; needs negative_conditioning in conditioning_path
    "output_dir",  # default: <training.output_dir>/validation
    "decode",  # "flux" | "wan": also write images / frames
    "pipeline_path",  # stock pipeline with the VAE (needed with decode)
    "dtype",  # dtype of the decode pipeline
)


@dataclass(frozen=True)
class ValidationConfig:
    every_n_steps: int = 0
    num_samples: int = 1
    num_steps: int = 20
    seed: int = 0
    conditioning_path: Optional[str] = None
    guidance_scale: float = 3.5
    cfg_scale: Optional[float] = None
    output_dir: Optional[str] = None
    decode: Optional[str] = None
    pipeline_path: Optional[str] = None
    dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        if self.every_n_steps < 0:
            raise ValueError(f"{SECTION}.every_n_steps must be >= 0")
        if self.every_n_steps and (self.num_samples < 1 or self.num_steps < 1):
            raise ValueError(f"{SECTION}.num_samples and num_steps must be >= 1")
        if self.decode not in (None, "flux", "wan"):
            raise ValueError(f"{SECTION}.decode must be flux or wan, got {self.decode!r}")
        if self.decode and not self.pipeline_path:
            raise ValueError(
                f"{SECTION}.decode needs {SECTION}.pipeline_path (a stock pipeline with the VAE)"
            )
        if self.cfg_scale is not None and self.cfg_scale > 1 and not self.conditioning_path:
            raise ValueError(f"{SECTION}.cfg_scale needs conditioning_path with negative_conditioning")
        if self.dtype not in ("bfloat16", "float16", "float32"):
            raise ValueError(f"{SECTION}.dtype must be bfloat16, float16 or float32, got {self.dtype!r}")

    @classmethod
    def from_options(cls) -> "ValidationConfig":
        d = cls.__dataclass_fields__
        return cls(
            every_n_steps=options.integer(f"{SECTION}.every_n_steps", 0) or 0,
            num_samples=options.integer(f"{SECTION}.num_samples", d["num_samples"].default),
            num_steps=options.integer(f"{SECTION}.num_steps", d["num_steps"].default),
            seed=options.integer(f"{SECTION}.seed", 0),
            conditioning_path=options.string(f"{SECTION}.conditioning_path", "") or None,
            guidance_scale=options.number(f"{SECTION}.guidance_scale", d["guidance_scale"].default),
            cfg_scale=options.number(f"{SECTION}.cfg_scale", None),
            output_dir=options.string(f"{SECTION}.output_dir", "") or None,
            decode=options.string(f"{SECTION}.decode", "") or None,
            pipeline_path=options.string(f"{SECTION}.pipeline_path", "") or None,
            dtype=options.string(f"{SECTION}.dtype", d["dtype"].default),
        )


def _sigma_window(engine: Any) -> Optional[tuple]:
    """The noise range the model is trained on, ``None`` for a model that covers the whole ``[0, 1]``."""
    base = engine._base_model() if hasattr(engine, "_base_model") else getattr(engine, "module", None)
    window = getattr(base, "sigma_window", None)
    return window() if callable(window) else None


def _rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return 0


def _first(cond: Mapping[str, Any], n: int, batch: int) -> dict:
    """The first ``n`` samples of a batched conditioning (tensors with a leading batch dimension; others as they are)."""
    return {
        k: (v[:n] if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == batch else v)
        for k, v in cond.items()
    }


def _one(cond: Mapping[str, Any], i: int, batch: int) -> dict:
    return {
        k: (v[i : i + 1] if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == batch else v)
        for k, v in cond.items()
    }


def load_conditioning(path: str):
    """``(list of conditioning dicts, negative or None)`` from a ``torch.save`` file of plain tensors, dicts,
    lists, tuples, strings and numbers (read with ``weights_only=True``: any other object is refused)."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    neg = None
    if isinstance(data, Mapping):
        neg = data.get("negative_conditioning")
        data = data["conditioning"]
    if isinstance(data, Mapping):
        data = [data]
    return list(data), neg


class ValidationSampler(BaseStepCallback):
    priority = 70  #: after resilience (50) and MLPerf (60), before metrics (100)

    def __init__(self) -> None:
        self.cfg: Optional[ValidationConfig] = None
        self._pipe: Any = None
        self.calls: List[int] = []  #: steps validated (read by tests)

    # ------------------------------------------------------------------------------------------ setup
    def on_setup(self, trainer: Any) -> None:
        cfg = ValidationConfig.from_options()  # a bad section fails before the model is built
        if cfg.every_n_steps and cfg.conditioning_path and not os.path.isfile(cfg.conditioning_path):
            raise FileNotFoundError(f"{SECTION}.conditioning_path {cfg.conditioning_path!r} is not a file")

    def on_train_begin(self, trainer: Any) -> None:
        self.cfg = ValidationConfig.from_options()
        self._pipe = None
        if not self.cfg.every_n_steps:
            return
        pm = trainer.engine._pmesh()
        if pm is not None and pm.dims.cp > 1:
            raise ValueError(f"{SECTION} is not supported with context parallelism (cp={pm.dims.cp})")
        if pm is not None and pm.dims.tp > 1:
            raise ValueError(f"{SECTION} is not supported with tensor parallelism (tp={pm.dims.tp})")
        if _sigma_window(trainer.engine) is not None:
            raise ValueError(
                f"{SECTION} is not supported with a timestep-expert model (Wan 2.2 A14B: one expert per noise range): "
                "the sampler would run this one expert over the whole noise schedule, where the other expert's range "
                f"is not its own. Set {SECTION}.every_n_steps: 0"
            )
        self._check_decode(trainer.engine._base_model())
        self._fixed = load_conditioning(self.cfg.conditioning_path) if self.cfg.conditioning_path else None

    def _check_decode(self, model: Any) -> None:
        """Refuse a ``decode`` family the model says it has no decode path for (an optional ``validation_decode_families``
        tuple on the model; a model without it is accepted as before), at the start of the run instead of at the first sample.
        """
        decode = self.cfg.decode
        families = getattr(model, "validation_decode_families", None)
        if decode and families is not None and decode not in families:
            raise ValueError(
                f"{SECTION}.decode: {decode} is not supported for {type(model).__name__} (decode families it supports: "
                f"{', '.join(families) or 'none'}). Leave {SECTION}.decode unset to write the latent files only"
            )

    # ------------------------------------------------------------------------------------------ sampling
    def on_step_end(self, trainer: Any, step: int, metrics: dict) -> None:
        cfg = self.cfg
        if cfg is None or not cfg.every_n_steps or step % cfg.every_n_steps:
            return
        flush = getattr(trainer, "flush_lagged_metrics", None)
        if flush is not None:
            flush(include_current=True)  # sync-free loop: a blocking boundary, as for the MLPerf evaluation
        with trainer.busy():  # a long sampling is not a stalled step
            self.validate(trainer, step)

    def _inputs(self, trainer: Any):
        """``(latent shape without batch, [conditioning dict per sample], negative or None)``."""
        batch = trainer.last_batch
        if batch is None:
            raise RuntimeError("validation sampling ran before any training batch")
        latents = batch["latents"]
        shape = tuple(latents.shape[1:])
        if self._fixed is not None:
            conds, neg = self._fixed
            return shape, [conds[i % len(conds)] for i in range(self.cfg.num_samples)], neg
        # The count comes from the config, not from this rank's batch: a sharded forward is a collective, so every rank must
        # run the same number of them, and with drop_last: false the ranks' batches can differ in size.
        size = int(latents.shape[0])
        return shape, [_one(batch["conditioning"], i % size, size) for i in range(self.cfg.num_samples)], None

    def validate(self, trainer: Any, step: int) -> List[torch.Tensor]:
        from primus.backends.diffusion.diffusers.generate.core import _with_guidance
        from primus.backends.diffusion.diffusers.samplers.config import SamplerConfig
        from primus.backends.diffusion.diffusers.samplers.flow_match import (
            FlowMatchSampler,
        )

        cfg, engine = self.cfg, trainer.engine
        shape, conds, neg = self._inputs(trainer)
        sampler = FlowMatchSampler(SamplerConfig.from_options())
        dtype = next(
            engine.module.parameters()
        ).dtype  # the master dtype; the engine's autocast sets the compute
        if not dtype.is_floating_point or dtype.itemsize < 2:
            dtype = torch.bfloat16
        predict = _with_guidance(engine.module, cfg.guidance_scale)
        outputs: List[torch.Tensor] = []
        with trainer.eval_scope():  # the samples are one evaluation pass: the state it must not change is put back after the last
            for i, cond in enumerate(conds):
                gen = torch.Generator().manual_seed(int(cfg.seed) + i)
                noise = torch.randn((1,) + shape, generator=gen, dtype=torch.float32).to(dtype)
                res = engine.sample_with(
                    sampler,
                    noise,
                    cond,
                    predict=predict,
                    num_steps=cfg.num_steps,
                    negative_conditioning=neg,
                    guidance_scale=cfg.cfg_scale,
                    generator=gen,
                )
                outputs.append(res.latents.detach().float().cpu())
        self.calls.append(step)
        if engine.is_mp_src_rank_with_outputs() and self._writer_rank(engine):
            self._write(trainer, step, outputs, conds)
        return outputs

    @staticmethod
    def _writer_rank(engine: Any) -> bool:
        """One writer: global rank 0. The noise is seeded the same on every rank; the conditioning is each rank's own
        last batch unless a fixed prompt set is configured, so the files hold rank 0's samples."""
        return _rank() == 0

    def _write(self, trainer: Any, step: int, outputs: List[torch.Tensor], conds: List[dict]) -> None:
        cfg = self.cfg
        root = cfg.output_dir or (
            os.path.join(trainer.output_dir, "validation") if trainer.output_dir else None
        )
        if root is None:
            raise ValueError(
                f"{SECTION}.output_dir (or training.output_dir) is required to write the samples"
            )
        out = os.path.join(root, f"step_{step:07d}")
        os.makedirs(out, exist_ok=True)
        for i, latents in enumerate(outputs):
            torch.save(latents, os.path.join(out, f"sample_{i:02d}_latents.pt"))
        if cfg.decode:
            from primus.backends.diffusion.diffusers.generate import core

            if self._pipe is None:
                self._pipe = core.load_stock_pipeline(
                    cfg.decode, cfg.pipeline_path, cfg.dtype, "cuda" if torch.cuda.is_available() else "cpu",
                    vae_only=True,
                )  # fmt: skip
            model = trainer.engine._base_model()
            for i, (latents, cond) in enumerate(zip(outputs, conds)):
                images = core.decode_latents(cfg.decode, model, self._pipe, latents, cond)
                if cfg.decode == "wan":
                    frames = os.path.join(out, f"sample_{i:02d}")
                    os.makedirs(frames, exist_ok=True)
                    for j, im in enumerate(images):
                        im.save(os.path.join(frames, f"frame_{j:04d}.png"))
                else:
                    images[0].save(os.path.join(out, f"sample_{i:02d}.png"))
        _LOG.info("validation samples of step %d written to %s", step, out)
