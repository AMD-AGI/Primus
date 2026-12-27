###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Options of the generation CLI (section ``primus_diffusion_generate``); the sampler itself is configured by
``primus_diffusion_sampler`` (see ``samplers/config.py``)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

from primus.backends.diffusion.diffusers import options

SECTION = "primus_diffusion_generate"

options.declare(
    SECTION,
    "model",  # registered model name: "flux" or "wan"
    "model_path",  # diffusers-format transformer directory: an export, a ``final/`` directory or a hub id
    "subfolder",  # subfolder of model_path holding the transformer (unset: model_path itself)
    "pipeline_path",  # stock diffusers pipeline directory with the text encoders, tokenizers, VAE and scheduler
    # optional LoRA adapter: the diffusers-format one the trainer writes (a directory with
    # pytorch_lora_weights.safetensors, or that file)
    "lora_path",
    "prompt",  # one prompt, or a list of prompts (one output each)
    "negative_prompt",
    "height",
    "width",
    "frames",  # video models: number of frames
    "num_steps",
    "guidance_scale",  # embedded guidance of a guidance-distilled model (Flux dev); ignored by the others
    "cfg_scale",  # classifier-free guidance (needs a negative branch); null or <= 1: off
    "seed",
    "dtype",  # "bfloat16" | "float16" | "float32"
    "device",  # "cuda" | "cpu"
    "output_dir",
    "save_latents",  # also write the final latents as a .pt next to each output
)

MODELS = ("flux", "wan")
DTYPES = ("bfloat16", "float16", "float32")


@dataclass(frozen=True)
class GenerateConfig:
    model: str = ""
    model_path: str = ""
    subfolder: Optional[str] = None
    pipeline_path: str = ""
    lora_path: Optional[str] = None
    prompts: Tuple[str, ...] = ()
    negative_prompt: str = ""
    height: int = 512
    width: int = 512
    frames: int = 33
    num_steps: int = 28
    guidance_scale: float = 3.5
    cfg_scale: Optional[float] = None
    seed: int = 0
    dtype: str = "bfloat16"
    device: str = "cuda"
    output_dir: str = ""
    save_latents: bool = False

    def __post_init__(self) -> None:
        if self.model not in MODELS:
            raise ValueError(f"{SECTION}.model must be one of {MODELS}, got {self.model!r}")
        for key in ("model_path", "pipeline_path", "output_dir"):
            if not getattr(self, key):
                raise ValueError(f"{SECTION}.{key} is required")
        if not self.prompts:
            raise ValueError(f"{SECTION}.prompt is required")
        if self.dtype not in DTYPES:
            raise ValueError(f"{SECTION}.dtype must be one of {DTYPES}, got {self.dtype!r}")
        if self.height <= 0 or self.width <= 0 or self.num_steps <= 0 or self.frames <= 0:
            raise ValueError(f"{SECTION}: height, width, frames and num_steps must be positive")
        if self.height % 16 or self.width % 16:
            raise ValueError(
                f"{SECTION}: height and width must be multiples of 16, got {self.height}x{self.width}"
            )

    @classmethod
    def from_options(cls) -> "GenerateConfig":
        d = cls.__dataclass_fields__
        raw: Any = options.get(f"{SECTION}.prompt")
        prompts = (
            tuple(str(p) for p in raw) if isinstance(raw, (list, tuple)) else ((str(raw),) if raw else ())
        )
        return cls(
            model=options.string(f"{SECTION}.model", ""),
            model_path=options.string(f"{SECTION}.model_path", ""),
            subfolder=options.string(f"{SECTION}.subfolder", "") or None,
            pipeline_path=options.string(f"{SECTION}.pipeline_path", ""),
            lora_path=options.string(f"{SECTION}.lora_path", "") or None,
            prompts=prompts,
            negative_prompt=options.string(f"{SECTION}.negative_prompt", ""),
            height=options.integer(f"{SECTION}.height", d["height"].default),
            width=options.integer(f"{SECTION}.width", d["width"].default),
            frames=options.integer(f"{SECTION}.frames", d["frames"].default),
            num_steps=options.integer(f"{SECTION}.num_steps", d["num_steps"].default),
            guidance_scale=options.number(f"{SECTION}.guidance_scale", d["guidance_scale"].default),
            cfg_scale=options.number(f"{SECTION}.cfg_scale", None),
            seed=options.integer(f"{SECTION}.seed", 0),
            dtype=options.string(f"{SECTION}.dtype", d["dtype"].default),
            device=options.string(f"{SECTION}.device", d["device"].default),
            output_dir=options.string(f"{SECTION}.output_dir", ""),
            save_latents=options.flag(f"{SECTION}.save_latents", False),
        )
