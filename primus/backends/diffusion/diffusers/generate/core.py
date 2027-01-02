###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Generation: prompt -> sampler -> VAE decode, on the backend's own model and sampler.

The transformer is a Primus model (``predict``), the sampler is :class:`FlowMatchSampler` (deterministic ODE by
default, so a seed reproduces an image), and everything else (tokenizers, text encoders, VAE, image processor,
scheduler config) comes from a stock diffusers pipeline loaded without its transformer. Two families are
supported through a small adapter each (:class:`FluxAdapter`, :class:`WanAdapter`); an adapter only needs a pipeline
object with ``encode_prompt``, ``vae``, a ``scheduler`` and a processor, which the CPU tests replace with fakes.

Caveats: Wan 2.1's released pipeline uses UniPC; the sampler here is Euler with the same ``flow_shift`` (see
``samplers/flow_match.py``), so a Wan image differs from the stock pipeline's. Flux uses the pipeline's dynamic-shift
schedule. Wan 2.2 A14B (two timestep experts) is refused.
"""

from __future__ import annotations

import dataclasses
import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.generate.config import SECTION, GenerateConfig
from primus.backends.diffusion.diffusers.samplers.config import (
    SECTION as SAMPLER_SECTION,
)
from primus.backends.diffusion.diffusers.samplers.config import SamplerConfig
from primus.backends.diffusion.diffusers.samplers.flow_match import FlowMatchSampler

Conditioning = Dict[str, Any]


@dataclass
class Prepared:
    """What an adapter returns for one prompt: the model conditioning, the negative branch (or ``None``) and the
    sampler that matches the family (schedule, shift)."""

    conditioning: Conditioning
    negative: Optional[Conditioning]
    sampler: FlowMatchSampler


def _sampler_config(family_defaults: Dict[str, Any]) -> SamplerConfig:
    """``primus_diffusion_sampler`` over the family's defaults: a key the user set wins, the others take the
    family's value (Flux: linspace sigmas; Wan: the flow shift)."""
    cfg = SamplerConfig.from_options()
    own = {k: v for k, v in family_defaults.items() if not options.explicit(f"{SAMPLER_SECTION}.{k}")}
    return dataclasses.replace(cfg, **own)


def _with_guidance(model, guidance: Optional[float]):
    """``predict`` for the sampler; an embedded-guidance model (Flux dev) gets its guidance tensor here."""
    if guidance is None or not getattr(getattr(model, "config", None), "guidance_embeds", False):
        return model.predict

    def predict(latents, timestep, conditioning):
        g = torch.full((latents.shape[0],), float(guidance), device=latents.device, dtype=latents.dtype)
        return model.predict(latents, timestep, conditioning, guidance=g)

    return predict


def _to_vae(vae, latents: torch.Tensor) -> torch.Tensor:
    """``latents`` on the device and in the dtype of the VAE's weights: validation sampling keeps its samples on the
    host, while the decode pipeline sits on the GPU."""
    weight = next(vae.parameters())
    return latents.to(device=weight.device, dtype=weight.dtype)


def decode_flux(model, pipe, latents: torch.Tensor, conditioning: Conditioning) -> List[Any]:
    """Packed Flux latents ``[B, N, C]`` (model space) -> PIL images through the pipeline's VAE."""
    vae = pipe.vae
    img = model.denormalize_latents(model.unpack_latents(latents, conditioning).float())
    with torch.no_grad():
        image = vae.decode(_to_vae(vae, img), return_dict=False)[0]
    return list(pipe.image_processor.postprocess(image, output_type="pil"))


def decode_wan(model, pipe, latents: torch.Tensor) -> List[Any]:
    """Wan latents ``[1, C, F, H, W]`` (model space) -> the frames of the video (PIL) through the pipeline's VAE."""
    vae = pipe.vae
    lat = model.denormalize_latents(latents.float())
    with torch.no_grad():
        video = vae.decode(_to_vae(vae, lat), return_dict=False)[0]
    return list(pipe.video_processor.postprocess_video(video, output_type="pil")[0])


def decode_latents(family: str, model, pipe, latents: torch.Tensor, conditioning: Conditioning) -> List[Any]:
    return (
        decode_flux(model, pipe, latents, conditioning)
        if family == "flux"
        else decode_wan(model, pipe, latents)
    )


class FluxAdapter:
    """Flux (packed ``[B, N, C]`` latents, T5 + CLIP conditioning, linspace sigmas with dynamic shift)."""

    video = False

    def __init__(self, model, pipe, cfg: GenerateConfig):
        self.model, self.pipe, self.cfg = model, pipe, cfg

    def _encode(self, prompt: str, device) -> Conditioning:
        embeds, pooled, text_ids = self.pipe.encode_prompt(
            prompt=prompt, prompt_2=None, device=device, num_images_per_prompt=1, max_sequence_length=512
        )
        h2, w2 = self.cfg.height // 16, self.cfg.width // 16
        from primus.backends.diffusion.diffusers.models.flux.model import flux_ids

        img_ids, txt_ids = flux_ids(h2, w2, embeds.shape[1], device)
        return {
            "encoder_hidden_states": embeds,
            "pooled_projections": pooled,
            "img_ids": img_ids.unsqueeze(0),
            "txt_ids": txt_ids.unsqueeze(0),
        }

    def prepare(self, prompt: str, device) -> Prepared:
        cfg = self.cfg
        cond = self._encode(prompt, device)
        use_cfg = cfg.cfg_scale is not None and cfg.cfg_scale > 1.0
        neg = self._encode(cfg.negative_prompt, device) if use_cfg else None
        sched = dict(self.pipe.scheduler.config)
        tokens = (cfg.height // 16) * (cfg.width // 16)
        mu = None
        if sched.get("use_dynamic_shifting"):
            base_seq, max_seq = sched.get("base_image_seq_len", 256), sched.get("max_image_seq_len", 4096)
            base_shift, max_shift = sched.get("base_shift", 0.5), sched.get("max_shift", 1.15)
            slope = (max_shift - base_shift) / (max_seq - base_seq)
            mu = tokens * slope + (base_shift - slope * base_seq)  # diffusers' calculate_shift
        sampler = FlowMatchSampler(
            _sampler_config({"sigma_schedule": "linspace", "guidance_scale": cfg.cfg_scale}), sched, mu
        )
        return Prepared(cond, neg, sampler)

    def noise(self, generator: torch.Generator, dtype) -> torch.Tensor:
        c = self.cfg
        channels = self.model.config.in_channels // 4
        raw = torch.randn(
            1, channels, 2 * (c.height // 16), 2 * (c.width // 16), generator=generator, dtype=torch.float32
        )
        return self.model.pack_latents(raw).to(dtype)

    def predict_fn(self):
        return _with_guidance(self.model, self.cfg.guidance_scale)

    def decode(self, latents: torch.Tensor, conditioning: Conditioning) -> List[Any]:
        return decode_flux(self.model, self.pipe, latents, conditioning)


class WanAdapter:
    """Wan 2.1-style video (``[B, C, F, H, W]`` latents, UMT5 conditioning, Euler on the ``flow_shift`` schedule)."""

    video = True

    def __init__(self, model, pipe, cfg: GenerateConfig):
        if model.sigma_window() is not None:
            raise ValueError(
                "this model is a timestep expert (Wan 2.2 A14B): generation needs both experts and the boundary "
                "switch, which this CLI does not implement"
            )
        self.model, self.pipe, self.cfg = model, pipe, cfg

    def prepare(self, prompt: str, device) -> Prepared:
        cfg = self.cfg
        use_cfg = cfg.cfg_scale is not None and cfg.cfg_scale > 1.0
        embeds, neg = self.pipe.encode_prompt(
            prompt=prompt,
            negative_prompt=cfg.negative_prompt,
            do_classifier_free_guidance=use_cfg,
            num_videos_per_prompt=1,
            max_sequence_length=512,
            device=device,
        )
        shift = float(dict(self.pipe.scheduler.config).get("flow_shift", 3.0))
        sampler = FlowMatchSampler(
            _sampler_config({"sigma_schedule": "scheduler", "shift": shift, "guidance_scale": cfg.cfg_scale})
        )
        return Prepared(
            {"encoder_hidden_states": embeds},
            {"encoder_hidden_states": neg} if use_cfg else None,
            sampler,
        )

    def noise(self, generator: torch.Generator, dtype) -> torch.Tensor:
        c = self.cfg
        ft = int(getattr(self.pipe, "vae_scale_factor_temporal", 4))
        fs = int(getattr(self.pipe, "vae_scale_factor_spatial", 8))
        if (c.frames - 1) % ft:
            raise ValueError(f"frames must be 1 + a multiple of {ft}, got {c.frames}")
        shape = (1, self.model.config.in_channels, (c.frames - 1) // ft + 1, c.height // fs, c.width // fs)
        return torch.randn(shape, generator=generator, dtype=torch.float32).to(dtype)

    def predict_fn(self):
        return self.model.predict

    def decode(self, latents: torch.Tensor, conditioning: Conditioning) -> List[Any]:
        return decode_wan(self.model, self.pipe, latents)


ADAPTERS = {"flux": FluxAdapter, "wan": WanAdapter}


@dataclass
class Generated:
    prompt: str
    latents: torch.Tensor
    images: List[Any]  # PIL images (one for an image model, the frames for a video model)


def generate(model, pipe, cfg: GenerateConfig) -> List[Generated]:
    """One output per prompt. Prompt ``i`` uses seed ``cfg.seed + i``; the sampler is deterministic (ODE) unless
    ``primus_diffusion_sampler.kind`` says otherwise, so the same seed gives the same latents."""
    adapter = ADAPTERS[cfg.model](model, pipe, cfg)
    device = torch.device(cfg.device)
    dtype = getattr(torch, cfg.dtype)
    out: List[Generated] = []
    for i, prompt in enumerate(cfg.prompts):
        prep = adapter.prepare(prompt, device)
        gen = torch.Generator().manual_seed(int(cfg.seed) + i)
        noise = adapter.noise(gen, dtype).to(device)
        res = prep.sampler.sample(
            adapter.predict_fn(),
            noise,
            prep.conditioning,
            num_steps=cfg.num_steps,
            negative_conditioning=prep.negative,
            guidance_scale=cfg.cfg_scale,
            generator=gen,
        )
        out.append(
            Generated(prompt, res.latents.detach().cpu(), adapter.decode(res.latents, prep.conditioning))
        )
    return out


def write_outputs(results: List[Generated], cfg: GenerateConfig) -> List[str]:
    """PNGs: ``sample_0000.png`` (image models) or ``sample_0000/frame_0000.png`` (video models), plus an mp4 when
    imageio is available and the latents (``.pt``) with ``save_latents``. Returns the written paths."""
    os.makedirs(cfg.output_dir, exist_ok=True)
    paths: List[str] = []
    for i, r in enumerate(results):
        stem = os.path.join(cfg.output_dir, f"sample_{i:04d}")
        if cfg.model == "wan":
            os.makedirs(stem, exist_ok=True)
            for j, frame in enumerate(r.images):
                p = os.path.join(stem, f"frame_{j:04d}.png")
                frame.save(p)
                paths.append(p)
            try:
                from diffusers.utils import export_to_video

                export_to_video(r.images, stem + ".mp4", fps=16)
                paths.append(stem + ".mp4")
            except Exception:  # no video writer in the image: the PNG frames are the output
                logging.getLogger(__name__).debug("no video written for %s", stem, exc_info=True)
        else:
            p = stem + ".png"
            r.images[0].save(p)
            paths.append(p)
        if cfg.save_latents:
            torch.save(r.latents, stem + "_latents.pt")
            paths.append(stem + "_latents.pt")
    return paths


LORA_FILE = (
    "pytorch_lora_weights.safetensors"  # the diffusers-format adapter the trainer export and ``final/`` write
)


def _lora_source(path: str) -> Tuple[str, str]:
    """``(directory, weight_name)`` of a LoRA-only checkpoint: a directory holding ``pytorch_lora_weights.safetensors``,
    or the path of a ``.safetensors`` file."""
    if os.path.isfile(path):
        return os.path.dirname(path) or ".", os.path.basename(path)
    if not os.path.isfile(os.path.join(path, LORA_FILE)):
        raise FileNotFoundError(
            f"lora_path {path!r} has no {LORA_FILE} (the diffusers-format LoRA-only checkpoint the trainer "
            "writes; a PEFT save_pretrained directory is not read)"
        )
    return path, LORA_FILE


def load_model(cfg: GenerateConfig):
    """The Primus model class of ``cfg.model`` loaded from ``model_path`` (diffusers format), with the LoRA adapter
    applied when ``lora_path`` is set, cast to ``cfg.dtype`` and moved to ``cfg.device`` in eval mode."""
    from primus.backends.diffusion.diffusers import models, registry

    models.load_all()
    cls = registry.get_by_name(cfg.model).primus_cls
    conf: Dict[str, Any] = {"load_from_pretrained_path": cfg.model_path}
    if cfg.subfolder:
        conf["subfolder"] = cfg.subfolder
    model = cls.load(conf, torch_dtype=getattr(torch, cfg.dtype))
    if cfg.lora_path:
        if not cls.capabilities.lora:
            raise ValueError(f"{cfg.model} does not declare LoRA support")
        directory, weight_name = _lora_source(cfg.lora_path)
        model.load_lora_adapter(directory, weight_name=weight_name, prefix="transformer")
    return model.to(cfg.device).eval()


def load_pipeline(cfg: GenerateConfig):
    """The stock pipeline without its transformer: tokenizers, text encoders, VAE, scheduler."""
    return load_stock_pipeline(cfg.model, cfg.pipeline_path, cfg.dtype, cfg.device)


def load_stock_pipeline(family: str, path: str, dtype: str, device: str, vae_only: bool = False):
    """``FluxPipeline`` / ``WanPipeline`` from ``path`` without the transformer; ``vae_only`` also drops the text
    encoders (a decode-only user such as validation sampling). The text encoders are loaded with
    :func:`load_pretrained_strict`: stock ``from_pretrained`` initialises a key that the checkpoint lacks at random
    (and only logs it), so the prompts would be encoded by weights other than the ones that were asked for."""
    from transformers import CLIPTextModel, T5EncoderModel, UMT5EncoderModel

    if family == "flux":
        from diffusers import FluxPipeline as Pipe

        encoders = {"text_encoder": CLIPTextModel, "text_encoder_2": T5EncoderModel}
    else:
        from diffusers import WanPipeline as Pipe

        encoders = {"text_encoder": UMT5EncoderModel}
    torch_dtype = getattr(torch, dtype)
    loaded = {
        name: None if vae_only else _load_text_encoder(cls, path, name, torch_dtype)
        for name, cls in encoders.items()
    }
    pipe = Pipe.from_pretrained(path, transformer=None, torch_dtype=torch_dtype, **loaded)
    _refuse_meta_tensors(pipe, path)
    return pipe.to(device)


def _load_text_encoder(model_cls: Any, path: str, name: str, torch_dtype: torch.dtype) -> Any:
    """One text encoder of the stock pipeline through :func:`load_pretrained_strict`, with the remedy of this caller: the
    strict loader's own message sends the user to the transformer checkpoint (``model_path``), and a text encoder comes
    from ``pipeline_path``. The refusal and its key list are kept."""
    from primus.backends.diffusion.diffusers.models._loading import (
        load_pretrained_strict,
    )

    try:
        return load_pretrained_strict(model_cls, path, subfolder=name, torch_dtype=torch_dtype)
    except ValueError as err:
        detail = str(err).split(" The model would run with", 1)[0]  # the strict loader's remedy follows this
        raise ValueError(
            f"{detail} The {name} of the stock pipeline would run with uninitialised or dropped weights. Check "
            f"{SECTION}.pipeline_path (the stock pipeline directory; model_path is the transformer): its {name!r} "
            f"subfolder must hold a complete {model_cls.__name__} checkpoint, every shard file named in its index included."
        ) from err


#: how many tensor names the error of :func:`_refuse_meta_tensors` lists before it says "and N more"
_SHOWN_META = 8


def _refuse_meta_tensors(pipe: Any, path: str) -> None:
    """Refuse a pipeline component with a tensor left on the meta device, naming the component and the tensors.

    Diffusers takes the key lists of a sharded checkpoint from its index, so a tensor that the index lists and its shard
    lacks shows in no list: the parameter stays on the meta device and the move to the device fails with "Cannot copy
    out of meta tensor", which names nothing. (``load_pretrained_strict`` does the same for the transformer.)
    """
    left = sorted(
        f"{name}.{key}"
        for name, component in pipe.components.items()
        if isinstance(component, torch.nn.Module)
        for key, tensor in component.state_dict().items()
        if tensor.is_meta
    )
    if left:
        more = f", and {len(left) - _SHOWN_META} more" if len(left) > _SHOWN_META else ""
        raise ValueError(
            f"the pipeline at {path} has {len(left)} tensor(s) left on the meta device after loading, which no "
            f"checkpoint file supplied (a sharded checkpoint whose index lists a tensor that its shard lacks): "
            + ", ".join(repr(k) for k in left[:_SHOWN_META])
            + more
            + ". Check that every shard file named in the index is complete."
        )
