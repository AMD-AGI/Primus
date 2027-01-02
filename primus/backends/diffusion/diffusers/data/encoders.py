###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""In-tree real-encoder routes of the ``online`` data sources: Wan 2.1 (``AutoencoderKLWan`` + UMT5) and FLUX.1
(``AutoencoderKL`` + T5-XXL + CLIP-L), selected by ``primus_diffusion_data.online`` (no environment variable)::

    data: {source: online}                       # wan;  flux: source: flux_online
    primus_diffusion_data:
      normalize_latents: true                    # wan: required (the VAE returns the raw posterior), checked
      online:
        route: wan                               # wan | flux
        sample: false                            # wan: false (default) = posterior mean, as AutoModel; true = a seeded
                                                 # posterior sample
        model: /models/Wan2.1-T2V-14B-Diffusers  # local pipeline dir (not a Hub id on multi-rank runs); components
                                                 # are read from its subfolders
        clips_dir: /data/clips                   # reader: media files + captions jsonl ({"file": ..., "caption": ...})
        captions: /data/clips/captions.jsonl

AutoModel alignment. AutoModel has no online route: its ``tools/diffusion/processors`` encode offline into a cache. These
routes call the same models in the same way for the text and VAE forward, but an online batch is **not** a cache entry
of that tool; the differences are deliberate and listed here.

Same as AutoModel:

* the components are loaded from the pipeline's subfolders (``vae``, ``text_encoder``, ``tokenizer`` and for FLUX
  ``text_encoder_2``, ``tokenizer_2``), a local directory or a Hub id (see the multi-rank note below);
* Wan text: UMT5 in bfloat16 (float32 on CPU), the prompt cleaned as the Wan pipeline does (ftfy when installed, HTML
  unescape, whitespace), tokenized to 226 tokens with the attention mask, trimmed to the prompt length and zero-padded
  back; Wan VAE float16 on CUDA (float32 on CPU) encoding the posterior **mean** (``online.sample: false``, the default;
  AutoModel's ``encode_video(deterministic=True)``); ``primus_diffusion_data.normalize_latents: true`` (required,
  checked) applies the Wan 2.1 channel mean / std;
* FLUX: both encoders bfloat16, tokenizers with ``padding="max_length"``, ``truncation`` and the tokenizer's
  ``model_max_length``, the T5 last hidden state and the CLIP pooled output.

Differences from AutoModel (not options, except the first; change the others by passing ``reader`` / ``vae`` /
``text_encoder`` callables):

* Wan VAE with ``online.sample: true``: a posterior *sample* from a seeded generator (see ``online.py``) instead of the
  posterior *mean* AutoModel caches by default (``encode_video(deterministic=True)``). Each latent then differs from the
  AutoModel one by the posterior noise ``exp(0.5 * logvar) * eps`` (before the channel normalization, ``eps`` fixed per
  seed and sample indices), so a run with it is not the same data as a run on an AutoModel cache of the same clips. The
  default, ``sample: false``, is the mean, as AutoModel. The Wan VAE posterior std is small (median about 1e-4 on the
  test clip), below the float16 resolution of the latents, so the sample is drawn in float32. The key is for the
  ``wan`` route only: the ``flux`` route hands the posterior ``mean`` / ``logvar`` to the objective, which samples
  each step, and refuses ``sample: true``;
* Wan VAE tiling and slicing: AutoModel's Wan processor calls ``vae.enable_slicing()`` and ``vae.enable_tiling()``;
  this route does not. ``AutoencoderKLWan`` tiles an input larger than 256 pixels in height or width (checked on
  diffusers 0.44.0.dev0), so AutoModel's 480x832 cache entries are tiled encodes with blended seams and this route's
  are not;
* Wan frames: the first ``frames`` consecutive frames of a clip (a shorter clip repeats its last frame); AutoModel takes
  ``num_frames`` frames spread evenly over the whole clip (``np.linspace``);
* resizing: ``torch`` bilinear with antialiasing, scale to cover and centre crop; AutoModel resizes with cv2
  ``INTER_LINEAR``;
* FLUX VAE: the posterior ``mean`` / ``logvar`` (the MLPerf Flux contract, the objective samples each step) where
  AutoModel caches one scaled sample; the CLIP penultimate hidden state AutoModel also caches is not computed (Flux.1
  does not read it).

Dtypes and host memory. ``vae_dtype`` and ``text_dtype`` apply on CUDA only: a role that runs off CUDA (the VAE on a
CPU, and the text encoders with ``primus_diffusion_data.text_encoder_device: cpu``) is always float32 and an explicit
dtype is ignored without a message. A UMT5-XXL encoder on the host therefore takes four bytes per parameter on every
rank, twice what it takes in bfloat16 on the GPU, and each rank on the node holds its own copy.

Defaults to know. FLUX ``t5_max_length`` defaults to the T5 tokenizer's ``model_max_length`` (512 for FLUX.1), as
AutoModel; the MLPerf Flux data (``flux_precomputed``) use 256, so set ``t5_max_length: 256`` to match it. Wan
``text_max_length`` defaults to 226 (AutoModel), the harness-style 512 is not the default.

Multi-rank runs. Every rank loads its own copy of the components. Give ``model`` as a local directory: with a Hub id all
ranks call ``from_pretrained`` at the same time and race on the Hub cache (download once, or point at the snapshot).

Options: each route has its own list (``ROUTE_ONLY``); an option of the other route is refused, not ignored, and a
misspelt name is refused as before.

Reader: the captions file holds one ``{"file", "caption"}`` per line and the caption must be a string (a ``null`` would
reach the text encoder as the prompt "None"); a line that is not is refused with its number and file. Captions are matched
to files by base name, so two lines with the same base name are refused (the second would replace the first); files
without a caption and captions without a file are not used, and the reader logs both counts. The reader's resume
fingerprint hashes the name and the caption of every file used (not the pixels), so a state saved on other files or other
captions is refused. A file replaced under the same name by one with other pixels is not detected: the resume
continues on the new pixels. Keep the files of a run as they are, or give a replaced file a new name.

Each route logs one INFO line when its encoders are loaded and :class:`~.online.OnlineEncodingSource` one on the first
encode call. The in-tree Wan route does not change the options of the generic source: ``reader`` / ``vae`` /
``text_encoder`` callables, when given, still replace the role.
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
import threading
from dataclasses import dataclass, fields
from typing import Any, List, Mapping, Optional, Tuple

import torch

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.data.config import SECTION, DataConfig
from primus.backends.diffusion.diffusers.data.online import announce, load_callable

KEY = SECTION + ".online"
ROUTES = ("wan", "flux")
VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".webm")
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp")
#: The options only one route reads; every other option is shared. The reader and the text and VAE classes of the other
#: route never look at them, so an option listed here for the other route is refused instead of ignored.
ROUTE_ONLY = {
    "wan": ("sample", "text_max_length", "frames", "height", "width"),
    "flux": ("t5_max_length", "clip_max_length", "text_encoder_2_path", "tokenizer_2_path", "size"),
}
_DTYPES = {
    "bfloat16": torch.bfloat16, "bf16": torch.bfloat16, "float16": torch.float16, "fp16": torch.float16,
    "float32": torch.float32, "fp32": torch.float32,
}  # fmt: skip


@dataclass(frozen=True)
class OnlineEncoderConfig:
    route: str  # wan | flux
    sample: bool = (
        False  # wan: encode a seeded posterior sample (True) instead of the posterior mean, as AutoModel
    )
    model: Optional[str] = None  # pipeline dir or Hub id: components come from its subfolders
    vae_path: Optional[str] = None  # a component directory instead of <model>/<subfolder>
    text_encoder_path: Optional[str] = None
    tokenizer_path: Optional[str] = None
    text_encoder_2_path: Optional[str] = None  # flux: T5 (the pipeline's text_encoder_2 / tokenizer_2)
    tokenizer_2_path: Optional[str] = None
    vae_dtype: Optional[str] = (
        None  # default: wan float16, flux bfloat16 (float32 on CPU), as the AutoModel processors
    )
    text_dtype: Optional[str] = None  # default bfloat16 (float32 on CPU)
    text_max_length: int = 226  # wan: AutoModel's MAX_SEQUENCE_LENGTH
    t5_max_length: Optional[int] = None  # flux: default the T5 tokenizer's model_max_length
    clip_max_length: Optional[int] = None  # flux: default the CLIP tokenizer's model_max_length
    clips_dir: Optional[str] = None  # reader
    captions: Optional[str] = (
        None  # reader: jsonl, one {"file": <name in clips_dir>, "caption": <str>} per line
    )
    n_clips: int = 0  # reader: use the first N media files (sorted by name), 0 = all
    frames: int = 81  # wan reader
    height: int = 480  # wan reader
    width: int = 832  # wan reader
    size: int = 256  # flux reader: square side

    @classmethod
    def from_mapping(cls, raw: Optional[Mapping[str, Any]]) -> Optional["OnlineEncoderConfig"]:
        if raw is None:
            return None
        if not isinstance(raw, Mapping):
            raise ValueError(f"{KEY} must be a mapping, got {raw!r}")
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ValueError(f"unknown {KEY} option(s): {', '.join(unknown)}; known: {sorted(known)}")
        if raw.get("route") not in ROUTES:
            raise ValueError(f"{KEY}.route must be one of {ROUTES}, got {raw.get('route')!r}")
        other_route = "flux" if raw["route"] == "wan" else "wan"
        wrong = sorted(set(raw) & set(ROUTE_ONLY[other_route]))
        if wrong:
            raise ValueError(
                f"{KEY} option(s) {', '.join(wrong)} are for route: {other_route}; route: {raw['route']} does not read "
                f"them (it reads: {', '.join(sorted(known - set(ROUTE_ONLY[other_route])))})"
            )
        for k in ("vae_dtype", "text_dtype"):
            if raw.get(k) is not None and raw[k] not in _DTYPES:
                raise ValueError(f"{KEY}.{k} must be one of {sorted(_DTYPES)}, got {raw[k]!r}")
        out = {k: v for k, v in raw.items() if v is not None}
        if "sample" in out and not isinstance(out["sample"], bool):
            raise ValueError(f"{KEY}.sample must be true or false, got {out['sample']!r}")
        for k in (
            "text_max_length",
            "t5_max_length",
            "clip_max_length",
            "n_clips",
            "frames",
            "height",
            "width",
            "size",
        ):
            low = 0 if k == "n_clips" else 1  # n_clips 0 = all
            if k in out and (isinstance(out[k], bool) or not isinstance(out[k], int) or out[k] < low):
                raise ValueError(f"{KEY}.{k} must be an integer >= {low}, got {out[k]!r}")
        for k in ("height", "width", "size"):
            if k in out and out[k] % 16 != 0:  # a remainder would fail far from the key
                raise ValueError(
                    f"{KEY}.{k} must be a multiple of 16 (VAE stride 8 x patch size 2), got {out[k]}"
                )
        cfg = cls(**out)
        if cfg.route == "wan" and cfg.frames % 4 != 1:
            raise ValueError(
                f"{KEY}.frames must be 4k + 1 for the Wan VAE (temporal stride 4), got {cfg.frames}"
            )
        return cfg

    @classmethod
    def from_options(cls) -> Optional["OnlineEncoderConfig"]:
        return cls.from_mapping(options.get(KEY))

    def component(self, role: str, subfolder: str) -> Tuple[str, dict]:
        """``(name_or_dir, from_pretrained kwargs)`` of one component: the explicit ``<role>_path`` or ``model`` + subfolder."""
        path = getattr(self, role + "_path")
        if path:
            return path, {}
        if not self.model:
            raise ValueError(f"{KEY} needs model (a pipeline dir or Hub id) or {role}_path")
        return self.model, {"subfolder": subfolder}

    def where(self, role: str, subfolder: str) -> str:
        name, kw = self.component(role, subfolder)
        return name + ("/" + kw["subfolder"] if kw else "")


# ------------------------------------------------------------------------------------------------------ helpers
#: how many key names the refusal of a mismatched checkpoint lists per kind
_SHOWN_KEYS = 8


def _on_cuda(device: Optional[str]) -> bool:
    return device is not None and torch.device(device).type == "cuda"


def _dtype(name: Optional[str], default: torch.dtype, device: Optional[str]) -> torch.dtype:
    if not _on_cuda(device):
        return torch.float32  # as the AutoModel processors: half precision only on the GPU
    return _DTYPES[name] if name else default


def _load_strict(model_cls: Any, cfg: "OnlineEncoderConfig", role: str, subfolder: str, **kwargs: Any) -> Any:
    """``model_cls.from_pretrained`` on one component of the pipeline, refused when the checkpoint and the model do not
    have the same keys. Stock ``from_pretrained`` only warns: a key the checkpoint lacks leaves that weight at its
    random initialisation, and a key the model lacks is dropped, so every sample would be encoded by weights other than
    the ones that were asked for. The stock Wan 2.2 and FLUX.1 VAEs and text encoders load with neither.

    Two more cases are refused, as ``load_pretrained_strict`` does for the transformer: a key whose shape differs that
    diffusers kept at the model's initial value (``mismatched_keys``, when a caller passes ``ignore_mismatched_sizes``),
    and a tensor left on the meta device. A sharded checkpoint is checked by diffusers against its index, not its
    shards, so a tensor that the index lists and its shard lacks shows in no key list and stays on the meta device.
    """
    name, kw = cfg.component(role, subfolder)
    model, info = model_cls.from_pretrained(name, output_loading_info=True, **kw, **kwargs)
    missing = sorted(info.get("missing_keys") or ())
    unexpected = sorted(info.get("unexpected_keys") or ())
    mismatched = sorted(
        str(e[0] if isinstance(e, (tuple, list)) else e) for e in info.get("mismatched_keys") or ()
    )
    on_meta = [] if (missing or unexpected or mismatched) else _meta_tensors(model)
    if missing or unexpected or mismatched or on_meta:
        parts = []
        for keys, what in (
            (mismatched, "whose shape differs, which the model keeps at its initial value"),
            (missing, "the model has and the checkpoint lacks"),
            (unexpected, "the checkpoint has and the model lacks"),
            (on_meta, "left on the meta device, which no checkpoint file supplied (a sharded checkpoint whose "
                      "index lists a tensor that its shard lacks)"),
        ):  # fmt: skip
            if keys:
                more = f", and {len(keys) - _SHOWN_KEYS} more" if len(keys) > _SHOWN_KEYS else ""
                parts.append(
                    f"{len(keys)} key(s) {what}: " + ", ".join(repr(k) for k in keys[:_SHOWN_KEYS]) + more
                )
        raise ValueError(
            f"{KEY}: the {role} checkpoint at {cfg.where(role, subfolder)} does not match {model_cls.__name__}: "
            + "; ".join(parts)
            + f". The encoder would run with uninitialised or dropped weights. Check {KEY}.model or {KEY}.{role}_path."
        )  # fmt: skip
    return model


def _meta_tensors(model: torch.nn.Module) -> List[str]:
    return sorted(name for name, tensor in model.state_dict().items() if tensor.is_meta)


def _frozen(module: torch.nn.Module, device: Optional[str]) -> torch.nn.Module:
    module = module.eval().requires_grad_(False)
    return module.to(device) if device else module


def _params(module: torch.nn.Module) -> str:
    return f"{sum(p.numel() for p in module.parameters()) / 1e9:.2f}B params"


def _loaded(
    role: str, module: torch.nn.Module, source: str, dtype: torch.dtype, device: Optional[str]
) -> None:
    announce(
        f"[Primus:Diffusion] online encoder loaded: {role} {type(module).__name__} from {source}, "
        f"dtype={dtype}, device={device or 'default'}, {_params(module)}"
    )


def _logged_once(obj: Any, what: str) -> None:
    if not getattr(obj, "_first_call_done", False):
        obj._first_call_done = True
        announce(f"[Primus:Diffusion] online encoder first call: {what}")


def _basic_clean(text: str) -> str:
    try:
        import ftfy

        text = ftfy.fix_text(text)
    except ImportError:
        pass
    return html.unescape(html.unescape(text)).strip()


def prompt_clean(text: str) -> str:
    """The Wan pipeline's prompt cleaning (whitespace collapsed after ``ftfy`` and HTML unescape)."""
    return re.sub(r"\s+", " ", _basic_clean(text)).strip()


# ------------------------------------------------------------------------------------------------------ reader
def _some(names: list) -> str:
    """`` (a, b, c, ...)`` for the first few names of a non-empty list, else nothing."""
    return f" ({', '.join(names[:3])}{', ...' if len(names) > 3 else ''})" if names else ""


class MediaReader:
    """Raw samples from a directory of clips / images and a captions jsonl; ``read(i)`` -> ``{"pixels": [3, T, H, W] in
    [-1, 1], "prompt", "video_path"}``. Scale to cover and centre crop to ``(height, width)``; a clip shorter than
    ``frames`` repeats its last frame; ``frames: 1`` takes the first frame (the FLUX image)."""

    def __init__(self, directory: str, captions: str, frames: int, height: int, width: int, n_clips: int = 0):
        caps, line_of = {}, {}
        with open(captions) as f:
            for number, line in enumerate(f, 1):
                if line.strip():
                    r = json.loads(line)
                    file, caption = r.get("file"), r.get("caption")
                    if not isinstance(file, str):
                        raise ValueError(f"{captions} line {number}: file must be a string, got {file!r}")
                    if not isinstance(caption, str):
                        raise ValueError(
                            f"{captions} line {number} ({file}): the caption must be a string, got "
                            f"{type(caption).__name__} ({caption!r})"
                        )
                    base = os.path.basename(file)
                    if base in caps:
                        raise ValueError(
                            f"{captions} line {number} ({file}) and line {line_of[base]} have the same base name "
                            f"{base!r}: captions are matched to files by base name, so one would replace the other"
                        )
                    caps[base], line_of[base] = caption, number
        ext = VIDEO_EXT + IMAGE_EXT
        media = sorted(n for n in os.listdir(directory) if n.lower().endswith(ext))
        names = [n for n in media if n in caps]
        no_caption, no_file = [n for n in media if n not in caps], sorted(set(caps) - set(media))
        if no_caption or no_file:
            announce(
                f"[Primus:Diffusion] online reader: {len(media)} media files and {len(caps)} captions, {len(names)} "
                f"matched by base name; {len(no_caption)} files without a caption{_some(no_caption)} and "
                f"{len(no_file)} captions without a file{_some(no_file)} are not used"
            )
        if n_clips:
            names = names[:n_clips]
        if not names:
            raise FileNotFoundError(f"no media file with a caption under {directory} (captions: {captions})")
        self.dir, self.names, self.caps = directory, names, caps
        self.frames, self.h, self.w = int(frames), int(height), int(width)
        self.shapes = [(self.h, self.w, self.frames)] * len(names)
        digest = hashlib.sha256()
        # every name and caption of the used files: a resume must see the same data. Not the pixels: reading and
        # decoding every file at setup is what this source avoids, so a replaced file of the same name is not seen.
        for name in names:
            digest.update(f"{name}\0{caps[name]}\0".encode())
        self.fingerprint = f"media:{len(names)}:{names[0]}:{names[-1]}:{digest.hexdigest()[:32]}:{self.h}x{self.w}x{self.frames}"

    def _load(self, i: int) -> torch.Tensor:
        """[T, H, W, 3] uint8."""
        path = os.path.join(self.dir, self.names[i])
        if path.lower().endswith(IMAGE_EXT):
            import numpy as np
            from PIL import Image

            return (
                torch.from_numpy(np.array(Image.open(path).convert("RGB")))
                .unsqueeze(0)
                .expand(self.frames, -1, -1, -1)
            )
        import decord

        vr = decord.VideoReader(path, num_threads=1)
        idx = [min(k, len(vr) - 1) for k in range(self.frames)]
        return torch.from_numpy(vr.get_batch(idx).asnumpy())

    def _fit(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(3, 0, 1, 2).float() / 127.5 - 1.0  # [3, T, H, W]
        _, _, h, w = x.shape
        s = max(self.h / h, self.w / w)
        nh, nw = max(self.h, round(h * s)), max(self.w, round(w * s))
        y = torch.nn.functional.interpolate(
            x.permute(1, 0, 2, 3), size=(nh, nw), mode="bilinear", align_corners=False, antialias=True
        ).permute(1, 0, 2, 3)
        top, left = (nh - self.h) // 2, (nw - self.w) // 2
        return y[:, :, top : top + self.h, left : left + self.w].contiguous()

    def read(self, i: int) -> Mapping[str, Any]:
        return {
            "pixels": self._fit(self._load(i)),
            "prompt": self.caps[self.names[i]],
            "video_path": self.names[i],
        }


def media_reader(cfg: OnlineEncoderConfig) -> MediaReader:
    if not cfg.clips_dir or not cfg.captions:
        raise ValueError(f"{KEY} needs clips_dir and captions (or a primus_diffusion_data.reader callable)")
    if cfg.route == "flux":
        return MediaReader(cfg.clips_dir, cfg.captions, 1, cfg.size, cfg.size, cfg.n_clips)
    return MediaReader(cfg.clips_dir, cfg.captions, cfg.frames, cfg.height, cfg.width, cfg.n_clips)


# ------------------------------------------------------------------------------------------------------ Wan
def _posterior_sample(dist: Any, generator: Optional[torch.Generator]) -> torch.Tensor:
    """``mean + std * eps`` in float32, with ``eps`` drawn as ``DiagonalGaussianDistribution.sample`` draws it (same
    generator and device handling) but in float32. The Wan VAE's posterior std is far below the float16 resolution of
    its latents (about 1e-4 against a spacing of about 1e-3), so a draw computed in the VAE dtype rounds the noise away
    and returns the mean; the sample must be formed after the cast. The std is ``exp(0.5 * logvar)`` in float32 too
    (``dist.std`` is float16, subnormal below 6e-5, where its step is percent-level of the value); ``logvar`` is
    already clamped by diffusers."""
    from diffusers.utils.torch_utils import randn_tensor

    mean = dist.mean.float()
    eps = randn_tensor(mean.shape, generator=generator, device=mean.device, dtype=torch.float32)
    return mean + torch.exp(0.5 * dist.logvar.float()) * eps


class WanVae:
    """``encode(pixels [B,3,T,H,W], generator=None)`` -> raw posterior ``[B,16,T',H/8,W/8]`` float32: the posterior mean
    (``online.sample: false``, the default, as AutoModel's ``encode_video(deterministic=True)``; ``generator`` is then
    unused) or a sample drawn with ``generator`` in float32 (``online.sample: true``). The data option
    ``normalize_latents: true`` applies the Wan 2.1 mean / std, as AutoModel's ``encode_video``.
    """

    def __init__(self, cfg: OnlineEncoderConfig, device: Optional[str]):
        from diffusers import AutoencoderKLWan

        self.sample = cfg.sample
        self.dtype = _dtype(cfg.vae_dtype, torch.float16, device)
        self.vae = _frozen(_load_strict(AutoencoderKLWan, cfg, "vae", "vae", torch_dtype=self.dtype), device)
        _loaded("vae", self.vae, cfg.where("vae", "vae"), self.dtype, device)

    def describe(self) -> str:
        return (
            f"{type(self.vae).__name__}(dtype={self.dtype}, device={self.vae.device}, "
            f"posterior={'sample' if self.sample else 'mean'})"
        )

    @torch.no_grad()
    def encode(self, pixels: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        dist = self.vae.encode(pixels.to(device=self.vae.device, dtype=self.vae.dtype)).latent_dist
        out = _posterior_sample(dist, generator) if self.sample else dist.mode().float()
        _logged_once(
            self,
            f"WanVae pixels={tuple(pixels.shape)} -> latents={tuple(out.shape)} {out.dtype}, "
            f"posterior {'sample' if self.sample else 'mean'}",
        )
        return out


class WanText:
    """``encode(list[str])`` -> ``(embeds [B, L, 4096], mask [B, L] bool)``: UMT5 last hidden state of the cleaned prompt,
    each row trimmed to its prompt length and zero-padded back to ``L`` (``text_max_length``), as the Wan pipeline and
    AutoModel's ``encode_text``; the mask is the tokenizer attention mask."""

    def __init__(self, cfg: OnlineEncoderConfig, device: Optional[str]):
        from transformers import AutoTokenizer, UMT5EncoderModel

        self.dtype = _dtype(cfg.text_dtype, torch.bfloat16, device)  # UMT5 overflows in float16
        self.max_len = cfg.text_max_length
        # a fast tokenizer raises "Already borrowed" when two threads use it at once
        self._lock = threading.Lock()
        tname, tkw = cfg.component("tokenizer", "tokenizer")
        self.tok = AutoTokenizer.from_pretrained(tname, **tkw)
        enc = _load_strict(UMT5EncoderModel, cfg, "text_encoder", "text_encoder", torch_dtype=self.dtype)
        shared = getattr(enc, "shared", None)
        embed = getattr(getattr(enc, "encoder", None), "embed_tokens", None)
        if shared is not None and embed is not None and embed.weight.data_ptr() != shared.weight.data_ptr():
            embed.weight = (
                shared.weight
            )  # transformers >= 5 no longer ties them: the embeddings would be all zero
        self.enc = _frozen(enc, device)
        _loaded("text_encoder", self.enc, cfg.where("text_encoder", "text_encoder"), self.dtype, device)

    def describe(self) -> str:
        return f"{type(self.enc).__name__}(dtype={self.dtype}, device={self.enc.device}, max_length={self.max_len})"

    @torch.no_grad()
    def encode(self, prompts) -> Tuple[torch.Tensor, torch.Tensor]:
        with self._lock:
            t = self.tok(
                [prompt_clean(p) for p in prompts], padding="max_length", max_length=self.max_len, truncation=True,
                add_special_tokens=True, return_attention_mask=True, return_tensors="pt",
            )  # fmt: skip
            ids, mask = t.input_ids.to(self.enc.device), t.attention_mask.to(self.enc.device)
            h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        h = h * mask.unsqueeze(-1).to(h.dtype)  # == trim to the prompt length and zero-pad back
        _logged_once(
            self,
            f"WanText prompts={len(prompts)} ids={tuple(ids.shape)} -> embeds={tuple(h.shape)} {h.dtype}",
        )
        return h, mask.bool()


# ------------------------------------------------------------------------------------------------------ Flux
class FluxVae:
    """``posterior(pixels [B,3,H,W])`` -> ``(mean, logvar)`` ``[B,16,H/8,W/8]``: the raw posterior parameters, as the
    MLPerf ``mean`` / ``logvar`` columns. ``encode`` (the generic call) returns the mean."""

    def __init__(self, cfg: OnlineEncoderConfig, device: Optional[str]):
        from diffusers import AutoencoderKL

        self.dtype = _dtype(cfg.vae_dtype, torch.bfloat16, device)
        self.vae = _frozen(_load_strict(AutoencoderKL, cfg, "vae", "vae", torch_dtype=self.dtype), device)
        _loaded("vae", self.vae, cfg.where("vae", "vae"), self.dtype, device)

    def describe(self) -> str:
        return f"{type(self.vae).__name__}(dtype={self.dtype}, device={self.vae.device})"

    @torch.no_grad()
    def posterior(self, pixels: torch.Tensor):
        d = self.vae.encode(pixels.to(device=self.vae.device, dtype=self.vae.dtype)).latent_dist
        _logged_once(
            self, f"FluxVae pixels={tuple(pixels.shape)} -> mean={tuple(d.mean.shape)} {d.mean.dtype}, logvar"
        )
        return d.mean, d.logvar

    @torch.no_grad()
    def encode(self, pixels: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        return self.posterior(pixels)[0]


class FluxText:
    """``encode_flux(list[str])`` -> ``(t5 [B, L, 4096], clip pooled [B, 768])``. ``encode`` is the generic
    ``(embeds, mask)`` call (an all-true mask: Flux attends to every T5 row)."""

    def __init__(self, cfg: OnlineEncoderConfig, device: Optional[str]):
        from transformers import AutoTokenizer, CLIPTextModel, T5EncoderModel

        self.dtype = _dtype(cfg.text_dtype, torch.bfloat16, device)
        self._lock = threading.Lock()
        ck, ckw = cfg.component("tokenizer", "tokenizer")
        tk, tkw = cfg.component("tokenizer_2", "tokenizer_2")
        self.clip_tok, self.t5_tok = AutoTokenizer.from_pretrained(ck, **ckw), AutoTokenizer.from_pretrained(
            tk, **tkw
        )
        self.clip_len = cfg.clip_max_length or self.clip_tok.model_max_length
        self.t5_len = cfg.t5_max_length or self.t5_tok.model_max_length
        self.clip = _frozen(
            _load_strict(CLIPTextModel, cfg, "text_encoder", "text_encoder", torch_dtype=self.dtype), device
        )
        self.t5 = _frozen(
            _load_strict(T5EncoderModel, cfg, "text_encoder_2", "text_encoder_2", torch_dtype=self.dtype),
            device,
        )
        _loaded(
            "text_encoder (CLIP-L)", self.clip, cfg.where("text_encoder", "text_encoder"), self.dtype, device
        )
        _loaded(
            "text_encoder_2 (T5)", self.t5, cfg.where("text_encoder_2", "text_encoder_2"), self.dtype, device
        )

    def describe(self) -> str:
        return (
            f"{type(self.t5).__name__}+{type(self.clip).__name__}(dtype={self.dtype}, device={self.t5.device}, "
            f"t5_len={self.t5_len}, clip_len={self.clip_len})"
        )

    @torch.no_grad()
    def encode_flux(self, prompts) -> Tuple[torch.Tensor, torch.Tensor]:
        prompts = list(prompts)
        with self._lock:
            a = self.t5_tok(
                prompts, padding="max_length", max_length=self.t5_len, truncation=True, return_tensors="pt"
            )
            b = self.clip_tok(
                prompts, padding="max_length", max_length=self.clip_len, truncation=True, return_tensors="pt"
            )
            t5 = self.t5(a.input_ids.to(self.t5.device), output_hidden_states=False).last_hidden_state
            pooled = self.clip(b.input_ids.to(self.clip.device)).pooler_output
        _logged_once(
            self,
            f"FluxText prompts={len(prompts)} t5={tuple(t5.shape)} {t5.dtype}, pooled={tuple(pooled.shape)} {pooled.dtype}",
        )
        return t5, pooled

    def encode(self, prompts) -> Tuple[torch.Tensor, torch.Tensor]:
        t5, _ = self.encode_flux(prompts)
        return t5, torch.ones(t5.shape[:2], dtype=torch.bool, device=t5.device)


_ROLES = {
    "wan": {"reader": media_reader, "vae": WanVae, "text_encoder": WanText},
    "flux": {"reader": media_reader, "vae": FluxVae, "text_encoder": FluxText},
}


#: the in-tree route each online data source reads
SOURCE_ROUTES = {"online": "wan", "flux_online": "flux"}


def _check_options(cfg: DataConfig, route: Optional[str]) -> Tuple[Optional[OnlineEncoderConfig], bool]:
    """``(the parsed online section or None, whether an in-tree route serves some role)``; the checks that need no model
    and no file: a bad section, a route the source cannot use, a Wan route without latent normalization, and a
    ``prompt_dropout`` that the source would ignore."""
    if route == SOURCE_ROUTES["online"] and (options.number(f"{SECTION}.prompt_dropout", 0.0) or 0.0) != 0:
        raise ValueError(
            f"{SECTION}.prompt_dropout is read by the flux_online source only, and the online source would ignore it "
            f"(no sample would be dropped): use data.source: flux_online with {KEY}.route: flux, or remove it"
        )
    enc = OnlineEncoderConfig.from_options()
    in_tree = enc is not None and not all(getattr(cfg, r) for r in ("reader", "vae", "text_encoder"))
    if in_tree and route is not None and enc.route != route:  # a route no role uses is not checked
        raise ValueError(f"{KEY}.route is {enc.route!r} but this data source needs {route!r}")
    if in_tree and enc.route == "wan" and not cfg.vae and not cfg.normalize_latents:
        raise ValueError(
            f"{KEY}.route: wan returns the raw posterior (its mean, or a sample with {KEY}.sample: true): set "
            f"{SECTION}.normalize_latents: true "
            "(the model's Wan 2.1 channel mean / std), else the model trains on unnormalized latents"
        )
    return enc, in_tree


def validate_for_run(data_section: Mapping[str, Any]) -> None:
    """Setup-time check (called by the trainer) for an online data source: the checks of :func:`build_parts` that need
    no model and no file, so a bad ``primus_diffusion_data.online`` section fails before the model is loaded, not when
    the source is built after it."""
    route = SOURCE_ROUTES.get(data_section.get("source"))
    if route is not None:
        _check_options(DataConfig.from_options(), route)


def build_parts(
    cfg: DataConfig, config: Mapping[str, Any], device: Optional[str], route: Optional[str] = None
) -> Tuple[Any, Any, Any]:
    """``(reader, vae, text_encoder)``: a ``primus_diffusion_data.reader|vae|text_encoder`` callable per role when given
    (``'pkg.module:callable'``, called ``callable(config=<data section>, device=<str>)``), else the in-tree route of
    ``primus_diffusion_data.online``. ``route`` (the source's own) must match the configured one."""
    enc, _ = _check_options(cfg, route)
    out = []
    for role in ("reader", "vae", "text_encoder"):
        spec = getattr(cfg, role)
        if spec:
            out.append(load_callable(spec)(config=config, device=device))
        elif enc is None:
            raise ValueError(
                f"the online data sources need {KEY} (route: wan | flux) or primus_diffusion_data.{role} "
                "('pkg.module:callable')"
            )
        elif role == "reader":
            out.append(media_reader(enc))
        else:
            out.append(
                _ROLES[enc.route][role](
                    enc, "cpu" if role == "text_encoder" and cfg.text_encoder_device == "cpu" else device
                )
            )
    return tuple(out)
