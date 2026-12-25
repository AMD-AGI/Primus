###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``synthetic_latents`` source: random latents and text embeddings of a configured shape, for step-time and memory
measurements. No dataset, no file or network IO, no loader thread.

Options (``primus_diffusion_data.synthetic``, every key declared and validated; ``batch_size`` and ``seed`` come from
the section's own keys)::

    primus_diffusion_data:
      batch_size: 8
      seed: 0
      synthetic:
        latent_c: 16        # channels
        latent_t: 8         # latent frames (video layout); omit it, or set 1, for an image layout
        latent_h: 60
        latent_w: 104
        text_len: 512
        text_dim: 4096
        pooled_dim: null    # set (768 for Flux): image layout with T5 + pooled CLIP vectors and a posterior mean / logvar
        per_step: false     # false: one batch per rank, built once and reused (zero data cost); true: a new draw per step
        device_resident: false  # true (needs per_step: false): the finished batch lives on the GPU, so a step has no host copy

Layouts. Without ``pooled_dim`` the batch is the video layout of the ``latents`` source (``latents`` ``[B, C, T, H, W]``,
``text_embeds`` ``[B, L, D]``, all-true ``text_mask``), passed through the model's conditioning adapter like a real
batch. With ``pooled_dim`` it is the layout of the Flux ``flux_precomputed`` source: T5 ``[B, L, D]``, pooled
``[B, pooled_dim]``, ``mean`` / ``logvar`` ``[B, C, H, W]`` (``requires_posterior_sampling``), through the Flux adapter,
which is required. Tensors are bfloat16 CPU tensors.

Shapes that give the token counts of the Wan 2.1 14B cells (patch 1 x 2 x 2): ``16 x 8 x 60 x 104`` -> 12,480 and
``16 x 24 x 60 x 104`` -> 37,440 video tokens per sample, text ``512 x 4096``. Flux schnell at 256 x 256: ``latent_c: 16,
latent_h: 32, latent_w: 32, text_len: 256, text_dim: 4096, pooled_dim: 768`` -> 256 image tokens (2 x 2 packing).

Determinism. The draw of a batch is a pure function of ``(seed, dp_rank, step)`` (a CPU generator seeded from a hash of
the three), so a resumed run and a rerun see the same data and the ranks of one data-parallel group differ. With
``per_step: false`` the step does not enter: every step of a rank gets the same batch. ``device_resident: true`` draws
and finishes that one batch on the CPU exactly as before and then copies it to the GPU once, so the values are
identical and a step does no (unpinned) host-to-device copy; without a GPU it changes nothing. The position is the number of
batches handed out (``state_dict`` / ``load_state_dict`` / ``skip``).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, fields
from typing import Any, Dict, Mapping, Optional

import torch

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.data.config import SECTION, DataConfig
from primus.backends.diffusion.diffusers.data.latents import finish_batch

KEY = SECTION + ".synthetic"
SOURCE_NAME = "synthetic_latents"
_REQUIRED = ("latent_c", "latent_h", "latent_w", "text_len", "text_dim")
_PATCH = 2  # every supported model patchifies (Wan) or packs (Flux) 2 x 2 latent pixels per token


@dataclass(frozen=True)
class SyntheticConfig:
    latent_c: int
    latent_h: int
    latent_w: int
    text_len: int
    text_dim: int
    latent_t: Optional[int] = None
    pooled_dim: Optional[int] = None
    per_step: bool = False
    device_resident: bool = False

    def __post_init__(self) -> None:
        for name in _REQUIRED:
            if getattr(self, name) < 1:
                raise ValueError(f"{KEY}.{name} must be >= 1, got {getattr(self, name)}")
        for name in ("latent_t", "pooled_dim"):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ValueError(f"{KEY}.{name} must be >= 1 when set, got {value}")
        if self.latent_h % _PATCH or self.latent_w % _PATCH:
            raise ValueError(
                f"{KEY}.latent_h and latent_w must be even (2 x 2 patches), got {self.latent_h} x {self.latent_w}"
            )
        if self.pooled_dim is not None and self.latent_t not in (None, 1):
            raise ValueError(
                f"{KEY}.pooled_dim selects the image layout: latent_t must be omitted or 1, got {self.latent_t}"
            )
        if self.pooled_dim is None and self.latent_t is None:
            raise ValueError(
                f"{KEY}.latent_t is required for the video layout (omit it only with pooled_dim)"
            )

        if self.device_resident and self.per_step:
            raise ValueError(
                f"{KEY}.device_resident keeps one batch on the device and needs per_step: false "
                "(a per-step draw is made on the host every step)"
            )

    @property
    def image_layout(self) -> bool:
        return self.pooled_dim is not None

    def tokens_per_sample(self) -> int:
        """Image / video tokens of one sample (the transformer's sequence), text excluded."""
        frames = 1 if self.image_layout else int(self.latent_t)
        return frames * (self.latent_h // _PATCH) * (self.latent_w // _PATCH)

    @classmethod
    def from_mapping(cls, raw: Any) -> "SyntheticConfig":
        if raw is None:
            raise ValueError(
                f"data.source {SOURCE_NAME} needs {KEY} ({', '.join(_REQUIRED)}, ...): it has no shape defaults"
            )
        if not isinstance(raw, Mapping):
            raise ValueError(f"{KEY} must be a mapping with {', '.join(_REQUIRED)}, got {raw!r}")
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ValueError(f"unknown {KEY} option(s): {', '.join(unknown)}; known: {sorted(known)}")
        missing = [k for k in _REQUIRED if raw.get(k) is None]
        if missing:
            raise ValueError(f"{KEY} needs {', '.join(missing)} (the source has no shape defaults)")
        out: Dict[str, Any] = {}
        for k in known:
            v = raw.get(k)
            if v is None:
                continue
            if k in ("per_step", "device_resident"):
                if not isinstance(v, bool):
                    raise ValueError(f"{KEY}.{k} must be true or false, got {v!r}")
            elif isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(f"{KEY}.{k} must be an integer, got {v!r}")
            out[k] = v
        return cls(**out)

    @classmethod
    def from_options(cls) -> "SyntheticConfig":
        return cls.from_mapping(options.get(KEY))


def validate_for_run(data_section: Mapping[str, Any]) -> None:
    """Setup-time check (called by the trainer): the shape is valid when this source is selected, and not set otherwise."""
    selected = data_section.get("source") == SOURCE_NAME
    present = options.get(KEY) is not None
    if selected:
        SyntheticConfig.from_options()
    elif present:
        raise ValueError(
            f"{KEY} is only read by data.source: {SOURCE_NAME} (data.source is {data_section.get('source')!r})"
        )


def _to_device(obj: Any, device: torch.device) -> Any:
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, Mapping):
        return {k: _to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_device(v, device) for v in obj)
    return obj


class SyntheticLatentsSource:
    def __init__(
        self,
        scfg: SyntheticConfig,
        cfg: Optional[DataConfig] = None,
        dp_rank: int = 0,
        dp_size: int = 1,
        adapter: Any = None,
        device: Any = None,
    ):
        cfg = cfg or DataConfig()
        if not 0 <= dp_rank < dp_size:
            raise ValueError(f"dp_rank {dp_rank} is outside 0..{dp_size - 1}")
        if scfg.image_layout and adapter is None:
            raise ValueError(
                f"{SOURCE_NAME} with pooled_dim builds Flux-layout batches and needs the model's conditioning adapter "
                "(this model has none, or primus_diffusion_data.adapter is none)"
            )
        for name in ("text_dim", "pooled_dim"):  # an adapter that states its widths must agree with the shape
            want = getattr(adapter, name, None)
            have = getattr(scfg, name)
            if want is not None and have is not None and want != have:
                raise ValueError(
                    f"{KEY}.{name} {have} does not match the model's conditioning adapter ({want})"
                )
        self.scfg, self.cfg, self.adapter = scfg, cfg, adapter
        self.dp_rank, self.dp_size = dp_rank, dp_size
        self.step = 0  #: batches handed out so far
        self._template: Optional[Dict[str, Any]] = None
        # device_resident: the device to keep the finished batch on (None: the current CUDA device, or the CPU)
        if device is None and torch.cuda.is_available():
            device = torch.device("cuda", torch.cuda.current_device())
        self.device = torch.device(device) if device is not None else None
        self._resident: Optional[Mapping[str, Any]] = None

    # ------------------------------------------------------------------ data
    def _generator(self, step: int) -> torch.Generator:
        key = f"{self.cfg.seed}:{self.dp_rank}:{step if self.scfg.per_step else 'fixed'}"
        seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little") & (2**63 - 1)
        return torch.Generator().manual_seed(seed)

    def _draw(self, step: int) -> Dict[str, Any]:
        s, b, g = self.scfg, self.cfg.batch_size, self._generator(step)

        def f(*shape):
            return torch.randn(*shape, generator=g).to(torch.bfloat16)

        if s.image_layout:
            mean = f(b, s.latent_c, s.latent_h, s.latent_w)
            return {
                "t5_encodings": f(b, s.text_len, s.text_dim),
                "clip_encodings": f(b, s.pooled_dim),
                "mean": mean,
                "logvar": f(b, s.latent_c, s.latent_h, s.latent_w) * 0.5,
            }
        return {
            "latents": f(b, s.latent_c, s.latent_t, s.latent_h, s.latent_w),
            "text_embeds": f(b, s.text_len, s.text_dim),
            "text_mask": torch.ones(b, s.text_len, dtype=torch.bool),
            "prompts": [""] * b,
            "video_paths": [""] * b,
            "bucket": (s.latent_h * 8, s.latent_w * 8, (s.latent_t - 1) * 4 + 1),
        }

    def batch_at(self, step: int) -> Mapping[str, Any]:
        """The batch of ``step`` (pure in ``(seed, dp_rank, step)``; the step is ignored without ``per_step``)."""
        if self.scfg.device_resident and self.device is not None:
            if self._resident is None:  # built on the CPU like the host path, then copied once
                if self._template is None:
                    self._template = self._draw(0)
                self._resident = _to_device(self._finish(dict(self._template)), self.device)
            return dict(self._resident)  # shared device tensors, a fresh dict
        if self.scfg.per_step:
            raw = self._draw(step)
        else:
            if self._template is None:
                self._template = self._draw(0)
            raw = dict(self._template)  # shared tensors, a fresh dict: finish_batch adds keys
        return self._finish(raw)

    def _finish(self, raw: Dict[str, Any]) -> Mapping[str, Any]:
        if not self.scfg.image_layout:
            return finish_batch(raw, self.adapter)
        latents, conditioning = self.adapter.adapt(raw)
        return {
            "requires_posterior_sampling": True,
            "latents": latents,
            "conditioning": conditioning,
            "mean": raw["mean"],
            "logvar": raw["logvar"],
        }

    # ------------------------------------------------------------------ iteration and state
    def __iter__(self):
        while True:
            batch = self.batch_at(self.step)
            self.step += 1
            yield batch

    def __len__(self) -> int:
        raise TypeError(f"the {SOURCE_NAME} source is endless")

    def skip(self, n: int) -> int:
        self.step += n
        return n

    def close(self) -> None:
        pass

    def _identity(self) -> Dict[str, Any]:
        s = self.scfg
        return {
            "seed": self.cfg.seed, "dp_rank": self.dp_rank, "batch_size": self.cfg.batch_size,
            "shape": [s.latent_c, s.latent_t, s.latent_h, s.latent_w, s.text_len, s.text_dim, s.pooled_dim],
            "per_step": s.per_step,
        }  # fmt: skip

    def state_dict(self) -> Dict[str, Any]:
        return {"version": 1, "step": self.step, **self._identity()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        mine = self._identity()
        bad = [f"{k}: saved {state.get(k)!r}, now {v!r}" for k, v in mine.items() if state.get(k) != v]
        if bad:
            raise ValueError(
                "data state does not match this run (the batches would differ): " + "; ".join(bad)
            )
        self.step = int(state["step"])
