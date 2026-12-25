###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Options of the data sources (section ``primus_diffusion_data``), next to the public ``data.source`` and
``data.path`` keys.

Imported unconditionally by the trainer so the keys are declared before ``options.validate()``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from primus.backends.diffusion.diffusers import options

SECTION = "primus_diffusion_data"

options.declare(
    SECTION,
    "batch_size",  # samples per micro-batch on one data-parallel rank
    "seed",  # shuffle seed: with the epoch it fixes the whole data order
    "shuffle",  # shuffle samples inside a shape bucket and the order of the batches
    "bucketing",  # "shape": a batch holds one (height, width, frames); "none": no grouping (one shape expected)
    "sync_shapes",  # all data-parallel ranks get the same shape at the same step (no shape stragglers)
    "drop_last",  # drop a bucket's incomplete last batch
    "epochs",  # stop after this many epochs (0 = endless)
    "prefetch",  # batches loaded ahead by a background thread (0 = load in the training thread)
    "read_threads",  # threads reading the files of one batch
    "read_retries",  # retries of a transient read error (OSError, EOFError, truncated zip) before the run stops
    "retry_backoff_s",  # first retry delay (doubles per attempt)
    "retry_backoff_max_s",  # cap of the retry delay
    "carry_leftovers",  # samples a bucket cannot use in an epoch (fewer than batch_size * dp_size) lead the next one
    "text_len",  # latents: pad the text to this many rows (0 = the length of the first sample, 512 in the Wan cache)
    "normalize_latents",  # pass normalize_latents=True to the model's conditioning_adapter (needs it to accept it)
    "text_encoder_device",  # online: "auto" (the training device) or "cpu" (keeps the text encoder out of GPU memory)
    "adapter",  # "auto": the model's conditioning adapter when it has one; "model": require it; "none"
    "split",  # sub-directory of data.path holding the index when data.path has no metadata.json
    "reader",  # online source: "pkg.module:callable" building the raw sample reader
    "vae",  # online source: "pkg.module:callable" building the VAE (encode(pixels) -> latents)
    "text_encoder",  # online source: "pkg.module:callable" building the text encoder (encode(prompts))
    "online",  # online sources: in-tree encoder route {route: wan | flux, model, clips_dir, captions, ...}, see encoders.py
    "synthetic",  # synthetic_latents source: mapping {latent_c, latent_t, latent_h, latent_w, text_len, text_dim, ...}
    "device_lookahead",  # the loop copies the next batch to the GPU before the optimizer step (data/lookahead.py; false)
)

options.declare_removed(
    SECTION,
    "raw_posterior_latents",
    "removed: the data source holds model-space latents "
    "(use normalize_latents: true for a raw-posterior dataset)",
)

_BUCKETING = ("shape", "none")
_ADAPTER = ("auto", "model", "none")
_ENC_DEVICE = ("auto", "cpu")


@dataclass(frozen=True)
class DataConfig:
    batch_size: int = 1
    seed: int = 0
    shuffle: bool = True
    bucketing: str = "shape"
    sync_shapes: bool = True
    drop_last: bool = True
    epochs: int = 0
    prefetch: int = 2
    read_threads: int = 4
    read_retries: int = 6
    retry_backoff_s: float = 1.0
    retry_backoff_max_s: float = 30.0
    carry_leftovers: bool = False
    text_len: int = 0
    normalize_latents: bool = False
    text_encoder_device: str = "auto"
    adapter: str = "auto"
    split: str = "train"
    reader: Optional[str] = None
    vae: Optional[str] = None
    text_encoder: Optional[str] = None

    def __post_init__(self) -> None:
        for name, low in (
            ("batch_size", 1),
            ("epochs", 0),
            ("prefetch", 0),
            ("read_threads", 1),
            ("text_len", 0),
        ):
            if getattr(self, name) < low:
                raise ValueError(f"{SECTION}.{name} must be >= {low}, got {getattr(self, name)}")
        if self.read_retries < 0 or self.retry_backoff_s < 0 or self.retry_backoff_max_s < 0:
            raise ValueError(f"{SECTION}.read_retries, retry_backoff_s and retry_backoff_max_s must be >= 0")
        if self.carry_leftovers and not self.drop_last:
            raise ValueError(f"{SECTION}.carry_leftovers needs drop_last: true")
        if self.text_encoder_device not in _ENC_DEVICE:
            raise ValueError(f"{SECTION}.text_encoder_device must be one of {_ENC_DEVICE}")
        if self.bucketing not in _BUCKETING:
            raise ValueError(f"{SECTION}.bucketing must be one of {_BUCKETING}, got {self.bucketing!r}")
        if self.adapter not in _ADAPTER:
            raise ValueError(f"{SECTION}.adapter must be one of {_ADAPTER}, got {self.adapter!r}")

    @classmethod
    def from_options(cls) -> "DataConfig":
        d, p = cls(), SECTION + "."
        return cls(
            batch_size=options.integer(p + "batch_size", d.batch_size),
            seed=options.integer(p + "seed", d.seed),
            shuffle=options.flag(p + "shuffle", d.shuffle),
            bucketing=options.string(p + "bucketing", d.bucketing),
            sync_shapes=options.flag(p + "sync_shapes", d.sync_shapes),
            drop_last=options.flag(p + "drop_last", d.drop_last),
            epochs=options.integer(p + "epochs", d.epochs),
            prefetch=options.integer(p + "prefetch", d.prefetch),
            read_threads=options.integer(p + "read_threads", d.read_threads),
            read_retries=options.integer(p + "read_retries", d.read_retries),
            retry_backoff_s=options.number(p + "retry_backoff_s", d.retry_backoff_s),
            retry_backoff_max_s=options.number(p + "retry_backoff_max_s", d.retry_backoff_max_s),
            carry_leftovers=options.flag(p + "carry_leftovers", d.carry_leftovers),
            text_len=options.integer(p + "text_len", d.text_len),
            normalize_latents=options.flag(p + "normalize_latents", d.normalize_latents),
            text_encoder_device=options.string(p + "text_encoder_device", d.text_encoder_device),
            adapter=options.string(p + "adapter", d.adapter),
            split=options.string(p + "split", d.split),
            reader=options.get(p + "reader"),
            vae=options.get(p + "vae"),
            text_encoder=options.get(p + "text_encoder"),
        )
