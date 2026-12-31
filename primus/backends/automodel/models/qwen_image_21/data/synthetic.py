###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Synthetic Qwen-Image-2.1 text-to-image dataloader.

WHY A DATACLASS AND NOT A REGISTRY ENTRY:
  The AutoModel diffusion recipe resolves ``data.dataloader`` through a closed
  registry keyed by the builder's dotted path. Anything not in that registry falls
  through to the target itself, and is accepted if and only if it is a dataclass
  exposing ``build()`` with the expected signature. Every field has to be a plain
  YAML scalar, because the recipe validates the config keys against the fields.

WHAT IT PRODUCES -- the keys the ``qwen_image_21`` adapter reads from the
post-collate batch of AutoModel's text-to-image cache loader for a Qwen-Image-2.1
cache, at matched shapes and dtypes:

  - ``image_latents``        ``[B, 64, grid_h, grid_w]``  fp16, the x0 the pipeline noises
  - ``text_embeddings``      ``[B, text_seq_len, 4096]``  bf16 Qwen3-VL features,
    right-padded with zeros
  - ``text_attention_mask``  ``[B, text_seq_len]``  bool, True on each prompt's tokens
  - ``data_type``            ``"image"``

  The Qwen-Image-2.1 latent is not patchified: the res/16 grid is the token grid
  (64 x 64 at 1024 px), and the adapter needs both sides even. The stock batch
  also carries ``metadata``, which nothing in training reads, so it is left out.

WHY PROMPT LENGTHS CAN VARY:
  The adapter trims every sample to its mask length and makes one transformer
  call per sample, so the work per sample follows the prompt length, as with a
  real cache. Each index draws its length from ``[min_text_seq_len,
  text_seq_len]``; the default is a fixed ``text_seq_len``, which gives
  ``torch.compile`` one shape.

WHY THE DATASET IS FIXED RATHER THAN RANDOM PER STEP:
  Each index generates the same tensors every epoch from a per-index seed, and
  each sample gets its own conditioning, so a correctly wired model memorizes the
  samples and the loss trends down. ``share_text_features`` draws one text buffer
  for every sample, which removes that signal; it exists for throughput runs only.
  With ``min_text_seq_len`` set, each sample still pads that buffer at its own
  prompt length, so the samples differ in prompt length and a shortened one is a
  copy. A full-length sample returns the buffer itself, so its text must not be
  modified in place; the collate here stacks it into a new tensor.

WHY A STATEFUL DATALOADER:
  The recipe checkpoints a dataloader's position only when it is a torchdata
  ``StatefulDataLoader``; the step scheduler itself keeps just the step and the
  epoch. With a plain ``DataLoader`` a run resumed mid-epoch starts that epoch's
  batches from the beginning, and from then on trains on a different sequence
  than the run it continues.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset, DistributedSampler
from torchdata.stateful_dataloader import StatefulDataLoader

logger = logging.getLogger(__name__)

# The Qwen3-VL feature width the transformer expects (context_in_dim) and the
# latent channels of the Qwen-Image-2.1 VAE.
TEXT_FEATURES_DIM = 4096
LATENT_CHANNELS = 64


def _dataloader_build(**kwargs):
    """AutoModel's build result, imported here so the module loads without AutoModel."""
    from nemo_automodel.components.datasets.diffusion.loader import (
        DiffusionDataloaderBuild,
    )

    return DiffusionDataloaderBuild(**kwargs)


class SyntheticQwenImage21Dataset(Dataset):
    """Deterministic synthetic samples: unpatched latents plus right-padded text features."""

    def __init__(
        self,
        *,
        num_samples: int,
        in_channels: int,
        grid_h: int,
        grid_w: int,
        text_seq_len: int,
        text_dim: int,
        feature_scale: float,
        latent_scale: float,
        seed: int,
        min_text_seq_len: Optional[int] = None,
        share_text_features: bool = False,
    ) -> None:
        sizes = {
            "num_samples": num_samples,
            "in_channels": in_channels,
            "grid_h": grid_h,
            "grid_w": grid_w,
            "text_seq_len": text_seq_len,
            "text_dim": text_dim,
        }
        if min_text_seq_len is not None:
            sizes["min_text_seq_len"] = min_text_seq_len
        for name, value in sizes.items():
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be an integer of at least 1, got {value!r}")
        for name, value in {"feature_scale": feature_scale, "latent_scale": latent_scale}.items():
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be finite and greater than 0, got {value!r}")
        if grid_h % 2 or grid_w % 2:
            raise ValueError(
                f"grid_h={grid_h} and grid_w={grid_w} must both be even: the Qwen-Image-2.1 adapter "
                "groups latent tokens 2x2 (image sides a multiple of 32 px)"
            )
        self.text_seq_len = int(text_seq_len)
        self.min_text_seq_len = self.text_seq_len if min_text_seq_len is None else int(min_text_seq_len)
        if not 1 <= self.min_text_seq_len <= self.text_seq_len:
            raise ValueError(
                f"min_text_seq_len={min_text_seq_len} must be between 1 and text_seq_len={text_seq_len}"
            )
        self.num_samples = int(num_samples)
        self.in_channels = int(in_channels)
        self.grid_h = int(grid_h)
        self.grid_w = int(grid_w)
        self.text_dim = int(text_dim)
        self.feature_scale = float(feature_scale)
        self.latent_scale = float(latent_scale)
        self.seed = int(seed)
        self.share_text_features = bool(share_text_features)
        self._shared_text: Optional[torch.Tensor] = None

    def __len__(self) -> int:
        return self.num_samples

    def _text(self, generator: torch.Generator) -> torch.Tensor:
        features = self.feature_scale * torch.randn(
            self.text_seq_len, self.text_dim, dtype=torch.float32, generator=generator
        )
        return features.to(torch.bfloat16)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        generator = torch.Generator().manual_seed(self.seed + int(idx))
        image_latents = self.latent_scale * torch.randn(
            self.in_channels, self.grid_h, self.grid_w, dtype=torch.float32, generator=generator
        )
        length = int(torch.randint(self.min_text_seq_len, self.text_seq_len + 1, (1,), generator=generator))
        if self.share_text_features:
            if self._shared_text is None:
                self._shared_text = self._text(torch.Generator().manual_seed(self.seed))
            text_embeddings = self._shared_text
        else:
            text_embeddings = self._text(generator)
        if length < self.text_seq_len:
            if self.share_text_features:
                text_embeddings = text_embeddings.clone()
            text_embeddings[length:] = 0
        text_attention_mask = torch.arange(self.text_seq_len) < length
        return {
            "image_latents": image_latents.to(torch.float16),
            "text_embeddings": text_embeddings,
            "text_attention_mask": text_attention_mask,
        }


def _collate(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, object]:
    return {
        "image_latents": torch.stack([b["image_latents"] for b in batch], dim=0),
        "text_embeddings": torch.stack([b["text_embeddings"] for b in batch], dim=0),
        "text_attention_mask": torch.stack([b["text_attention_mask"] for b in batch], dim=0),
        "data_type": "image",
    }


@dataclass
class SyntheticQwenImage21DataloaderConfig:
    """Construction-time config, selected from YAML by dotted path::

        data:
          dataloader:
            _target_: primus.backends.automodel.models.qwen_image_21.data.synthetic.SyntheticQwenImage21DataloaderConfig
            num_samples: 2048
            grid_h: 64            # the res/16 token grid: 64 at 1024 px; both sides even
            grid_w: 64
            text_seq_len: 256

    The runtime values -- data-parallel rank, world size and batch size -- are
    arguments to :meth:`build`, not fields, because the recipe supplies them.
    """

    num_samples: int = 2048
    in_channels: int = LATENT_CHANNELS
    grid_h: int = 64
    grid_w: int = 64
    text_seq_len: int = 256
    # Shortest prompt drawn; null means every prompt is text_seq_len tokens.
    min_text_seq_len: Optional[int] = None
    text_dim: int = TEXT_FEATURES_DIM
    feature_scale: float = 0.1
    latent_scale: float = 1.0
    seed: int = 1234
    shuffle: bool = True
    # Every step gets a full batch, so all ranks make the same number of transformer calls.
    drop_last: bool = True
    num_workers: int = 2
    pin_memory: bool = True
    # One text buffer for every sample, for throughput runs, padded at each sample's
    # prompt length when min_text_seq_len is set. It removes the overfit signal;
    # never set it for a run that reads the loss.
    share_text_features: bool = False

    def build(self, *, dp_rank: int, dp_world_size: int, batch_size: int):
        dataset = SyntheticQwenImage21Dataset(
            num_samples=self.num_samples,
            in_channels=self.in_channels,
            grid_h=self.grid_h,
            grid_w=self.grid_w,
            text_seq_len=self.text_seq_len,
            min_text_seq_len=self.min_text_seq_len,
            text_dim=self.text_dim,
            feature_scale=self.feature_scale,
            latent_scale=self.latent_scale,
            seed=self.seed,
            share_text_features=self.share_text_features,
        )

        sampler = None
        if dp_world_size > 1:
            sampler = DistributedSampler(
                dataset,
                num_replicas=dp_world_size,
                rank=dp_rank,
                shuffle=self.shuffle,
                drop_last=self.drop_last,
            )

        dataloader = StatefulDataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(sampler is None and self.shuffle),
            sampler=sampler,
            num_workers=self.num_workers,
            collate_fn=_collate,
            pin_memory=self.pin_memory,
            drop_last=self.drop_last,
        )
        if len(dataloader) == 0:
            raise ValueError(
                f"the synthetic loader gives rank {dp_rank} no batch: {len(dataset)} samples "
                f"over {dp_world_size} rank(s) at batch size {batch_size} with "
                f"drop_last={self.drop_last}. Raise num_samples to at least "
                f"{dp_world_size * batch_size}."
            )
        logger.info(
            "[SyntheticQwenImage21] %d samples, latents %dx%dx%d (%d image tokens), text %d-%d x %d "
            "(rank %d/%d, batch %d, %d batches per rank)",
            len(dataset),
            self.in_channels,
            self.grid_h,
            self.grid_w,
            self.grid_h * self.grid_w,
            dataset.min_text_seq_len,
            dataset.text_seq_len,
            self.text_dim,
            dp_rank,
            dp_world_size,
            batch_size,
            len(dataloader),
        )
        if self.share_text_features:
            logger.warning(
                "[SyntheticQwenImage21] share_text_features is on, so every sample has the same text "
                "features (padded at its own prompt length if min_text_seq_len is set). The overfit "
                "loss-decrease signal is not meaningful in this configuration."
            )
        return _dataloader_build(dataloader=dataloader, sampler=sampler)
