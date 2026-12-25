###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""A small synthetic dataset in the encoded-Wan format (see ``diffusers/data/latents.py``) and batch comparison."""

import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def write_dataset(root, shapes, text_dim=8, text_len=6, shard_size=7, latent_ch=4, split=None):
    """One ``.meta`` file per sample; sample i has latents filled with i (so batches show their samples).

    ``shapes``: list of (height, width, frames). Returns the dataset directory."""
    base = os.path.join(str(root), split) if split else str(root)
    shards = []
    for s0 in range(0, len(shapes), shard_size):
        items = []
        for i in range(s0, min(s0 + shard_size, len(shapes))):
            h, w, f = shapes[i]
            os.makedirs(os.path.join(base, f"{w}x{h}"), exist_ok=True)
            n = 2 + i % (text_len - 1)  # a different number of real text rows per sample
            text = torch.zeros(1, text_len, text_dim)
            text[0, :n] = float(i + 1)
            torch.save(
                {
                    "video_latents": torch.full(
                        (1, latent_ch, (f - 1) // 4 + 1, h // 8, w // 8), float(i)
                    ).half(),
                    "text_embeddings": text,
                    "prompt": f"prompt {i}",
                    "video_path": f"video_{i}.mp4",
                },
                os.path.join(base, f"{w}x{h}", f"s{i:05d}.meta"),
            )
            items.append(
                {
                    "cache_file": f"/elsewhere/{w}x{h}/s{i:05d}.meta",
                    "bucket_resolution": [w, h],
                    "num_frames": f,
                }
            )
        name = f"metadata_shard_{len(shards):04d}.json"
        with open(os.path.join(base, name), "w") as fh:
            json.dump(items, fh)
        shards.append(name)
    with open(os.path.join(base, "metadata.json"), "w") as fh:
        json.dump({"shards": shards, "total_items": len(shapes)}, fh)
    return str(root)


MIXED = (
    [(32, 48, 5)] * 14 + [(48, 32, 5)] * 9 + [(32, 48, 9)] * 11 + [(16, 16, 5)] * 6
)  # 40 samples, 4 shapes


def sample_ids(batch):
    """Sample numbers in a batch (the latents are filled with them)."""
    return [int(x) for x in batch["latents"].flatten(1)[:, 0].tolist()]


def take(source_or_iter, n):
    it = source_or_iter if hasattr(source_or_iter, "__next__") else iter(source_or_iter)
    return [next(it) for _ in range(n)]


def ids(batches):
    return [sample_ids(b) for b in batches]


def fn_source(make, n=40, device_batches=False, **cfg_kw):
    """An in-memory ``BatchSource`` whose batch ``i`` (one sample per batch, no shuffle, in dataset order) is ``make(i)``.
    ``src.built`` lists the batches read so far in reading order (a prefetch thread reads ahead). ``cfg_kw``: ``DataConfig``
    fields (``prefetch``, ``epochs``, ...)."""
    from primus.backends.diffusion.diffusers.data.config import DataConfig
    from primus.backends.diffusion.diffusers.data.source import BatchSource

    class _Src(BatchSource):
        def _build(self, indices):
            self.built.append(int(indices[0]))
            return make(int(indices[0]))

        @property
        def device_batches(self):
            return device_batches

    cfg = DataConfig(
        batch_size=1,
        shuffle=False,
        bucketing="none",
        sync_shapes=False,
        drop_last=True,
        read_threads=1,
        **cfg_kw,
    )
    src = _Src(np.zeros(n, dtype=np.int32), [(32, 32, 1)], cfg)
    src.built = []
    return src
