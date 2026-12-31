###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``latents`` source: precomputed video latents and text embeddings (the ``.meta`` cache of the encoded Wan data).

Dataset layout (read only)::

    <path>/[<split>/]metadata.json                 {"shards": ["metadata_shard_0000.json", ...], ...}
    <path>/[<split>/]metadata_shard_NNNN.json      [{"cache_file", "bucket_resolution": [W, H], "num_frames", ...}]
    <path>/[<split>/]<W>x<H>/<name>.meta           torch.save dict: video_latents [1, C, T, H/8, W/8],
                                                   text_embeddings [1, L, D] (zero-padded), prompt, video_path, ...

Index (memory): one shard's JSON (prompts included) is parsed at a time and dropped. What stays is two numpy arrays:
an int32 shape id per sample and the ``.meta`` basenames as one fixed-width bytes array (about 45 bytes per sample),
plus a table of the distinct shapes; the directory of a file is its shape's ``<W>x<H>``. Prompts are **not** kept:
they are read from the sample file when it is loaded. Every rank builds the index itself from the shard JSON (a few
MB per 4096 samples; nothing is written next to the dataset). The file is looked up as ``<W>x<H>/<basename of
cache_file>`` under the dataset directory (the absolute paths recorded at encoding time are not used).

Reads: whole files, in the batch's order, by ``read_threads`` threads. The order of the files is the shuffled order, so
the access pattern is random file by file, sequential inside a file; arrays come back as pageable CPU tensors (the
engine copies them to the GPU synchronously).

Batch (no model adapter)::

    {"latents": [B, C, T, H', W'], "conditioning": {"text_embeds": [B, L, D], "text_mask": [B, L] bool},
     "prompts": [str], "video_paths": [str], "bucket": (height, width, frames)}

``text_mask`` marks the rows with any non-zero value (the cache zero-pads the text to a fixed length), so an all-zero
embedding row is treated as padding; ``L`` is ``text_len`` (default: the length of the first sample) for every batch,
so shapes do not churn. With a model adapter the model's ``conditioning_adapter().adapt(raw)`` gets the flat raw dict
``{"latents", "text_embeds", "text_mask", "prompt_embeds", "prompt_embeds_mask", "prompts", "video_paths", "bucket"}``
(``prompt_embeds*`` alias ``text_embeds``/``text_mask`` for adapters written with the Qwen-Image names) and its
``(latents, conditioning)`` replace the first two keys. The adapter runs on CPU tensors in the prefetch thread.
"""

from __future__ import annotations

import inspect
import json
import os
from typing import Any, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from primus.backends.diffusion.diffusers.data.config import DataConfig
from primus.backends.diffusion.diffusers.data.source import BatchSource, fingerprint_of

LATENTS_KEY, TEXT_KEY = "video_latents", "text_embeddings"


class LatentIndex:
    """Shape and location of every sample, without loading any sample (see the module docstring)."""

    def __init__(self, root: str, split: str = "train"):
        base = root if os.path.exists(os.path.join(root, "metadata.json")) else os.path.join(root, split)
        meta_path = os.path.join(base, "metadata.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"no metadata.json in {root} or {base}")
        with open(meta_path) as f:
            meta = json.load(f)
        self.root = base
        self.table: List[Tuple[int, int, int]] = []  # distinct (height, width, frames)
        seen = {}
        names, ids, shard_sizes = [], [], []
        for shard in meta.get("shards") or []:
            spath = os.path.join(base, shard)
            shard_sizes.append((shard, os.stat(spath).st_size))
            with open(spath) as f:
                items = json.load(f)
            sid = np.empty(len(items), dtype=np.int32)
            for r, it in enumerate(items):
                w, h = it["bucket_resolution"]
                key = (int(h), int(w), int(it["num_frames"]))
                k = seen.get(key)
                if k is None:
                    k = seen[key] = len(self.table)
                    self.table.append(key)
                sid[r] = k
            names.append(np.array([os.path.basename(it["cache_file"]).encode() for it in items]))
            ids.append(sid)
            del items  # one shard's metadata (prompts included) at a time
        if not names:
            raise ValueError(f"{meta_path} lists no samples")
        self.names = np.concatenate(names)  # fixed-width bytes: one buffer, no per-sample Python object
        self.shape_ids = np.concatenate(ids)
        self._dirs = [f"{w}x{h}" for h, w, _ in self.table]
        self.fingerprint = fingerprint_of(
            self.names, self.shape_ids, extra=repr((shard_sizes, self.table, len(self.names)))
        )

    def __len__(self) -> int:
        return len(self.names)

    def shape(self, i: int) -> Tuple[int, int, int]:
        return self.table[self.shape_ids[i]]

    def path(self, i: int) -> str:
        return os.path.join(self.root, self._dirs[self.shape_ids[i]], self.names[i].decode())


def load_sample(path: str) -> Mapping[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except RuntimeError as exc:
        if "PytorchStreamReader" in str(
            exc
        ):  # a truncated or half-written zip: a partial read, worth a retry
            raise OSError(f"{path}: partial read ({exc})") from exc
        raise


def collate_text(
    embeds: Sequence[torch.Tensor], length: Optional[int] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Stack ``[L_i, D]`` embeddings zero-padded to ``length`` (default: the longest) and the non-zero-row mask."""
    longest = max(e.shape[0] for e in embeds)
    length = longest if length is None else length
    if longest > length:
        raise ValueError(f"a text of {longest} rows does not fit text_len={length}")
    out = torch.zeros(len(embeds), length, embeds[0].shape[1], dtype=embeds[0].dtype)
    for i, e in enumerate(embeds):
        out[i, : e.shape[0]] = e
    return out, out.ne(0).any(dim=-1)


_VARLEN_NEEDS_ADAPTER = (
    "primus_diffusion_varlen.enable needs the model's conditioning adapter (data adapter != none)"
)


def resolve_adapter(model: Any, mode: str, normalize_latents: bool = False, synthetic: bool = False):
    """The model's conditioning adapter for ``adapter: auto|model``, else ``None``.

    ``synthetic`` marks random latents of a configured shape: a ``conditioning_adapter`` that takes ``vae_layout`` is
    then built with ``vae_layout=True`` (FLUX.2 accepts its VAE channel layout there and refuses it for datasets).
    Only a missing ``conditioning_adapter`` (or the interface's ``NotImplementedError``) falls back to the raw batch;
    an error raised inside the factory propagates."""
    from primus.backends.diffusion.diffusers.attention import varlen

    if mode == "none":
        if varlen.enabled():  # the packing is attached by the adapter: refuse here, not at the first predict
            raise ValueError(_VARLEN_NEEDS_ADAPTER)
        return None
    factory = getattr(model, "conditioning_adapter", None)
    kwargs = {}
    if normalize_latents:
        if factory is None or "normalize_latents" not in inspect.signature(factory).parameters:
            raise ValueError(
                "normalize_latents needs a conditioning_adapter(normalize_latents=...) on the model"
            )
        kwargs["normalize_latents"] = True
    if synthetic and factory is not None and "vae_layout" in inspect.signature(factory).parameters:
        kwargs["vae_layout"] = True
    adapter = None
    if factory is not None:
        try:
            adapter = factory(**kwargs)
        except NotImplementedError:
            pass
    if adapter is None and mode == "model":
        raise ValueError("data adapter 'model' needs a model with conditioning_adapter()")
    if (
        varlen.enabled()
    ):  # packed variable-length batches: add the host-built text packing to the conditioning
        if adapter is None:
            raise ValueError(_VARLEN_NEEDS_ADAPTER)
        from primus.backends.diffusion.diffusers.data.packing import VarlenAdapter

        adapter = VarlenAdapter(adapter)
    return adapter


def finish_batch(raw: dict, adapter) -> dict:
    """The trainer batch from the flat raw dict (see the module docstring)."""
    raw["prompt_embeds"], raw["prompt_embeds_mask"] = raw["text_embeds"], raw["text_mask"]
    meta = {k: raw[k] for k in ("prompts", "video_paths", "bucket") if k in raw}
    if adapter is not None:
        latents, conditioning = adapter.adapt(raw)
    else:
        latents, conditioning = raw["latents"], {k: raw[k] for k in ("text_embeds", "text_mask")}
    return {"latents": latents, "conditioning": conditioning, **meta}


class LatentsSource(BatchSource):
    def __init__(
        self,
        path: str,
        cfg: Optional[DataConfig] = None,
        dp_rank: int = 0,
        dp_size: int = 1,
        adapter: Any = None,
    ):
        cfg = cfg or DataConfig()
        self.index = LatentIndex(path, cfg.split)
        self.adapter = adapter
        self._latent_shape: dict = {}
        super().__init__(
            self.index.shape_ids, self.index.table, cfg, dp_rank, dp_size, self.index.fingerprint
        )
        self.text_len = cfg.text_len or int(self.retrying(self._first_text_len, 0))

    def _first_text_len(self, i: int) -> int:
        return int(load_sample(self.index.path(i))[TEXT_KEY].shape[-2])

    def _read(self, i: int) -> Mapping[str, Any]:
        path = self.index.path(i)
        d = load_sample(path)
        lat = d[LATENTS_KEY]
        h, w, _ = self.index.shape(i)
        ok = (
            lat.ndim >= 4
            and h % lat.shape[-2] == 0
            and w % lat.shape[-1] == 0
            and h // lat.shape[-2] == w // lat.shape[-1]
        )
        if not ok:
            raise ValueError(
                f"{path}: latents {tuple(lat.shape)} do not match the indexed shape (height {h}, width {w}): "
                f"the metadata and the file disagree"
            )
        first = self._latent_shape.setdefault(int(self.index.shape_ids[i]), tuple(lat.shape))
        if first != tuple(lat.shape):
            raise ValueError(f"{path}: latents {tuple(lat.shape)}, but the same bucket has {first}")
        return d

    def _build(self, indices: List[int]) -> Mapping[str, Any]:
        samples = self._read_all(self._read, indices)
        text, mask = collate_text(
            [s[TEXT_KEY].reshape(-1, s[TEXT_KEY].shape[-1]) for s in samples], self.text_len
        )
        latents = torch.stack([s[LATENTS_KEY].reshape(s[LATENTS_KEY].shape[-4:]) for s in samples])
        raw = {
            "latents": latents,
            "text_embeds": text,
            "text_mask": mask,
            "prompts": [str(s.get("prompt", "")) for s in samples],
            "video_paths": [str(s.get("video_path", "")) for s in samples],
            "sample_paths": [
                self.index.path(i) for i in indices
            ],  # read by the varlen adapter's error messages
            "bucket": self.index.shape(indices[0]),
        }
        return finish_batch(raw, self.adapter)
