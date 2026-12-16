###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

from __future__ import annotations

import io
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset, default_collate

from primus.backends.diffusion.data.collator import RawBatchCollator

ImageFile.LOAD_TRUNCATED_IMAGES = True


def _tensor_from_serialized_numpy(value: bytes) -> torch.Tensor:
    array = np.load(io.BytesIO(value))
    tensor = torch.from_numpy(array)
    if tensor.dtype == torch.uint16:
        tensor = tensor.view(torch.bfloat16)
    return tensor


def _to_tensor(value: Any) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (bytes, bytearray)):
        return _tensor_from_serialized_numpy(bytes(value))
    if isinstance(value, np.ndarray):
        tensor = torch.from_numpy(value)
        if tensor.dtype == torch.uint16:
            tensor = tensor.view(torch.bfloat16)
        return tensor
    return torch.as_tensor(value)


class FluxPrecomputedDataset(Dataset):
    """Map-style dataset for precomputed FLUX text and VAE encodings."""

    required_fields = ("t5_encodings", "clip_encodings", "mean", "logvar")

    def __init__(self, dataset_path: str, *, require_timestep: bool = False):
        if not dataset_path:
            raise ValueError("FLUX precomputed dataset requires `dataset_path`.")
        if not os.path.isdir(dataset_path):
            raise FileNotFoundError(f"FLUX precomputed dataset directory not found: {dataset_path}")
        from datasets import load_from_disk

        self.dataset_path = dataset_path
        self.dataset = load_from_disk(dataset_path)
        self.require_timestep = require_timestep
        # FLUX_DATA_FADVISE=1: release each sample's shard from the host page cache after reading it (page_cache.py)
        from primus.backends.diffusion.data import page_cache as _pc

        self._page_drop = _pc.dropper_for(self.dataset, "t5_encodings")
        if require_timestep and "timestep" not in self.dataset.column_names:
            raise ValueError(
                "MLPerf FLUX evaluation dataset must contain an integer `timestep` column "
                "with values in [0, 7]."
            )

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        sample = self.dataset[idx]
        missing = [field for field in self.required_fields if field not in sample]
        if missing:
            raise KeyError(f"FLUX precomputed sample missing fields: {missing}")
        fields = self.required_fields + (("timestep",) if "timestep" in sample else ())
        result = {field: _to_tensor(sample[field]) for field in fields}
        if "timestep" in result:
            timestep = result["timestep"].to(dtype=torch.int64)
            if timestep.numel() != 1 or not 0 <= int(timestep.item()) <= 7:
                raise ValueError(
                    f"MLPerf FLUX evaluation timestep must be a scalar in [0, 7], got {sample['timestep']!r}."
                )
            result["timestep"] = timestep
        elif self.require_timestep:
            raise KeyError("MLPerf FLUX evaluation sample is missing `timestep`.")
        if self._page_drop is not None:
            self._page_drop.drop(idx)
        return result

    def get_collator(self):
        # Stack in DataLoader workers so pin_memory applies to complete batches.
        return default_collate


class FluxRawImageTextDataset(Dataset):
    """Map-style raw image-text dataset for online FLUX encoding."""

    def __init__(
        self,
        *,
        dataset_path: str | None,
        dataset_format: str = "webdataset",
        dataset_name: str | None = None,
        data_folder: str | None = None,
        benchmark_loader: bool = False,
    ):
        dataset_name = dataset_name or None
        dataset_path, dataset_format = self._resolve_dataset(dataset_name, dataset_path, dataset_format)
        self.dataset_path = dataset_path
        self.dataset_format = dataset_format
        self.dataset_name = dataset_name
        self.data_folder = data_folder
        self.benchmark_loader = bool(benchmark_loader)
        self._records: list[dict[str, Any]] | None = None

        if dataset_format == "jsonl":
            path = Path(dataset_path)
            if not path.is_file():
                raise FileNotFoundError(f"FLUX raw jsonl metadata not found: {dataset_path}")
            self._records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            self.dataset = None
        elif dataset_format == "hf_dataset":
            if not os.path.isdir(dataset_path):
                raise FileNotFoundError(f"FLUX raw HF dataset directory not found: {dataset_path}")
            from datasets import load_from_disk

            self.dataset = load_from_disk(dataset_path)
        elif dataset_format == "hf_repo":
            if self.benchmark_loader:
                from primus.backends.diffusion.data.benchmark import (
                    load_benchmark_image_dataset,
                )

                self.dataset = load_benchmark_image_dataset(dataset_path)
            else:
                from datasets import load_dataset

                self.dataset = load_dataset(dataset_path, split="train")
        elif dataset_format == "webdataset":
            if not os.path.isdir(dataset_path):
                raise FileNotFoundError(f"FLUX raw webdataset directory not found: {dataset_path}")
            from datasets import load_dataset

            self.dataset = load_dataset(
                "webdataset",
                split="train",
                data_dir=dataset_path,
                data_files={"train": "*.tar"},
            )
        else:
            raise ValueError("FLUX raw dataset_format must be one of: jsonl, hf_dataset, hf_repo, webdataset")

    @staticmethod
    def _resolve_dataset(
        dataset_name: str | None,
        dataset_path: str | None,
        dataset_format: str,
    ) -> tuple[str, str]:
        if dataset_name == "cc12m-test":
            return (dataset_path, dataset_format) if dataset_path else ("zirui3/cc12m-test", "hf_repo")
        if dataset_name == "cc12m-wds":
            return dataset_path or "pixparse/cc12m-wds", "hf_repo"
        if not dataset_path:
            raise ValueError("FLUX raw dataset requires either `dataset` or `dataset_path`.")
        return dataset_path, dataset_format

    def __len__(self) -> int:
        if self._records is not None:
            return len(self._records)
        return len(self.dataset)

    def _prompt_from_sample(self, sample: dict[str, Any]) -> str:
        for key in ("txt", "caption", "prompt", "text", "caption_0"):
            if key not in sample or sample[key] is None:
                continue
            value = sample[key]
            if isinstance(value, list):
                value = value[0] if value else None
            if value is None:
                continue
            return str(value)
        if self.benchmark_loader:
            from primus.backends.diffusion.data.benchmark import (
                caption_from_image_filename,
            )

            for key in ("image", "jpg", "png"):
                caption = caption_from_image_filename(sample.get(key))
                if caption:
                    return caption
        raise KeyError("FLUX raw sample requires one of: txt, caption, prompt, text, caption_0")

    def _image_from_jsonl_sample(self, sample: dict[str, Any]) -> Image.Image:
        image_key = "image" if "image" in sample else "jpg" if "jpg" in sample else "png"
        image_path = Path(str(sample[image_key]))
        if self.data_folder and not image_path.is_absolute():
            image_path = Path(self.data_folder) / image_path
        return Image.open(image_path).convert("RGB")

    @staticmethod
    def _image_from_dataset_sample(sample: dict[str, Any]) -> Image.Image:
        if "image" in sample:
            image = sample["image"]
        elif "jpg" in sample:
            image = sample["jpg"]
        elif "png" in sample:
            image = sample["png"]
        else:
            raise KeyError("FLUX raw dataset sample requires image, jpg, or png")
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        if isinstance(image, (bytes, bytearray)):
            return Image.open(io.BytesIO(image)).convert("RGB")
        return image.convert("RGB")

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if self._records is not None:
            sample = self._records[idx]
            image = self._image_from_jsonl_sample(sample)
        else:
            sample = self.dataset[idx]
            image = self._image_from_dataset_sample(sample)
        return {"image": image, "prompt": self._prompt_from_sample(sample)}

    def get_collator(self):
        return RawBatchCollator()


@dataclass
class FluxPrecomputedProcessor:
    config: dict[str, Any]

    def __post_init__(self):
        self.prompt_dropout_prob = float(self.config.get("prompt_dropout_prob", 0.0) or 0.0)
        self.empty_encodings_path = self.config.get("empty_encodings_path")
        self.img_size = int(self.config.get("img_size", 256) or 256)
        self._empty_t5: torch.Tensor | None = None
        self._empty_clip: torch.Tensor | None = None

    def build(self):
        if self.prompt_dropout_prob > 0.0:
            self._load_empty_encodings()

    @staticmethod
    def _normalize_empty_encoding(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim >= 1 and tensor.shape[0] == 1:
            return tensor[0]
        return tensor

    def _check_empty_encoding_shapes(self, t5_encodings: torch.Tensor, clip_encodings: torch.Tensor) -> None:
        # The empty encodings are broadcast-assigned into the per-sample encodings
        # for dropped prompts, so their trailing (non-batch) shape must match the
        # dataset encodings exactly. Fail fast with a clear message instead of a
        # cryptic in-place assignment shape error mid-training.
        assert self._empty_t5 is not None and self._empty_clip is not None
        if self._empty_t5.shape != t5_encodings.shape[1:]:
            raise ValueError(
                "FLUX prompt dropout: empty T5 encoding shape "
                f"{tuple(self._empty_t5.shape)} does not match the per-sample T5 encoding shape "
                f"{tuple(t5_encodings.shape[1:])}. Regenerate t5_empty.npy with a matching "
                "sequence length / hidden size."
            )
        if self._empty_clip.shape != clip_encodings.shape[1:]:
            raise ValueError(
                "FLUX prompt dropout: empty CLIP encoding shape "
                f"{tuple(self._empty_clip.shape)} does not match the per-sample CLIP encoding shape "
                f"{tuple(clip_encodings.shape[1:])}. Regenerate clip_empty.npy with a matching shape."
            )

    def _load_empty_encodings(self):
        if self._empty_t5 is not None and self._empty_clip is not None:
            return
        if not self.empty_encodings_path:
            raise ValueError("FLUX prompt dropout requires `data.empty_encodings_path`.")
        t5_path = os.path.join(self.empty_encodings_path, "t5_empty.npy")
        clip_path = os.path.join(self.empty_encodings_path, "clip_empty.npy")
        if not os.path.isfile(t5_path) or not os.path.isfile(clip_path):
            raise FileNotFoundError(
                "FLUX empty encodings must contain t5_empty.npy and clip_empty.npy "
                f"under {self.empty_encodings_path}"
            )
        self._empty_t5 = self._normalize_empty_encoding(torch.from_numpy(np.load(t5_path)))
        self._empty_clip = self._normalize_empty_encoding(torch.from_numpy(np.load(clip_path)))

    @staticmethod
    def _collate_raw(batch: Any) -> dict[str, torch.Tensor]:
        if isinstance(batch, dict):
            return {key: _to_tensor(value) for key, value in batch.items()}
        if not isinstance(batch, Sequence) or not batch:
            raise ValueError(f"FLUX prepare_batch expected non-empty sequence, got {type(batch).__name__}")

        keys = ("t5_encodings", "clip_encodings", "mean", "logvar")
        if "timestep" in batch[0]:
            if any("timestep" not in sample for sample in batch):
                raise ValueError("FLUX batch mixes samples with and without MLPerf `timestep` metadata.")
            keys += ("timestep",)
        collated: dict[str, torch.Tensor] = {}
        for key in keys:
            collated[key] = torch.stack([_to_tensor(sample[key]) for sample in batch], dim=0)
        return collated

    @staticmethod
    def make_synthetic_batch(batch_size: int, *, include_timestep: bool = False) -> dict[str, torch.Tensor]:
        batch = {
            "t5_encodings": torch.zeros(batch_size, 256, 4096, dtype=torch.bfloat16),
            "clip_encodings": torch.zeros(batch_size, 768, dtype=torch.bfloat16),
            "mean": torch.zeros(batch_size, 16, 32, 32, dtype=torch.bfloat16),
            "logvar": torch.zeros(batch_size, 16, 32, 32, dtype=torch.bfloat16),
        }
        if include_timestep:
            batch["timestep"] = torch.zeros(batch_size, dtype=torch.int64)
        return batch

    def prepare_batch(
        self, *, batch: Any, device: torch.device, dtype: torch.dtype
    ) -> dict[str, torch.Tensor]:
        tensors = self._collate_raw(batch)
        for key, value in tensors.items():
            if (
                (key == "t5_encodings" or os.getenv("FLUX_PERF_PIN_H2D", "0") == "1")
                and device.type == "cuda"
                and not value.is_cuda
                and os.getenv("PIN_FLUX_T5_STACK", "1") == "1"
            ):
                value = value.pin_memory()
            if os.getenv("FLUX_BATCH_NOSYNC", "1") == "1":
                if key == "timestep":
                    tensors[key] = value.to(device=device, non_blocking=True).to(torch.int64)
                else:
                    tensors[key] = value.to(device=device, non_blocking=True).to(dtype)
            else:
                if key == "timestep":
                    tensors[key] = value.to(device=device, dtype=torch.int64, non_blocking=True)
                else:
                    tensors[key] = value.to(device=device, dtype=dtype, non_blocking=True)

        if self.prompt_dropout_prob > 0.0:
            self._load_empty_encodings()
            assert self._empty_t5 is not None and self._empty_clip is not None
            self._check_empty_encoding_shapes(tensors["t5_encodings"], tensors["clip_encodings"])
            bsz = tensors["t5_encodings"].shape[0]
            # TorchTitan draws CFG dropout from Python's rank-distinct RNG.
            # Do not consume the CUDA RNG used for latent noise/timesteps.
            if os.getenv("FLUX_BATCH_NOSYNC", "1") == "1":
                drop = [random.random() < self.prompt_dropout_prob for _ in range(bsz)]
                drop_idx = [i for i, d in enumerate(drop) if d]
                if drop_idx:
                    idx = torch.tensor(drop_idx, dtype=torch.long)
                    if device.type == "cuda":
                        idx = idx.pin_memory()
                    idx = idx.to(device=device, non_blocking=True)
                    if getattr(self, "_empty_dev_key", None) != (device, dtype):
                        self._empty_t5_dev = self._empty_t5.to(device=device, dtype=dtype)
                        self._empty_clip_dev = self._empty_clip.to(device=device, dtype=dtype)
                        self._empty_dev_key = (device, dtype)
                    tensors["t5_encodings"][idx] = self._empty_t5_dev
                    tensors["clip_encodings"][idx] = self._empty_clip_dev
            else:
                drop_mask = torch.tensor(
                    [random.random() < self.prompt_dropout_prob for _ in range(bsz)],
                    device=device,
                    dtype=torch.bool,
                )
                if drop_mask.any():
                    tensors["t5_encodings"][drop_mask] = self._empty_t5.to(device=device, dtype=dtype)
                    tensors["clip_encodings"][drop_mask] = self._empty_clip.to(device=device, dtype=dtype)

        return tensors


@dataclass
class FluxRawImageTextProcessor:
    config: dict[str, Any]

    def __post_init__(self):
        self.prompt_dropout_prob = float(self.config.get("prompt_dropout_prob", 0.0) or 0.0)
        self.img_size = int(self.config.get("img_size", 256) or 256)
        self.skip_low_resolution = bool(self.config.get("skip_low_resolution", True))

    def build(self):
        return

    def _process_image(self, image: Image.Image) -> torch.Tensor | None:
        width, height = image.size
        if self.skip_low_resolution and (width < self.img_size or height < self.img_size):
            return None

        if width == self.img_size and height == self.img_size:
            resized = image
        elif width >= height:
            new_width, new_height = math.ceil(self.img_size / height * width), self.img_size
            image = image.resize((new_width, new_height), Image.Resampling.BICUBIC)
            left = int(torch.randint(0, new_width - self.img_size + 1, (1,)).item())
            resized = image.crop((left, 0, left + self.img_size, self.img_size))
        else:
            new_width, new_height = self.img_size, math.ceil(self.img_size / width * height)
            image = image.resize((new_width, new_height), Image.Resampling.BICUBIC)
            lower = int(torch.randint(0, new_height - self.img_size + 1, (1,)).item())
            resized = image.crop((0, lower, self.img_size, lower + self.img_size))

        if resized.mode != "RGB":
            resized = resized.convert("RGB")
        np_img = np.array(resized).transpose((2, 0, 1))
        return torch.tensor(np_img).float() / 255.0 * 2.0 - 1.0

    @staticmethod
    def _is_host_prepared(batch: Any) -> bool:
        return (
            isinstance(batch, dict)
            and isinstance(batch.get("image"), torch.Tensor)
            and batch["image"].ndim == 4
        )

    def prepare_batch(self, *, batch: Any, device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
        host = batch if self._is_host_prepared(batch) else self.prepare_host_batch(batch)
        return {
            "image": host["image"].to(device=device, dtype=dtype, non_blocking=True),
            "prompts": host["prompts"],
        }

    def prepare_host_batch(self, batch: Any) -> dict[str, Any]:
        """Resize and crop on the host, leaving the device copy to ``prepare_batch``."""
        if self._is_host_prepared(batch):
            return batch
        if isinstance(batch, dict):
            batch = [batch]
        if not isinstance(batch, Sequence) or not batch:
            raise ValueError(
                f"FLUX raw prepare_batch expected non-empty sequence, got {type(batch).__name__}"
            )

        images: list[torch.Tensor] = []
        prompts: list[str] = []
        for sample in batch:
            image = self._process_image(sample["image"])
            if image is None:
                continue
            prompt = str(sample.get("prompt", ""))
            if self.prompt_dropout_prob > 0.0 and random.random() < self.prompt_dropout_prob:
                prompt = ""
            images.append(image)
            prompts.append(prompt)

        if not images:
            raise ValueError("FLUX raw batch contained no usable images after preprocessing")
        return {"image": torch.stack(images, dim=0), "prompts": prompts}
