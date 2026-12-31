###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""WAI multi-view dataset loader for MapAnything in the Primus vision backend."""

from __future__ import annotations

import itertools
import os
from typing import Any

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

_DEFAULT_MAX_IMAGES_PER_GPU = 48
_DEFAULT_NUM_VIEWS = 4
_DEFAULT_RESOLUTION = (518, 392)


def _max_images(dataset_config: dict[str, Any]) -> int:
    return int(dataset_config.get("max_images_per_gpu", _DEFAULT_MAX_IMAGES_PER_GPU))


def _dataset_namespace() -> dict[str, Any]:
    from primus.backends.vision.mapanything import datasets as ma_datasets

    return {
        "__builtins__": __builtins__,
        **{name: getattr(ma_datasets, name) for name in dir(ma_datasets) if not name.startswith("_")},
    }


def _default_dataset_expression(dataset_config: dict[str, Any], *, split: str) -> str | None:
    root = str(
        dataset_config.get("val_root_data_dir" if split != "train" else "root_data_dir")
        or dataset_config.get("root_data_dir")
        or ""
    ).strip()
    if not root:
        return None
    metadata_dir = str(dataset_config.get("metadata_dir") or "").strip()
    if not metadata_dir:
        raise ValueError("Set data.metadata_dir (WAI dataset_metadata_dir) for MapAnything.")

    dataset_cls = str(dataset_config.get("dataset_class") or "BlendedMVSWAI").strip()
    num_views = int(dataset_config.get("num_views", _DEFAULT_NUM_VIEWS))
    variable_num_views = split == "train" and bool(dataset_config.get("variable_num_views", True))
    resolution = dataset_config.get("resolution") or _DEFAULT_RESOLUTION
    if isinstance(resolution, list) and len(resolution) == 2 and all(isinstance(x, int) for x in resolution):
        resolution = tuple(resolution)
    data_norm_type = str(dataset_config.get("data_norm_type", "dinov2"))
    aug_crop = int(dataset_config.get("aug_crop", 16)) if split == "train" else 0
    transform = (
        str(dataset_config.get("transform", "colorjitter+grayscale+gaublur"))
        if split == "train"
        else "imgnorm"
    )
    covisibility_thres = float(dataset_config.get("covisibility_thres", 0.25))
    # Fixed per-sample seed: without it view sampling and augmentation depend on torch.initial_seed()
    # of each DataLoader worker, so two runs see different views for the same scene order.
    sample_seed = int(dataset_config.get("seed", 42))
    samples = dataset_config.get("samples_per_epoch")
    prefix = f"{int(samples)} @ " if (split == "train" and samples not in (None, "", 0)) else ""
    return (
        f"{prefix}{dataset_cls}("
        f"split={split!r}, "
        f"resolution={resolution!r}, "
        f"principal_point_centered=True, "
        f"aug_crop={aug_crop}, "
        f"transform={transform!r}, "
        f"data_norm_type={data_norm_type!r}, "
        f"ROOT={root!r}, "
        f"dataset_metadata_dir={metadata_dir!r}, "
        f"variable_num_views={variable_num_views!r}, "
        f"num_views={num_views}, "
        f"covisibility_thres={covisibility_thres}, "
        f"seed={sample_seed})"
    )


def _train_expression(dataset_config: dict[str, Any]) -> str:
    configured = dataset_config.get("train_datasets")
    if configured:
        if isinstance(configured, (list, tuple)):
            return " + ".join(str(item) for item in configured)
        return str(configured)
    expr = _default_dataset_expression(dataset_config, split="train")
    if not expr:
        raise ValueError("Set data.train_datasets or data.root_data_dir + data.metadata_dir for MapAnything.")
    return expr


def _eval_expression(dataset_config: dict[str, Any]) -> str | None:
    configured = dataset_config.get("val_datasets") or dataset_config.get("test_datasets")
    if configured:
        if isinstance(configured, (list, tuple)):
            return " + ".join(str(item) for item in configured)
        return str(configured)
    if not dataset_config.get("val_root_data_dir"):
        return None
    return _default_dataset_expression(dataset_config, split="val")


def mlperf_batch_events(
    dataset_config: dict[str, Any], world: int, accum: int
) -> list[tuple[str, object, dict | None]]:
    """Describe MapAnything's dynamic image-budget batch to the MLPerf log."""
    return [
        (
            "global_batch_size",
            _max_images(dataset_config) * world * accum,
            {"unit": "images", "kind": "max_per_step"},
        )
    ]


def build_mapanything_dataset(dataset_config: dict[str, Any]):
    from primus.backends.vision.mapanything.datasets import get_train_data_loader

    expression = _train_expression(dataset_config)
    dataset = eval(expression, _dataset_namespace())  # noqa: S307 - same dataset expression as upstream
    loader = get_train_data_loader(
        dataset=dataset,
        max_num_of_imgs_per_gpu=_max_images(dataset_config),
        num_workers=int(dataset_config.get("num_workers", 4)),
        shuffle=True,
        drop_last=True,
        pin_mem=True,
    )
    if hasattr(dataset, "set_epoch"):
        dataset.set_epoch(0)
    return loader, None


def build_mapanything_eval_dataset(dataset_config: dict[str, Any], num_batches: int):
    """Build a fixed, deterministic list of validation batches shared across ranks."""
    from torch.utils.data import DataLoader, SequentialSampler

    expression = _eval_expression(dataset_config)
    if expression is None or num_batches <= 0:
        return None

    dataset = eval(expression, _dataset_namespace())  # noqa: S307 - same dataset expression as upstream
    num_views = max(int(dataset_config.get("num_views", _DEFAULT_NUM_VIEWS)), 1)
    batch_size = max(
        int(dataset_config.get("val_batch_size") or (_max_images(dataset_config) // num_views)), 1
    )
    workers = int(dataset_config.get("val_num_workers", min(int(dataset_config.get("num_workers", 4)), 4)))
    # Single unshuffled replica so every rank materializes the identical eval batch list.
    loader = DataLoader(
        dataset,
        sampler=SequentialSampler(dataset),
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=False,
        drop_last=False,
    )
    batches = list(itertools.islice(loader, int(num_batches)))
    if not batches:
        raise RuntimeError(f"MapAnything validation data produced no batches: {expression}")
    return batches
