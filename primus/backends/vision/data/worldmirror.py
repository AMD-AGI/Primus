###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Hypersim loader for WorldMirror, using the in-tree sampler."""

from __future__ import annotations

import os


def _transform(dataset_config: dict) -> str:
    # WM_AUG=0 turns augmentation off so a loss comparison sees the same pixels as the
    # official trainer. The default keeps the WorldMirror color jitter.
    enabled = str(dataset_config.get("augment", os.environ.get("WM_AUG", "1"))).lower() not in {
        "0",
        "false",
        "no",
    }
    return (
        "ImageAugmentation(apply_aug="
        + ("True" if enabled else "False")
        + ", color_jitter={'brightness': 0.5, 'contrast': 0.5, "
        "'saturation': 0.5, 'hue': 0.1, 'p': 0.9}, gray_scale=True, gau_blur=False)"
    )


def _train_expression(dataset_config: dict) -> str:
    configured = dataset_config.get("train_datasets")
    if configured:
        if isinstance(configured, (list, tuple)):
            return " + ".join(str(item) for item in configured)
        return str(configured)
    root = str(dataset_config.get("hypersim_dir") or "").strip()
    if not root:
        raise ValueError("Set HYPERSIM_DIR or data.hypersim_dir for WorldMirror.")
    views = int(dataset_config.get("max_images_per_gpu", 24))
    # DATA_SEED makes the frame choice inside a scene depend on the sample index
    # (seed + index) instead of whichever worker happens to load it.
    seed = dataset_config.get("seed", os.environ.get("DATA_SEED") or None)
    seed_arg = f", seed={int(seed)}" if seed not in (None, "") else ""
    return (
        "400 @ HyperSim_Multi(split='train', "
        f"num_views={views}, aug_crop=0.77, transform={_transform(dataset_config)}, "
        f"ROOT={root!r}{seed_arg})"
    )


def _expression_namespace() -> dict:
    """Names a dataset expression can use (HyperSim_Multi, FrameFolder_Multi, ImageAugmentation)."""
    from primus.backends.vision.worldmirror.training.data.train.frame_folder import (
        FrameFolder_Multi,
    )
    from primus.backends.vision.worldmirror.training.data.train.hypersim import (
        HyperSim_Multi,
    )
    from primus.backends.vision.worldmirror.training.utils.image import (
        ImageAugmentation,
    )

    return {
        "__builtins__": __builtins__,
        "HyperSim_Multi": HyperSim_Multi,
        "FrameFolder_Multi": FrameFolder_Multi,
        "ImageAugmentation": ImageAugmentation,
    }


def build_worldmirror_dataset(dataset_config: dict):
    from torch.utils.data import DataLoader

    from primus.backends.vision.worldmirror.training.data.sampler.dynamic_sampler import (
        DynamicBatchSampler,
        DynamicDistributedSampler,
    )

    expression = _train_expression(dataset_config)
    dataset = eval(  # noqa: S307 - same dataset expression WorldMirror resolves from its config
        expression, _expression_namespace()
    )
    # Pass the replica count explicitly so a single process does not need torch.distributed.
    sampler = DynamicDistributedSampler(
        dataset,
        num_replicas=int(os.environ.get("WORLD_SIZE", "1")),
        rank=int(os.environ.get("RANK", "0")),
        shuffle=True,
    )
    max_images = int(dataset_config.get("max_images_per_gpu", 24))
    batch_sampler = DynamicBatchSampler(
        sampler,
        int(dataset_config.get("min_num_of_views", 2)),
        max_images,
        max_img_per_gpu=max_images,
        aspect_ratio_range=list(dataset_config.get("aspect_ratios") or [0.5, 2.0]),
        num_pixels_range=list(dataset_config.get("num_pixels_range") or [100000, 250000]),
    )
    workers = int(dataset_config.get("num_workers", 4))
    loader = DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
    )
    if hasattr(dataset, "set_epoch"):
        dataset.set_epoch(0)
    return loader, None


def _eval_expression(dataset_config: dict) -> str | None:
    """Dataset expression for the held-out set, or None when no validation data is configured."""
    configured = dataset_config.get("val_datasets")
    if configured:
        if isinstance(configured, (list, tuple)):
            return " + ".join(str(item) for item in configured)
        return str(configured)
    root = str(dataset_config.get("val_hypersim_dir") or "").strip()
    if not root:
        return None
    views = int(dataset_config.get("max_images_per_gpu", 24))
    seed = dataset_config.get("seed", os.environ.get("DATA_SEED") or None)
    seed_arg = f", seed={int(seed)}" if seed not in (None, "") else ""
    # No augmentation and no random crop, so a validation sample is the same on every pass.
    return (
        f"HyperSim_Multi(split='test', num_views={views}, "
        f"transform=ImageAugmentation(apply_aug=False), ROOT={root!r}{seed_arg})"
    )


def build_worldmirror_eval_dataset(dataset_config: dict, num_batches: int):
    """Fixed list of validation batches for this rank, or None without validation data.

    The batches are read once, up front, with the same dynamic sampler the training loader uses
    (views 2 to ``max_images_per_gpu``, the same aspect and pixel ranges). The sampler is unshuffled
    and seeded, so every run and every rank-by-rank pass draws the same batches, and the trainer
    reuses them at every eval step. The held-out directory must not share scenes with the
    training directory.
    """
    import itertools

    from torch.utils.data import DataLoader

    expression = _eval_expression(dataset_config)
    if expression is None or num_batches <= 0:
        return None

    from primus.backends.vision.worldmirror.training.data.sampler.dynamic_sampler import (
        DynamicBatchSampler,
        DynamicDistributedSampler,
    )

    dataset = eval(expression, _expression_namespace())  # noqa: S307 - same mechanism as training
    sampler = DynamicDistributedSampler(
        dataset,
        num_replicas=int(os.environ.get("WORLD_SIZE", "1")),
        rank=int(os.environ.get("RANK", "0")),
        shuffle=False,
    )
    max_images = int(dataset_config.get("max_images_per_gpu", 24))
    batch_sampler = DynamicBatchSampler(
        sampler,
        int(dataset_config.get("min_num_of_views", 2)),
        max_images,
        max_img_per_gpu=max_images,
        aspect_ratio_range=list(dataset_config.get("aspect_ratios") or [0.5, 2.0]),
        num_pixels_range=list(dataset_config.get("num_pixels_range") or [100000, 250000]),
    )
    workers = int(dataset_config.get("val_num_workers", min(int(dataset_config.get("num_workers", 4)), 4)))
    loader = DataLoader(dataset, batch_sampler=batch_sampler, num_workers=workers, pin_memory=False)
    batches = list(itertools.islice(loader, int(num_batches)))
    if not batches:
        raise RuntimeError(f"Validation data produced no batches: {expression}")
    return batches
