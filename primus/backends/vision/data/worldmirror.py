###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Hypersim loader for WorldMirror, using the in-tree sampler."""

from __future__ import annotations

import os

_EVAL_DATA_SEED = 1234
# Training samples drawn per epoch (with replacement). The fixed-shape default is 2^7 x 3, so every
# global batch of the form 2^a or 3 x 2^a up to 384 divides it and no step is short.
_DYNAMIC_SAMPLES_PER_EPOCH = 400
_FIXED_SAMPLES_PER_EPOCH = 384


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
        f"{samples_per_epoch(dataset_config)} @ HyperSim_Multi(split='train', "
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


def _data_seed(dataset_config: dict) -> int:
    seed = dataset_config.get("seed", os.environ.get("DATA_SEED") or None)
    return int(seed) if seed not in (None, "") else 0


def fixed_shape(dataset_config: dict) -> tuple[int, int, int] | None:
    """``(views, width, height)`` when the config pins the input shape, None for the dynamic sampler."""
    views = int(dataset_config.get("fixed_num_views") or 0)
    if views <= 0:
        return None
    width, height = (int(side) for side in (dataset_config.get("fixed_resolution") or [518, 392]))
    patch = int(dataset_config.get("patch_size", 14))
    if width <= 0 or height <= 0 or width % patch or height % patch:
        raise ValueError(
            f"fixed_resolution {width}x{height} must be positive multiples of the {patch}-pixel patch."
        )
    max_images = int(dataset_config.get("max_images_per_gpu", 24))
    min_views = int(dataset_config.get("min_num_of_views", 2))
    if not min_views <= views <= max_images:
        raise ValueError(
            f"fixed_num_views={views} must be between {min_views} and max_images_per_gpu={max_images}."
        )
    return views, width, height


def samples_per_epoch(dataset_config: dict) -> int:
    configured = dataset_config.get("samples_per_epoch")
    if configured not in (None, "", 0):
        return int(configured)
    return _FIXED_SAMPLES_PER_EPOCH if fixed_shape(dataset_config) else _DYNAMIC_SAMPLES_PER_EPOCH


def _world_and_accum(dataset_config: dict, world: int | None, accum: int | None) -> tuple[int, int]:
    world = int(world if world is not None else os.environ.get("WORLD_SIZE", "1"))
    accum = int(accum if accum is not None else dataset_config.get("gradient_accumulation_steps") or 1)
    return max(world, 1), max(accum, 1)


def samples_per_gpu(dataset_config: dict, world: int | None = None, accum: int | None = None) -> int | None:
    """Samples in every per-GPU training batch with a fixed shape, None when the dynamic sampler varies it.

    With ``global_batch_size`` set it is ``global_batch_size / (GPUs x gradient_accumulation_steps)``;
    otherwise as many samples as fit in ``max_images_per_gpu``.
    """
    shape = fixed_shape(dataset_config)
    gbs = dataset_config.get("global_batch_size")
    if shape is None:
        if gbs not in (None, "", 0):
            raise ValueError("global_batch_size needs a fixed input shape (fixed_num_views > 0).")
        return None
    views = shape[0]
    max_images = int(dataset_config.get("max_images_per_gpu", 24))
    if gbs in (None, "", 0):
        return max_images // views
    gbs = int(gbs)
    world, accum = _world_and_accum(dataset_config, world, accum)
    if gbs % (world * accum):
        raise ValueError(
            f"global_batch_size={gbs} is not divisible by {world} GPUs x {accum} accumulation steps."
        )
    per_gpu = gbs // (world * accum)
    if per_gpu * views > max_images:
        raise ValueError(
            f"global_batch_size={gbs} needs {per_gpu} samples x {views} views = {per_gpu * views} images per GPU, "
            f"more than max_images_per_gpu={max_images}. Use more GPUs or gradient accumulation."
        )
    return per_gpu


def global_batch_size(dataset_config: dict, world: int | None = None, accum: int | None = None) -> int | None:
    per_gpu = samples_per_gpu(dataset_config, world, accum)
    if per_gpu is None:
        return None
    world, accum = _world_and_accum(dataset_config, world, accum)
    return per_gpu * world * accum


def check_full_steps(epoch_samples: int, per_gpu: int, world: int) -> None:
    """Raise unless an epoch splits into whole per-GPU batches on every GPU, so no step is short."""
    if epoch_samples % world or (epoch_samples // world) % per_gpu:
        valid = [b for b in range(world, epoch_samples + 1, world) if epoch_samples % b == 0]
        fix = (
            f"values that do on {world} GPUs: {valid}."
            if valid
            else f"none does on {world} GPUs; use a GPU count that divides it, or change samples_per_epoch."
        )
        raise ValueError(
            f"{epoch_samples} samples per epoch over {world} GPUs x {per_gpu} samples per step leaves a short "
            f"last step every epoch. The global batch per step (global_batch_size / gradient_accumulation_steps) "
            f"must divide samples_per_epoch={epoch_samples}; {fix}"
        )


def _batch_sampler(
    dataset,
    dataset_config: dict,
    shuffle: bool,
    seed: int,
    num_replicas: int,
    rank: int,
    batch_size: int | None = None,
):
    """The WorldMirror batch sampler, shared by the training and the held-out loader.

    ``batch_size`` fixes the samples per batch (fixed shape only); None fills ``max_images_per_gpu``.
    """
    from primus.backends.vision.worldmirror.training.data.sampler.dynamic_sampler import (
        DynamicBatchSampler,
        DynamicDistributedSampler,
    )

    # Pass the replica count explicitly so a single process does not need torch.distributed.
    sampler = DynamicDistributedSampler(
        dataset,
        num_replicas=num_replicas,
        rank=rank,
        shuffle=shuffle,
        seed=seed,
    )
    max_images = int(dataset_config.get("max_images_per_gpu", 24))
    aspect_range = list(dataset_config.get("aspect_ratios") or [0.5, 2.0])
    pixel_range = list(dataset_config.get("num_pixels_range") or [100000, 250000])
    shape = fixed_shape(dataset_config)
    views = None
    if shape is not None:
        views, width, height = shape
        # The dataset floors each side to the patch grid after a float square root, so aim at the
        # middle of the patch cell: an exact target can round down to one patch less.
        half = int(dataset_config.get("patch_size", 14)) / 2.0
        aspect_range = [(width + half) / (height + half)] * 2
        pixels = int((width + half) * (height + half))
        pixel_range = [pixels, pixels]
    return DynamicBatchSampler(
        sampler,
        int(dataset_config.get("min_num_of_views", 2)),
        max_images,
        seed=seed,
        max_img_per_gpu=max_images,
        aspect_ratio_range=aspect_range,
        num_pixels_range=pixel_range,
        fixed_view_count=views,
        fixed_batch_size=batch_size if views is not None else None,
    )


def build_worldmirror_dataset(dataset_config: dict):
    from torch.utils.data import DataLoader

    expression = _train_expression(dataset_config)
    dataset = eval(  # noqa: S307 - same dataset expression WorldMirror resolves from its config
        expression, _expression_namespace()
    )
    world = int(os.environ.get("WORLD_SIZE", "1"))
    per_gpu = samples_per_gpu(dataset_config, world)
    if per_gpu is not None:
        check_full_steps(len(dataset), per_gpu, world)
    batch_sampler = _batch_sampler(
        dataset,
        dataset_config,
        shuffle=True,
        seed=_data_seed(dataset_config),
        num_replicas=world,
        rank=int(os.environ.get("RANK", "0")),
        batch_size=per_gpu,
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
    # Its own seed, not data.seed, so runs with different training seeds score on the same frames.
    seed = int(dataset_config.get("val_seed", _EVAL_DATA_SEED))
    # No augmentation and no random crop, so a validation sample is the same on every pass.
    return (
        f"HyperSim_Multi(split='test', num_views={views}, "
        f"transform=ImageAugmentation(apply_aug=False), ROOT={root!r}, seed={seed})"
    )


def build_worldmirror_eval_dataset(dataset_config: dict, num_batches: int):
    """The whole fixed list of validation batches, or None without validation data.

    ``num_batches`` is the total over all ranks. Every rank builds the same list, with the same
    sampler the training loader uses (the fixed shape when one is set, otherwise views 2 to
    ``max_images_per_gpu`` and the same aspect and pixel ranges) run as a single unshuffled replica
    with the eval seed, so the list does not depend on the
    number of GPUs. ``global_batch_size`` does not apply: each held-out batch fills ``max_images_per_gpu``,
    so the held-out set is the same whatever the training batch. The trainer splits it across ranks and
    reuses it at every eval step. The held-out directory must not share scenes with the training directory.
    """
    import itertools

    from torch.utils.data import DataLoader

    expression = _eval_expression(dataset_config)
    if expression is None or num_batches <= 0:
        return None

    dataset = eval(expression, _expression_namespace())  # noqa: S307 - same mechanism as training
    batch_sampler = _batch_sampler(
        dataset,
        dataset_config,
        shuffle=False,
        seed=int(dataset_config.get("val_seed", _EVAL_DATA_SEED)),
        num_replicas=1,
        rank=0,
    )
    workers = int(dataset_config.get("val_num_workers", min(int(dataset_config.get("num_workers", 4)), 4)))
    loader = DataLoader(dataset, batch_sampler=batch_sampler, num_workers=workers, pin_memory=False)
    batches = list(itertools.islice(loader, int(num_batches)))
    if not batches:
        raise RuntimeError(f"Validation data produced no batches: {expression}")
    return batches
