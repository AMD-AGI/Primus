###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Hypersim loader for WorldMirror, using the in-tree sampler."""

from __future__ import annotations

import os

_EVAL_DATA_SEED = 1234
# Training samples drawn per epoch (with replacement). The fixed-shape default is 2^7 x 3, so the
# global batches 16, 24, 32, 48, 64, 96, 128, 192 and 384 all divide it and no step is short.
_DYNAMIC_SAMPLES_PER_EPOCH = 400
_FIXED_SAMPLES_PER_EPOCH = 384
_DEFAULT_MAX_IMAGES_PER_GPU = 24
_DEFAULT_PATCH_SIZE = 14
_DEFAULT_FIXED_RESOLUTION = (518, 392)


def _optional_positive_int(dataset_config: dict, key: str) -> int | None:
    """``dataset_config[key]`` as a positive int; None when unset, empty or 0 (an empty env substitution)."""
    value = dataset_config.get(key)
    if value in (None, ""):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a whole number, got {value!r}.") from None
    if number < 0:
        raise ValueError(f"{key} must be positive, got {number}.")
    return number or None


def _max_images(dataset_config: dict) -> int:
    return int(dataset_config.get("max_images_per_gpu", _DEFAULT_MAX_IMAGES_PER_GPU))


def _patch_size(dataset_config: dict) -> int:
    return int(dataset_config.get("patch_size", _DEFAULT_PATCH_SIZE))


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
    views = _max_images(dataset_config)
    # DATA_SEED makes the frame choice inside a scene depend on the sample index
    # (seed + index) instead of whichever worker happens to load it.
    seed = _configured_seed(dataset_config)
    seed_arg = f", seed={seed}" if seed is not None else ""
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


def _configured_seed(dataset_config: dict) -> int | None:
    """``data.seed``, else ``DATA_SEED``, else None."""
    seed = dataset_config.get("seed", os.environ.get("DATA_SEED") or None)
    return int(seed) if seed not in (None, "") else None


def _data_seed(dataset_config: dict) -> int:
    seed = _configured_seed(dataset_config)
    return 0 if seed is None else seed


def fixed_shape(dataset_config: dict) -> tuple[int, int, int] | None:
    """``(views, width, height)`` when the config pins the input shape, None for the dynamic sampler."""
    views = _optional_positive_int(dataset_config, "fixed_num_views")
    if views is None:
        return None
    resolution = list(dataset_config.get("fixed_resolution") or _DEFAULT_FIXED_RESOLUTION)
    if len(resolution) != 2:
        raise ValueError(f"fixed_resolution must be [width, height], got {resolution!r}.")
    width, height = (int(side) for side in resolution)
    patch = _patch_size(dataset_config)
    if width <= 0 or height <= 0 or width % patch or height % patch:
        raise ValueError(
            f"fixed_resolution {width}x{height} must be positive multiples of the {patch}-pixel patch."
        )
    max_images = _max_images(dataset_config)
    min_views = int(dataset_config.get("min_num_of_views", 2))
    if not min_views <= views <= max_images:
        raise ValueError(
            f"fixed_num_views={views} must be between {min_views} and max_images_per_gpu={max_images}."
        )
    return views, width, height


def samples_per_epoch(dataset_config: dict) -> int:
    configured = _optional_positive_int(dataset_config, "samples_per_epoch")
    if configured is not None:
        return configured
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
    gbs = _optional_positive_int(dataset_config, "global_batch_size")
    if shape is None:
        if gbs is not None:
            raise ValueError("global_batch_size needs a fixed input shape (fixed_num_views > 0).")
        return None
    views = shape[0]
    max_images = _max_images(dataset_config)
    if gbs is None:
        return max_images // views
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


def mlperf_batch_events(
    dataset_config: dict, world: int, accum: int
) -> list[tuple[str, object, dict | None]]:
    """The MLPerf log's batch description, as ``(key, value, metadata)``."""
    shape = fixed_shape(dataset_config)
    if shape is None:
        # Upper bound in images: the dynamic sampler fills each GPU with up to max_images_per_gpu photos.
        return [
            (
                "global_batch_size",
                _max_images(dataset_config) * world * accum,
                {"unit": "images", "kind": "max_per_step"},
            )
        ]
    views, width, height = shape
    events = [("global_batch_size", global_batch_size(dataset_config, world, accum), None)]
    if not dataset_config.get("train_datasets"):
        events.append(("samples_per_epoch", samples_per_epoch(dataset_config), None))
    events.append(("views_per_sample", views, None))
    events.append(("image_resolution", [width, height], {"order": "width_height"}))
    return events


def check_full_steps(
    epoch_samples: int, per_gpu: int, world: int, accum: int = 1, max_per_gpu: int | None = None
) -> None:
    """Raise unless an epoch splits into whole optimizer steps, so no step is short or crosses epochs.

    ``max_per_gpu`` (samples that fit on one GPU) limits the batch sizes the error message suggests.
    """
    accum = max(int(accum), 1)
    step = per_gpu * world * accum
    if epoch_samples % step:
        unit = world * accum
        valid = [
            b
            for b in range(unit, epoch_samples + 1, unit)
            if epoch_samples % b == 0 and (max_per_gpu is None or b // unit <= max_per_gpu)
        ]
        setup = f"{world} GPUs x {accum} accumulation steps"
        fix = (
            f"global_batch_size values that do with {setup}: {valid}."
            if valid
            else f"none does with {setup}; change the GPU count, gradient_accumulation_steps or samples_per_epoch."
        )
        raise ValueError(
            f"{epoch_samples} samples per epoch is not a whole number of optimizer steps of {step} samples "
            f"({setup} x {per_gpu} samples per GPU), so a step would be short or cross an epoch. "
            f"global_batch_size must divide samples_per_epoch={epoch_samples}; {fix}"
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
    max_images = _max_images(dataset_config)
    aspect_range = list(dataset_config.get("aspect_ratios") or [0.5, 2.0])
    pixel_range = list(dataset_config.get("num_pixels_range") or [100000, 250000])
    shape = fixed_shape(dataset_config)
    views = None
    if shape is not None:
        views, width, height = shape
        # The dataset floors each side to the patch grid after a float square root, so aim at the
        # middle of the patch cell: an exact target can round down to one patch less.
        half = _patch_size(dataset_config) / 2.0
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
    world, accum = _world_and_accum(dataset_config, None, None)
    per_gpu = samples_per_gpu(dataset_config, world, accum)
    if per_gpu is not None:
        views = fixed_shape(dataset_config)[0]
        check_full_steps(len(dataset), per_gpu, world, accum, _max_images(dataset_config) // views)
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
    views = _max_images(dataset_config)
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
