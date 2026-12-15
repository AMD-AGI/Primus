###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Primus lifecycle wrapper for vision backend training."""

from __future__ import annotations

import os
from typing import Any

import torch.distributed as dist

from primus.backends.vision.registry import (
    get_dataset_builder,
    get_eval_dataset_builder,
    get_model_builder,
    get_trainer_builder,
)
from primus.backends.vision.trainers import mlperf_log
from primus.core.trainer.base_trainer import BaseTrainer
from primus.core.utils.module_utils import log_rank_0
from primus.core.utils.yaml_utils import nested_namespace_to_dict


def _as_dict(value: Any) -> dict:
    if isinstance(value, dict):
        return value
    return nested_namespace_to_dict(value)


def _eval_total_batches(trainer_args: dict) -> int:
    """Eval batches over all ranks. ``eval_batches`` (per rank) is the older setting and scales with the GPU count."""
    total = trainer_args.get("eval_total_batches")
    if total not in (None, "", 0):
        return int(total)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    per_rank = int(trainer_args.get("eval_batches", 2))
    log_rank_0(
        f"[Primus:Vision] eval_total_batches is not set; using eval_batches={per_rank} x {world} ranks. "
        "Set eval_total_batches so the eval set does not depend on the GPU count."
    )
    return per_rank * world


def _cache_cleared() -> bool:
    """Whether the launcher dropped the page cache before this run (``MLPERF_CACHE_CLEARED``).

    The trainer cannot do it itself: it needs root on the host, before any data is read.
    """
    return os.environ.get("MLPERF_CACHE_CLEARED", "").strip().lower() in {"1", "true", "yes", "on"}


def _log_submission(mllogger, trainer_args: dict, dataset_config: dict) -> None:
    c = mllogger.constants
    world = int(os.environ.get("WORLD_SIZE", "1"))
    accum = int(trainer_args.get("gradient_accumulation_steps", 1))
    mllogger.event(c.SUBMISSION_BENCHMARK, trainer_args.get("mlperf_benchmark") or "worldmirror")
    mllogger.event(c.SUBMISSION_ORG, os.environ.get("MLPERF_SUBMISSION_ORG", "reference_implementation"))
    mllogger.event(c.SUBMISSION_DIVISION, os.environ.get("MLPERF_DIVISION", c.CLOSED))
    mllogger.event(c.SUBMISSION_STATUS, os.environ.get("MLPERF_STATUS", c.ONPREM))
    mllogger.event(c.SUBMISSION_PLATFORM, os.environ.get("MLPERF_PLATFORM", f"{world}xGPU"))
    mllogger.event(c.SEED, trainer_args.get("seed"))
    from primus.backends.vision.data.worldmirror import (
        fixed_shape,
        global_batch_size,
        samples_per_epoch,
    )

    shape = fixed_shape(dataset_config)
    if shape is not None:
        views, width, height = shape
        mllogger.event(c.GLOBAL_BATCH_SIZE, global_batch_size(dataset_config, world, accum))
        if not dataset_config.get("train_datasets"):
            mllogger.event("samples_per_epoch", samples_per_epoch(dataset_config))
        mllogger.event("views_per_sample", views)
        mllogger.event("image_resolution", [width, height], metadata={"order": "width_height"})
    else:
        # Upper bound in images: the dynamic sampler fills each GPU with up to max_images_per_gpu photos.
        max_images = int(dataset_config.get("max_images_per_gpu", 24))
        mllogger.event(
            c.GLOBAL_BATCH_SIZE,
            max_images * world * accum,
            metadata={"unit": "images", "kind": "max_per_step"},
        )
    mllogger.event(c.GRADIENT_ACCUMULATION_STEPS, accum)
    # opt_base_learning_rate and opt_adamw_weight_decay come from the built optimizer (the trainer logs
    # them before init_stop), because the model can set both per parameter group.
    mllogger.event(c.OPT_NAME, "adamw")
    mllogger.event(c.OPT_ADAMW_BETA_1, float(trainer_args.get("adam_beta1", 0.9)))
    mllogger.event(c.OPT_ADAMW_BETA_2, float(trainer_args.get("adam_beta2", 0.95)))
    mllogger.event(c.OPT_ADAMW_EPSILON, float(trainer_args.get("adam_epsilon", 1.0e-8)))
    mllogger.event(c.OPT_LR_WARMUP_STEPS, int(trainer_args.get("warmup_steps", 0)))
    mllogger.event(c.OPT_GRADIENT_CLIP_NORM, float(trainer_args.get("max_grad_norm", 1.0)))
    mllogger.event(
        "opt_lr_schedule_steps", int(trainer_args.get("lr_schedule_steps") or trainer_args["max_steps"])
    )
    mllogger.event("eval_total_batches", _eval_total_batches(trainer_args))
    if trainer_args.get("target_metric"):
        mllogger.event(
            "target_quality",
            float(trainer_args["target_value"]),
            metadata={
                "metric": trainer_args["target_metric"],
                "mode": trainer_args.get("target_mode", "min"),
            },
        )


def _seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and torch the way Lightning's ``seed_everything`` does.

    Every rank gets the same seed. The model is built after this call, so the
    random draws made while building it match the WorldMirror trainer's order.
    """
    import random

    import numpy as np
    import torch

    os.environ["PL_GLOBAL_SEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_distributed(local_rank: int) -> None:
    """Join the torchrun process group before data samplers are built."""
    import torch

    world = int(os.environ.get("WORLD_SIZE", "1"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        if not dist.is_initialized() and (world > 1 or "RANK" in os.environ):
            dist.init_process_group(backend="nccl")
        return
    if world > 1 and not dist.is_initialized():
        dist.init_process_group(backend="gloo")


class VisionPretrainTrainer(BaseTrainer):
    """Build a registered vision model and run the Primus training loop."""

    def __init__(self, backend_args: Any, *args, **kwargs):
        super().__init__(backend_args=backend_args, *args, **kwargs)
        self.vision_trainer = None

    def setup(self):
        trainer_args = _as_dict(self.backend_args.trainer).get("args", {})
        backend = str(trainer_args.get("attention_backend") or "aiter").strip().lower()
        if backend in {"flash_attn_aiter", "aiter"}:
            backend = "aiter"
        os.environ["VISION_ATTN_BACKEND"] = backend
        os.environ["WORLD_MIRROR_ATTN_BACKEND"] = backend
        log_rank_0(f"[Primus:Vision] attention_backend={backend}")

    def init(self):
        model_cfg = _as_dict(self.backend_args.model)
        dataset_cfg = _as_dict(self.backend_args.dataset)
        trainer_cfg = _as_dict(self.backend_args.trainer)
        trainer_args = trainer_cfg["args"]
        mllogger = mlperf_log.configure(trainer_args)
        if mllogger.enabled:
            mllogger.event(mllogger.constants.CACHE_CLEAR, _cache_cleared())
            mllogger.start(mllogger.constants.INIT_START)
        seed = trainer_args.get("seed")
        if seed is not None:
            _seed_everything(int(seed))

        ensure_distributed(self.local_rank)
        if mllogger.enabled:
            _log_submission(mllogger, trainer_args, dataset_cfg["config"])
        # WorldMirror's logger reads Lightning's rank. Primus does not start a Lightning Trainer.
        from lightning_utilities.core.rank_zero import rank_zero_only

        if getattr(rank_zero_only, "rank", None) is None:
            rank_zero_only.rank = int(os.environ.get("RANK", "0"))
        model_name = model_cfg["name"]
        dataset_name = dataset_cfg["name"]
        trainer_name = trainer_cfg["name"]
        log_rank_0(
            f"[Primus:Vision] Building model={model_name}, dataset={dataset_name}, trainer={trainer_name}"
        )
        model = get_model_builder(model_name)(model_cfg["config"])
        dataset, processor = get_dataset_builder(dataset_name)(dataset_cfg["config"])
        eval_dataset = None
        if int(trainer_args.get("eval_steps", 0) or 0) > 0:
            eval_builder = get_eval_dataset_builder(dataset_name)
            if eval_builder is None:
                log_rank_0(f"[Primus:Vision] dataset {dataset_name!r} has no eval data builder")
            else:
                eval_dataset = eval_builder(dataset_cfg["config"], _eval_total_batches(trainer_args))
                if eval_dataset is None:
                    log_rank_0("[Primus:Vision] eval_steps is set but no validation data is configured")
        self.vision_trainer = get_trainer_builder(trainer_name)(
            model=model,
            dataset=dataset,
            processor=processor,
            trainer_args=trainer_args,
            eval_dataset=eval_dataset,
        )

    def train(self):
        if self.vision_trainer is None:
            raise RuntimeError("VisionPretrainTrainer.init() must be called before train().")
        self.vision_trainer.train()

    def cleanup(self, on_error: bool = False):
        try:
            if dist.is_available() and dist.is_initialized():
                dist.destroy_process_group()
        except Exception as exc:
            log_rank_0(f"[Primus:Vision] distributed cleanup failed: {exc}")
