###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""DDP and FSDP2 training loop for vision models.

The model owns its forward and loss. This loop owns the device, the data
parallel wrapper, the optimizer, the schedule, the checkpoint, and the log.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from primus.backends.vision.trainers import mlperf_log
from primus.backends.vision.trainers.schedule import lr_factor
from primus.core.utils.module_utils import log_rank_0


def _log(message: str) -> None:
    try:
        log_rank_0(message)
    except Exception:
        if int(os.environ.get("RANK", "0")) == 0:
            print(message)


def _rank() -> int:
    return mlperf_log.rank()


def _sync_device() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _images_per_gpu(batch: Any) -> int:
    """Count images on this rank the way the WorldMirror step callback does."""
    if isinstance(batch, (list, tuple)) and batch and isinstance(batch[0], dict):
        image = batch[0].get("img", batch[0].get("images"))
        if torch.is_tensor(image) and image.ndim >= 4:
            return int(image.shape[0]) * len(batch)
        if torch.is_tensor(image):
            return len(batch)
    if isinstance(batch, dict):
        image = batch.get("img", batch.get("images"))
        if torch.is_tensor(image) and image.ndim == 5:
            return int(image.shape[0] * image.shape[1])
        if torch.is_tensor(image) and image.ndim == 4:
            return int(image.shape[0])
    return 0


def _samples_per_gpu(batch: Any) -> int:
    """Multi-view samples on this rank (one sample is one group of photos of one scene)."""
    if isinstance(batch, (list, tuple)) and batch and isinstance(batch[0], dict):
        image = batch[0].get("img", batch[0].get("images"))
        return int(image.shape[0]) if torch.is_tensor(image) and image.ndim >= 4 else 1
    if isinstance(batch, dict):
        image = batch.get("img", batch.get("images"))
        if torch.is_tensor(image) and image.ndim >= 4:
            return int(image.shape[0])
        return 1 if torch.is_tensor(image) else 0
    return 0


def _world() -> int:
    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


def _unwrap(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if isinstance(model, DDP) else model


_as_bool = mlperf_log.as_bool


def _matmul_precision() -> tuple[str, str, str]:
    """The legacy fp32 matmul precision, then the CUDA and oneDNN ones."""
    cuda, mkldnn = torch.backends.cuda.matmul, torch.backends.mkldnn.matmul
    backends = (cuda.fp32_precision, mkldnn.fp32_precision)
    # The legacy getter raises while the backends disagree with it; "ieee" never does.
    cuda.fp32_precision = mkldnn.fp32_precision = "ieee"
    legacy = torch.get_float32_matmul_precision()
    cuda.fp32_precision, mkldnn.fp32_precision = backends
    return (legacy, *backends)


def _set_matmul_precision(legacy: str, cuda: str, mkldnn: str) -> None:
    # The legacy setter also overwrites both backends.
    torch.set_float32_matmul_precision(legacy)
    torch.backends.cuda.matmul.fp32_precision = cuda
    torch.backends.mkldnn.matmul.fp32_precision = mkldnn


def _read_metrics(module: torch.nn.Module) -> dict[str, float]:
    """Scalar entries of ``module.last_metrics`` as plain floats."""
    metrics: dict[str, float] = {}
    for key, value in getattr(module, "last_metrics", {}).items():
        if torch.is_tensor(value):
            if value.numel() == 1:
                metrics[key] = float(value.detach().float().cpu())
        elif isinstance(value, (int, float)):
            metrics[key] = float(value)
    return metrics


def _mean_across_ranks(values: dict[str, float]) -> dict[str, float]:
    """Average each key over the ranks that report it. Every rank must call this."""
    if _world() <= 1:
        return dict(values)
    gathered: list[Any] = [None] * _world()
    dist.all_gather_object(gathered, dict(values))
    merged: dict[str, float] = {}
    for key in sorted({key for item in gathered for key in item}):
        reported = [item[key] for item in gathered if key in item]
        merged[key] = sum(reported) / len(reported)
    return merged


def _sum_across_ranks(sums: dict[str, float], counts: dict[str, int]) -> tuple[dict, dict]:
    """Per-key sums and counts over all ranks. Every rank must call this."""
    if _world() <= 1:
        return dict(sums), dict(counts)
    gathered: list[Any] = [None] * _world()
    dist.all_gather_object(gathered, (dict(sums), dict(counts)))
    total_sums: dict[str, float] = {}
    total_counts: dict[str, int] = {}
    for rank_sums, rank_counts in gathered:
        for key, value in rank_sums.items():
            total_sums[key] = total_sums.get(key, 0.0) + value
        for key, value in rank_counts.items():
            total_counts[key] = total_counts.get(key, 0) + value
    return total_sums, total_counts


def _plain_state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Full tensors on CPU. Every rank calls this; DTensor gathers are collective."""
    state = module.export_state_dict()
    plain = {}
    for key, value in state.items():
        tensor = value.full_tensor() if hasattr(value, "full_tensor") else value
        plain[key] = tensor.detach().to("cpu").contiguous().clone()
    return plain


class VisionFSDP2Trainer:
    """Train one vision model with DDP or FSDP2."""

    def __init__(
        self,
        *,
        model,
        dataset,
        processor,
        trainer_args: dict,
        eval_dataset=None,
        eval_processor=None,
    ):
        self.model = model
        self.dataset = dataset
        self.processor = processor
        self.eval_dataset = eval_dataset
        self.eval_processor = eval_processor
        self.args = trainer_args
        self.steps = 0
        self.skipped_steps = 0
        self.train_samples = 0
        self.converged = False
        self.optimizer = None
        self.scheduler = None
        self._eval_shard = None
        self._eval_total = 0
        self._block_open = False

    def train(self) -> None:
        saved = _matmul_precision()
        if self._device().type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = bool(self.args.get("allow_tf32", True))
        try:
            self._train()
        finally:
            _set_matmul_precision(*saved)

    def _train(self) -> None:
        args = self.args
        device = self._device()
        # Seeding happens once in VisionPretrainTrainer.init(), before the model is built,
        # with the same seed on every rank. Reseeding here would change the random draws
        # the data workers see.
        model = self.model.to(device)
        if bool(args.get("gradient_checkpointing", False)):
            self._checkpoint_blocks(model)
        if bool(args.get("compile_transformer_blocks", False)):
            self._compile_blocks(model)
        model.param_groups()
        model = self._parallelize(model, device)
        self.model = model
        self.optimizer = self._optimizer(_unwrap(model))
        self.scheduler = self._scheduler(self.optimizer)
        resume = str(args.get("resume_from_checkpoint") or "").strip()
        if resume and mlperf_log.get().enabled:
            raise RuntimeError(
                "mlperf_logging does not support resume_from_checkpoint: an MLPerf run is one uninterrupted "
                "process from init_start to run_stop."
            )
        if resume:
            self._load_checkpoint(resume)

        output_dir = Path(args["output_dir"])
        if _rank() == 0:
            output_dir.mkdir(parents=True, exist_ok=True)
        self._barrier()

        max_steps = int(args.get("max_steps", 100))
        max_epochs = int(args.get("num_train_epochs", 1000))
        accum_steps = max(int(args.get("gradient_accumulation_steps", 1)), 1)
        log_every = max(int(args.get("logging_steps", 1)), 1)
        save_every = int(args.get("save_steps", 0) or 0)
        use_autocast = bool(args.get("bf16", False)) and device.type == "cuda"
        profiler = self._start_profiler(output_dir)
        eval_every = int(args.get("eval_steps", 0) or 0)
        if eval_every > 0 and not self._eval_items():
            _log("[Primus:Vision] eval_steps is set but there is no eval data. Evaluation is off.")
            eval_every = 0
        if args.get("target_metric") and eval_every <= 0:
            raise RuntimeError("training.target_metric needs evaluation: set eval_steps and validation data.")
        mllogger = mlperf_log.get()
        self._metrics_path = output_dir / "metrics.jsonl"
        if not resume and _rank() == 0 and self._metrics_path.exists():
            # A fresh run starts a new log. The previous run's log is kept beside it.
            self._metrics_path.replace(output_dir / "metrics.prev.jsonl")

        _log(
            "[Primus:Vision] "
            f"mode={args.get('parallelism_mode', 'ddp')} steps={max_steps} "
            f"accum={accum_steps} bf16={use_autocast} device={device}"
        )
        model.train()
        self.optimizer.zero_grad(set_to_none=True)
        epoch = 0
        pending = 0
        # Same clock as the WorldMirror step callback: wall time from the end of
        # the previous optimizer step, after a device sync, including the loader.
        step_started = time.perf_counter()
        step_images = 0
        # Every rank's batch has the same sample count with a fixed input shape, so the global count is the
        # local one times the world size. The dynamic sampler's last batch of an epoch can be short, so there
        # it is an upper bound.
        world = _world()
        if eval_every > 0 and self.steps == 0 and _as_bool(args.get("eval_at_start", True)):
            # Baseline before any update, so the eval curve starts from the initial weights. It runs before
            # run_start, outside the timed run, and never counts as meeting the quality target.
            self._evaluate(model, device, use_autocast, max_steps, baseline=True)
        if mllogger.enabled:
            self._log_optimizer()
            mllogger.end(mllogger.constants.INIT_STOP)
            mllogger.start(mllogger.constants.RUN_START)
        self._block_start()
        if _rank() == 0:
            _sync_device()
            step_started = time.perf_counter()
        while self.steps < max_steps and epoch < max_epochs and not self.converged:
            loader = self._loader(epoch)
            saw_batch = False
            for batch in loader:
                saw_batch = True
                step_images += _images_per_gpu(batch)
                self.train_samples += _samples_per_gpu(batch) * world
                sync = pending + 1 >= accum_steps
                loss_value = self._forward_backward(model, batch, device, use_autocast, sync, accum_steps)
                if loss_value is None:
                    self.optimizer.zero_grad(set_to_none=True)
                    pending = 0
                    self.skipped_steps += 1
                    self.steps += 1
                    step_images = 0
                    if eval_every > 0 and (self.steps % eval_every == 0 or self.steps >= max_steps):
                        self._run_eval(model, device, use_autocast, max_steps)
                    if save_every > 0 and self.steps % save_every == 0:
                        self._save_checkpoint(output_dir / f"step_{self.steps}.pt")
                    if _rank() == 0:
                        _sync_device()
                        step_started = time.perf_counter()
                    if self.steps >= max_steps or self.converged:
                        break
                    continue
                pending += 1
                if pending < accum_steps:
                    continue
                pending = 0
                self._clip()
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.steps += 1
                if profiler is not None:
                    profiler.step()
                step_time = 0.0
                if _rank() == 0:
                    _sync_device()
                    finished = time.perf_counter()
                    step_time = finished - step_started
                    step_started = finished
                if self.steps % log_every == 0:
                    self._log_step(loss_value, batch, max_steps, step_time, step_images)
                    # The log averages over ranks; keep that collective out of the next step_time_s.
                    if _rank() == 0:
                        step_started = time.perf_counter()
                step_images = 0
                if eval_every > 0 and (self.steps % eval_every == 0 or self.steps >= max_steps):
                    self._run_eval(model, device, use_autocast, max_steps)
                    # Keep eval time out of the next training step's step_time_s.
                    _sync_device()
                    step_started = time.perf_counter()
                if save_every > 0 and self.steps % save_every == 0:
                    self._save_checkpoint(output_dir / f"step_{self.steps}.pt")
                if self.steps >= max_steps or self.converged:
                    break
            if not saw_batch:
                break
            epoch += 1

        if profiler is not None:
            profiler.stop()
        if self.steps == 0 and not self.converged:
            raise RuntimeError("Vision trainer ran zero steps. The dataloader produced no batches.")
        self._run_stop()
        self._save_checkpoint(output_dir / "last.pt")
        self._export(output_dir / "model.safetensors")
        _log(f"[Primus:Vision] finished steps={self.steps} skipped={self.skipped_steps}")

    def _log_optimizer(self) -> None:
        """Learning rates and weight decay as the optimizer applies them.

        Models such as WorldMirror set both per parameter group, so the trainer-level
        ``learning_rate`` and ``weight_decay`` settings may not be used at all.
        """
        mllogger = mlperf_log.get()
        c = mllogger.constants
        groups = [
            {
                "name": str(group.get("name", f"group{index}")),
                # The scheduler rescales "lr" from the start; "initial_lr" is the group's peak rate.
                "lr": float(group.get("initial_lr", group["lr"])),
                "weight_decay": float(group["weight_decay"]),
                "params": int(sum(param.numel() for param in group["params"])),
            }
            for index, group in enumerate(self.optimizer.param_groups)
        ]
        first = self.optimizer.param_groups[0]
        mllogger.event(c.OPT_NAME, type(self.optimizer).__name__.lower())
        mllogger.event(c.OPT_ADAMW_BETA_1, float(first["betas"][0]))
        mllogger.event(c.OPT_ADAMW_BETA_2, float(first["betas"][1]))
        mllogger.event(c.OPT_ADAMW_EPSILON, float(first["eps"]))
        mllogger.event(c.OPT_BASE_LR, max(group["lr"] for group in groups))
        decays = {group["weight_decay"] for group in groups}
        # opt_param_groups has every group's rate and weight decay; mixed decays are flagged, not averaged.
        mllogger.event(
            c.OPT_ADAMW_WEIGHT_DECAY,
            max(decays),
            metadata=None if len(decays) == 1 else {"mixed": True, "see": "opt_param_groups"},
        )
        mllogger.event("opt_param_groups", groups)

    def _block_start(self) -> None:
        mllogger = mlperf_log.get()
        if mllogger.enabled and not self._block_open:
            mllogger.start(
                mllogger.constants.BLOCK_START,
                metadata={mllogger.constants.SAMPLES_COUNT: self.train_samples, "step": self.steps},
            )
            self._block_open = True

    def _block_stop(self) -> None:
        mllogger = mlperf_log.get()
        if mllogger.enabled and self._block_open:
            mllogger.end(
                mllogger.constants.BLOCK_STOP,
                metadata={mllogger.constants.SAMPLES_COUNT: self.train_samples, "step": self.steps},
            )
            self._block_open = False

    def _run_eval(self, model, device, use_autocast: bool, max_steps: int) -> None:
        """One scheduled eval inside the training loop, bracketed by MLPerf training blocks."""
        self._block_stop()
        self._evaluate(model, device, use_autocast, max_steps)
        if not self.converged:
            self._block_start()

    def _run_stop(self) -> None:
        """Close the run: success once an eval met the target, aborted otherwise."""
        self._block_stop()
        target = self.args.get("target_metric")
        status = "success" if self.converged else "aborted"
        if target:
            _log(
                f"[Primus:Vision] run_stop status={status} target={target} "
                f"step={self.steps} samples={self.train_samples}"
            )
            self._write_metrics(
                {"type": "run_stop", "status": status, "step": self.steps, "samples": self.train_samples}
            )
        mllogger = mlperf_log.get()
        if mllogger.enabled:
            c = mllogger.constants
            mllogger.end(
                c.RUN_STOP,
                metadata={
                    c.STATUS: c.SUCCESS if self.converged else c.ABORTED,
                    c.SAMPLES_COUNT: self.train_samples,
                    "step": self.steps,
                },
            )

    def _device(self) -> torch.device:
        if not torch.cuda.is_available():
            return torch.device("cpu")
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        return torch.device("cuda", local_rank)

    def _parallelize(self, model: torch.nn.Module, device: torch.device) -> torch.nn.Module:
        if _world() <= 1:
            return model
        mode = str(self.args.get("parallelism_mode", "ddp")).lower()
        if mode == "fsdp2":
            return self._fsdp2(model)
        local_rank = device.index if device.type == "cuda" else None
        find_unused = bool(getattr(model, "find_unused_parameters", False))
        return DDP(
            model,
            device_ids=None if local_rank is None else [local_rank],
            find_unused_parameters=find_unused,
        )

    def _fsdp2(self, model: torch.nn.Module) -> torch.nn.Module:
        from torch.distributed._composable.fsdp import MixedPrecisionPolicy, fully_shard

        reduce = torch.float32
        param_dtype = torch.bfloat16 if bool(self.args.get("bf16", False)) else torch.float32
        policy = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=reduce)
        reshard = bool(self.args.get("fsdp2_reshard_after_forward", True))
        block_types = tuple(model.block_classes())
        if block_types:
            for module in model.modules():
                if isinstance(module, block_types):
                    fully_shard(module, mp_policy=policy, reshard_after_forward=reshard)
        fully_shard(model, mp_policy=policy, reshard_after_forward=reshard)
        return model

    def _optimizer(self, module: torch.nn.Module) -> torch.optim.Optimizer:
        learning_rate = float(self.args.get("learning_rate", 1.0e-4))
        weight_decay = float(self.args.get("weight_decay", 0.05))
        groups = []
        for group in module.param_groups():
            params = [param for param in group.get("params", []) if param.requires_grad]
            if not params:
                continue
            built = dict(group)
            built["params"] = params
            built.setdefault("lr", learning_rate)
            built.setdefault("weight_decay", weight_decay)
            groups.append(built)
        if not groups:
            raise RuntimeError("Vision model produced no optimizer parameter groups.")
        return torch.optim.AdamW(
            groups,
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=(float(self.args.get("adam_beta1", 0.9)), float(self.args.get("adam_beta2", 0.95))),
            eps=float(self.args.get("adam_epsilon", 1.0e-8)),
        )

    def _scheduler(self, optimizer: torch.optim.Optimizer):
        args = self.args
        # Separate from max_steps, so stopping early at the quality target never changes the schedule.
        schedule_steps = int(args.get("lr_schedule_steps") or args.get("max_steps", 100))

        def factor(step: int) -> float:
            return lr_factor(
                step,
                scheduler_type=str(args.get("lr_scheduler_type", "cosine")),
                warmup_steps=int(args.get("warmup_steps", 0)),
                total_steps=schedule_steps,
                eta_min_ratio=float(args.get("eta_min_ratio", 0.1)),
            )

        return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)

    def _loader(self, epoch: int):
        source = self.dataset
        if hasattr(source, "get_loader"):
            return source.get_loader(epoch)
        dataset = getattr(source, "dataset", None)
        if hasattr(dataset, "set_epoch"):
            dataset.set_epoch(epoch)
        for sampler in (getattr(source, "batch_sampler", None), getattr(source, "sampler", None)):
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)
        return source

    def _forward_backward(self, model, batch, device, use_autocast: bool, sync: bool, accum_steps: int):
        sync_context = self._sync_context(model, sync)
        try:
            with sync_context:
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_autocast):
                    loss = model(batch)
                if not torch.isfinite(loss.detach()):
                    _log("[Primus:Vision] skipping a non-finite loss")
                    return None
                (loss / accum_steps).backward()
        except Exception:
            self.optimizer.zero_grad(set_to_none=True)
            raise
        return float(loss.detach().float().item())

    @staticmethod
    def _sync_context(model, sync: bool):
        if sync:
            return contextlib.nullcontext()
        if isinstance(model, DDP):
            return model.no_sync()
        setter = getattr(model, "set_requires_gradient_sync", None)
        if setter is None:
            return contextlib.nullcontext()

        class _FSDPSync:
            def __enter__(self_nonlocal):
                setter(False)

            def __exit__(self_nonlocal, exc_type, exc, tb):
                setter(True)
                return False

        return _FSDPSync()

    def _clip(self) -> None:
        max_norm = float(self.args.get("max_grad_norm", 1.0))
        if max_norm <= 0:
            return
        clip = getattr(self.model, "clip_grad_norm_", None)
        if clip is not None and not isinstance(self.model, DDP):
            clip(max_norm)
            return
        torch.nn.utils.clip_grad_norm_(_unwrap(self.model).parameters(), max_norm)

    def _log_step(
        self,
        loss_value: float,
        batch: Any,
        max_steps: int,
        step_time_s: float,
        images_per_gpu: int,
    ) -> None:
        module = _unwrap(self.model)
        metrics = _read_metrics(module)
        metrics["loss"] = float(loss_value)
        # Mean over all ranks, so the logged loss is the loss of the whole global batch and
        # not just rank 0's share of it. Every rank takes part in this collective.
        metrics = _mean_across_ranks(metrics)
        # WorldMirror's training_step logs this same weighted total as train/loss_all.
        loss_all = metrics.get("total_loss", metrics.get("objective", metrics["loss"]))
        world = _world()
        if images_per_gpu <= 0 and "num_images" in metrics:
            images_per_gpu = int(metrics["num_images"])
        images_per_s = (images_per_gpu * world) / step_time_s if step_time_s > 0 else 0.0
        images_per_s_per_gpu = images_per_gpu / step_time_s if step_time_s > 0 else 0.0
        learning_rate = self.optimizer.param_groups[0]["lr"]
        parts = [
            f"step={self.steps}/{max_steps}",
            f"loss_all={loss_all:.6f}",
            f"step_time_s={step_time_s:.3f}",
            f"images_per_s={images_per_s:.2f}",
            f"images_per_s_per_gpu={images_per_s_per_gpu:.2f}",
            f"images_per_gpu={images_per_gpu}",
            f"lr={learning_rate:.3e}",
            f"skipped={self.skipped_steps}",
        ]
        components = {
            key: value
            for key, value in sorted(metrics.items())
            if key not in {"loss", "num_images", "objective", "total_loss"}
        }
        for key, value in components.items():
            parts.append(f"{key}={value:.4f}")
        _log("[Primus:Vision] " + " ".join(parts))
        self._write_metrics(
            {
                "type": "train",
                "step": self.steps,
                "loss_all": loss_all,
                "step_time_s": step_time_s,
                "lr": learning_rate,
                "skipped": self.skipped_steps,
                **components,
            }
        )

    @staticmethod
    def _shard_eval_batches(batches, rank: int, world: int) -> list[tuple[int, Any, float]]:
        """This rank's share of the global eval list, as (global index, batch, weight).

        Rank r takes batches r, r + world, ... Under FSDP2 each eval forward is a collective, so ranks
        that run out pad with a repeated batch of weight 0: every rank runs the same number of forwards
        and the padding never reaches the metric.
        """
        if not batches:
            return []
        total = len(batches)
        per_rank = -(-total // world)
        items = []
        for k in range(per_rank):
            index = rank + k * world
            if index < total:
                items.append((index, batches[index], 1.0))
            else:
                items.append((index % total, batches[index % total], 0.0))
        return items

    def _eval_items(self) -> list[tuple[int, Any, float]]:
        """Shard the eval list once. Every rank must call this the first time (it checks the list sizes agree)."""
        if self._eval_shard is not None:
            return self._eval_shard
        total = len(self.eval_dataset) if self.eval_dataset else 0
        world = _world()
        if world > 1:
            totals: list[Any] = [None] * world
            dist.all_gather_object(totals, total)
            if len(set(totals)) != 1:
                raise RuntimeError(
                    f"Every rank must build the same eval list; eval batch counts per rank: {totals}"
                )
        self._eval_total = total
        self._eval_shard = self._shard_eval_batches(self.eval_dataset, _rank(), world)
        # Only this rank's share stays in host memory.
        self.eval_dataset = None
        return self._eval_shard

    def _check_target_metric(self, record: dict[str, Any]) -> None:
        metric = self.args.get("target_metric")
        if metric and metric not in record:
            keys = sorted(key for key in record if key.startswith("eval_"))
            raise RuntimeError(
                f"training.target_metric {metric!r} is not an eval metric. Eval metrics: {keys}"
            )

    def _reached_target(self, record: dict[str, Any]) -> bool:
        metric = self.args.get("target_metric")
        if not metric:
            return False
        value = record[metric]
        if record.get("eval_nonfinite_batches", 0) > 0 or not math.isfinite(value):
            return False
        target = float(self.args["target_value"])
        if str(self.args.get("target_mode", "min")).strip().lower() == "max":
            return value >= target
        return value <= target

    def _write_metrics(self, record: dict[str, Any]) -> None:
        """Append one JSON line to ``<output_dir>/metrics.jsonl`` (rank 0 only)."""
        path = getattr(self, "_metrics_path", None)
        if path is None or _rank() != 0:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as handle:
            handle.write(json.dumps(record) + "\n")

    def _evaluate(
        self,
        model: torch.nn.Module,
        device: torch.device,
        use_autocast: bool,
        max_steps: int,
        baseline: bool = False,
    ) -> None:
        """Mean metrics over the whole fixed eval list. Every rank must call this.

        ``baseline`` is the eval before training: it goes to metrics.jsonl only, not to the MLPerf log,
        and it is never checked against the quality target.

        Each rank runs its share of the global list; the metrics are summed over all ranks and divided
        by the global batch count, so the result does not depend on the number of GPUs. Each batch is
        seeded from its global index, so random draws inside the model (such as WorldMirror's condition
        flags) are the same whichever rank runs the batch. ``eval_condition_flags`` fixes those flags
        instead. The module stays in train mode on purpose: WorldMirror's Gaussian renderer renders the
        ground-truth cameras only when ``self.training`` is set, so train mode keeps the eval loss the
        same quantity as the train loss. Gradients are off, and the RNG state is restored afterwards so
        an eval never changes the training run.
        """
        items = self._eval_items()
        if not items:
            return
        module = _unwrap(model)
        mllogger = mlperf_log.get()
        log_mlperf = mllogger.enabled and not baseline
        if log_mlperf:
            mllogger.start(
                mllogger.constants.EVAL_START,
                metadata={mllogger.constants.SAMPLES_COUNT: self.train_samples, "step": self.steps},
            )
        started = time.perf_counter()
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        seed = int(self.args.get("eval_seed", 1234))
        sums: dict[str, float] = {}
        counts: dict[str, int] = {}
        nonfinite = 0
        # Novel-view PSNR/SSIM/LPIPS are computed only while evaluating (models without them ignore this).
        has_nvs = hasattr(module, "nvs_metrics_enabled")
        if has_nvs:
            module.nvs_metrics_enabled = True
        has_eval_mode = hasattr(module, "eval_mode")
        if has_eval_mode:
            module.eval_mode = True
        fixed_flags = self.args.get("eval_condition_flags")
        has_flags = fixed_flags is not None and hasattr(module, "eval_condition_flags")
        if has_flags:
            module.eval_condition_flags = list(fixed_flags)
        try:
            with torch.no_grad():
                for index, batch, weight in items:
                    random.seed(seed + index)
                    np.random.seed(seed + index)
                    torch.manual_seed(seed + index)
                    with torch.amp.autocast(
                        device_type=device.type, dtype=torch.bfloat16, enabled=use_autocast
                    ):
                        loss = module(batch)
                    if weight == 0.0:
                        continue
                    value = float(loss.detach().float().item())
                    if not math.isfinite(value):
                        nonfinite += 1
                        continue
                    metrics = _read_metrics(module)
                    metrics["loss"] = value
                    for key, item in metrics.items():
                        sums[key] = sums.get(key, 0.0) + item
                        counts[key] = counts.get(key, 0) + 1
        finally:
            if has_nvs:
                module.nvs_metrics_enabled = False
            if has_eval_mode:
                module.eval_mode = False
            if has_flags:
                module.eval_condition_flags = None
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.set_rng_state(torch_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state_all(cuda_state)
        sums["nonfinite_batches"] = float(nonfinite)
        counts["nonfinite_batches"] = 1
        sums, counts = _sum_across_ranks(sums, counts)
        nonfinite_total = int(sums.pop("nonfinite_batches"))
        counts.pop("nonfinite_batches")
        # Novel-view keys appear only on batches with target views, so each key has its own count.
        metrics = {key: total / counts[key] for key, total in sums.items()}
        eval_time = time.perf_counter() - started
        if "loss" not in metrics:
            _log(f"[Primus:Vision] eval step={self.steps}/{max_steps} produced no finite batch")
            if log_mlperf:
                mllogger.end(
                    mllogger.constants.EVAL_STOP,
                    metadata={mllogger.constants.SAMPLES_COUNT: self.train_samples, "step": self.steps},
                )
            return
        loss_all = metrics.get("total_loss", metrics.get("objective", metrics["loss"]))
        components = {
            key: value
            for key, value in metrics.items()
            if key not in {"loss", "num_images", "objective", "total_loss"}
        }
        # Same number the benchmark scorer reports: the held-out loss without the two confidence terms.
        # Printed as eval_geometry_score, the way Stage 2 prints eval_nvs_psnr.
        if "loss_conf_depth" in metrics and "loss_conf_point" in metrics:
            components["geometry_score"] = loss_all - metrics["loss_conf_depth"] - metrics["loss_conf_point"]
        components = dict(sorted(components.items()))
        record = {
            "type": "eval",
            "step": self.steps,
            "samples": self.train_samples,
            "eval_loss_all": loss_all,
            "eval_time_s": eval_time,
            "eval_batches_total": self._eval_total,
            "eval_nonfinite_batches": nonfinite_total,
            **{f"eval_{key}": value for key, value in components.items()},
        }
        self._check_target_metric(record)
        if not baseline and self._reached_target(record):
            self.converged = True
            record["target_reached"] = True
        parts = [
            f"step={self.steps}/{max_steps}",
            f"eval_loss_all={loss_all:.6f}",
            f"eval_batches_total={self._eval_total}",
            f"eval_nonfinite={nonfinite_total}",
            f"eval_time_s={eval_time:.2f}",
        ]
        parts.extend(f"eval_{key}={value:.4f}" for key, value in components.items())
        if self.converged:
            parts.append(f"target_reached={self.args['target_metric']}")
        _log("[Primus:Vision] eval " + " ".join(parts))
        self._write_metrics(record)
        if log_mlperf:
            c = mllogger.constants
            metric = self.args.get("target_metric") or "eval_loss_all"
            meta = {c.SAMPLES_COUNT: self.train_samples, "step": self.steps, "metric": metric}
            mllogger.event(c.EVAL_ACCURACY, record.get(metric), metadata=meta)
            mllogger.end(c.EVAL_STOP, metadata={c.SAMPLES_COUNT: self.train_samples, "step": self.steps})

    def _checkpoint_blocks(self, model: torch.nn.Module) -> None:
        from torch.utils.checkpoint import checkpoint

        block_types = tuple(model.block_classes())
        if not block_types:
            return
        for module in model.modules():
            if not isinstance(module, block_types) or getattr(module, "_vision_ckpt", False):
                continue
            original = module.forward

            def wrapped(*args, _original=original, **kwargs):
                return checkpoint(_original, *args, use_reentrant=False, **kwargs)

            module.forward = wrapped
            module._vision_ckpt = True

    def _compile_blocks(self, model: torch.nn.Module) -> None:
        block_types = tuple(model.block_classes())
        for module in model.modules():
            if isinstance(module, block_types):
                module.forward = torch.compile(module.forward)

    def _start_profiler(self, output_dir: Path):
        if not bool(self.args.get("profile", False)):
            return None
        from torch.profiler import ProfilerActivity, profile, schedule

        activities = [ProfilerActivity.CPU]
        if torch.cuda.is_available():
            activities.append(ProfilerActivity.CUDA)
        trace_dir = output_dir / "profiler"
        if _rank() == 0:
            trace_dir.mkdir(parents=True, exist_ok=True)
        profiler = profile(
            activities=activities,
            schedule=schedule(wait=1, warmup=1, active=2, repeat=1),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(str(trace_dir)),
        )
        profiler.start()
        return profiler

    def _save_checkpoint(self, path: Path) -> None:
        module = _unwrap(self.model)
        model_state = _plain_state(module)
        if _rank() == 0:
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "step": self.steps,
                    "model": model_state,
                    "optimizer": self.optimizer.state_dict(),
                    "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
                    "skipped_steps": self.skipped_steps,
                    "train_samples": self.train_samples,
                    "converged": self.converged,
                },
                path,
            )
            limit = int(self.args.get("save_total_limit", 3) or 0)
            if limit > 0 and path.name.startswith("step_"):
                files = sorted(path.parent.glob("step_*.pt"), key=lambda item: item.stat().st_mtime)
                while len(files) > limit:
                    files.pop(0).unlink(missing_ok=True)
        self._barrier()

    def _load_checkpoint(self, path: str) -> None:
        checkpoint = torch.load(path, map_location="cpu")
        module = _unwrap(self.model)
        incoming = checkpoint.get("model", {})
        current = module.export_state_dict()
        matched = {
            key: value
            for key, value in incoming.items()
            if key in current and tuple(current[key].shape) == tuple(value.shape)
        }
        inner = (
            getattr(module, "vggt", None)
            or getattr(module, "wm", None)
            or getattr(module, "mapanything", None)
            or module
        )
        inner.load_state_dict(matched, strict=False)
        if "optimizer" in checkpoint and self.optimizer is not None:
            try:
                self.optimizer.load_state_dict(checkpoint["optimizer"])
            except ValueError as exc:
                raise RuntimeError(
                    f"{path}: the optimizer state does not match this model's parameter groups (checkpoints "
                    "written before the learning-rate group fix have different groups). Start a new run."
                ) from exc
        self.steps = int(checkpoint.get("step", 0))
        self.skipped_steps = int(checkpoint.get("skipped_steps", 0))
        self.train_samples = int(checkpoint.get("train_samples", 0))
        self.converged = bool(checkpoint.get("converged", False))
        if self.scheduler is not None:
            if checkpoint.get("scheduler"):
                self.scheduler.load_state_dict(checkpoint["scheduler"])
            else:
                # Older checkpoints: the schedule advances once per optimizer step, and skipped steps have none.
                self.scheduler.last_epoch = self.steps - self.skipped_steps
        _log(f"[Primus:Vision] resumed {path} at step {self.steps} ({len(matched)} tensors)")

    def _export(self, path: Path) -> None:
        state = _plain_state(_unwrap(self.model))
        if _rank() != 0:
            self._barrier()
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            from safetensors.torch import save_file

            save_file(state, str(path))
        except Exception:
            torch.save(state, path.with_suffix(".pt"))
            _log(f"[Primus:Vision] safetensors export failed, wrote {path.with_suffix('.pt')}")
            self._barrier()
            return
        _log(f"[Primus:Vision] wrote {path}")
        self._barrier()

    @staticmethod
    def _barrier() -> None:
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
