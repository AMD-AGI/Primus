###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The engine of the diffusers path: one object for pretraining and RL.

Implements ``protocols.Engine`` (the veRL ``BaseEngine`` method set). Pretraining passes a loss
function built from an ``Objective`` (:func:`objective_loss`); an RL framework passes its own.

``loss_function(outputs, batch) -> (loss, metrics)``. ``outputs`` is :class:`EngineOutputs`: the
engine's model plus, when the batch carries ``noisy_latents``/``timesteps``/``conditioning``, the model
prediction. Objectives that draw their own noise read ``outputs.model``.

Limits: a frozen role added with ``add_frozen_role`` is not checkpointed (re-add it from the same source
on resume), and resuming with a different trainable set than at save time is not supported.

Roles: the trainable *policy* is ``engine.module``; a reference is either "LoRA off"
(:meth:`disable_adapter`) or a frozen copy added with :meth:`add_frozen_role`.
"""

from __future__ import annotations

import contextlib
import copy
import glob
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, Mapping, Optional, Sequence, Tuple, Union

import torch

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.export.names import diffusers_lora_names
from primus.backends.diffusion.diffusers.interface import PrimusDiffusionModel
from primus.backends.diffusion.diffusers.objectives.h2d import to_device_async
from primus.backends.diffusion.diffusers.protocols import (
    LORA_SLOT,
    Batch,
    ExtensionPoints,
    LossFn,
    Trajectory,
)
from primus.backends.diffusion.diffusers.protocols import (
    extension_points as default_extension_points,
)
from primus.backends.diffusion.diffusers.sync_free.census import boundary
from primus.backends.diffusion.diffusers.sync_free.device_metrics import (
    device_metrics as _device_metrics_ctx,
)

#: Build-hook order slot where LoRA is applied (see ``ExtensionPoints.build_model``).
LORA_ORDER = LORA_SLOT

_LOG = logging.getLogger(__name__)
#: key of the pipeline layout record in a checkpoint's ``extra`` state (``trainer_state.pt``), written by a pipeline run
PP_LAYOUT_KEY = "pp_layout"


def _fsync_file(path: str) -> None:
    """Flush a file that ``torch.save`` or ``json.dump`` wrote to disk. DCP syncs the shard files it writes; the small
    files next to them (``trainer_state.pt``, ``providers_dp*.pt``, ``COMPLETE``) were not, and neither was the
    consolidated ``zero1_state.pt``, so after a node crash a ``COMPLETE`` directory could hold a truncated one.
    """
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _providers_file(local_path: str, dp_rank: int, pp_rank: int = 0) -> str:
    """The provider-state file of one data-parallel group and pipeline stage. Stage 0, and every run without a
    pipeline, keeps the name ``providers_dp<k>.pt`` checkpoints have always had; a later stage ``s`` adds ``_pp<s>``.
    """
    return os.path.join(local_path, f"providers_dp{dp_rank}{f'_pp{pp_rank}' if pp_rank else ''}.pt")


def _fsync_dir(path: str) -> None:
    """Flush a directory's entries (the files created or renamed in it). Best effort: a few filesystems refuse it."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        _LOG.debug("fsync of the directory %s is not supported here", path)
    finally:
        os.close(fd)


def _async_save(state: Dict[str, Any], path: str, writer: Any, group: Any):
    """``dcp.async_save`` of *state* into *path* with *writer* and the stager torch builds for a call without a writer.

    Given a writer, ``async_save`` stages through it when it is an ``AsyncStager`` (a ``FileSystemWriter`` is a
    ``BlockingAsyncStager``) and builds no stager of its own, so the staging would depend on whether the writer is
    given. Without one it builds ``DefaultStager(StagingOptions(False, False, False, False))``: a blocking copy to CPU
    memory, no pinned or shared memory. That one is passed here. A stager that is passed belongs to the caller, so it is
    closed when the write ends (torch closes the one it builds itself). Checked in torch 2.14, 2.15 and 2.16: all have
    the ``async_stager`` argument and ``DefaultStager`` with these options.

    The writer stages nothing here: ``dcp.async_save`` does not call its ``stage`` when a stager is passed, and that is
    where ``FileSystemWriter`` sets ``per_thread_copy_ahead = 0`` for a state that is already on the CPU. Without it
    the write thread keeps the default copy-ahead size and, on a machine with a GPU, builds torch's
    ``_OverlappingCpuLoader`` (a copy-ahead of GPU tensors) that sorts the items by size and writes the smallest
    first. The next training step runs while those small items are written, and it is slowed by that, most likely
    through contention for the GIL between the write thread and the training thread. With 0 the write thread builds
    the serial loader and writes the items in plan order, as it does for a save that the writer stages. The setting,
    the loader condition and the sort read the same in the sources of torch 2.12, 2.14, 2.15 and 2.16 (read in each;
    the tests ran in 2.14 and 2.16)."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.staging import DefaultStager, StagingOptions

    writer.per_thread_copy_ahead = 0
    stager = DefaultStager(
        StagingOptions(
            use_pinned_memory=False,
            use_shared_memory=False,
            use_async_staging=False,
            use_non_blocking_copy=False,
        )
    )
    try:
        future = dcp.async_save(
            state, checkpoint_id=path, storage_writer=writer, async_stager=stager, process_group=group
        )
    except BaseException:
        stager.close()
        raise
    future.add_done_callback(lambda _: stager.close())
    return future


options.declare("primus_diffusion_lora", "rank", "alpha", "dropout", "target_modules")


@dataclass
class LoraConfig:
    rank: int = 0  #: 0 = full-weight training
    alpha: Optional[float] = None  #: defaults to rank
    dropout: float = 0.0
    target_modules: Union[str, Sequence[str]] = "all-linear"

    @classmethod
    def from_options(cls) -> "LoraConfig":
        rank = options.integer("primus_diffusion_lora.rank", 0) or 0
        alpha = options.number("primus_diffusion_lora.alpha", None)
        tm = options.get("primus_diffusion_lora.target_modules", "all-linear")
        return cls(
            rank=rank,
            alpha=alpha,
            dropout=options.number("primus_diffusion_lora.dropout", 0.0) or 0.0,
            target_modules=tm,
        )


#: ``optimizer.impl`` values. ``auto`` is resolved when the optimizer is built: ``local_shard`` for FSDP2 (DTensor)
#: parameters, ``fused`` (``torch.optim.AdamW(fused=True)``) for plain tensors, ``torch`` when neither applies.
OPTIMIZER_IMPLS = ("torch", "local_shard", "fused", "auto")
LR_SCHEDULERS = ("constant", "linear_warmup")
#: impls whose fused kernel honours ``grad_scale`` (the gradient clip can be folded into the step)
GRAD_SCALE_IMPLS = ("local_shard", "fused")


@dataclass
class EngineConfig:
    lr: float = 1e-5
    weight_decay: float = 0.0
    betas: Tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    max_grad_norm: Optional[float] = 1.0
    warmup_steps: int = 0
    lr_scheduler: str = "constant"  #: "constant" | "linear_warmup" (linear warmup then constant)
    #: ``optimizer.impl``: "torch" (``torch.optim.AdamW``, the default) | "local_shard" (``LocalShardAdamW``) |
    #: "fused" (``AdamW(fused=True)``) | "auto" (resolved at ``initialize``, see ``resolve_optimizer_impl``)
    optimizer_impl: str = "torch"
    #: fold the gradient clip into the fused optimizer step: the clip coefficient goes to the kernel as ``grad_scale``
    #: and the gradients are not multiplied (``fused`` / ``local_shard`` only; pinned off with a logged reason else)
    fold_grad_clip: bool = False
    device: str = "cpu"
    dtype: Optional[torch.dtype] = None  #: cast the model on initialize; None keeps it
    #: Compute under ``torch.autocast`` in this dtype while parameters (and AdamW state) stay in their own
    #: dtype. Use with fp32 parameters for bf16 training with fp32 master weights; a bf16 model with a
    #: small LR would otherwise not learn (updates below the bf16 resolution round away).
    autocast_dtype: Optional[torch.dtype] = None
    #: ``primus_diffusion_parallel.param_dtype`` of the run (``"float32"`` | ``"bfloat16"``), set by the trainer: the dtype
    #: the parameters, gradients and optimizer state are stored in. Written to ``trainer_state.pt``; a resume under another
    #: value is refused, because loading would round the saved weights and AdamW moments (or widen them) silently.
    param_dtype: str = "float32"
    #: a non-finite gradient norm drops the step (no update, LR not advanced); False raises instead (MLPerf mode)
    skip_nonfinite_grad: bool = True
    #: the sync-free step (``primus_diffusion_perf.sync_free``): the loss, the gradient norm and the finite check stay on
    #: the device, the update is gated by the fused kernel's ``found_inf`` (needs ``impl`` local_shard or fused), the
    #: LR schedule advances on a dropped step, and nothing here reads a device value on the host (see ``sync_free``)
    sync_free: bool = False
    lora: LoraConfig = field(default_factory=LoraConfig)

    def __post_init__(self) -> None:
        # only ``None`` turns the clip off: ``clip_grad_norm_(params, 0)`` multiplies every gradient by 0 (the logged
        # norm is taken before the clip, so the run looks healthy and learns nothing) and a negative value reverses them
        if self.max_grad_norm is not None and not self.max_grad_norm > 0:
            raise ValueError(
                f"optimizer.max_grad_norm must be > 0, or null to turn gradient clipping off, got {self.max_grad_norm!r} "
                "(0 does not mean 'no clipping' on this path: it would scale every gradient by 0)"
            )
        if self.warmup_steps > 0 and self.lr_scheduler != "linear_warmup":
            raise ValueError(
                f"lr_scheduler.warmup_steps is {self.warmup_steps}, but lr_scheduler.type {self.lr_scheduler!r} has no "
                "warmup and would train at the full learning rate from step 1; set lr_scheduler.type: linear_warmup "
                "(or warmup_steps: 0)"
            )

    @classmethod
    def from_sections(cls, sections: Mapping[str, Mapping[str, Any]], device: str = "cpu") -> "EngineConfig":
        opt = sections.get("optimizer") or {}
        sched = sections.get("lr_scheduler") or {}
        betas = opt.get("betas")
        impl = str(opt.get("impl") or "torch").strip().lower()
        if impl not in OPTIMIZER_IMPLS:
            raise ValueError(f"optimizer.impl must be one of {OPTIMIZER_IMPLS}, got {impl!r}")
        sched_type = str(sched.get("type", "constant"))
        if sched_type not in LR_SCHEDULERS:
            raise ValueError(f"lr_scheduler.type must be one of {LR_SCHEDULERS}, got {sched_type!r}")
        return cls(
            optimizer_impl=impl,
            lr=float(opt.get("lr", 1e-5)),
            weight_decay=float(opt.get("weight_decay", 0.0)),
            betas=tuple(betas) if betas else (0.9, 0.999),
            eps=float(opt.get("eps", 1e-8)),
            max_grad_norm=(
                None if opt.get("max_grad_norm", 1.0) is None else float(opt.get("max_grad_norm", 1.0))
            ),
            warmup_steps=int(sched.get("warmup_steps") or 0),  # an explicit null is no warmup
            lr_scheduler=sched_type,
            device=device,
            lora=LoraConfig.from_options(),
        )


def resolve_optimizer_impl(requested: str, params) -> "Tuple[str, str]":
    """``(impl, reason)`` for ``requested`` (``auto`` resolves; anything else is returned unchanged with an empty reason).

    ``auto``: ``local_shard`` when every parameter is a DTensor with Shard / Replicate placements (the update is
    elementwise per tensor, so it runs on the local shard and equals the fused DTensor dispatch bit for bit); ``fused`` when none is a DTensor and ``AdamW(fused=True)`` accepts the parameters; otherwise ``torch``
    with the reason (the safety condition did not hold: never a silent change of numerics)."""
    if requested != "auto":
        return requested, ""
    from torch.distributed.tensor import DTensor, Partial

    dts = [isinstance(p, DTensor) for p in params]
    if dts and all(dts):
        if any(isinstance(pl, Partial) for p in params for pl in p.placements):
            return "torch", "a parameter has a Partial placement, which the local-shard update does not cover"
        return "local_shard", "FSDP2 parameters (DTensor, Shard/Replicate)"
    if any(dts):
        return "torch", "DTensor and plain parameters are mixed"
    try:
        torch.optim.AdamW(params, fused=True)  # raises when the device or dtype has no fused kernel
    except (RuntimeError, ValueError) as exc:
        return "torch", f"AdamW(fused=True) is not supported for these parameters: {exc}"
    return "fused", "plain parameters"


@dataclass
class EngineOutputs:
    model: Any
    prediction: Optional[torch.Tensor] = None


def objective_loss(objective, generator: Optional[torch.Generator] = None) -> LossFn:
    """Wrap an ``Objective`` as an engine loss function."""

    def loss_fn(outputs: EngineOutputs, batch: Batch):
        res = objective.compute_loss(outputs.model, batch, generator=generator)
        return res.loss, res.metrics

    return loss_fn


def _record_stock_class_name(path: str, model: Any) -> None:
    """Make ``config.json`` in ``path`` name the stock diffusers class the model extends.

    diffusers writes the name of the class that saves (``_class_name``). Saved by a Primus subclass, that is a name
    only Primus defines, so ``diffusers.AutoModel.from_pretrained`` and any other reader that resolves the class from
    ``config.json`` fails. The weights and the rest of the config are the stock model's; the Primus runtime settings
    live in the sidecar file, which stock diffusers ignores."""
    from primus.backends.diffusion.diffusers import registry

    try:
        stock = registry.lookup(model).diffusers_cls.__name__
    except registry.RegistryError:
        _LOG.warning(
            "%s is not registered: config.json in %s keeps the class name diffusers wrote",
            type(model).__name__,
            path,
        )
        return
    config_path = os.path.join(path, "config.json")
    with open(config_path) as f:
        config = json.load(f)
    if config.get("_class_name") != stock:
        config["_class_name"] = stock
        with open(config_path, "w") as f:  # the layout diffusers writes: sorted keys, indent 2, final newline
            f.write(json.dumps(config, indent=2, sort_keys=True) + "\n")


class DiffusersEngine:
    #: debug callable ``(engine, stage)`` at ``optimizer_step`` ('pre_sync' / 'post_sync': before / after the TP-replica
    #: gradient average; before the norm and the clip). Set by the gradient debugging tool (tools/diffusion/grad_probe.py).
    grad_probe: Optional[Any] = None
    #: the dynamo graph-break counter is read once, at the first optimizer step (:meth:`_check_compile_breaks_once`)
    _compile_breaks_checked: bool = False

    def __init__(
        self,
        model: PrimusDiffusionModel,
        config: Optional[EngineConfig] = None,
        extension_points: Optional[ExtensionPoints] = None,
        sampler: Any = None,
    ):
        self.config = config or EngineConfig()
        self.extension_points = extension_points if extension_points is not None else default_extension_points
        self.sampler = sampler  #: a ``protocols.Sampler``; needed by compute_log_probs
        self.module: Any = model
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.lr_scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None
        self.frozen_roles: Dict[str, torch.nn.Module] = {}
        self.global_step = 0
        self._initialized = False
        self._skipped = False
        self._peft = False
        self._param_offloaded = False
        self._optim_offloaded = False
        self.async_checkpoint = (
            False  #: save_checkpoint defaults to the async path (set by the resilience callback)
        )
        self.checkpoint_stats: Dict[str, Any] = (
            {}
        )  #: path, step, async, blocking_s, total_s of the latest save
        self._pending_checkpoint: Optional[Dict[str, Any]] = None
        self._ckpt_group = None
        self.optimizer_impl: str = (
            self.config.optimizer_impl
        )  #: the impl in use (``auto`` resolved at initialize)
        self.fold_grad_clip: bool = False  #: the clip is folded into the step (resolved at initialize)
        #: what the resolution of ``auto`` / the fold decided and why, for the run's perf-policy record
        self.perf_notes: Dict[str, str] = {}
        self.perf_record: Optional[Dict[str, Any]] = (
            None  #: the resolved perf policy (set by the trainer), saved in checkpoints
        )
        self._fold_warned = False
        # sync-free bookkeeping: the number of applied updates lives on the device until flush_counters()
        self._dev_applied: Optional[torch.Tensor] = (
            None  #: int64 device scalar: updates applied since the last flush
        )
        self._dev_attempts = (
            0  #: device-gated steps since the last flush (host count: the call count is known)
        )
        self.skipped_steps = (
            0  #: steps that did not update (non-finite norm or a guard); exact after flush_counters()
        )
        self.last_step_ok: Optional[torch.Tensor] = (
            None  #: device bool of the latest sync-free optimizer step
        )

    def aux_loss_scale(self, grad_accum: int) -> float:
        """The factor ``AuxLossAutoScaler`` sends into a router's auxiliary loss, so that the aux gradient is weighted exactly like the
        gradient of a micro-batch's main loss (``1 / grad_accum``). A pipeline engine overrides it (its schedule divides again).
        """
        return 1.0 / max(1, int(grad_accum))

    # ------------------------------------------------------------------ build
    def _require_mesh_when_distributed(self) -> None:
        """Several ranks and no parallel mesh would leave every rank training its own replica: no data-parallel
        wrapping applies without a mesh, the sync loop would take step-guard and rollback decisions on rank-local
        losses, and the sync-free loop would average over the whole world."""
        if (
            torch.distributed.is_available()
            and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
            and self._pmesh() is None
        ):
            raise ValueError(
                f"the engine runs on {torch.distributed.get_world_size()} ranks but no parallel mesh is set: build one "
                "with distributed.mesh.build_mesh(...) and call distributed.state.set_parallel_mesh(...) before "
                "initialize() (the trainer does this), or run on one rank"
            )

    def initialize(self) -> None:
        self._require_mesh_when_distributed()
        cfg = self.config
        if (
            self.sampler is not None
            and (options.integer("primus_diffusion_precision.fprop_switch_step", 0) or 0) > 0
        ):
            raise ValueError(
                "primus_diffusion_precision.fprop_switch_step is refused with an RL sampler: the switch is a step callback of the "
                "trainer loop (it flips the forward at a step and owns the delayed scale states), and an RL driver that builds the engine "
                "with sampler= does not run it, so the key would be ignored; set fprop_switch_step: 0"
            )
        model = self.module
        if cfg.dtype is not None:
            model = model.to(cfg.dtype)
        # hooks before LoRA (attention, quantization), then LoRA, then hooks after it (checkpointing, FSDP)
        model = self.extension_points.build_model(model, cfg, max_order=LORA_ORDER - 1)
        if cfg.lora.rank > 0:
            model = self._apply_lora(model)
        else:
            model.requires_grad_(True)
        model = self.extension_points.build_model(model, cfg, min_order=LORA_ORDER + 1)
        self.module = model.to(cfg.device)
        params = self._trainable_parameters()
        if not params:
            raise ValueError("no trainable parameters")
        if self._is_ddp() and self.sampler is not None:
            raise ValueError(
                f"sharding {self._sharding()} is refused with an RL sampler: compute_log_probs runs several forwards "
                "with gradient before one backward, which DistributedDataParallel does not support through its "
                "wrapper (use sharding: zero2 or zero3)"
            )
        flat = self._flat()
        if flat is not None:
            if self.sampler is not None:
                raise ValueError(
                    f"sharding {self._sharding()} is refused with an RL sampler: compute_log_probs runs several "
                    "forwards with gradient before one backward, and its gradient buckets reduce once per backward "
                    "(use sharding: zero2 or zero3)"
                )
            # the ``model.to(device)`` above swapped the content of every pre-quantized weight (a tensor-subclass parameter) and with it
            # the gradient hook the build had registered on it: register it again, before any backward
            flat.rearm_grad_hooks()
            # the optimizer steps the fp32 shard of every bucket, not the bf16 weights
            params = flat.master_params()
        flat_mode = self._flat_optimizer_mode(flat)
        impl, why = resolve_optimizer_impl(cfg.optimizer_impl, params)
        self.optimizer_impl = impl
        if flat_mode != "stock" and impl != "fused":
            from primus.backends.diffusion.diffusers.distributed.flat_buckets import (
                KEY_OPTIMIZER,
            )

            raise ValueError(
                f"{KEY_OPTIMIZER}: {flat_mode} steps the buckets with torch's fused AdamW kernel, so optimizer.impl must "
                f"resolve to fused (got {impl!r}: {why or 'set explicitly'}); use impl: auto or fused"
            )
        if cfg.optimizer_impl == "auto":
            self.perf_notes["optimizer.impl"] = f"auto -> {impl}: {why}"
        extra = {}
        if impl == "local_shard":
            if self._is_ddp() or flat is not None:
                raise ValueError(
                    "optimizer.impl local_shard updates the local shard of DTensor parameters; "
                    f"primus_diffusion_parallel.sharding {self._sharding()} has plain tensors (use auto, fused or torch)"
                )
            from primus.backends.diffusion.diffusers.engine.local_adamw import (
                LocalShardAdamW,
            )

            optimizer_cls = LocalShardAdamW
        else:
            optimizer_cls = torch.optim.AdamW
            if impl == "fused":
                extra["fused"] = True
        if flat_mode != "stock":
            from primus.backends.diffusion.diffusers.distributed.flat_optim import (
                FlatAdamW,
            )

            self.optimizer = FlatAdamW(
                flat,
                params,
                mode=flat_mode,
                lr=cfg.lr,
                betas=cfg.betas,
                eps=cfg.eps,
                weight_decay=cfg.weight_decay,
            )
        elif self._is_zero1():
            from torch.distributed.optim import ZeroRedundancyOptimizer

            dtypes = {p.dtype for p in params}
            if (
                len(dtypes) != 1
            ):  # torch's flat per-rank bucket assumes one dtype and would silently cast the rest
                raise ValueError(
                    f"sharding zero1 (parameters_as_bucket_view) needs one dtype across the trainable parameters, "
                    f"got {sorted(str(d) for d in dtypes)}"
                )
            self.optimizer = ZeroRedundancyOptimizer(
                params,
                optimizer_class=optimizer_cls,
                process_group=self._pmesh().dp_group,
                parameters_as_bucket_view=True,  # one flat bucket per rank: the post-step broadcast moves views
                lr=cfg.lr,
                betas=cfg.betas,
                eps=cfg.eps,
                weight_decay=cfg.weight_decay,
                **extra,
            )
        else:
            self.optimizer = optimizer_cls(
                params, lr=cfg.lr, betas=cfg.betas, eps=cfg.eps, weight_decay=cfg.weight_decay, **extra
            )
        if flat is not None:
            # the shard cast and the all-gathers run after every step; FlatAdamW does them bucket by bucket itself
            flat.attach_optimizer(self.optimizer, post_hook=flat_mode == "stock")
        self.fold_grad_clip = self._decide_fold(params)
        if flat_mode == "fused" and cfg.max_grad_norm is not None and not self.fold_grad_clip:
            from primus.backends.diffusion.diffusers.distributed.flat_buckets import (
                KEY_OPTIMIZER,
            )

            raise ValueError(
                f"{KEY_OPTIMIZER}: fused has no fp32 gradient to scale, so the gradient clip has to be folded into the "
                "optimizer step (grad_scale); set primus_diffusion_perf.fold_grad_clip: true (the performance policy does), "
                "or optimizer.max_grad_norm: null for a run without a clip"
            )
        warm = max(cfg.warmup_steps, 0)
        if cfg.lr_scheduler == "linear_warmup" and warm > 0:
            fn = lambda step: min(1.0, (step + 1) / warm)  # noqa: E731
        elif cfg.lr_scheduler in LR_SCHEDULERS:
            fn = lambda step: 1.0  # noqa: E731
        else:
            raise ValueError(f"unknown lr_scheduler {cfg.lr_scheduler!r}")
        self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, fn)
        self._initialized = True

    def _flat_optimizer_mode(self, flat) -> str:
        """``primus_diffusion_parallel.flat_optimizer`` (``stock`` | ``overlap`` | ``fused``) for this engine: the two
        others need the flat buckets (``sharding: zero1_flat`` on more than one data-parallel rank) and ``fused`` needs
        them built without the fp32 gradient store (the same key at build)."""
        from primus.backends.diffusion.diffusers.distributed.flat_buckets import (
            KEY_OPTIMIZER,
            flat_optimizer_from_options,
        )

        mode = flat_optimizer_from_options()
        if mode != "stock" and flat is None:
            raise ValueError(
                f"{KEY_OPTIMIZER}: {mode} steps the zero1_flat master buckets one at a time; this run has none "
                f"(primus_diffusion_parallel.sharding is {self._sharding()}, or there is a single data-parallel rank)"
            )
        if flat is not None and flat.fused_step != (mode == "fused"):
            raise ValueError(
                f"{KEY_OPTIMIZER}: {mode} does not match the flat buckets (built with fused_step={flat.fused_step})"
            )
        return mode

    def _trainable_parameters(self) -> list:
        """The parameters the optimizer updates (and the clip and the checkpoint cover): the model's trainable ones. An engine whose
        trainable parameters are not the model's own objects at this point overrides it."""
        return [p for p in self.module.parameters() if p.requires_grad]

    def _decide_fold(self, params) -> bool:
        """Whether the clip folds into the optimizer step; a failed safety condition pins it off with a note."""
        if not self.config.fold_grad_clip:
            return False
        reason = None
        if self.optimizer_impl not in GRAD_SCALE_IMPLS:
            reason = f"optimizer.impl {self.optimizer_impl!r} (foreach AdamW) does not honour grad_scale"
        elif self._is_zero1():
            reason = "ZeroRedundancyOptimizer does not forward grad_scale to its partition's optimizer (zero1 clips explicitly)"
        elif self.optimizer_impl == "fused" and any(hasattr(p, "full_tensor") for p in params):
            reason = "a plain fused AdamW cannot mix the plain grad_scale tensor with DTensor gradients"
        if reason:
            self.perf_notes["fold_grad_clip"] = f"pinned off: {reason}"
            return False
        return True

    def sync_free_blockers(self) -> list:
        """Why this engine cannot run the sync-free step (empty: it can). The update is gated by the fused kernel's
        ``found_inf``, which only ``local_shard`` and ``fused`` honour; the foreach AdamW (``impl: torch``) would apply the
        non-finite update."""
        out = []
        if self._is_ddp():
            out.append(
                f"sharding {self._sharding()}: sync-free is not validated with DDP / ZeroRedundancyOptimizer"
            )
        if self._is_zero1():
            out.append(
                "sharding zero1 (ZeroRedundancyOptimizer) does not forward found_inf to its partition's optimizer, "
                "so a non-finite step could not be gated on the device"
            )
        if self.optimizer_impl not in GRAD_SCALE_IMPLS:
            out.append(
                f"optimizer.impl {self.optimizer_impl!r} (foreach AdamW) does not honour the fused kernel's found_inf, so "
                "a non-finite step could not be gated on the device; use impl auto, local_shard or fused"
            )
        return out

    def flush_counters(self) -> None:
        """Move the device counters of the sync-free steps to the host (one blocking read: a save, the train end).

        ``global_step`` (``engine_step`` of a checkpoint) counts applied updates; the device holds the count of the steps
        since the last flush, because a non-finite step applies none and the host does not know which."""
        if self._dev_applied is None and not self._dev_attempts:
            return
        with boundary("engine_counters"):
            applied = int(self._dev_applied) if self._dev_applied is not None else 0
        self.global_step += applied
        self.skipped_steps += self._dev_attempts - applied
        self._dev_applied, self._dev_attempts = None, 0

    def _apply_lora(self, model):
        from peft import LoraConfig as PeftLoraConfig
        from peft import get_peft_model

        l = self.config.lora
        caps = getattr(type(model), "capabilities", None)
        if caps is not None and not caps.lora:
            raise ValueError(f"{type(model).__name__} does not declare LoRA support")
        peft_cfg = PeftLoraConfig(
            r=l.rank,
            lora_alpha=l.alpha if l.alpha is not None else l.rank,
            lora_dropout=l.dropout,
            target_modules=l.target_modules,
        )
        self._peft = True
        self._peft_cfg = peft_cfg
        # PEFT keeps the adapters of a bf16 base in fp32 unless told not to (``autocast_adapter_dtype``), which would
        # leave the trainable parameters, their gradients and AdamW state in fp32 under ``param_dtype: bfloat16``
        bf16 = self.config.param_dtype == "bfloat16"
        peft_model = get_peft_model(model, peft_cfg, autocast_adapter_dtype=not bf16)
        if bf16:  # adapters of a module the model keeps in fp32 follow the run's dtype too
            for p in peft_model.parameters():
                if p.requires_grad and p.dtype is not torch.bfloat16:
                    p.data = p.data.to(torch.bfloat16)
        return peft_model

    def add_frozen_role(self, name: str, module: Optional[torch.nn.Module] = None) -> torch.nn.Module:
        """A frozen copy (reference, teacher). ``module=None`` deep-copies the current policy."""
        if name in self.frozen_roles:
            raise ValueError(f"role {name!r} already exists")
        if module is None and (self._is_fsdp() or self._flat() is not None):
            raise NotImplementedError(
                "add_frozen_role(None) copies the policy; pass a module when sharded (or use the LoRA-off reference)"
            )
        role = module if module is not None else copy.deepcopy(self._base_model())
        role.requires_grad_(False)
        self.frozen_roles[name] = role.to(self.config.device).eval()
        return self.frozen_roles[name]

    def _base_model(self):
        return self.module.get_base_model() if self._peft else self.module

    # ------------------------------------------------------------------ modes / state
    @property
    def is_param_offload_enabled(self) -> bool:
        return self._param_offloaded

    @property
    def is_optimizer_offload_enabled(self) -> bool:
        return self._optim_offloaded

    @staticmethod
    def _pmesh():
        from primus.backends.diffusion.diffusers.distributed.state import (
            get_parallel_mesh,
        )

        return get_parallel_mesh()

    def get_data_parallel_size(self) -> int:
        pm = self._pmesh()
        if pm is not None:
            return pm.dp_size
        return torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1

    def get_data_parallel_rank(self) -> int:
        pm = self._pmesh()
        if pm is not None:
            return pm.dp_rank
        return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0

    def get_data_parallel_group(self) -> Any:
        pm = self._pmesh()
        if pm is not None:
            return pm.dp_group
        return torch.distributed.group.WORLD if torch.distributed.is_initialized() else None

    def is_mp_src_rank_with_outputs(self) -> bool:
        """True on one rank per model-parallel group: the ranks of a CP x TP group hold the same outputs."""
        pm = self._pmesh()
        return pm is None or pm.dims.is_mp_src(pm.rank)

    @contextlib.contextmanager
    def train_mode(self, **kwargs: Any):
        prev = self.module.training
        self.module.train()
        try:
            yield
        finally:
            self.module.train(prev)

    @contextlib.contextmanager
    def eval_mode(self, **kwargs: Any):
        prev = self.module.training
        self.module.eval()
        try:
            yield
        finally:
            self.module.train(prev)

    def disable_adapter(self):
        """LoRA off: the reference policy. A no-op context for full-weight training."""
        return self.module.disable_adapter() if self._peft else contextlib.nullcontext()

    # ------------------------------------------------------------------ steps
    def optimizer_zero_grad(self) -> None:
        flat = self._flat()
        # the gradients live in the flat buckets; the optimizer's are views of the shard gradient
        if flat is not None:
            flat.zero_grad()
            return
        self.optimizer.zero_grad(set_to_none=True)

    def sync_tp_replicated_grads(self) -> int:
        """Combine the TP-replicated parameters' gradients over the TP group: averaged, or summed for the parameters that
        hold a partial gradient (see ``tp.sync_tp_replicated_grads``); a
        no-op without tensor parallelism. Called by ``optimizer_step`` before the norm and the clip."""
        from primus.backends.diffusion.diffusers.distributed.state import (
            get_parallel_mesh,
        )
        from primus.backends.diffusion.diffusers.distributed.tp import (
            sync_tp_replicated_grads,
        )

        pmesh = get_parallel_mesh()
        group = None if pmesh is None else pmesh.tp_group
        if group is None:
            return 0
        return sync_tp_replicated_grads(self.module, group)

    def _check_compile_breaks_once(self) -> None:
        """Rank 0 warns, once, at the first optimizer step of a compiled run (every compile of the first step has happened), when dynamo
        counted a graph break other than a MoE layer run eagerly. The pipeline engine does the same after its second schedule step.
        """
        if self._compile_breaks_checked:
            return
        self._compile_breaks_checked = True
        from primus.backends.diffusion.diffusers.compile.config import CompileConfig

        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        if CompileConfig.from_options().enable and rank == 0:
            from primus.backends.diffusion.diffusers.compile.hook import (
                warn_unexpected_graph_breaks,
            )

            warn_unexpected_graph_breaks()

    def optimizer_step(self) -> float:
        self._check_compile_breaks_once()
        if self.grad_probe is not None:
            self.grad_probe(self, "pre_sync")
        self.sync_tp_replicated_grads()
        if self.grad_probe is not None:
            self.grad_probe(self, "post_sync")
        params = [p for g in self.optimizer.param_groups for p in g["params"]]
        # clip_grad_norm_ is DTensor-aware (the norm is global over FSDP shards); an infinite max only measures
        max_norm = self.config.max_grad_norm if self.config.max_grad_norm is not None else float("inf")
        scale = None
        flat = self._flat()
        if flat is not None:
            # flat buckets: finish the reduce-scatters, then the norm is a local sum of squares over this rank's fp32
            # shard plus one scalar all-reduce (``clip_grad_norm_`` over uneven shards is not collective-safe)
            flat.finish_grad_sync()
            total = flat.global_grad_norm()
            if self.fold_grad_clip and self._can_fold(params):
                gn_t, scale = self._norm_and_scale(params, max_norm, total_norm=total)
            else:
                gn_t = total
                if max_norm != float("inf"):  # the same formula and epsilon as ``clip_grads_with_norm_``
                    coef = torch.clamp(max_norm / (total + 1e-6), max=1.0)
                    torch._foreach_mul_([p.grad for p in params], coef)
        elif self.fold_grad_clip and self._can_fold(params):
            gn_t, scale = self._norm_and_scale(params, max_norm)
        else:
            groups = _mesh_groups(params)
            if len(groups) > 1:  # parameters on different meshes (see ``_mixed_mesh_clip``)
                gn_t = _mixed_mesh_clip(groups, max_norm)
            else:
                gn_t = torch.nn.utils.clip_grad_norm_(params, max_norm)
        if self.config.sync_free:
            return self._step_on_device(gn_t, scale)
        gn = gn_t
        if hasattr(gn, "full_tensor"):
            gn = gn.full_tensor()
        gn = float(gn)
        self._skipped = not (gn == gn and gn != float("inf"))
        if self._skipped and not self.config.skip_nonfinite_grad:
            self.optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError(
                f"non-finite gradient norm ({gn}) at step {self.global_step}: this run does not skip such steps"
            )
        # non-finite gradient: no update, counted in skipped_steps (not global_step), LR not advanced
        if self._skipped:
            self.optimizer.zero_grad(set_to_none=True)
            self.skipped_steps += 1
        else:
            if scale is None:
                self.optimizer.step()
            else:  # the clip is folded: the fused kernel divides the gradients by the (device) scale
                self.optimizer.grad_scale = scale
                try:
                    self.optimizer.step()
                finally:
                    self.optimizer.grad_scale = None
            self.global_step += 1
        return gn

    def _step_on_device(self, gn_t, scale):
        """The sync-free update: the finite check and the gate are device ops, the host reads nothing.

        ``found_inf`` (1.0 when the norm is not finite) goes to the fused kernel, which then leaves the parameters, both
        Adam moments and the Adam ``step`` untouched: a dropped step is a no-op on the optimizer state. (Multiplying the
        gradients by 0 would not do it: ``nan * 0`` is ``nan``.) The attribute is set around the call and cleared in a
        ``finally``, so a stale flag cannot skip a later step (the checkpoint-time ``_init_unstepped_optimizer_state`` step
        and the MLPerf warm-up reset see none). The norm is global (a DTensor norm is gathered), so every rank agrees.
        Returns the device norm; the loop reads it a step late. In MLPerf mode (``skip_nonfinite_grad`` False) the update
        is still gated and the loop raises at the lagged read."""
        full = gn_t.full_tensor() if hasattr(gn_t, "full_tensor") else gn_t
        ok = torch.isfinite(full)
        opt = self.optimizer
        opt.found_inf = torch.where(ok, 0.0, 1.0).to(torch.float32)
        if scale is not None:
            opt.grad_scale = scale
        try:
            opt.step()
        finally:
            opt.found_inf = None
            opt.grad_scale = None
        self._dev_applied = ok.long() if self._dev_applied is None else self._dev_applied + ok.long()
        self._dev_attempts += 1
        self.last_step_ok = ok
        self._skipped = False  # the host does not know; the loop reads the device flag at the lagged flush
        return full

    def _can_fold(self, params) -> bool:
        """Per step safety condition of the folded clip: every gradient is fp32 (a bf16 gradient would take the
        scale in bf16: the Megatron bf16-multiplier lesson). If not, this step clips explicitly and says so once.

        ``flat_optimizer: fused`` has no fp32 gradient: its kernel reads the bf16 shard and divides it by the scale in fp32
        (one rounding of the quotient), so the folded clip is always safe there (and the only clip it has).
        """
        flat = self._flat()
        if flat is not None and flat.fused_step:
            return True
        grads = [p.grad for p in params if p.grad is not None]
        if all(g.dtype == torch.float32 for g in grads):
            return bool(grads)  # no gradient at all: the plain path (a zero norm)
        if not self._fold_warned:
            self._fold_warned = True
            self.perf_notes["fold_grad_clip"] = "pinned off at step time: a gradient is not fp32"
            self._record_pin("primus_diffusion_perf.fold_grad_clip", False, self.perf_notes["fold_grad_clip"])
            _LOG.warning(
                "grad clip not folded into the optimizer step: gradients are not all fp32; clipping explicitly"
            )
        return False

    def _record_pin(self, key: str, value: Any, note: str) -> None:
        """A decision taken at step time (the fold pinned off) goes into the resolved perf record in place, so
        ``run_summary.json`` and every later checkpoint say what the run did."""
        rec = self.perf_record
        if rec is None:
            return
        rec["values"][key] = value
        rec["sources"][key] = "pinned"
        rec.setdefault("notes", {})[key] = note
        rec.setdefault("pinned", {})[key] = note

    @staticmethod
    def grad_norm_sq_by_mesh(params) -> torch.Tensor:
        """The squared global gradient norm as a plain fp32 tensor (see the module function of the same name)."""
        return grad_norm_sq_by_mesh(params)

    @staticmethod
    def _norm_and_scale(params, max_norm: float, total_norm=None):
        """Global gradient norm (the call ``clip_grad_norm_`` makes, so the same value; returned already gathered
        over the shards, a replicated tensor) and the fp32 device scale ``max(1, (norm + 1e-6) / max_norm)`` the
        fused kernel divides the gradients by. Not clipping gives exactly 1.0, a division that changes no bit. The
        fused kernel writes the clipped gradient back into ``p.grad`` (the post-step state equals the explicit
        clip's)."""
        if total_norm is not None:  # already global (flat buckets: the shard norm reduced over the group)
            norm = total_norm
            full = norm.full_tensor() if hasattr(norm, "full_tensor") else norm
        else:
            groups = _mesh_groups(params)
            if len(groups) > 1:
                full = _mixed_mesh_norm(groups)
            else:
                grads = [p.grad for p in params if p.grad is not None]
                norm = torch.nn.utils.get_total_norm(grads, 2.0, False, None)
                full = norm.full_tensor() if hasattr(norm, "full_tensor") else norm
        if max_norm == float("inf"):
            return full, None  # nothing to clip: no scale at all
        ratio = (full + 1e-6) / max_norm
        return full, torch.where(ratio > 1.0, ratio, torch.ones_like(ratio))

    def skip_step(self) -> None:
        """Drop this step's gradients without updating (a loss spike); the LR schedule does not advance."""
        self.optimizer.zero_grad(set_to_none=True)
        self._skipped = True
        self.skipped_steps += 1

    def lr_scheduler_step(self) -> float:
        # a step the host knows it dropped (``skip_step``) does not advance the schedule, in either loop. A device-gated
        # non-finite step of the sync-free loop is not known on the host (``_skipped`` stays False): the schedule advances
        # (the Megatron behaviour); the sync loop holds it
        if not self._skipped:
            self.lr_scheduler.step()
        return self.lr_scheduler.get_last_lr()[0]

    def _autocast(self):
        if self.config.autocast_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(torch.device(self.config.device).type, dtype=self.config.autocast_dtype)

    def _dtype(self) -> Optional[torch.dtype]:
        """The dtype holding most parameters. Not the first parameter's: diffusers keeps some modules
        (time embedders, norms) in fp32 inside a bf16 model, and inputs must follow the bulk."""
        if self.config.autocast_dtype is not None:
            return None  # autocast casts the ops; inputs keep their dtype
        counts: Dict[torch.dtype, int] = {}
        for p in self.module.parameters():
            counts[p.dtype] = counts.get(p.dtype, 0) + p.numel()
        return max(counts, key=counts.get)

    def _forward(self, batch: Batch) -> EngineOutputs:
        pred = None
        if "noisy_latents" in batch and "timesteps" in batch:
            pred = self.module.predict(
                batch["noisy_latents"], batch["timesteps"], batch["conditioning"], batch.get("guidance")
            )
        return EngineOutputs(model=self.module, prediction=pred)

    def forward_backward_batch(
        self, batch: Batch, loss_function: LossFn, forward_only: bool = False, loss_scale: float = 1.0
    ) -> Dict[str, Any]:
        batch = _to_device(batch, self.config.device, self._dtype())
        sync_free = self.config.sync_free and not forward_only
        with torch.set_grad_enabled(not forward_only), self._autocast(), _device_metrics_ctx(sync_free):
            loss, metrics = loss_function(self._forward(batch), batch)
            if not forward_only:
                (loss * loss_scale).backward()
        if (
            sync_free
        ):  # this rank's loss as a device tensor: the data-parallel mean rides the lagged packed collective
            return {"loss": loss.detach(), "metrics": dict(metrics)}
        return {"loss": self._dp_mean(loss.detach()), "metrics": dict(metrics)}

    def _dp_mean(self, value: torch.Tensor) -> float:
        """The loss as logged: the mean over data-parallel ranks (each rank's own loss is local)."""
        pm = self._pmesh()
        if pm is None or pm.dp_size == 1:
            return float(value)
        v = value.float().clone().to(self.config.device)
        torch.distributed.all_reduce(v, group=pm.dp_group)
        return float(v) / pm.dp_size

    def train_batch(self, batch: Batch, loss_function: LossFn) -> Dict[str, Any]:
        with self.train_mode():
            self.optimizer_zero_grad()
            out = self.forward_backward_batch(batch, loss_function)
            out["metrics"]["grad_norm"] = self.optimizer_step()
            out["metrics"]["lr"] = self.lr_scheduler_step()
        return out

    def infer_batch(
        self, batch: Batch, loss_function: Optional[LossFn] = None, reduce_loss: bool = True
    ) -> Any:
        """``reduce_loss=False`` returns this rank's loss as a device tensor and skips the per-batch data-parallel
        mean (a host read plus an all-reduce); an evaluator that reduces its own sums once passes it."""
        with self.eval_mode(), torch.no_grad(), self._autocast():
            batch = _to_device(batch, self.config.device, self._dtype())
            outputs = self._forward(batch)
            if loss_function is None:
                return outputs
            loss, metrics = loss_function(outputs, batch)
            value = self._dp_mean(loss.detach()) if reduce_loss else loss.detach()
            return {"loss": value, "metrics": dict(metrics), "outputs": outputs}

    def compute_log_probs(
        self, trajectory: Trajectory, conditioning: Mapping[str, Any], **kwargs: Any
    ) -> torch.Tensor:
        """Per-step log-probabilities ``[B, steps]`` of a recorded SDE trajectory under the current policy.

        ``kwargs`` (``negative_conditioning``, ``guidance_scale``) go to the sampler. Gradients flow when the caller
        has them enabled (a training step); wrap in ``torch.no_grad()`` for the old-policy values.

        The forward runs under the engine's autocast, the backward runs wherever the caller calls it. Inside
        ``train_batch`` (the loss function calls this) that is the engine's own backward, inside autocast. For a
        model whose attention backward cannot run outside autocast (``check_backward_outside_autocast``: FLUX.2 with
        context parallelism, fp32 blocks and the native sdpa backend) the result carries a hook that refuses a
        backward outside autocast, when that backward starts: call this and run its backward inside
        ``torch.autocast`` (the autocast state at the call does not matter), or use ``backend: flash``."""
        if self.sampler is None:
            raise NotImplementedError("compute_log_probs needs a Sampler; pass sampler= to the engine")
        with self._autocast():
            log_probs = self.sampler.replay_log_probs(self.module.predict, trajectory, conditioning, **kwargs)
        self._refuse_backward_outside_autocast(log_probs)
        return log_probs

    def _refuse_backward_outside_autocast(self, log_probs: Any) -> None:
        """Put a hook on a result that has a graph: when its backward starts outside autocast, ask the model whether
        its attention backward can run there (it raises if not). What fails is the backward, not the call, so the
        autocast state at the call is not read; inside ``forward_backward_batch`` the engine's backward is inside
        autocast and the hook passes."""
        if self.config.autocast_dtype is None or not (torch.is_tensor(log_probs) and log_probs.requires_grad):
            return
        from primus.backends.diffusion.diffusers.attention import cp

        ulysses, ring = cp.cp_degrees()
        check = getattr(self._base_model(), "check_backward_outside_autocast", None)
        if ulysses * ring <= 1 or check is None:
            return
        device_type = torch.device(self.config.device).type
        dtype = self.config.autocast_dtype

        def refuse(_grad: torch.Tensor) -> None:
            if not torch.is_autocast_enabled(device_type):
                check(ulysses, ring, dtype)

        log_probs.register_hook(refuse)

    # ------------------------------------------------------------------ weights
    def get_per_tensor_param(
        self,
        lora_only: Optional[bool] = None,
        dtype: Optional[torch.dtype] = None,
        to_cpu: Optional[bool] = None,
        rank0_only: Optional[bool] = None,
        base_sync_done: bool = True,
        layered_summon: bool = False,
        **kwargs: Any,
    ) -> Tuple[Iterator[Tuple[str, torch.Tensor]], Optional[dict]]:
        """Full tensors one at a time with diffusers names, plus the PEFT config when the adapter is yielded.

        Unset arguments come from ``primus_diffusion_export`` (``dtype``, ``to_cpu``, ``rank0_only``, ``lora_only``).
        A LoRA run yields the adapter in diffusers LoRA naming by default; veRL's ``base_sync_done=False`` (the
        receiver has no base weights yet) yields the unmerged base weights instead, as does ``lora_only=False``. A
        full-weight run yields every weight. ``layered_summon`` is accepted for veRL compatibility and has no
        effect: sharded weights are always gathered one tensor at a time. The gather is a collective, so every
        rank must iterate the generator in step (``export/exporter.py``).
        """
        from primus.backends.diffusion.diffusers.export.config import ExportConfig
        from primus.backends.diffusion.diffusers.export.exporter import export_tensors

        self._wait_flat_params()
        cfg = ExportConfig.from_options()
        if lora_only is None:
            lora_only = cfg.lora_only if cfg.lora_only is not None else self._peft
        if self._peft and not base_sync_done:
            lora_only = False
        dtype = dtype if dtype is not None else cfg.torch_dtype()
        to_cpu = cfg.to_cpu if to_cpu is None else to_cpu
        rank0_only = cfg.rank0_only if rank0_only is None else rank0_only
        tensors = export_tensors(
            self.module, lora_only=lora_only, dtype=dtype, to_cpu=to_cpu, rank0_only=rank0_only
        )
        return tensors, (self._peft_cfg.to_dict() if self._peft and lora_only else None)

    def sample(self, noise: torch.Tensor, conditioning: Mapping[str, Any], **kwargs: Any):
        """Run the engine's sampler on the current policy (eval mode, no grad, the engine's autocast).

        ``kwargs`` go to ``sampler.sample`` (``num_steps``, ``negative_conditioning``, ``guidance_scale``,
        ``generator``, ``record_trajectory``)."""
        if self.sampler is None:
            raise NotImplementedError("sample needs a Sampler; pass sampler= to the engine")
        return self.sample_with(self.sampler, noise, conditioning, **kwargs)

    def sample_with(
        self,
        sampler: Any,
        noise: torch.Tensor,
        conditioning: Mapping[str, Any],
        predict: Optional[Any] = None,
        **kwargs: Any,
    ):
        """:meth:`sample` with an explicit sampler (validation sampling during training builds its own and leaves
        ``self.sampler`` alone) and optionally a wrapper of the policy's ``predict`` (``predict(x, t, conditioning)``,
        e.g. to pass an embedded guidance). Every rank of a sharded model must call it: the forward is a collective.

        The noise, the conditioning and a ``negative_conditioning`` keyword are moved to the engine's device together:
        the sampler concatenates the negative branch with the positive one, which needs both on the same device.
        """
        moved = {"noise": noise, "conditioning": conditioning}
        negative = kwargs.get("negative_conditioning")
        if negative is not None:
            moved["negative_conditioning"] = negative
        batch = _to_device(moved, self.config.device, None)
        if negative is not None:
            kwargs = {**kwargs, "negative_conditioning": batch["negative_conditioning"]}
        with self.eval_mode(), torch.no_grad(), self._autocast():
            fn = self.module.predict if predict is None else predict
            return sampler.sample(fn, batch["noise"], batch["conditioning"], **kwargs)

    def to(self, device: str, model: bool = True, optimizer: bool = True, grad: bool = True) -> None:
        if model and self._is_ddp():
            raise NotImplementedError(
                f"DiffusersEngine.to() is not supported with sharding {self._sharding()}: moving a DDP-wrapped model "
                "rebinds its parameter storage, which breaks the reducer buckets (and ZeroRedundancyOptimizer's "
                "parameter buckets, so ranks would silently stop receiving each other's updates); use zero2 / zero3 "
                "or keep the model on the device"
            )
        if grad and not model:
            raise ValueError("gradients can only be moved together with the model")
        if self._is_flat():
            raise NotImplementedError(
                "moving the model or the optimizer state is not supported with sharding zero1_flat: the parameters "
                "are views of flat device buffers"
            )
        if model:
            self.module.to(device)
            self._param_offloaded = torch.device(device).type == "cpu" and self.config.device != "cpu"
            if grad:
                for p in self.module.parameters():
                    if p.grad is not None:
                        p.grad = p.grad.to(device)
        if optimizer and self.optimizer is not None:
            # ZeroRedundancyOptimizer keeps its (sharded) state in the wrapped local optimizer, not in its own ``state``
            inner = getattr(self.optimizer, "optim", self.optimizer)
            for state in inner.state.values():
                for k, v in state.items():
                    if torch.is_tensor(v):
                        state[k] = v.to(device)
            self._optim_offloaded = torch.device(device).type == "cpu" and self.config.device != "cpu"

    # ------------------------------------------------------------------ checkpoints
    def save_pretrained(self, path: str, dtype: Optional[torch.dtype] = None) -> None:
        """Diffusers-format weights: loads in stock diffusers (full; ``config.json`` names the stock class, so
        ``diffusers.AutoModel.from_pretrained`` reads it) or as a PEFT adapter (LoRA).

        Floating tensors are cast to ``dtype`` (default: ``primus_diffusion_export.dtype``; unset keeps the stored
        dtype, which is fp32 for a run with fp32 master weights) before they are written. Under ``sharding:
        zero1_flat`` the stored weights are the resident bf16 ones (the fp32 masters are sharded optimizer state and
        are not written): ``final/`` is bf16, and an fp32 ``dtype`` only upcasts them.

        With several ranks, every rank calls it (sharded weights are gathered collectively, and the other ranks wait
        at a barrier); only rank 0 writes ``path``."""
        self._wait_flat_params()
        if dtype is None:
            from primus.backends.diffusion.diffusers.export.config import ExportConfig

            dtype = ExportConfig.from_options().torch_dtype()

        from primus.backends.diffusion.diffusers.export.exporter import keeps_fp32

        def cast(t: torch.Tensor, name: str = "") -> torch.Tensor:
            t = t.detach()
            return (
                t.to(dtype) if (dtype is not None and t.is_floating_point() and not keeps_fp32(name)) else t
            )

        full = self._gather_full_state()  # a collective under FSDP: every rank calls it
        # With several ranks only rank 0 writes (DDP replicas hold the same weights; the others have nothing to add),
        # so a second writer never truncates the config.json that rank 0 is reading back.
        multi = (
            full is not None
            or self._is_ddp()
            or self._is_flat()  # replicated (DDP, flat) ranks hold the same weights: rank 0 writes
            or (torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1)
        )
        if multi and torch.distributed.get_rank() != 0:
            torch.distributed.barrier()  # wait for rank 0 to finish writing
            return
        os.makedirs(path, exist_ok=True)
        if self._peft:
            from peft import get_peft_model_state_dict
            from safetensors.torch import save_file

            adapter = get_peft_model_state_dict(self.module, state_dict=full)  # full None: the live weights
            if full is None and dtype is None:
                self.module.save_pretrained(path)  # adapter_model.safetensors + adapter_config.json
            else:  # sharded: PEFT would save DTensors, so write the gathered adapter itself
                self.module.peft_config["default"].save_pretrained(path)
                save_file(
                    {k: cast(v, k).contiguous().cpu() for k, v in adapter.items()},
                    os.path.join(path, "adapter_model.safetensors"),
                )
            # also the diffusers LoRA layout, which stock `load_lora_adapter` / `load_lora_weights` read
            state = diffusers_lora_names(adapter)
            save_file(
                {k: cast(v, k).contiguous().cpu() for k, v in state.items()},
                os.path.join(path, "pytorch_lora_weights.safetensors"),
            )
        elif full is not None or dtype is not None or self._fused_export():
            # not sharded but a dtype cast: cast on the host (a model with fused parameters always takes this path:
            # its own save_pretrained would write the fused names)
            if full is not None:  # cast in place, one tensor at a time: the host never holds both copies
                for k in list(full):
                    full[k] = cast(full.pop(k), k).cpu()
                weights = full
            else:
                weights = {k: cast(v, k).cpu() for k, v in self.module.state_dict().items()}
            # diffusers' save_pretrained reads the module's own (sharded) state, so load the gathered tensors
            # into a meta-device copy (assign: no second copy of the weights) and save that
            base = self._base_model()
            with torch.device("meta"):
                plain = type(base).from_config(base.config)
            copy_settings = getattr(base, "copy_runtime_settings", None)
            if (
                copy_settings is not None
            ):  # settings that live outside the diffusers config (e.g. Flux QK-norm eps)
                copy_settings(plain)
            stock = getattr(base, "stock_state_dict", None)
            if self._fused_export() and stock is not None:  # fused parameters -> the stock diffusers names
                full = None  # drop the gathered dict: stock() empties `weights`, so only the split tensors remain
                weights = stock(weights)
            plain.load_state_dict(weights, assign=True)
            plain.save_pretrained(path)
        else:
            self.module.save_pretrained(path)
        if not self._peft:  # a LoRA directory holds the adapter (adapter_config.json), not a model config
            _record_stock_class_name(path, self._base_model())
        if multi:
            torch.distributed.barrier()  # rank 0 has written; the other ranks wait for it above

    def _fused_export(self) -> bool:
        """The model's live parameters are concatenations of several diffusers tensors (``export_splits()``) or
        pieces of one (``export_merges()``): the stock names need a conversion."""
        base = self._base_model()
        splits, merges = getattr(base, "export_splits", None), getattr(base, "export_merges", None)
        return bool((splits is not None and splits()) or (merges is not None and merges()))

    def _is_ddp(self) -> bool:
        """The model was wrapped by the DDP build hook (``sharding: ddp | zero1`` on more than one rank)."""
        from primus.backends.diffusion.diffusers.distributed.ddp import ddp_of

        return ddp_of(self.module) is not None

    def _flat(self):
        """The flat-bucket manager the ``zero1_flat`` build hook attached to the model, else ``None``."""
        from primus.backends.diffusion.diffusers.distributed.flat_buckets import flat_of

        return flat_of(self.module)

    def _is_flat(self) -> bool:
        """The model's parameters are bf16 views of flat buckets (``sharding: zero1_flat`` on more than one rank)."""
        return self._flat() is not None

    def _wait_flat_params(self) -> None:
        """``zero1_flat``: the all-gathers of the last step are waited by the next forward's pre-hooks, and no forward
        runs before ``final/`` or an export reads the weights: wait for them here (a stream wait, not a host sync).
        """
        flat = self._flat()
        if flat is not None:
            flat.prepare_export()  # also waits; the pre-quantized weight buckets refresh their bf16 weights from the masters

    @staticmethod
    def _sharding() -> str:
        from primus.backends.diffusion.diffusers.distributed.ddp import (
            sharding_from_options,
        )

        return sharding_from_options()

    def _is_zero1(self) -> bool:
        return self._is_ddp() and self._sharding() == "zero1"

    def no_sync(self):
        """Context for a non-final micro-batch of a gradient accumulation: under DDP the gradient all-reduce is
        skipped (the final micro-batch reduces the sum, so one all-reduce per optimizer step). A no-op context
        otherwise (FSDP2 reduces every micro-batch)."""
        from primus.backends.diffusion.diffusers.distributed.ddp import no_sync_context

        flat = self._flat()
        if flat is not None:  # the bf16 buckets accumulate; the last micro-batch reduce-scatters
            return flat.no_sync()
        return no_sync_context(self.module)

    def _is_fsdp(self) -> bool:
        from torch.distributed.fsdp import FSDPModule

        return isinstance(self._base_model(), FSDPModule)

    def _gather_full_state(self) -> Optional[Dict[str, torch.Tensor]]:
        """Full (unsharded) CPU state dict when the module is FSDP-sharded; ``None`` otherwise."""
        from torch.distributed.fsdp import FSDPModule

        if not isinstance(self._base_model(), FSDPModule):
            return None
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions,
            get_model_state_dict,
        )

        # LoRA: only the trainable adapter is gathered, not the frozen base model (tens of GB on rank 0)
        return get_model_state_dict(
            self.module,
            options=StateDictOptions(full_state_dict=True, cpu_offload=True, ignore_frozen_params=self._peft),
        )

    # -- async checkpointing seam ---------------------------------------------------------
    def _checkpoint_group(self):
        """A gloo group for the background DCP thread and the completion flag, created once. It keeps the
        async save's collectives off the training (NCCL) group, so they never interleave with step collectives.
        """
        if not torch.distributed.is_initialized():
            return None
        if self._ckpt_group is None:
            from datetime import timedelta

            from primus.backends.diffusion.diffusers.resilience.config import (
                collective_timeout,
            )

            # bounded: a writer blocked on a dead peer fails after the timeout instead of keeping the process alive
            self._ckpt_group = torch.distributed.new_group(
                backend="gloo", timeout=collective_timeout() or timedelta(minutes=30)
            )
        return self._ckpt_group

    def wait_for_checkpoint(self) -> Optional[Dict[str, Any]]:
        """Finish the in-flight async save, if any: wait for the writers, then mark the checkpoint COMPLETE.

        A collective when sharded (every rank must call it at the same point; ``save_checkpoint`` and the
        loop do). Returns the stats of the finished save, ``None`` when nothing was pending."""
        pending, self._pending_checkpoint = self._pending_checkpoint, None
        if pending is None:
            return None
        t0 = time.perf_counter()
        error: Optional[BaseException] = None
        try:
            pending["future"].result()
        except BaseException as exc:  # noqa: BLE001 - reported on every rank below
            error = exc
        group = self._checkpoint_group()
        failed = error is not None
        if (
            group is not None
        ):  # every rank must know if any rank's writer failed, or rank 0 would mark it COMPLETE
            flag = torch.tensor([1 if failed else 0], dtype=torch.int32)
            torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX, group=group)
            failed = bool(flag.item())
        if failed:
            raise RuntimeError(f"async checkpoint {pending['path']} failed") from error
        self._mark_complete(pending["path"], pending["step"], group)
        stats = self.checkpoint_stats
        if stats.get("path") == pending["path"]:
            stats["total_s"] = time.perf_counter() - pending["t_start"]
            stats["wait_s"] = time.perf_counter() - t0
        return stats

    def _mark_complete(self, path: str, step: int, group=None) -> None:
        """COMPLETE goes last, after every rank's files exist (a barrier), then everyone waits for it."""
        if torch.distributed.is_initialized():
            torch.distributed.barrier(group=group)
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            _fsync_dir(path)  # the files every rank wrote are listed in the directory before the marker is
            tmp = os.path.join(path, "COMPLETE.tmp")
            with open(tmp, "w") as f:
                json.dump({"global_step": step}, f)
            _fsync_file(tmp)
            os.replace(tmp, os.path.join(path, "COMPLETE"))  # last: marks the checkpoint finished
            _fsync_dir(path)
        if torch.distributed.is_initialized():
            torch.distributed.barrier(group=group)

    def save_checkpoint(
        self,
        local_path: str,
        hdfs_path: Optional[str] = None,
        global_step: Optional[int] = None,
        max_ckpt_to_keep: Optional[int] = None,
        extra_state: Optional[Mapping[str, Any]] = None,
        async_save: Optional[bool] = None,
        **kwargs: Any,
    ) -> None:
        """DCP save of model + optimizer, plus scheduler/step/extra state in ``trainer_state.pt``.

        ``async_save`` (default: ``self.async_checkpoint``) stages the state to CPU and returns while the
        writers run in the background; the COMPLETE marker is written by :meth:`wait_for_checkpoint` once they
        finish. One save is in flight: this call first waits for the previous one. The time this call blocked
        the caller is in ``self.checkpoint_stats["blocking_s"]``."""
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint import FileSystemWriter
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions,
            get_state_dict,
        )

        if max_ckpt_to_keep is not None:
            raise ValueError(
                "max_ckpt_to_keep is not supported by the engine: set primus_diffusion_resilience.keep_last_n "
                "(retention is applied by the trainer loop, which owns the checkpoint directory)"
            )
        self.flush_counters()  # engine_step counts applied updates; the sync-free steps hold theirs on the device
        t_call = time.perf_counter()
        self.wait_for_checkpoint()  # one save in flight; the wait is part of what this call blocked
        wait_prev = time.perf_counter() - t_call
        use_async = self.async_checkpoint if async_save is None else bool(async_save)
        if use_async and self._is_zero1():
            raise ValueError(
                "an async checkpoint is refused with sharding zero1: its optimizer state is consolidated on rank 0 "
                "and saved synchronously (set primus_diffusion_resilience.async_checkpoint: false)"
            )
        t0 = time.perf_counter()
        group = self._checkpoint_group()
        # a re-save into a complete directory must not look complete while it is being rewritten
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            with contextlib.suppress(FileNotFoundError):
                os.remove(os.path.join(local_path, "COMPLETE"))
        if torch.distributed.is_initialized():
            torch.distributed.barrier(group=group)
        future = None
        flat = self._flat()
        if self._is_zero1():
            self._save_zero1(local_path)  # a collective (consolidate), then rank 0 writes
        elif flat is not None:
            # every rank writes its own shard of the masters and of the Adam state (DCP, no consolidation); the bf16
            # weights are round(master) and are rebuilt on load
            state = {"flat": flat.state_dict(self.optimizer)}
            # ``overwrite`` is passed here as for the layouts below: torch plans to flip its default to False
            writer = FileSystemWriter(local_path, overwrite=True)
            if use_async:
                future = _async_save(state, local_path, writer, self._checkpoint_group())
            else:
                dcp.save(state, checkpoint_id=local_path, storage_writer=writer)
        else:
            self._init_unstepped_optimizer_state()
            msd, osd = get_state_dict(
                self.module, self.optimizer, options=StateDictOptions(ignore_frozen_params=True)
            )
            state = {"model": msd, "optim": osd}
            # ``overwrite`` is passed, not left to torch's default (which torch plans to flip to False): a save into a
            # directory that holds an earlier one replaces its files, as it always has
            writer = FileSystemWriter(local_path, overwrite=True)
            if use_async:  # returns after staging to CPU: the live tensors may change from here on
                future = _async_save(state, local_path, writer, self._checkpoint_group())
            else:
                dcp.save(
                    state, checkpoint_id=local_path, storage_writer=writer
                )  # a collective: every rank is done here
        pm = self._pmesh()
        extra = dict(extra_state or {})
        # the loop counts every attempted step, skipped ones included, and ``TrainerLoop.resume`` reads this value as
        # the loop step: without a caller-supplied step, applied updates plus skipped steps is that count
        step = self.global_step + self.skipped_steps if global_step is None else global_step
        os.makedirs(local_path, exist_ok=True)
        if pm is not None and pm.dims.is_state_writer(pm.rank):
            # provider state (noise generator, process-wide generators, data position) differs per data-parallel
            # rank and, where a pipeline has stages that draw different amounts, per stage; the CP / TP peers of a
            # stage share it, so one of them writes it
            providers = _providers_file(local_path, pm.dp_rank, pm.pp_rank)
            torch.save(extra, providers)
            _fsync_file(providers)
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            torch.save(
                {
                    "global_step": step,
                    "engine_step": self.global_step,
                    # data-parallel size of the writer: a rank at or above it has no state of its own on resume
                    "dp_size": 1 if pm is None else pm.dp_size,
                    # one provider file per data-parallel group and pipeline stage (``providers_dp<k>[_pp<s>].pt``):
                    # a stage's file missing from such a checkpoint is an error, not a fallback to stage 0's
                    "providers_per_stage": pm is not None,
                    "skipped_steps": self.skipped_steps,
                    "scheduler": self.lr_scheduler.state_dict(),
                    "extra": extra,
                    # the resolved perf policy of the run that wrote this checkpoint (None: no policy resolved)
                    "perf_policy": self.perf_record,
                    # the storage dtype of the parameters and the optimizer state (primus_diffusion_parallel.param_dtype)
                    "param_dtype": self.config.param_dtype,
                    # settings outside the weights the model must be resumed with (e.g. the Wan 2.2 expert)
                    "model_runtime": dict(getattr(self._base_model(), "runtime_state", dict)()),
                    # zero1_flat: the layout the per-rank shards were written for, and the optimizer hyperparameters
                    # (the DCP route restores the latter through the optimizer state dict)
                    "flat_layout": None if flat is None else flat.layout_signature(),
                    "optimizer_groups": (
                        None
                        if flat is None
                        else [
                            {k: v for k, v in g.items() if k != "params"} for g in self.optimizer.param_groups
                        ]
                    ),
                },
                os.path.join(local_path, "trainer_state.pt"),
            )
            _fsync_file(os.path.join(local_path, "trainer_state.pt"))
        self.checkpoint_stats = {
            "path": local_path,
            "step": step,
            "async": use_async,
            "wait_prev_s": wait_prev,
        }
        if use_async:
            self._pending_checkpoint = {
                "future": future,
                "path": local_path,
                "step": step,
                "t_start": t0,
            }
        else:
            self._mark_complete(local_path, step, group)
        blocking = time.perf_counter() - t_call  # includes the wait for the previous save
        self.checkpoint_stats["blocking_s"] = blocking
        if not use_async:
            self.checkpoint_stats["total_s"] = time.perf_counter() - t0

    ZERO1_FILE = "zero1_state.pt"

    def _save_zero1(self, local_path: str) -> None:
        """``ZeroRedundancyOptimizer`` keeps each rank's partition of the Adam state, which DCP's optimizer
        state dict does not handle: ``consolidate_state_dict(to=0)`` (a collective) gathers the whole state on
        rank 0, which writes model and optimizer state itself (synchronous). Every rank has identical weights.
        """
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions,
            get_model_state_dict,
        )

        self.optimizer.consolidate_state_dict(to=0)
        if torch.distributed.get_rank() == 0:
            os.makedirs(local_path, exist_ok=True)
            model = get_model_state_dict(self.module, options=StateDictOptions(ignore_frozen_params=True))
            tmp = os.path.join(local_path, self.ZERO1_FILE + ".tmp")
            torch.save({"model": model, "optim": self.optimizer.state_dict()}, tmp)
            # not a DCP shard, so nothing else syncs it; the marker must not name a truncated file
            _fsync_file(tmp)
            os.replace(tmp, os.path.join(local_path, self.ZERO1_FILE))

    def _load_zero1(self, local_path: str) -> None:
        """Every rank reads rank 0's consolidated file (shared filesystem, as the DCP checkpoints assume);
        ``ZeroRedundancyOptimizer.load_state_dict`` keeps the partition each rank owns.

        Memory: ``torch.load`` materialises the whole consolidated state (model plus the full Adam state) in host
        RAM on every rank, so a resume needs world-size x that much host memory per node."""
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions,
            set_model_state_dict,
        )

        path = os.path.join(local_path, self.ZERO1_FILE)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{local_path} has no {self.ZERO1_FILE}: it was not written by a sharding zero1 run"
            )
        state = torch.load(path, map_location="cpu", weights_only=True)  # tensors and plain containers only
        set_model_state_dict(
            self.module, state["model"], options=StateDictOptions(ignore_frozen_params=True, strict=False)
        )
        self.optimizer.load_state_dict(state["optim"])

    def _load_flat(self, local_path: str, meta: Dict[str, Any]) -> None:
        """``zero1_flat``: every rank reads its own shard keys into the live master / Adam tensors, then the bf16 weights
        of all ranks are rebuilt from the masters (a collective). The layout (data-parallel size, buckets, parameters) has
        to match the writer's."""
        import torch.distributed.checkpoint as dcp

        flat = self._flat()
        saved = meta.get("flat_layout")
        if saved is None:
            raise ValueError(f"{local_path} was not written by a sharding zero1_flat run (no flat_layout)")
        now = flat.layout_signature()
        if saved != now:
            raise ValueError(
                f"{local_path} was written for a different zero1_flat layout: saved {saved}, this run {now} "
                "(the data-parallel size, the bucket size and the model must match)"
            )
        state = {"flat": flat.state_dict(self.optimizer)}
        dcp.load(state, checkpoint_id=local_path)
        for group, saved_group in zip(self.optimizer.param_groups, meta.get("optimizer_groups") or []):
            group.update(saved_group)  # lr, betas, weight_decay, ... as saved
        flat.sync_params_from_masters()

    def _init_unstepped_optimizer_state(self) -> None:
        """Give every trainable parameter that never received a gradient an (all-zero, step 0) optimizer state.

        AdamW only creates state for parameters that had a gradient. Some models have trainable parameters that
        never do (Qwen-Image's last-block text stream is computed but dropped by stock diffusers). A fresh engine
        that loads the checkpoint initializes state for every parameter (torch's ``get_state_dict`` does), so a
        checkpoint without those keys fails to load ("Missing key in checkpoint state_dict"): a run that
        restarted from its latest checkpoint could not resume. One zero-gradient, zero-learning-rate step on just
        those parameters creates the state without moving anything."""
        opt = self.optimizer
        missing = [p for g in opt.param_groups for p in g["params"] if p.requires_grad and p not in opt.state]
        if not missing or not opt.state:  # nothing stepped yet: torch initializes all of it on its own
            return
        grads = {p: p.grad for g in opt.param_groups for p in g["params"]}
        lrs = [g["lr"] for g in opt.param_groups]
        try:
            for p in grads:
                p.grad = None
            for p in missing:
                p.grad = torch.zeros_like(p)
            for g in opt.param_groups:
                g["lr"] = 0.0
            opt.step()
        finally:
            for p, grad in grads.items():
                p.grad = grad
            for g, lr in zip(opt.param_groups, lrs):
                g["lr"] = lr
        for p in missing:
            step = opt.state[p].get("step")
            if torch.is_tensor(step):
                step.zero_()

    def load_checkpoint(
        self,
        local_path: str,
        hdfs_path: Optional[str] = None,
        del_local_after_load: bool = True,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions,
            get_state_dict,
            set_state_dict,
        )

        if not os.path.exists(os.path.join(local_path, "COMPLETE")):
            raise FileNotFoundError(f"{local_path} is not a complete checkpoint")
        # weights_only: these files hold tensors, numbers, strings and plain containers, so a checkpoint directory
        # written by someone else cannot unpickle code. A state provider must return the same kinds of values.
        meta = torch.load(os.path.join(local_path, "trainer_state.pt"), weights_only=True)
        self._refuse_pipeline_checkpoint(local_path, meta)
        check = getattr(self._base_model(), "check_resume_state", None)
        if check is not None:  # a checkpoint of another expert / setting fails before any state is applied
            check(meta.get("model_runtime"))
        saved_dtype = meta.get(
            "param_dtype", "float32"
        )  # checkpoints from before the key always had fp32 masters
        if saved_dtype != self.config.param_dtype:
            raise ValueError(
                f"{local_path} was written with primus_diffusion_parallel.param_dtype: {saved_dtype}, this run has "
                f"{self.config.param_dtype}: loading would round the saved weights and AdamW state to the other dtype "
                "without a message. Resume with the same param_dtype, or start a new run from the diffusers-format "
                "weights the old run exported"
            )
        opts = StateDictOptions(ignore_frozen_params=True, strict=False)  # frozen base weights are not saved
        if self._is_zero1():
            self._load_zero1(local_path)
        elif self._flat() is not None:
            self._load_flat(local_path, meta)
        else:
            msd, osd = get_state_dict(self.module, self.optimizer, options=opts)
            state = {"model": msd, "optim": osd}
            dcp.load(state, checkpoint_id=local_path)
            set_state_dict(
                self.module,
                self.optimizer,
                model_state_dict=state["model"],
                optim_state_dict=state["optim"],
                options=opts,
            )
        # loading replaced the param groups with the saved ones (the DCP and the zero1 path alike): keep the
        # configured optimizer.impl
        from primus.backends.diffusion.diffusers.engine.local_adamw import reassert_impl

        reassert_impl(self.optimizer, self.optimizer_impl)
        pm = self._pmesh()
        own = self._own_providers_file(local_path, pm, meta)
        # this rank's own (data-parallel group, stage) generators / data position
        if own and os.path.exists(own):
            meta["extra"] = torch.load(own, weights_only=True)
        elif own and self._no_state_of_its_own(meta, pm, local_path):
            # more data-parallel ranks than wrote this checkpoint: ``meta["extra"]`` is rank 0's, so taking its
            # generator state would give this rank rank 0's noise and timesteps. Keep the generator this rank was
            # seeded with (seed + dp_rank); the data position is still remapped from rank 0's state
            providers = dict((meta.get("extra") or {}).get("providers") or {})
            if providers.pop("rng", None) is not None:
                meta["extra"] = {**meta["extra"], "providers": providers}
                _LOG.warning(
                    "data-parallel rank %d has no state of its own in %s (it was written by fewer ranks): "
                    "keeping its own noise generator instead of rank 0's",
                    pm.dp_rank, local_path,
                )  # fmt: skip
        self.lr_scheduler.load_state_dict(meta["scheduler"])
        self.global_step = meta["engine_step"]
        self.skipped_steps = int(meta.get("skipped_steps", 0))
        self._dev_applied, self._dev_attempts, self.last_step_ok = None, 0, None
        self._compare_perf_policy(meta.get("perf_policy"))
        return meta

    def _refuse_pipeline_checkpoint(self, local_path: str, meta: Dict[str, Any]) -> None:
        """A checkpoint written by a pipeline run holds stage-local names and per-stage optimizer groups: a run
        without a pipeline cannot load it. Refuse it with the layout message, before the distributed checkpoint load
        fails on a key. The pipeline engine checks the layout itself."""
        saved = (meta.get("extra") or {}).get(PP_LAYOUT_KEY)
        if saved is not None:
            raise ValueError(
                f"{local_path} was written with another pipeline layout and cannot be resumed here: "
                f"pp: checkpoint {saved.get('pp')} vs this run 1 "
                "(a PP checkpoint resumes only under the same pp_size, block split and data-parallel size)"
            )

    @staticmethod
    def _own_providers_file(local_path: str, pm: Any, meta: Dict[str, Any]) -> Optional[str]:
        """The provider-state file this rank loads: its pipeline stage's own.

        A checkpoint written since each stage kept its own says so (``providers_per_stage`` in ``trainer_state.pt``):
        a stage's file missing from it is an error, because the checkpoint is incomplete or was copied in part, and the
        rank would otherwise continue another stage's stream. A checkpoint from before has only the data-parallel
        rank's file (stage 0's state): a later stage then continues that stream, with a warning."""
        if pm is None:
            return None
        staged = _providers_file(local_path, pm.dp_rank, pm.pp_rank)
        base = _providers_file(local_path, pm.dp_rank)
        if os.path.exists(staged):
            return staged
        if meta.get("providers_per_stage"):
            if DiffusersEngine._no_state_of_its_own(meta, pm, local_path):
                return staged  # more data-parallel ranks than wrote it: the caller keeps this rank's own generator
            raise FileNotFoundError(
                f"{local_path} records one provider state per data-parallel group and pipeline stage, and "
                f"{os.path.basename(staged)} (data-parallel group {pm.dp_rank}, stage {pm.pp_rank}) is missing: the "
                "checkpoint is incomplete or was copied in part. Restore the file or resume from another checkpoint"
            )
        if staged != base and os.path.exists(base):
            _LOG.warning(
                "%s has no provider state for pipeline stage %d (it was written before each stage kept its own): "
                "this rank continues stage 0's process-wide random streams, so its draws after the resume are not "
                "those of an uninterrupted run",
                local_path, pm.pp_rank,
            )  # fmt: skip
            return base
        return staged

    @staticmethod
    def _no_state_of_its_own(meta: Dict[str, Any], pm: Any, local_path: str) -> bool:
        """True when this data-parallel rank is beyond the ranks that wrote the checkpoint. Decided from the writer's
        ``dp_size`` in ``trainer_state.pt``, so a checkpoint written without a mesh (no ``providers_dp*.pt``) counts too;
        a checkpoint from before that field falls back to the files present."""
        writer_dp = meta.get("dp_size")
        if writer_dp is not None:
            return pm.dp_rank >= int(writer_dp)
        return bool(glob.glob(os.path.join(glob.escape(local_path), "providers_dp*.pt")))

    def _compare_perf_policy(self, saved: Optional[Dict[str, Any]]) -> None:
        """Resuming under another perf policy is allowed (the parameters and the optimizer state keep their dtype, which
        :meth:`load_checkpoint` checks against ``param_dtype``; the impl is reasserted): warn with the differing knobs
        and record the diff in ``perf_record["resumed_diff"]`` (``run_summary.json`` ``perf_policy``). A checkpoint
        without a record is noted as unknown."""
        cur = self.perf_record
        if cur is None:
            return
        if not saved:
            cur["resumed_diff"] = {"unknown": "the checkpoint has no perf_policy record"}
            return
        changed = {}
        if saved.get("policy") != cur.get("policy"):
            changed["policy"] = [saved.get("policy"), cur.get("policy")]
        old, new = saved.get("values") or {}, cur.get("values") or {}
        for key in sorted(set(old) | set(new)):
            if old.get(key) != new.get(key):
                changed[key] = [old.get(key), new.get(key)]
        if changed:
            cur["resumed_diff"] = {"changed": changed}
            _LOG.warning(
                "resuming under a different perf policy than the checkpoint was written with: %s",
                "; ".join(f"{k}: {a!r} -> {b!r}" for k, (a, b) in changed.items()),
            )


def _mesh_groups(params) -> Dict[Any, list]:
    """Parameters with a gradient grouped by the device mesh of the gradient (``None``: a plain tensor). One group is the
    ordinary case (FSDP2 only, or no sharding); parameters sharded on different meshes (for example experts on
    ``(ep_shard, ep)`` and the rest on ``dp_shard_cp``) have norms that ``torch.stack`` refuses to combine."""
    groups: Dict[Any, list] = {}
    for p in params:
        if p.grad is not None:
            groups.setdefault(getattr(p.grad, "device_mesh", None), []).append(p)
    if None in groups and len(groups) > 1:
        raise ValueError(
            "gradient clipping found plain tensor gradients next to DTensor gradients: a plain gradient has no mesh, so "
            "its norm would be rank-local while the others are global (shard every trainable parameter, or freeze the rest)"
        )
    return groups


def _group_norm_sq(groups) -> torch.Tensor:
    """The sum over the mesh groups of the squared 2-norm of the group's gradients, as a plain fp32 0-dim tensor: each
    group's norm is gathered to a plain tensor (a DTensor norm is a ``_NormPartial``; ``full_tensor`` reduces it over
    the group's own mesh)."""
    sq = []
    for group in groups.values():
        n = torch.nn.utils.get_total_norm([p.grad for p in group], 2.0, False, None)
        sq.append((n.full_tensor() if hasattr(n, "full_tensor") else n).float().pow(2))
    return torch.stack(sq).sum()


def _mixed_mesh_norm(groups) -> torch.Tensor:
    """The global 2-norm over parameters on several meshes: the root of the sum of the groups' squared norms."""
    return _group_norm_sq(groups).sqrt()


def _mixed_mesh_clip(groups, max_norm: float) -> torch.Tensor:
    """``clip_grad_norm_`` for gradients on several meshes: the global norm, then every group scaled by the same
    coefficient ``min(1, max_norm / (norm + 1e-6))`` (the stock formula). Returns the (plain) norm."""
    total = _mixed_mesh_norm(groups)
    for group in groups.values():
        torch.nn.utils.clip_grads_with_norm_(list(group), max_norm, total)
    return total


#: Batch keys whose floating tensors are never cast to the model dtype: a timestep, a guidance value and a sigma
#: are positions on a continuous scale, and bf16 rounds them (0.123456 becomes 0.12353515625) before the model, the
#: noise schedule or the loss weights read them.
KEEP_PRECISION_KEYS = ("timesteps", "guidance", "sigmas")


def _to_device(batch: Batch, device: str, dtype: Optional[torch.dtype] = None) -> Batch:
    """Move a batch to the device. A CPU tensor bound for a CUDA device goes through pinned memory with
    ``non_blocking=True`` and ``record_stream`` (a pageable copy synchronizes the compute
    stream at every micro-batch when ``prefetch_to_device`` is off). The values are bitwise the blocking copy's.
    Floating tensors follow ``dtype`` (bf16 training) except under :data:`KEEP_PRECISION_KEYS`, which keep their own
    dtype, like the integer tensors and masks.
    """

    def move(v, keep=False):
        if torch.is_tensor(v):
            # floating inputs follow the model dtype (bf16 training); integer tensors, masks and the keys that
            # keep their precision are not cast
            cast = dtype if (dtype is not None and not keep and v.is_floating_point()) else None
            return to_device_async(v, torch.device(device), cast, record_stream=True)
        if isinstance(v, Mapping):
            return {k: move(x, keep or k in KEEP_PRECISION_KEYS) for k, x in v.items()}
        if isinstance(v, (list, tuple)) and v and torch.is_tensor(v[0]):
            return type(v)(move(x, keep) for x in v)
        return v

    return {k: move(v, k in KEEP_PRECISION_KEYS) for k, v in batch.items()}


def grad_norm_sq_by_mesh(params) -> torch.Tensor:
    """The squared global gradient 2-norm of ``params`` as a plain fp32 0-dim tensor, correct for gradients on several
    device meshes (tensor parallelism). It is the quantity a pipeline-parallel step all-reduces over the stage group
    before taking the root and calling ``torch.nn.utils.clip_grads_with_norm_``."""
    return _group_norm_sq(_mesh_groups(params))
