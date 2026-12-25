###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_parallel.sharding``: ``zero3`` (default) | ``zero2`` | ``zero1`` | ``ddp`` | ``zero1_flat``.

* ``zero3``: FSDP2 as always (the FSDP build hook).
* ``zero2``: FSDP2 with ``reshard_after_forward: false`` on every unit and the root (parameters stay gathered
  between forward and backward; gradients and optimizer state stay sharded).
* ``ddp``: ``DistributedDataParallel`` over the data-parallel group, replicated parameters and optimizer.
* ``zero1``: ``ddp`` plus ``ZeroRedundancyOptimizer`` (the engine builds it; ``parameters_as_bucket_view=True``):
  optimizer state is partitioned, parameters and gradients are replicated. This is optimizer-state sharding only,
  not Megatron's ``DistributedOptimizer`` (``zero2`` + ``bf16_all_gather`` + ``reduce_dtype: bfloat16`` is the closest
  equivalent, not an identical one). Its checkpoint is a consolidated state saved by rank 0 (synchronous).
* ``zero1_flat``: bf16 weights and gradients as views of flat bucket buffers on every rank, gradients reduce-scattered
  per bucket during backward, fp32 masters and Adam state sharded 1/DP, the bf16 shards all-gathered per bucket after the
  step and overlapped with the next forward (``distributed/flat_buckets.py``). Not DDP: its own hook, no wrapper module.

DDP options (YAML only): ``ddp_bucket_cap_mb`` (positive; unset: not passed, torch's own default incl. its small first bucket), ``gradient_as_bucket_view`` is always on,
``reduce_dtype: bfloat16`` registers torch's ``bf16_compress_hook`` (the gradient all-reduce moves bf16; the
optimizer still sees fp32 gradients; rank 0 logs it; the key was ignored under ddp / zero1 before).

``ddp`` / ``zero1`` are small-model modes (a replica of the fp32 masters plus Adam state per rank). They are
refused with ``dp_replicate > 1`` (HSDP has no meaning here) and with ``sp_size > 1`` (the CP gradients are partial
sums: the DDP mean would divide by dp x cp), and ``zero1`` with an async checkpoint. Compile stays pinned off
(the perf policy).

The DDP build hook (order 400) and the FSDP build hook are mutually exclusive: each applies for its own values.
DDP's reducer hooks run in ``DistributedDataParallel.forward``, so the engine's ``module.predict`` is routed
through a one-method shim module that DDP wraps; the engine keeps the plain model (``state_dict``, PEFT, export
names are unchanged) and reaches DDP through ``model._primus_ddp``.
"""

from __future__ import annotations

import contextlib
import logging
import math
from typing import Any, Optional

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.distributed.state import get_parallel_mesh

_LOG = logging.getLogger(__name__)

DDP_HOOK_ORDER = 400  # same slot as FSDP: the two hooks are mutually exclusive

options.declare("primus_diffusion_parallel", "sharding", "ddp_bucket_cap_mb")

SHARDINGS = ("zero3", "zero2", "zero1", "ddp", "zero1_flat")
REPLICATED = ("zero1", "ddp")
FLAT_SHARDINGS = ("zero1_flat",)  #: bf16 flat buckets with sharded masters (``distributed/flat_buckets.py``)
FSDP_SHARDINGS = ("zero3", "zero2")
KEY = "primus_diffusion_parallel.sharding"
BUCKET_CAP_KEY = "primus_diffusion_parallel.ddp_bucket_cap_mb"
REDUCE_DTYPE_KEY = "primus_diffusion_parallel.reduce_dtype"


def _is_rank0() -> bool:
    """True on rank 0 of the launched job (or when no process group exists)."""
    import torch.distributed as dist

    return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0


def bucket_cap_mb_from_options() -> Optional[float]:
    """``primus_diffusion_parallel.ddp_bucket_cap_mb``; ``None`` when unset (torch keeps its own default, including the
    small first bucket, only when ``bucket_cap_mb`` is not passed); raises unless set to a finite positive number.
    """
    value = options.number(BUCKET_CAP_KEY, None)
    if value is None:
        return None
    if not (math.isfinite(value) and value > 0):  # also rejects nan and inf
        raise ValueError(
            f"{BUCKET_CAP_KEY} must be a finite positive number of MiB, got {options.get(BUCKET_CAP_KEY)!r}"
        )
    return float(value)


def ddp_reduce_dtype() -> str:
    """``primus_diffusion_parallel.reduce_dtype`` (float32 | bfloat16), shared with the FSDP2 path."""
    from primus.backends.diffusion.diffusers.distributed.fsdp import (
        reduce_dtype_from_options,
    )

    return reduce_dtype_from_options()


def sharding_from_options() -> str:
    """The ``sharding`` value (unset or blank: ``zero3``); raises on anything outside ``SHARDINGS``."""
    value = options.get(KEY)
    if value is None or (isinstance(value, str) and not value.strip()):
        return "zero3"
    text = str(value).strip().lower()
    if text not in SHARDINGS:
        raise ValueError(f"{KEY} must be one of {SHARDINGS}, got {value!r}")
    return text


def validate_sharding(
    sharding: str, world: int, dp_replicate: int, cp: int, async_checkpoint: bool, grad_accum: int = 1
) -> None:
    """The composition rules, enforced at setup. ``world`` is the launched world size; ``grad_accum`` is
    ``training.gradient_accumulation_steps``."""
    bucket_cap_mb_from_options()  # a non-positive / malformed ddp_bucket_cap_mb fails at setup, for every sharding
    if sharding not in FLAT_SHARDINGS:
        from primus.backends.diffusion.diffusers.distributed.flat_buckets import (
            KEY_OPTIMIZER,
            flat_optimizer_from_options,
        )

        mode = flat_optimizer_from_options()
        if mode != "stock":
            raise ValueError(
                f"{KEY_OPTIMIZER}: {mode} steps the zero1_flat master buckets one at a time and needs "
                f"{KEY}: zero1_flat (got {sharding}); remove it or use sharding: zero1_flat"
            )
    if sharding == "zero2":
        for key in ("reshard_after_forward", "reshard_root_after_forward"):
            path = f"primus_diffusion_parallel.{key}"
            if options.explicit(path) and options.flag(path, None):
                raise ValueError(
                    f"{KEY}: zero2 means no reshard after forward, but {path}: true is set; remove it "
                    "(or use sharding: zero3)"
                )
    if sharding in FLAT_SHARDINGS:
        from primus.backends.diffusion.diffusers.distributed.flat_buckets import (
            validate_flat,
        )

        validate_flat(dp_replicate, cp, grad_accum)
        return
    from primus.backends.diffusion.diffusers.distributed.flat_buckets import (
        FLAT,
        KEY_FUSED_WGRAD,
        KEY_SMALL_GRAD_BYTES,
        fused_wgrad_from_options,
        small_grad_bytes_from_options,
    )

    if fused_wgrad_from_options():
        raise ValueError(
            f"{KEY_FUSED_WGRAD} writes the weight gradients into the flat gradient buffer, which only {KEY}: {FLAT} has; "
            f"it has nothing to attach to with {sharding}: remove it or use {KEY}: {FLAT}"
        )

    if small_grad_bytes_from_options():
        raise ValueError(
            f"{KEY_SMALL_GRAD_BYTES} batches the gradient copy-in of the flat buckets, which only {KEY}: {FLAT} has; "
            f"it has nothing to attach to with {sharding}: remove it, set it to 0, or use {KEY}: {FLAT}"
        )
    if sharding not in REPLICATED:
        return
    ddp_reduce_dtype()  # a bad reduce_dtype fails at setup under ddp / zero1 too (FSDP validates it when it applies)
    from primus.backends.diffusion.diffusers.distributed.sdma_all_gather import (
        BACKEND_KEY,
        all_gather_backend_from_options,
    )

    if all_gather_backend_from_options() != "nccl":
        raise ValueError(
            f"{KEY}: {sharding} has no FSDP parameter all-gather, so {BACKEND_KEY} has nothing to replace; "
            f"remove it or use sharding: zero2 / zero3"
        )
    if dp_replicate > 1:
        raise ValueError(
            f"{KEY}: {sharding} is refused with parallelism.dp_replicate > 1 (HSDP exists for zero2 / zero3 only; "
            f"with {sharding} the whole data-parallel group is the replica group)"
        )
    if cp > 1:
        raise ValueError(
            f"{KEY}: {sharding} is refused with parallelism.sp_size > 1: the context-parallel gradients are partial "
            "sums and the DDP mean would divide by dp x cp, not dp"
        )
    if sharding == "zero1" and async_checkpoint:
        raise ValueError(
            f"{KEY}: zero1 saves a consolidated optimizer state from rank 0 (synchronous); "
            "primus_diffusion_resilience.async_checkpoint: true is refused with it"
        )
    if world > 1:
        from primus.backends.diffusion.diffusers.compile.config import CompileConfig

        if CompileConfig.from_options().enable:
            raise ValueError(
                f"{KEY}: {sharding} with primus_diffusion_compile.enable: true is not validated (no compile gate "
                "evidence for DDP); leave compile off"
            )


REPLICA_HBM_WARN_FRACTION = 0.5  #: warn when the replicated parameters alone take more than this share of HBM


def _device_total_memory(device: Any = None) -> Any:
    """Total memory of the current CUDA device in bytes, or ``None`` when CUDA is not available (CPU runs)."""
    import torch

    if not torch.cuda.is_available():
        return None
    return int(
        torch.cuda.get_device_properties(
            device if device is not None else torch.cuda.current_device()
        ).total_memory
    )


def warn_replica_memory(model: Any, sharding: str, total_memory_fn: Any = None, rank: Any = None) -> Any:
    """Rank-0 warning  when the parameters of the replica exceed half the device memory.

    ``ddp`` / ``zero1`` keep a full copy of the parameters (plus gradients, and for ``ddp`` the Adam state) on every
    rank; the estimate is parameters only (numel x element size), so it is a lower bound. Skipped when no device
    memory is known (CPU). ``total_memory_fn`` returns the device total in bytes (tests inject a fake).
    Returns the message, or ``None``."""
    import os

    fn = total_memory_fn or _device_total_memory
    total = fn()
    if not total:
        return None
    nbytes = sum(p.numel() * p.element_size() for p in model.parameters())
    if nbytes <= REPLICA_HBM_WARN_FRACTION * total:
        return None
    msg = (
        f"[diffusers] warning: {KEY} {sharding} replicates the model on every rank: the parameters alone are "
        f"{nbytes / 2**30:.1f} GiB, over {REPLICA_HBM_WARN_FRACTION:.0%} of the {total / 2**30:.1f} GiB device memory "
        "(gradients and optimizer state come on top); consider sharding: zero2 or zero3"
    )
    if (os.environ.get("RANK", "0") if rank is None else str(rank)) == "0":
        _LOG.warning(msg)
    return msg


def _make_shim(model: Any, predict: Any):
    import torch

    class PredictShim(torch.nn.Module):
        """What DDP wraps: its ``forward`` is the model's ``predict``. The model is a registered child, so DDP
        sees every parameter; ``predict`` is the original bound method (the model's own attribute is rebound to
        DDP afterwards)."""

        def __init__(self, inner, call):
            super().__init__()
            self.inner = inner
            self._call = call

        def forward(self, *args, **kwargs):
            return self._call(*args, **kwargs)

    return PredictShim(model, predict)


def apply_ddp(model: Any, pmesh: Any, device: Any = None) -> Any:
    """Wrap ``model`` in DDP over the data-parallel group; ``model.predict`` goes through it from here on."""
    import torch
    from torch.nn.parallel import DistributedDataParallel

    if device is not None:
        model = model.to(device)
    warn_replica_memory(model, "ddp / zero1")
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    grad_free = getattr(base, "grad_free_prefixes", None)
    unused = bool(grad_free()) if callable(grad_free) else False  # e.g. Qwen-Image's dropped last text stream
    shim = _make_shim(model, model.predict)
    kwargs = {}
    bucket_cap = bucket_cap_mb_from_options()
    if (
        bucket_cap is not None
    ):  # unset: do not pass it, so torch keeps its default (including its small first bucket)
        kwargs["bucket_cap_mb"] = bucket_cap
    if torch.device(device or "cpu").type == "cuda" or (device is None and next(model.parameters()).is_cuda):
        kwargs["device_ids"] = [torch.cuda.current_device()]
    ddp = DistributedDataParallel(
        shim,
        process_group=pmesh.dp_group,
        broadcast_buffers=False,  # like FSDP2: ranks start identical (the constructor syncs from rank 0)
        find_unused_parameters=unused,
        gradient_as_bucket_view=True,  # .grad aliases the reducer bucket: one gradient copy less per step
        **kwargs,
    )
    if (
        ddp_reduce_dtype() == "bfloat16"
    ):  # the DDP counterpart of FSDP2's reduce_dtype (Megatron grad_reduce_in_bf16)
        from torch.distributed.algorithms.ddp_comm_hooks import default_hooks

        ddp.register_comm_hook(pmesh.dp_group, default_hooks.bf16_compress_hook)
        if _is_rank0():
            _LOG.info(
                "%s: reduce_dtype bfloat16 registers the bf16 gradient all-reduce hook (rounding differs from fp32)",
                KEY,
            )
    object.__setattr__(
        model, "_primus_ddp", ddp
    )  # not an nn.Module child: state_dict and parameters unchanged
    object.__setattr__(
        model, "predict", ddp
    )  # the forward-prepare hook of the reducer runs inside DDP.forward
    return model


def ddp_of(model: Any) -> Any:
    """The DDP wrapper a build hook attached to ``model`` (or its PEFT wrapper), else ``None``."""
    return getattr(model, "__dict__", {}).get("_primus_ddp")


@contextlib.contextmanager
def no_sync_context(model: Any):
    """Skip the gradient all-reduce inside the block (a non-final micro-batch of an accumulation)."""
    ddp = ddp_of(model)
    if ddp is None:
        yield
        return
    with ddp.no_sync():
        yield


class DdpBuildHook:
    name = "ddp"
    order = DDP_HOOK_ORDER

    def applies(self, model: Any, config: Any) -> bool:
        pmesh = get_parallel_mesh()
        applies = pmesh is not None and pmesh.mesh is not None and sharding_from_options() in REPLICATED
        if not applies and options.explicit(BUCKET_CAP_KEY) and _is_rank0():
            _LOG.warning(
                "%s ignored: DDP is not applied (sharding is not ddp / zero1, or no device mesh)",
                BUCKET_CAP_KEY,
            )
        if (
            not applies
            and sharding_from_options() in REPLICATED
            and options.explicit(REDUCE_DTYPE_KEY)
            and _is_rank0()
        ):
            # the FSDP hook says the same for its own sharding values; here ddp / zero1 met no device mesh
            _LOG.warning("%s ignored: DDP is not applied (no device mesh, single process)", REDUCE_DTYPE_KEY)
        return applies

    def apply(self, model: Any, config: Any) -> Any:
        pmesh = get_parallel_mesh()
        if pmesh.dims.dp_replicate > 1 or pmesh.dims.cp > 1:
            raise ValueError(
                f"{KEY}: {sharding_from_options()} needs dp_replicate = 1 and sp_size = 1 "
                f"(dp_replicate={pmesh.dims.dp_replicate}, cp={pmesh.dims.cp})"
            )
        return apply_ddp(model, pmesh, device=getattr(config, "device", None))
