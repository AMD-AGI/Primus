###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Keep per-step logging off the GPU's communication queue (``light_log_sync: true``).

With ``log_interval: 1``, every step's ``training_log`` reads Megatron's ``interval-time`` timer with
``barrier=True``, and each ``Timer.start`` / ``stop`` runs ``torch.distributed.barrier()`` (an NCCL
collective) and ``torch.cuda.synchronize()`` (every stream on the device). On single-node runs Primus'
``print_rank_last`` patch then forwards the last rank's log line to rank 0 with ``broadcast_object_list`` over
NCCL. The device-wide sync and the NCCL barriers queue behind any collective already in flight (for example
the next step's parameter all-gathers with ``overlap_param_gather``), so the host cannot launch the next
forward until all of them have finished.

When enabled, this patch:

* turns the barrier of Megatron's ``interval-time`` timer (the per-step timer ``training_log`` reads) from an
  NCCL barrier on the world group into a gloo barrier (a host-side rendezvous: the same rank alignment, nothing
  on the GPU queue); a barrier group given explicitly is kept;
* replaces that timer's ``torch.cuda.synchronize()`` with a sync of the current (compute) stream: the step time
  measures the step's compute, and the optimizer step already waits for its gradient reduce-scatters;
* forwards the single-node log line over the same gloo group;
* gives ``training_log`` its per-step zero accumulators without a host-to-device copy. ``training_log`` builds
  ``torch.tensor([0.0], device='cuda')`` every step (a ``dict.get`` default, evaluated on each call, and the
  reset after logging); on ROCm a synchronous copy from pageable host memory waits for the whole device.
  ``megatron.training.training`` gets a ``torch`` proxy that delegates everything to ``torch`` and turns an
  all-zeros CUDA ``tensor(list)`` with an explicit ``dtype`` into ``torch.zeros`` (an asynchronous fill of the
  same values and dtype).

Every other ``megatron.core.timers.Timer`` -- the per-op timers of ``timing_log_level >= 1``, evaluation and
checkpoint timers, the zero-bubble schedule timers -- keeps Megatron's barrier and device-wide sync.

The logged loss, learning rate, grad norm and sample counts are unchanged; the interval time ends when the
compute stream's work ends rather than when every stream's has. Requires the gloo process groups
(``enable_gloo_process_groups``). Off by default.
"""

import time
import types

import torch

from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0

_GLOO = [None]
_INTERVAL_TIMER = "interval-time"
# Megatron's Timer.start / Timer.stop, for every timer other than the interval timer.
_MEGATRON_TIMER = [None, None]

# Set by light_log_sync_events while it runs a deferred training_log: the all-zeros accumulators training_log
# creates then live on the host, so the loss sums it reads with .item() are host tensors.
HOST_ZEROS = [False]


def gloo_world_group():
    """A gloo group over all ranks, created on first use.

    Its callers (the interval timer and the log forwarder) run on every rank at the same points of each logged
    step, so every rank creates the group in the same order.
    """
    if _GLOO[0] is None:
        _GLOO[0] = torch.distributed.new_group(backend="gloo")
    return _GLOO[0]


def _barrier(timer):
    if timer._barrier_group is None and torch.distributed.is_initialized():
        torch.distributed.barrier(group=gloo_world_group())
    else:
        torch.distributed.barrier(group=timer._barrier_group)


def timer_start(self, barrier=False):
    """``megatron.core.timers.Timer.start``; the interval timer gets a gloo barrier and a compute-stream sync."""
    if self.name != _INTERVAL_TIMER:
        return _MEGATRON_TIMER[0](self, barrier=barrier)
    assert not self._started, "timer has already been started"
    if barrier:
        _barrier(self)
    torch.cuda.current_stream().synchronize()
    self._start_time = time.time()
    self._started = True


def timer_stop(self, barrier=False):
    """``megatron.core.timers.Timer.stop``; the interval timer gets a gloo barrier and a compute-stream sync."""
    if self.name != _INTERVAL_TIMER:
        return _MEGATRON_TIMER[1](self, barrier=barrier)
    assert self._started, "timer is not started"
    if barrier:
        _barrier(self)
    torch.cuda.current_stream().synchronize()
    elapsed = time.time() - self._start_time
    self._elapsed += elapsed
    self._active_time += elapsed
    self._started = False


def zeros_tensor(data, *a, **k):
    """``torch.tensor`` that builds an all-zeros CUDA tensor from a list with ``torch.zeros`` (no host copy).

    Only calls with an explicit ``dtype`` are rewritten (``torch.tensor`` infers the dtype from the values, which
    ``torch.zeros`` would not reproduce); every ``training_log`` accumulator passes one.

    While a deferred training_log runs (``HOST_ZEROS``), the zeros are created on the host instead.
    """
    dev = k.get("device")
    if (
        not a
        and isinstance(data, list)
        and data
        and all(isinstance(v, (int, float)) and v == 0 for v in data)
        and k.get("dtype") is not None
        and dev is not None
        and str(dev).startswith("cuda")
    ):
        return torch.zeros(
            len(data),
            dtype=k.get("dtype"),
            device="cpu" if HOST_ZEROS[0] else dev,
            requires_grad=k.get("requires_grad", False),
        )
    return torch.tensor(data, *a, **k)


class _TorchProxy(types.ModuleType):
    """Stands in for ``torch`` in ``megatron.training.training``; only ``tensor`` differs."""

    def __getattr__(self, name):
        return getattr(torch, name)


def make_torch_proxy():
    proxy = _TorchProxy("torch")
    proxy.tensor = zeros_tensor
    return proxy


def _enabled(ctx: PatchContext) -> bool:
    args = get_args(ctx)
    if not getattr(args, "light_log_sync", False):
        return False
    if not getattr(args, "enable_gloo_process_groups", True) or not getattr(
        args, "use_gloo_process_groups", True
    ):
        raise ValueError(
            "light_log_sync moves the per-step timer barrier and log forwarding to a gloo group and requires "
            "the gloo process groups (enable_gloo_process_groups: true)"
        )
    return True


@register_patch(
    "megatron.training.light_log_sync",
    backend="megatron",
    phase="before_train",
    description="Interval-timer barrier on gloo, its syncs on the compute stream, log forwarding on gloo.",
    condition=_enabled,
)
def patch_light_log_sync(ctx: PatchContext) -> None:
    import megatron.training.training as MT
    from megatron.core import timers as T

    from primus.backends.megatron.patches._patch_guard import is_patched, mark_patched
    from primus.backends.megatron.patches.training_log import (
        print_rank_last_patches as P,
    )

    key = "megatron.training.light_log_sync"
    if is_patched(T, key):
        return
    _MEGATRON_TIMER[:] = [T.Timer.start, T.Timer.stop]
    T.Timer.start, T.Timer.stop = timer_start, timer_stop
    MT.torch = make_torch_proxy()
    P.FORWARD_LOG_GROUP = gloo_world_group
    mark_patched(T, key)
    log_rank_0(
        "[Patch:megatron.training.light_log_sync] interval timer: gloo barrier, compute-stream sync; "
        "gloo log forwarding"
    )
