###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Per-step logging without host syncs of its own (``light_log_sync_events: true``, on top of ``light_log_sync: true``).

``light_log_sync`` keeps the logging off the NCCL queue, but a logged step still stops the host:

* ``timers('interval-time').elapsed(barrier=True)`` stops and restarts the timer, each with a (gloo) barrier
  and a compute-stream sync;
* ``training_log`` reads the accumulated loss with ``.item()``; on the last rank the TensorBoard writer
  converts the loss every step;
* every value it prints was produced by the step that has just been launched, so any read waits for that step
  to finish.

The host then cannot launch the next step's data loading or forward until the GPU has drained, and the GPU
idles at the step boundary for as long as the host takes to log.

This patch defers each ``training_log`` call by one step. At the call it only enqueues non-blocking
device-to-host copies of the tensors the call will read (losses, the gradient and parameter norms if they are
tensors, Primus' runtime metrics) and records a CUDA event. The real ``training_log`` runs at the next call --
or before the interval timer is stopped (evaluation, checkpointing) and when ``train()`` returns -- with host
tensors in place of device ones. By then the event has long completed, so nothing waits:

* the loss accumulators are created on the host (``light_log_sync``'s ``torch.tensor`` proxy), so the sums and
  the ``.item()`` reads are host operations; fp32 adds in the same order give the same values;
* ``consumed_train_samples`` / ``skipped_train_samples`` and the runtime metrics are restored to their values
  at the original call for its duration;
* ``interval-time`` is read without a barrier, as the GPU time between the events of successive logged steps
  (a rank-local step time; the timer is still started and stopped around evaluation and checkpoints as
  before).

The loss, learning rate, grad norm and sample counts in the log line, TensorBoard and the MLPerf log are the
values the synchronous path produces; the line is printed one step later. Values that ``training_log`` reads
from global state at the time it runs -- the per-op timers of ``timing_log_level >= 1``, memory reports --
describe the most recent step rather than the logged one.

Refused (``ValueError``) where ``training_log`` reports from trackers that the next step's forward refills
before the deferred call runs: MoE models that record a metric there (a router's load-balancing auxiliary loss
or z-loss, the DeepSeek-V4 and MiniMax-M3 indexer losses), MTP (``mtp_num_layers``), the DSA indexer loss and
RL steps. An MoE model that records nothing (``moe_router_load_balancing_type`` without an ``aux_loss`` type,
no ``moe_z_loss_coeff``, no such indexer loss) is deferred like a dense one: its MoE metrics tracker stays
empty, so there is nothing for ``training_log`` to report from it. A ``training_log`` call that finds an entry
in the tracker anyway (something that records under another setting) raises instead of logging a value the
next forward has already added to.

Hooks that must run at the time of the step's ``training_log`` call rather than when it is written
(``training_log_args.CALL_TIME_HOOKS``: MLPerf's ``INIT_STOP`` / ``RUN_START``) run at the call.

The last pending call is written when ``checkpoint_and_decide_exit`` decides to leave the training loop or the
loop reaches ``train_iters``: every rank takes those decisions together (through collectives or the iteration
count), and Megatron's teardown that follows -- closing the W&B run, shutting down the fault-tolerance client,
``sys.exit`` -- must not run before the last line is written. As a fallback, it is also written when
``train()`` returns or exits through ``sys.exit``. If ``train()`` raises anything else, the pending call is
dropped rather than run: the exception may be this rank's alone, and the deferred ``training_log`` issues
collectives (the learning-rate reduction, the single-node log forwarding) that the other ranks would never
join, turning a crash into a hang until the distributed timeout.

Megatron's own reads stay: ``training_log`` reduces the learning rate over the model-parallel group (an
``all_reduce`` then ``.item()``), a host sync unless ``skip_redundant_mp_sync`` removes it (TP=PP=1), and
``train()`` reads ``optimizer.get_loss_scale().item()`` every step.

Off by default.
"""

import time

import torch

from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0

_INTERVAL_TIMER = "interval-time"
_KEY = "megatron.training.light_log_sync_events"


def _moe_metrics_recorded(args):
    """Whether Megatron's routers record a metric in the MoE metrics tracker on every forward: a
    load-balancing auxiliary loss (``aux_loss``, ``seq_aux_loss``, ``global_aux_loss``) or the z-loss. A
    balancing type that is unset or None counts as Megatron's default, ``aux_loss``."""
    balancing = getattr(args, "moe_router_load_balancing_type", None) or "aux_loss"
    types = balancing if isinstance(balancing, (list, tuple)) else [balancing]
    return any("aux_loss" in str(t) for t in types) or getattr(args, "moe_z_loss_coeff", None) is not None


def _primus_moe_metrics(ctx):
    """The settings of the Primus losses that are recorded in the MoE metrics tracker and reported with it:
    those whose logging patch (it adds the loss to what ``training_log`` reports) is on."""
    from primus.backends.megatron.patches import (
        deepseek_v4_indexer_loss_patches,
        minimax_m3_indexer_loss_patches,
    )

    settings = []
    if deepseek_v4_indexer_loss_patches._indexer_distill_enabled(ctx):
        settings.append("v4_indexer_distill_loss_coeff")
    if minimax_m3_indexer_loss_patches._indexer_loss_enabled(ctx):
        settings.append("sparse_indexer_loss_coeff")
    return settings


def _refuse_recorded_moe_metrics(metrics):
    """Raise when the MoE metrics tracker holds entries: something records a metric on every forward, and the
    deferred training_log would report it after the next step has added to it."""
    if metrics:
        raise ValueError(
            "light_log_sync_events defers training_log by one step and cannot be used with MoE metrics "
            f"recorded on every forward ({', '.join(sorted(metrics))})"
        )


def _unsupported(ctx):
    """Settings whose trackers the next step refills before a deferred training_log reads them."""
    args = get_args(ctx)
    reasons = []
    if getattr(args, "num_experts", None) is not None:
        if _moe_metrics_recorded(args):
            reasons.append("num_experts with a router auxiliary or z loss (MoE metrics tracker)")
        reasons += [
            f"num_experts with {setting} (MoE metrics tracker)" for setting in _primus_moe_metrics(ctx)
        ]
    if getattr(args, "mtp_num_layers", None) is not None:
        reasons.append("mtp_num_layers (MTP loss tracker)")
    if (getattr(args, "dsa_indexer_loss_coeff", None) or 0) > 0:
        reasons.append("dsa_indexer_loss_coeff (indexer loss tracker)")
    if getattr(args, "perform_rl_step", False):
        reasons.append("perform_rl_step (RL runtime state)")
    return reasons


def _enabled(ctx: PatchContext) -> bool:
    args = get_args(ctx)
    if not getattr(args, "light_log_sync_events", False):
        return False
    if not getattr(args, "light_log_sync", False):
        raise ValueError("light_log_sync_events requires light_log_sync: true")
    reasons = _unsupported(ctx)
    if reasons:
        raise ValueError(
            "light_log_sync_events defers training_log by one step and cannot be used with "
            + ", ".join(reasons)
        )
    return True


def _to_host(value):
    """Start a non-blocking copy of a CUDA tensor to host memory; other values pass through."""
    if isinstance(value, torch.Tensor) and value.is_cuda:
        return value.detach().to("cpu", non_blocking=True)
    return value


class _Entry:
    __slots__ = ("bound", "event", "host_time", "consumed", "skipped", "metrics")


class _DeferredTrainingLog:
    def __init__(self, inner, get_megatron_args, runtime_state, get_timers):
        self.inner = inner
        self.megatron_args = get_megatron_args  # the namespace training_log reads (Megatron's global args)
        self.runtime_state = runtime_state
        self.timers = get_timers
        self.pending = None
        self.report_memory_flag = None
        # Start of the current measured interval: an event and a host time, set when the interval timer
        # (re)starts and advanced each time the deferred training_log reads it.
        self.prev_event = None
        self.prev_host_time = time.time()
        # Elapsed time carried over a non-resetting read (Megatron's first-iteration log keeps accumulating).
        self.carry = 0.0

    # -- capture ---------------------------------------------------------------------------------------------

    def capture(self, bound):
        e = _Entry()
        a = bound.arguments
        a["loss_dict"] = {k: _to_host(v) for k, v in a["loss_dict"].items()}
        for key in ("grad_norm", "params_norm", "num_zeros_in_grad", "max_attention_logit"):
            if key in a:
                a[key] = _to_host(a[key])
        e.metrics = None
        rs = self.runtime_state
        if rs is not None and getattr(rs, "last_metrics", None) is not None:
            e.metrics = {k: _to_host(v) for k, v in rs.last_metrics.items()}
        margs = self.megatron_args()
        e.consumed = margs.consumed_train_samples
        e.skipped = margs.skipped_train_samples
        e.event = torch.cuda.Event(enable_timing=True)
        e.event.record()
        e.host_time = time.time()
        e.bound = bound
        if self.report_memory_flag is None:
            self.report_memory_flag = a["report_memory_flag"]
        return e

    # -- deferred run ----------------------------------------------------------------------------------------

    def _interval_elapsed(self, e):
        def elapsed(reset=True, barrier=False):
            if self.prev_event is not None:
                dt = self.prev_event.elapsed_time(e.event) / 1000.0
            else:
                dt = e.host_time - self.prev_host_time
            secs = self.carry + dt
            self.carry = 0.0 if reset else secs
            self.prev_event, self.prev_host_time = e.event, e.host_time
            return secs

        return elapsed

    def run(self, e):
        from primus.backends.megatron.patches import light_log_sync_patches as L

        e.event.synchronize()  # the copies above; long complete by now
        a = e.bound.arguments
        a["report_memory_flag"] = self.report_memory_flag

        args, rs = self.megatron_args(), self.runtime_state
        timer = self.timers()(_INTERVAL_TIMER)
        saved = (args.consumed_train_samples, args.skipped_train_samples)
        saved_metrics = rs.last_metrics if (rs is not None and e.metrics is not None) else None
        args.consumed_train_samples, args.skipped_train_samples = e.consumed, e.skipped
        if saved_metrics is not None:
            rs.last_metrics = e.metrics
        timer.elapsed = self._interval_elapsed(e)
        L.HOST_ZEROS[0] = True
        try:
            self.report_memory_flag = self.inner(*e.bound.args, **e.bound.kwargs)
        finally:
            L.HOST_ZEROS[0] = False
            del timer.elapsed
            args.consumed_train_samples, args.skipped_train_samples = saved
            if saved_metrics is not None:
                rs.last_metrics = saved_metrics

    def flush(self):
        e, self.pending = self.pending, None
        if e is not None:
            self.run(e)

    def __call__(self, bound):
        from primus.backends.megatron.patches.training_log.training_log_args import (
            CALL_TIME_HOOKS,
        )

        for hook in CALL_TIME_HOOKS:
            hook()
        e = self.capture(bound)
        self.flush()
        self.pending = e
        return self.report_memory_flag

    # -- interval timer pauses (evaluation, checkpointing) ---------------------------------------------------

    def on_timer_start(self):
        self.prev_event = torch.cuda.Event(enable_timing=True)
        self.prev_event.record()
        self.prev_host_time = time.time()

    def on_timer_stop(self):
        self.flush()
        if self.prev_event is not None:
            # With log_interval > 1 the last logged step is before the stop: the GPU time since then is
            # part of the interval (total_iterations still counts those steps), so carry it to the next read.
            stop = torch.cuda.Event(enable_timing=True)
            stop.record()
            stop.synchronize()
            self.carry += self.prev_event.elapsed_time(stop) / 1000.0
        self.prev_event = None


def _flushing_decide_exit(orig_decide_exit, deferred, get_megatron_args):
    """``checkpoint_and_decide_exit`` that writes the last deferred training_log when the training loop ends.

    ``train`` calls it at the end of every step. When it decides to exit (exit interval, exit signal, duration
    limit: decided on every rank together), or the step was the last one (``train_iters``), the loop ends and
    Megatron's teardown follows: it flushes the TensorBoard writer, closes the W&B run and, on the exit paths,
    shuts down the fault-tolerance and one-logger clients and calls ``sys.exit``. The last line is written
    before that, while every writer is still open.
    """

    def checkpoint_and_decide_exit(*a, **k):
        should_exit = orig_decide_exit(*a, **k)
        iteration = a[3] if len(a) > 3 else k.get("iteration")
        train_iters = getattr(get_megatron_args(), "train_iters", None)
        if should_exit or (iteration is not None and train_iters is not None and iteration >= train_iters):
            deferred.flush()
        return should_exit

    return checkpoint_and_decide_exit


def _flushing_train(orig_train, deferred):
    """``train`` that writes a deferred training_log still pending when it returns or leaves through ``sys.exit``.

    A fallback: the last call is normally written by ``_flushing_decide_exit`` before Megatron's teardown.
    Megatron leaves ``train`` through ``sys.exit`` for the exit interval, the exit signal and the duration
    limit; every rank decides those together, through a collective. Any other exception may be this rank's
    alone (an out-of-memory error, a bad batch), and the deferred training_log issues collectives that the
    other ranks will never join: flushing there would hold the failing rank until the distributed timeout,
    turning the crash into a hang instead of letting the launcher stop the job. The last deferred line is
    dropped instead. A failing flush on the ``sys.exit`` path does not replace the exit that is already
    propagating.
    """

    def train(*a, **k):
        try:
            result = orig_train(*a, **k)
        except SystemExit:
            try:
                deferred.flush()
            except Exception as err:  # noqa: BLE001
                log_rank_0(f"[Patch:{_KEY}] last deferred training_log lost: {err}")
            raise
        except BaseException:
            deferred.pending = None  # never run collectives on a path the other ranks may not take
            raise
        deferred.flush()
        return result

    return train


@register_patch(
    _KEY,
    backend="megatron",
    phase="before_train",
    description="Defer training_log by one step and read every logged value back without a host sync.",
    # Outermost training_log wrapper: after MLPerf logging (15) and the Primus log line (50).
    priority=96,
    condition=_enabled,
)
def patch_light_log_sync_events(ctx: PatchContext) -> None:
    import megatron.training.training as MT
    from megatron.core import timers as T
    from megatron.training.global_vars import get_args as get_megatron_args
    from megatron.training.global_vars import get_timers

    from primus.backends.megatron.patches._patch_guard import is_patched, mark_patched
    from primus.backends.megatron.patches.training_log.training_log_args import (
        bind_training_log_args,
    )

    if is_patched(MT, _KEY):
        return

    deferred = _DeferredTrainingLog(
        MT.training_log, get_megatron_args, ctx.extra.get("runtime_state"), get_timers
    )

    moe_metrics = None
    if getattr(get_args(ctx), "num_experts", None) is not None:
        from megatron.core.transformer.moe.moe_logging import get_moe_metrics_tracker

        def moe_metrics():
            return get_moe_metrics_tracker().metrics

    def training_log(*a, **k):
        if moe_metrics is not None:
            _refuse_recorded_moe_metrics(moe_metrics())
        bound = bind_training_log_args(a, k)
        if bound is None:  # a call this patch does not understand runs synchronously, in order
            deferred.flush()
            return deferred.inner(*a, **k)
        return deferred(bound)

    MT.training_log = training_log

    timer_start, timer_stop = T.Timer.start, T.Timer.stop

    def start(self, barrier=False):
        timer_start(self, barrier=barrier)
        if self.name == _INTERVAL_TIMER:
            deferred.on_timer_start()

    def stop(self, barrier=False):
        if self.name == _INTERVAL_TIMER:
            deferred.on_timer_stop()
        timer_stop(self, barrier=barrier)

    T.Timer.start, T.Timer.stop = start, stop

    MT.checkpoint_and_decide_exit = _flushing_decide_exit(
        MT.checkpoint_and_decide_exit, deferred, get_megatron_args
    )
    MT.train = _flushing_train(MT.train, deferred)
    mark_patched(MT, _KEY)
    log_rank_0(
        f"[Patch:{_KEY}] training_log deferred by one step; values read back asynchronously, "
        "interval time from CUDA events"
    )
