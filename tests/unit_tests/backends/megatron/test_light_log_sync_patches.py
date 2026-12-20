###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""light_log_sync / light_log_sync_events.

* The deferred training_log is flushed when the loop decides to exit or reaches train_iters, before Megatron's
  teardown closes the writers, and as a fallback when train() returns or exits through sys.exit (paths every
  rank takes together); on any other exception it is dropped, never run (its collectives would hold the
  failing rank until the distributed timeout), and a failing flush does not hide the exit.
* Call-time hooks (MLPerf's RUN_START) run at the training_log call, not when it is written.
* light_log_sync changes the interval timer only; every other timer keeps Megatron's start/stop.
* The configurations whose training_log reads trackers the next step refills are refused; MoE is one only
  when its routers record a metric (an auxiliary or z loss), and a metric found in the tracker anyway raises.
* The bound training_log signature matches Megatron's.
* On one GPU, Megatron's real training_log logs the same losses bit for bit with the patches off, with
  light_log_sync, and with light_log_sync + light_log_sync_events.
"""

import inspect
import re
import sys
from types import SimpleNamespace

import pytest
import torch

from primus.backends.megatron.patches import light_log_sync_patches as L
from primus.backends.megatron.patches.light_log_sync_events_patches import (
    _DeferredTrainingLog,
    _enabled,
    _Entry,
    _flushing_decide_exit,
    _flushing_train,
    _refuse_recorded_moe_metrics,
)
from primus.backends.megatron.patches.training_log import training_log_args
from primus.backends.megatron.patches.training_log.training_log_args import (
    TRAINING_LOG_SIGNATURE,
    bind_training_log_args,
)

# ----------------------------------------------------------------------------------------------------------
# Exit paths of the deferred log (no GPU, no Megatron)
# ----------------------------------------------------------------------------------------------------------


class _Deferred:
    def __init__(self, fail=False):
        self.flushes, self.fail = 0, fail
        self.pending = object()

    def flush(self):
        self.flushes += 1
        if self.fail:
            raise RuntimeError("flush failed")


def test_flush_on_return():
    d = _Deferred()
    assert _flushing_train(lambda x: x + 1, d)(1) == 2
    assert d.flushes == 1


def test_flush_on_sys_exit():
    d = _Deferred()
    with pytest.raises(SystemExit):
        _flushing_train(lambda: sys.exit(0), d)()
    assert d.flushes == 1


def test_failing_flush_keeps_the_exit():
    d = _Deferred(fail=True)
    with pytest.raises(SystemExit):
        _flushing_train(lambda: sys.exit(3), d)()
    assert d.flushes == 1


@pytest.mark.parametrize("exc", [ValueError("training failed"), KeyboardInterrupt()])
def test_no_flush_on_a_rank_local_exception(exc):
    """A rank-local failure must not enter the deferred training_log's collectives (a hang, not a crash)."""
    d = _Deferred()

    def boom():
        raise exc

    with pytest.raises(type(exc)):
        _flushing_train(boom, d)()
    assert d.flushes == 0 and d.pending is None


@pytest.mark.parametrize(
    "should_exit, iteration, flushes",
    [(True, 3, 1), (False, 3, 0), (False, 10, 1)],
)
def test_flush_when_the_loop_ends(should_exit, iteration, flushes):
    d = _Deferred()
    args = SimpleNamespace(train_iters=10)
    decide = _flushing_decide_exit(lambda *a, **k: should_exit, d, lambda: args)
    assert decide("model", "opt", "sched", iteration, 0.0, None, None) is should_exit
    assert d.flushes == flushes


def test_exit_path_flushes_before_the_teardown():
    """Megatron's exit path closes W&B and calls sys.exit after the loop: the last line goes out first."""
    order = []

    class D(_Deferred):
        def flush(self):  # as _DeferredTrainingLog.flush: a no-op once nothing is pending
            if self.pending is not None:
                order.append("flush")
            self.pending = None

    d = D()
    args = SimpleNamespace(train_iters=100)
    decide = _flushing_decide_exit(lambda *a, **k: True, d, lambda: args)

    def train():
        if decide(None, None, None, 5, 0.0, None, None):
            order.append("wandb.finish")
            sys.exit(0)

    with pytest.raises(SystemExit):
        _flushing_train(train, d)()
    assert order == ["flush", "wandb.finish"]


def test_call_time_hooks_run_at_the_call(monkeypatch):
    calls = []
    monkeypatch.setattr(training_log_args, "CALL_TIME_HOOKS", [lambda: calls.append("hook")])
    d = _DeferredTrainingLog(inner=None, get_megatron_args=None, runtime_state=None, get_timers=None)
    d.capture = lambda bound: calls.append(("capture", bound)) or bound
    d.run = lambda e: calls.append(("run", e))
    d("step1")
    assert calls == ["hook", ("capture", "step1")]  # nothing written yet, the hook already ran
    d("step2")
    assert calls[2:] == ["hook", ("capture", "step2"), ("run", "step1")]


# ----------------------------------------------------------------------------------------------------------
# light_log_sync: only the interval timer changes
# ----------------------------------------------------------------------------------------------------------


def test_only_the_interval_timer_is_changed(monkeypatch):
    from megatron.core.timers import Timer

    megatron_calls = []
    monkeypatch.setattr(
        L,
        "_MEGATRON_TIMER",
        [
            lambda self, barrier=False: megatron_calls.append(("start", self.name, barrier)),
            lambda self, barrier=False: megatron_calls.append(("stop", self.name, barrier)),
        ],
    )
    stream_syncs = []
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda: SimpleNamespace(synchronize=lambda: stream_syncs.append(1))
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.distributed, "barrier", lambda group=None: None)

    # Per-op timers (timing_log_level >= 1) and the zero-bubble schedule timers keep Megatron's start/stop.
    for name in ("forward-backward", "optimizer", "zb-f"):
        t = Timer(name)
        L.timer_start(t, barrier=True)
        L.timer_stop(t, barrier=True)
    assert megatron_calls == [
        (op, name, True) for name in ("forward-backward", "optimizer", "zb-f") for op in ("start", "stop")
    ]
    assert stream_syncs == []

    t = Timer("interval-time")
    L.timer_start(t, barrier=True)
    L.timer_stop(t, barrier=True)
    assert len(megatron_calls) == 6 and stream_syncs == [1, 1]  # compute-stream syncs, not Megatron's


def test_zeros_tensor_without_dtype_is_torch_tensor(monkeypatch):
    seen = []
    monkeypatch.setattr(torch, "tensor", lambda data, *a, **k: seen.append(("tensor", data, k)) or "t")
    monkeypatch.setattr(torch, "zeros", lambda *a, **k: seen.append(("zeros", a, k)) or "z")
    assert L.zeros_tensor([0], device="cuda") == "t"  # dtype inferred by torch.tensor (int64), untouched
    assert L.zeros_tensor([False], device="cuda") == "t"
    assert L.zeros_tensor([0.0], dtype=torch.float, device="cuda") == "z"
    assert [s[0] for s in seen] == ["tensor", "tensor", "zeros"]


def test_light_log_sync_requires_gloo_groups():
    def ctx(**kw):
        return SimpleNamespace(
            extra={"module_config": SimpleNamespace(params=SimpleNamespace(light_log_sync=True, **kw))}
        )

    assert L._enabled(ctx()) is True
    assert L._enabled(ctx(enable_gloo_process_groups=True)) is True
    with pytest.raises(ValueError, match="gloo process groups"):
        L._enabled(ctx(enable_gloo_process_groups=False))
    with pytest.raises(ValueError, match="gloo process groups"):
        L._enabled(ctx(use_gloo_process_groups=False))


# ----------------------------------------------------------------------------------------------------------
# Enable condition
# ----------------------------------------------------------------------------------------------------------


def _ctx(**kw):
    base = dict(
        light_log_sync=True,
        light_log_sync_events=True,
        num_experts=None,
        mtp_num_layers=None,
        dsa_indexer_loss_coeff=None,
        perform_rl_step=False,
    )
    base.update(kw)
    return SimpleNamespace(extra={"module_config": SimpleNamespace(params=SimpleNamespace(**base))})


def test_enabled_condition():
    assert _enabled(_ctx()) is True
    assert _enabled(_ctx(light_log_sync_events=False)) is False
    with pytest.raises(ValueError, match="requires light_log_sync"):
        _enabled(_ctx(light_log_sync=False))


@pytest.mark.parametrize(
    "kw",
    [
        dict(num_experts=8),
        dict(mtp_num_layers=1),
        dict(dsa_indexer_loss_coeff=0.1),
        dict(perform_rl_step=True),
    ],
)
def test_refuses_trackers_the_next_step_refills(kw):
    with pytest.raises(ValueError, match="cannot be used with"):
        _enabled(_ctx(**kw))


@pytest.mark.parametrize(
    "kw",
    [
        dict(moe_router_load_balancing_type="aux_loss"),
        dict(moe_router_load_balancing_type="seq_aux_loss"),
        dict(moe_router_load_balancing_type="global_aux_loss"),
        dict(moe_router_load_balancing_type=["none", "seq_aux_loss"]),
        dict(moe_router_load_balancing_type=None),  # counts as unset: Megatron's default, aux_loss
        dict(moe_router_load_balancing_type="none", moe_z_loss_coeff=1e-3),
        # Primus losses recorded in the same tracker and reported with it
        dict(
            moe_router_load_balancing_type="none", model_type="deepseek_v4", v4_indexer_distill_loss_coeff=0.1
        ),
        dict(
            moe_router_load_balancing_type="none",
            minimax_sparse_attention=True,
            sparse_indexer_loss_coeff=0.01,
        ),
    ],
)
def test_refuses_moe_models_that_record_a_metric(kw):
    with pytest.raises(ValueError, match="MoE metrics tracker"):
        _enabled(_ctx(num_experts=8, **kw))


@pytest.mark.parametrize(
    "kw",
    [
        dict(moe_router_load_balancing_type="none"),
        dict(moe_router_load_balancing_type=["none"]),
        dict(moe_router_load_balancing_type="sinkhorn", moe_z_loss_coeff=None),
        dict(
            moe_router_load_balancing_type="none", model_type="deepseek_v4", v4_indexer_distill_loss_coeff=0.0
        ),
        dict(
            moe_router_load_balancing_type="none",
            minimax_sparse_attention=True,
            sparse_indexer_loss_coeff=0.0,
        ),
    ],
)
def test_moe_models_that_record_nothing_are_deferred(kw):
    assert _enabled(_ctx(num_experts=8, **kw)) is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="megatron.training needs a GPU to import")
def test_patched_training_log_checks_megatrons_moe_tracker(monkeypatch):
    """With MoE the patched training_log looks into Megatron's tracker before every call."""
    MT = pytest.importorskip("megatron.training.training")
    from megatron.core import timers as T
    from megatron.core.transformer.moe.moe_logging import get_moe_metrics_tracker

    from primus.backends.megatron.patches.light_log_sync_events_patches import (
        patch_light_log_sync_events,
    )

    calls = []
    monkeypatch.setattr(MT, "training_log", lambda *a, **k: calls.append(a))
    # Everything else the patch replaces is restored by monkeypatch at the end of the test.
    for target, name in (
        (MT, "checkpoint_and_decide_exit"),
        (MT, "train"),
        (T.Timer, "start"),
        (T.Timer, "stop"),
    ):
        monkeypatch.setattr(target, name, getattr(target, name))
    monkeypatch.setattr(MT, "_primus_applied_patch_keys", set(), raising=False)
    tracker = get_moe_metrics_tracker()
    monkeypatch.setattr(tracker, "_metrics", {})
    patch_light_log_sync_events(_ctx(num_experts=8, moe_router_load_balancing_type="none"))

    MT.training_log("a call that does not bind")  # nothing recorded: it runs (synchronously)
    assert calls == [("a call that does not bind",)]
    tracker.record("z_loss", torch.ones(()), layer_number=1, num_layers=2)
    with pytest.raises(ValueError, match="z_loss"):
        MT.training_log("a call that does not bind")
    assert len(calls) == 1


def test_a_metric_in_the_moe_tracker_stops_the_deferred_log():
    _refuse_recorded_moe_metrics({})
    with pytest.raises(ValueError, match="load_balancing_loss, z_loss"):
        _refuse_recorded_moe_metrics({"z_loss": object(), "load_balancing_loss": object()})


@pytest.mark.parametrize(
    ("patch_id", "kw", "match"),
    [
        ("megatron.training.light_log_sync", dict(enable_gloo_process_groups=False), "gloo process groups"),
        ("megatron.training.light_log_sync_events", dict(light_log_sync=False), "requires light_log_sync"),
        ("megatron.training.light_log_sync_events", dict(num_experts=8), "cannot be used with"),
    ],
    ids=["no-gloo", "events-without-light-log-sync", "moe"],
)
def test_refusals_stop_the_run_through_run_patches(monkeypatch, patch_id, kw, match):
    """run_patches evaluates the conditions before its per-patch try, so a refusal is raised, not logged and
    skipped, and the patch body never runs."""
    from primus.core.patches import PatchRegistry
    from primus.core.patches.patch_runner import run_patches

    patch = PatchRegistry.get(patch_id)
    ran = []
    monkeypatch.setattr(patch, "handler", lambda ctx: ran.append(ctx))
    with pytest.raises(ValueError, match=match):
        run_patches(
            backend="megatron",
            phase="before_train",
            extra=_ctx(**kw).extra,
            enabled_ids=[patch_id],
        )
    assert ran == []


# ----------------------------------------------------------------------------------------------------------
# training_log signature, zero accumulators
# ----------------------------------------------------------------------------------------------------------


def test_bind_training_log_args():
    b = bind_training_log_args((1, 2, 3, 7, 5, 6, 0, 8, 9, 10, 11), {"pg_collection": None})
    assert b.arguments["iteration"] == 7 and b.arguments["max_attention_logit"] == 11
    assert bind_training_log_args((1, 2), {}) is None


def test_signature_matches_megatron():
    MT = pytest.importorskip("megatron.training.training")
    ours = [(p.name, p.default) for p in TRAINING_LOG_SIGNATURE.parameters.values()]
    theirs = [(p.name, p.default) for p in inspect.signature(MT.training_log).parameters.values()]
    assert ours == theirs


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_zeros_tensor_matches_torch_tensor():
    for data, dtype in (([0.0], torch.float), ([0.0, 0.0], torch.float), ([0, 0, 0], torch.long)):
        ref = torch.tensor(data, dtype=dtype, device="cuda")
        got = L.zeros_tensor(data, dtype=dtype, device="cuda")
        assert got.dtype == ref.dtype and got.device == ref.device and torch.equal(got, ref)
    # Anything else is torch.tensor's.
    assert torch.equal(L.zeros_tensor([1.0], device="cuda"), torch.tensor([1.0], device="cuda"))
    L.HOST_ZEROS[0] = True
    try:
        assert L.zeros_tensor([0.0], dtype=torch.float, device="cuda").device.type == "cpu"
    finally:
        L.HOST_ZEROS[0] = False


class _FakeEvent:
    def __init__(self, t=0.0):
        self.t = t

    def synchronize(self):
        pass

    def elapsed_time(self, other):  # milliseconds
        return (other.t - self.t) * 1000.0


class _FakeTimer:
    pass


def _deferred(inner, timer=None, args=None):
    args = args or SimpleNamespace(consumed_train_samples=0, skipped_train_samples=0, log_interval=1)
    timer = timer or _FakeTimer()
    return _DeferredTrainingLog(inner, lambda: args, None, lambda: (lambda name: timer))


def _entry(d, bound, t):
    e = _Entry()
    e.bound, e.event, e.host_time = bound, _FakeEvent(t), t
    e.consumed, e.skipped, e.metrics = 0, 0, None
    return e


def test_timer_stop_carries_the_unlogged_tail(monkeypatch):
    """log_interval > 1: the GPU time from the last logged step to the timer stop is not lost."""
    stop = _FakeEvent(2.5)
    stop.record = lambda: None
    monkeypatch.setattr(torch.cuda, "Event", lambda enable_timing=False: stop)
    d = _deferred(lambda *a, **k: None)
    d.prev_event = _FakeEvent(0.0)
    d.on_timer_stop()
    assert d.carry == pytest.approx(2.5)
    assert d.prev_event is None
    # The next read (the timer restarted, host time) includes the carried time.
    d.prev_host_time = 10.0
    assert d._interval_elapsed(_entry(d, None, 11.0))() == pytest.approx(2.5 + 1.0)
    assert d.carry == 0.0


# ----------------------------------------------------------------------------------------------------------
# Megatron's training_log, patches off / on: identical logged losses
# ----------------------------------------------------------------------------------------------------------


class _Writer:
    def __init__(self):
        self.scalars = []

    def add_scalar(self, tag, value, step):
        self.scalars.append((tag, float(value), step))


_STEPS = 6


def _losses(seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.rand(1, generator=g).item() * 3 + 1 for _ in range(_STEPS)]


def _run_training_log(monkeypatch, mode, log_interval):
    """Drive Megatron's training_log as train() does for _STEPS steps; return the TensorBoard scalars, the
    logged loss strings and the final loss accumulator."""
    import megatron.training.global_vars as gv
    import megatron.training.training as MT
    from megatron.core import timers as T
    from megatron.core.num_microbatches_calculator import (
        destroy_num_microbatches_calculator,
        init_num_microbatches_calculator,
    )
    from megatron.training.arguments import parse_args

    from primus.backends.megatron.patches.light_log_sync_events_patches import (
        patch_light_log_sync_events,
    )
    from primus.backends.megatron.patches.training_log import (
        print_rank_last_patches as P,
    )

    monkeypatch.setattr(sys, "argv", ["test"])
    args = parse_args(ignore_unknown_args=True)
    args.micro_batch_size, args.global_batch_size, args.data_parallel_size = 1, 1, 1
    args.train_iters, args.log_interval, args.tensorboard_log_interval = _STEPS, log_interval, 1
    args.consumed_train_samples, args.skipped_train_samples = 0, 0
    args.timing_log_level, args.world_size, args.gtp_weight_remat_size = 0, 1, 1  # set by validate_args
    args.light_log_sync = mode != "off"
    args.light_log_sync_events = mode == "events"
    gv._GLOBAL_ARGS = args
    destroy_num_microbatches_calculator()
    init_num_microbatches_calculator(0, None, 1, 1, 1)
    gv._GLOBAL_TIMERS = None
    gv._set_timers(args)
    writer = _Writer()
    monkeypatch.setattr(gv, "_GLOBAL_TENSORBOARD_WRITER", writer)
    monkeypatch.setattr(MT, "num_floating_point_operations", lambda *a, **k: 1.0)
    monkeypatch.setattr(MT, "get_energy_monitor", lambda: None)
    printed = []
    monkeypatch.setattr(MT, "print_rank_last", printed.append)

    total_loss_dict = {}
    lines_after_call = []

    def train():
        timers = gv.get_timers()
        timers("interval-time", log_level=0).start(barrier=True)
        for i, loss in enumerate(_losses(), start=1):
            # The step's loss is produced on the device, as train_step's reduction leaves it.
            loss_dict = {"lm loss": torch.tensor(loss, device="cuda") * torch.ones((), device="cuda")}
            args.consumed_train_samples += 1
            MT.training_log(
                loss_dict,
                total_loss_dict,
                1.0e-4,
                i,
                1.0,
                False,
                0,
                0.5 * i,
                None,
                None,
                0,
                pg_collection=None,
                is_first_iteration=i == 1,
                seqlen_squared_sum_in_batch=None,
                total_real_tokens_in_batch=None,
            )
            lines_after_call.append(len(printed))
        return i

    # Everything the patches replace is restored by monkeypatch at the end of the test.
    for target, name in (
        (T.Timer, "start"),
        (T.Timer, "stop"),
        (MT, "torch"),
        (MT, "training_log"),
        (P, "FORWARD_LOG_GROUP"),
    ):
        monkeypatch.setattr(target, name, getattr(target, name))
    monkeypatch.setattr(MT, "train", train)
    monkeypatch.setattr(MT, "_primus_applied_patch_keys", set(), raising=False)
    monkeypatch.setattr(T, "_primus_applied_patch_keys", set(), raising=False)
    monkeypatch.setattr(L, "_GLOO", [None])  # a gloo group of this test's process group
    ctx = SimpleNamespace(extra={"module_config": SimpleNamespace(params=args)})
    if mode != "off":
        L.patch_light_log_sync(ctx)
    if mode == "events":
        patch_light_log_sync_events(ctx)

    assert MT.train() == _STEPS
    return writer.scalars, printed, total_loss_dict, lines_after_call


def _loss_fields(lines):
    return [
        re.search(r"iteration +(\d+)/.*?(lm loss: \S+ \|).*?(grad norm: \S+ \|)", s).groups() for s in lines
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("log_interval", [1, 4])
def test_logged_losses_bitwise_equal(monkeypatch, init_parallel_state, log_interval):
    pytest.importorskip("megatron.training.training")
    results = {}
    for mode in ("off", "light", "events"):
        with monkeypatch.context() as m:
            results[mode] = _run_training_log(m, mode, log_interval)
    off_scalars, off_lines, off_total, off_counts = results["off"]
    assert [t for t, _, _ in off_scalars].count("lm loss") == _STEPS
    assert len(off_lines) == (
        _STEPS if log_interval == 1 else 2
    )  # the first iteration, then every log_interval
    assert results["light"][3] == off_counts
    # Deferred: each line is printed one training_log call later, and the last when train() returns.
    assert results["events"][3] == [0] + off_counts[:-1]
    for mode in ("light", "events"):
        scalars, lines, total, _ = results[mode]
        assert scalars == off_scalars, mode  # per-step loss, learning rate, grad norm: bit for bit
        assert _loss_fields(lines) == _loss_fields(off_lines), mode  # the averaged log line
        assert total.keys() == off_total.keys()
        assert total["lm loss"].item() == off_total["lm loss"].item(), mode  # the accumulator, bit for bit
