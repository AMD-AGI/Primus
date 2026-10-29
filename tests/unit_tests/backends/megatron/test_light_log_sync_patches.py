###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""light_log_sync / light_log_sync_events.

* The deferred training_log is flushed when train() returns or exits through sys.exit (paths every rank takes
  together); on any other exception it is dropped, never run (its collectives would hold the failing rank
  until the distributed timeout), and a failing flush does not hide the exit.
* The configurations whose training_log reads trackers the next step refills are refused.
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
    _enabled,
    _flushing_train,
)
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
    logged
    loss strings and the final loss accumulator."""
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
