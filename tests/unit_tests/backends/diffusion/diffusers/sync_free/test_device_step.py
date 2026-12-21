###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The sync-free engine step: the update is gated on the device by the fused kernel's
``found_inf``, nothing is read on the host (CPU, plain tensors; the CPU fused kernel honours ``found_inf`` like the GPU one)."""

import pytest

torch = pytest.importorskip("torch")

from primus.backends.diffusion.diffusers.engine.engine import (  # noqa: E402
    DiffusersEngine,
    EngineConfig,
)
from primus.backends.diffusion.diffusers.protocols import ExtensionPoints  # noqa: E402
from primus.backends.diffusion.diffusers.sync_free import SyncCensus  # noqa: E402


def make(impl="fused", sync_free=True, fold=False, max_norm=1.0, sched="constant", warmup=0, **kw):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.GELU(), torch.nn.Linear(16, 4))
    eng = DiffusersEngine(
        model,
        EngineConfig(
            lr=1e-3,
            weight_decay=0.01,
            max_grad_norm=max_norm,
            optimizer_impl=impl,
            fold_grad_clip=fold,
            sync_free=sync_free,
            lr_scheduler=sched,
            warmup_steps=warmup,
            **kw,
        ),
        extension_points=ExtensionPoints(),
    )
    eng.initialize()
    return eng


def step(eng, i, poison=False):
    x = torch.randn(5, 8, generator=torch.Generator().manual_seed(100 + i)) * 3
    if poison:
        x = x * float("nan")
    eng.optimizer_zero_grad()
    loss = eng.module(x).pow(2).mean()
    loss.backward()
    return eng.optimizer_step()


def state(eng):
    out = []
    for p in eng.module.parameters():
        st = eng.optimizer.state.get(p, {})
        out.append(
            (p.detach().clone(), *(st[k].clone() for k in ("exp_avg", "exp_avg_sq", "step") if k in st))
        )
    return out


def same(a, b):
    return len(a) == len(b) and all(
        len(x) == len(y) and all(torch.equal(i, j) for i, j in zip(x, y)) for x, y in zip(a, b)
    )


@pytest.mark.parametrize("impl", ["fused", "local_shard"])
@pytest.mark.parametrize("fold", [False, True])
def test_a_nonfinite_step_is_a_noop_on_params_moments_and_adam_step(impl, fold):
    eng = make(impl, fold=fold)
    for i in range(3):
        step(eng, i)
    before = state(eng)
    gn = step(eng, 3, poison=True)  # device norm is NaN
    assert torch.is_tensor(gn) and not torch.isfinite(gn)
    assert same(before, state(eng))  # params, exp_avg, exp_avg_sq and Adam step: bitwise unchanged
    step(eng, 4)  # a good step after it trains
    assert not same(before, state(eng))


def test_the_step_counters_stay_on_the_device_until_flushed():
    eng = make()
    for i in range(4):
        step(eng, i, poison=(i == 2))
    assert eng.global_step == 0 and eng.skipped_steps == 0  # nothing read yet
    eng.flush_counters()
    assert eng.global_step == 3 and eng.skipped_steps == 1
    eng.flush_counters()  # idempotent
    assert eng.global_step == 3 and eng.skipped_steps == 1
    step(eng, 5)
    eng.flush_counters()
    assert eng.global_step == 4


def test_the_sync_step_makes_no_host_read():
    eng = make(fold=True)
    step(eng, 0)  # initialises the optimizer state (lazy)
    with SyncCensus(count_cpu=True) as census:
        for i in range(1, 5):
            step(eng, i, poison=(i == 3))
    assert census.total() == 0, census.summary()


def test_the_sync_loop_step_does_read_the_host():
    eng = make(sync_free=False)
    with SyncCensus(count_cpu=True) as census:
        step(eng, 0)
    assert census.total() > 0  # float(gn): the census sees what the sync path does


def test_nan_step_equals_the_host_skip_of_the_sync_engine():
    sf, ref = make(sync_free=True), make(sync_free=False)
    for i in range(6):
        a, b = step(sf, i, poison=(i == 3)), step(ref, i, poison=(i == 3))
        assert (float(a) == b) or (a != a and b != b)
    assert same(state(sf), state(ref))
    sf.flush_counters()
    assert sf.global_step == ref.global_step == 5


def test_the_lr_schedule_advances_on_a_dropped_step_in_sync_free_mode():
    sf, ref = make(sync_free=True, sched="linear_warmup", warmup=8), make(
        sync_free=False, sched="linear_warmup", warmup=8
    )
    for i in range(4):
        step(sf, i, poison=(i == 1))
        step(ref, i, poison=(i == 1))
        sf.lr_scheduler_step()
        ref.lr_scheduler_step()
    # linear warm-up over 8 steps, four steps taken one of which was dropped: sync-free advanced 4 times, the sync
    # engine 3 times (its LR holds on a dropped step)
    assert sf.lr_scheduler.get_last_lr()[0] == pytest.approx(1e-3 * 5 / 8)
    assert ref.lr_scheduler.get_last_lr()[0] == pytest.approx(1e-3 * 4 / 8)


def test_found_inf_is_never_left_on_the_optimizer():
    eng = make()
    step(eng, 0, poison=True)
    assert eng.optimizer.found_inf is None and eng.optimizer.grad_scale is None
    step(eng, 1)
    before = state(eng)
    eng.optimizer_zero_grad()
    # the checkpoint-time step that creates state for never-stepped parameters must not see a stale flag
    eng._init_unstepped_optimizer_state()
    assert same(before, state(eng))
    step(eng, 2)
    assert not same(before, state(eng))  # the next real step still updates


def test_mlperf_mode_gates_the_update_too_and_leaves_the_raise_to_the_loop():
    eng = make(skip_nonfinite_grad=False)
    step(eng, 0)
    before = state(eng)
    gn = step(eng, 1, poison=True)  # no FloatingPointError here: the host cannot know
    assert not torch.isfinite(gn)
    assert same(before, state(eng))


def test_impl_torch_is_a_blocker_and_auto_resolves_to_a_fused_impl():
    assert make("torch").sync_free_blockers()
    assert not make("fused").sync_free_blockers() and not make("local_shard").sync_free_blockers()
    eng = make("auto")
    assert eng.optimizer_impl == "fused" and not eng.sync_free_blockers()


def test_load_checkpoint_resets_the_device_counters(tmp_path):
    eng = make()
    for i in range(3):
        step(eng, i)
    eng.save_checkpoint(str(tmp_path / "step_3"), global_step=3)
    assert eng.global_step == 3  # save flushed the counters: engine_step is exact
    step(eng, 3)
    eng.load_checkpoint(str(tmp_path / "step_3"))
    assert eng.global_step == 3 and eng._dev_applied is None
    eng.flush_counters()
    assert eng.global_step == 3
