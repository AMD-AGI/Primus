###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Async DCP checkpointing: staging, COMPLETE ordering, one in flight, blocking time, loop integration."""

import os
import threading

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.protocols import ExtensionPoints  # noqa: E402
from primus.backends.diffusion.diffusers.resilience.checkpoint import (  # noqa: E402
    AsyncCheckpointCallback,
)
from primus.backends.diffusion.diffusers.trainer import latest_checkpoint  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.resilience.helpers import (  # noqa: E402
    build_engine,
    build_loop,
    params,
)


def _train(eng, n=2, model="wan"):
    loop = build_loop(n, engine=eng, ext=eng.extension_points, model=model)
    loop.run(resume=False)


@pytest.mark.parametrize("model", ["wan", "qwen"])
def test_async_round_trip_and_complete_only_after_wait(tmp_path, model):
    eng = build_engine(model=model)
    _train(eng, model=model)
    snap = params(eng)
    path = str(tmp_path / "step_2")
    eng.save_checkpoint(path, global_step=2, async_save=True)
    assert eng.checkpoint_stats["async"] is True
    # the live weights change right after save returns; the checkpoint must hold the staged copy
    with torch.no_grad():
        for p in eng.module.parameters():
            p.add_(1.0)
    stats = eng.wait_for_checkpoint()
    assert os.path.exists(os.path.join(path, "COMPLETE"))
    assert stats["total_s"] >= stats["blocking_s"] >= 0
    other = build_engine(seed=5, model=model)
    meta = other.load_checkpoint(path)
    assert meta["global_step"] == 2
    for n, v in params(other).items():
        assert torch.equal(v, snap[n]), n


def test_complete_is_written_after_the_writer_finishes(tmp_path):
    eng = build_engine()
    _train(eng, 1)
    gate = threading.Event()
    import torch.distributed.checkpoint as dcp

    real = dcp.async_save

    def slow_async_save(*a, **kw):
        fut = real(*a, **kw)
        gated = type(fut)()

        def finish(f):
            gate.wait(10)
            gated.set_result(f.result())

        fut.add_done_callback(lambda f: threading.Thread(target=finish, args=(f,), daemon=True).start())
        return gated

    dcp.async_save = slow_async_save
    try:
        path = str(tmp_path / "step_1")
        eng.save_checkpoint(path, global_step=1, async_save=True)
        assert not os.path.exists(os.path.join(path, "COMPLETE"))  # writers not "done" yet
        assert latest_checkpoint(str(tmp_path)) is None
        gate.set()
        eng.wait_for_checkpoint()
        assert latest_checkpoint(str(tmp_path)) == path
    finally:
        dcp.async_save = real


def test_one_save_in_flight_second_save_waits_for_first(tmp_path):
    eng = build_engine()
    _train(eng, 1)
    p1, p2 = str(tmp_path / "step_1"), str(tmp_path / "step_2")
    eng.save_checkpoint(p1, global_step=1, async_save=True)
    assert eng._pending_checkpoint["path"] == p1
    eng.save_checkpoint(p2, global_step=2, async_save=True)
    assert os.path.exists(os.path.join(p1, "COMPLETE"))  # finished before the second began
    assert eng._pending_checkpoint["path"] == p2
    eng.wait_for_checkpoint()
    assert os.path.exists(os.path.join(p2, "COMPLETE"))
    assert eng.wait_for_checkpoint() is None  # nothing pending


def test_failed_write_never_gets_a_complete_marker(tmp_path, monkeypatch):
    eng = build_engine()
    _train(eng, 1)
    import concurrent.futures

    import torch.distributed.checkpoint as dcp

    def failing(*a, **kw):
        f = concurrent.futures.Future()
        f.set_exception(OSError("disk full"))
        return f

    monkeypatch.setattr(dcp, "async_save", failing)
    path = str(tmp_path / "step_1")
    eng.save_checkpoint(path, global_step=1, async_save=True)
    with pytest.raises(RuntimeError, match="failed"):
        eng.wait_for_checkpoint()
    assert not os.path.exists(os.path.join(path, "COMPLETE"))


def test_blocking_time_is_measured_for_sync_and_async(tmp_path):
    eng = build_engine()
    _train(eng, 1)
    eng.save_checkpoint(str(tmp_path / "step_a"), global_step=1, async_save=False)
    sync = dict(eng.checkpoint_stats)
    assert sync["async"] is False and sync["blocking_s"] > 0
    assert sync["total_s"] == pytest.approx(sync["blocking_s"], abs=1e-3)
    eng.save_checkpoint(str(tmp_path / "step_b"), global_step=1, async_save=True)
    assert eng.checkpoint_stats["async"] is True and eng.checkpoint_stats["blocking_s"] > 0
    eng.wait_for_checkpoint()
    assert "total_s" in eng.checkpoint_stats


def test_sync_save_is_unchanged_by_default(tmp_path):
    eng = build_engine()
    _train(eng, 1)
    path = str(tmp_path / "step_1")
    eng.save_checkpoint(path, global_step=1)
    assert os.path.exists(os.path.join(path, "COMPLETE"))
    assert eng._pending_checkpoint is None


@pytest.mark.parametrize("model", ["wan", "qwen"])
def test_loop_with_async_callback_resumes_exactly(tmp_path, model):
    out = tmp_path / "out"
    logs = []
    ext = ExtensionPoints()
    ext.add_step_callback(AsyncCheckpointCallback(True, log=logs.append))
    full = build_loop(6, ext=ext, model=model)
    ref = full.run(resume=False)

    ext1 = ExtensionPoints()
    ext1.add_step_callback(AsyncCheckpointCallback(True, log=logs.append))
    first = build_loop(3, out=out, save_steps=3, ext=ext1, model=model)
    first.run(resume=False)
    # the loop waited for the pending save before the run returned: the checkpoint is complete
    assert latest_checkpoint(str(out)) == str(out / "step_3")
    assert any("async" in m and "blocked the loop" in m for m in logs)

    ext2 = ExtensionPoints()
    ext2.add_step_callback(AsyncCheckpointCallback(True, log=logs.append))
    second = build_loop(6, out=out, save_steps=0, ext=ext2, model=model)
    tail = second.run(resume=True)
    assert [m["loss"] for m in tail] == pytest.approx([m["loss"] for m in ref[3:]], rel=1e-6)


def test_resume_waits_for_pending_save(tmp_path):
    out = tmp_path / "out"
    ext = ExtensionPoints()
    loop = build_loop(2, out=out, save_steps=0, ext=ext)
    loop.engine.async_checkpoint = True
    loop.run(resume=False)
    loop.engine.save_checkpoint(str(out / "step_9"), global_step=9)  # pending
    assert latest_checkpoint(str(out)) != str(out / "step_9")
    assert loop.resume() is True  # waits first, then sees step_9
    assert loop.step == 9


@pytest.mark.parametrize("async_save", [False, True])
def test_resave_into_a_complete_directory_clears_complete_before_writing(tmp_path, monkeypatch, async_save):
    import concurrent.futures

    import torch.distributed.checkpoint as dcp

    eng = build_engine()
    _train(eng, 1)
    path = str(tmp_path / "step_1")
    eng.save_checkpoint(path, global_step=1, async_save=False)
    assert os.path.exists(os.path.join(path, "COMPLETE"))

    def fail_sync(*a, **kw):
        assert not os.path.exists(os.path.join(path, "COMPLETE")), "COMPLETE still present while writing"
        raise OSError("killed mid-write")

    def fail_async(*a, **kw):
        assert not os.path.exists(os.path.join(path, "COMPLETE"))
        f = concurrent.futures.Future()
        f.set_exception(OSError("killed mid-write"))
        return f

    monkeypatch.setattr(dcp, "async_save" if async_save else "save", fail_async if async_save else fail_sync)
    if async_save:
        eng.save_checkpoint(path, global_step=1, async_save=True)
        with pytest.raises(RuntimeError):
            eng.wait_for_checkpoint()
    else:
        with pytest.raises(OSError):
            eng.save_checkpoint(path, global_step=1, async_save=False)
    assert not os.path.exists(os.path.join(path, "COMPLETE"))
    assert latest_checkpoint(str(tmp_path)) is None


def test_blocking_time_includes_the_wait_for_the_previous_save(tmp_path, monkeypatch):
    import concurrent.futures
    import time

    import torch.distributed.checkpoint as dcp

    eng = build_engine()
    _train(eng, 1)
    real = dcp.async_save
    pool = concurrent.futures.ThreadPoolExecutor(1)

    def slow(*a, **kw):
        inner = real(*a, **kw)
        return pool.submit(lambda: (time.sleep(0.5), inner.result())[1])  # the writer takes 0.5 s more

    monkeypatch.setattr(dcp, "async_save", slow)
    eng.save_checkpoint(str(tmp_path / "step_1"), global_step=1, async_save=True)
    first = dict(eng.checkpoint_stats)
    assert first["wait_prev_s"] < 0.2
    eng.save_checkpoint(str(tmp_path / "step_2"), global_step=2, async_save=True)
    second = eng.checkpoint_stats
    assert second["wait_prev_s"] >= 0.3 and second["blocking_s"] >= second["wait_prev_s"]
    eng.wait_for_checkpoint()
    assert eng.checkpoint_stats["wait_s"] >= 0


def test_checkpoint_gives_never_updated_params_a_zero_optimizer_state_and_moves_nothing(tmp_path):
    """Qwen-Image's last-block text stream gets no gradient, hence no AdamW state: a checkpoint of that run must
    still load into a fresh engine (which initializes state for every parameter). Found by running the real class
    through the resume round trip; the save now adds an all-zero, step-0 state for those parameters."""
    eng = build_engine(model="qwen")
    _train(eng, model="qwen")
    free = eng._base_model().grad_free_prefixes()
    names = [n for n, _ in eng.module.named_parameters() if n.startswith(free)]
    assert names and all(p.grad is None for n, p in eng.module.named_parameters() if n in names)
    before = params(eng)
    eng.save_checkpoint(str(tmp_path / "step_2"), global_step=2)
    assert params(eng).keys() == before.keys() and all(
        torch.equal(before[n], v) for n, v in params(eng).items()
    )
    state = {n: eng.optimizer.state[p] for n, p in eng.module.named_parameters() if n in names}
    assert all(
        float(s["step"]) == 0 and not s["exp_avg"].any() and not s["exp_avg_sq"].any() for s in state.values()
    )
    build_engine(seed=5, model="qwen").load_checkpoint(str(tmp_path / "step_2"))  # no "Missing key"
