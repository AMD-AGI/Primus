###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Failure injection on GPUs (2, then 8): a killed rank resumes through the restart wrapper with the same loss
trajectory as an uninterrupted run; a stalled rank is caught by the watchdog within its timeout; async checkpoint
blocking time against sync on a larger tiny model.

Each case launches ``fail_worker.py`` under torchrun. Measured numbers are printed (run with ``-s``).
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from ..hardware import require_gpus  # noqa: E402

ROOT = Path(__file__).resolve().parents[6]
WORKER = Path(__file__).resolve().parent / "fail_worker.py"
WORLDS = [2, pytest.param(8, marks=pytest.mark.weekly)]  # 8 GPUs runs in the full tier only


def _env():
    return dict(os.environ, PYTHONPATH=f"{ROOT}:{os.environ.get('PYTHONPATH', '')}", PYTHONUNBUFFERED="1")


def _torchrun(world, cfg):
    return [
        sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={world}",
        str(WORKER), json.dumps(cfg),
    ]  # fmt: skip


def _wrapped(world, cfg, max_restarts=3):
    return [
        sys.executable, "-m", "primus.backends.diffusion.diffusers.resilience.restart",
        "--output-dir", cfg["out"], "--max-restarts", str(max_restarts), "--",
        *_torchrun(world, cfg),
    ]  # fmt: skip


def _run(cmd, timeout=900):
    return subprocess.run(cmd, env=_env(), capture_output=True, text=True, timeout=timeout, cwd=str(ROOT))


def _losses(path):
    """step -> loss; a step logged twice (before the kill and after the resume) keeps the later value."""
    out, first = {}, {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        first.setdefault(r["step"], r["loss"])
        out[r["step"]] = r["loss"]
    return out, first


def _record(name, data):
    print(f"RESULT {name} {json.dumps(data)}")


def _tail(proc):
    return "\n".join((proc.stdout + proc.stderr).splitlines()[-25:])


def _need(world):
    require_gpus(world)


def _cfg(tmp, name, **kw):
    out = Path(tmp) / name
    out.mkdir()
    return {"out": str(out), "log": str(Path(tmp) / f"{name}.jsonl"), "steps": 9, "save_steps": 3, **kw}


@pytest.mark.gpu
@pytest.mark.multi_gpu
@pytest.mark.parametrize("world", WORLDS)
@pytest.mark.parametrize("variant", ["kill_after_step", "kill_during_async_save"])
def test_killed_rank_resumes_with_matching_loss(tmp_path, world, variant):
    _need(world)
    ref_cfg = _cfg(tmp_path, "ref", **{"async": False})
    ref = _run(_torchrun(world, ref_cfg))
    assert "FAIL_WORKER_DONE" in ref.stdout, _tail(ref)
    ref_loss, _ = _losses(ref_cfg["log"])

    kill = dict(kill_rank=world - 1)
    if variant == "kill_after_step":
        kill.update(kill_step=5, **{"async": False})  # steps 1-5 done, step_3 saved, dies before step 6
    else:
        kill.update(
            kill_in_save_step=6, **{"async": True}
        )  # dies as step 6's async save is issued: a partial step_6
    cfg = _cfg(tmp_path, "killed", **kill)
    proc = _run(_wrapped(world, cfg))
    assert proc.returncode == 0 and (Path(cfg["out"]) / "injected").exists(), _tail(proc)
    assert "FAIL_WORKER_DONE" in proc.stdout, _tail(proc)
    out = Path(cfg["out"])
    if variant == "kill_during_async_save":
        # step 6's save was in flight when the rank died: no COMPLETE, so the wrapper set the directory aside
        assert (out / "step_6.partial").is_dir()
    got, first = _losses(cfg["log"])
    assert sorted(got) == list(range(1, 10)) == sorted(ref_loss)
    # the run resumed from step_3 (the latest complete checkpoint): the steps after it were logged twice
    lines = len(Path(cfg["log"]).read_text().splitlines())
    redone = 2 if variant == "kill_after_step" else 3
    assert lines == 9 + redone, lines
    resumed_from = 3
    rel = max(abs(got[s] - ref_loss[s]) / abs(ref_loss[s]) for s in ref_loss)
    rel_before = max(abs(first[s] - ref_loss[s]) / abs(ref_loss[s]) for s in first)
    _record(
        f"kill_{variant}_{world}gpu",
        {"max_rel_loss_diff_resumed_vs_uninterrupted": rel, "max_rel_diff_before_kill": rel_before,
         "resumed_from_step": resumed_from, "restarts": proc.stderr.count("restart ")},
    )  # fmt: skip
    assert rel < 1e-3, (rel, got, ref_loss)
    assert (out / "final").is_dir()


@pytest.mark.gpu
@pytest.mark.multi_gpu
@pytest.mark.parametrize("world", WORLDS)
def test_deterministic_spike_rolls_back_once_on_every_rank_and_does_not_recur(tmp_path, world):
    _need(world)
    cfg = _cfg(tmp_path, "spike", steps=10, save_steps=4, spike_index=6, **{"async": True})
    proc = _run(_torchrun(world, cfg))
    assert "FAIL_WORKER_DONE rollbacks=1" in proc.stdout, _tail(proc)
    got, _ = _losses(cfg["log"])
    assert max(got[s] for s in got) < 50  # the 1e3-scaled batch was skipped, not trained on
    _record(f"spike_rollback_{world}gpu", {"rollbacks": 1, "max_logged_loss": max(got.values())})


@pytest.mark.gpu
@pytest.mark.multi_gpu
@pytest.mark.parametrize("world", WORLDS)
@pytest.mark.weekly  # hang tests wait out real timeouts
def test_stalled_rank_is_detected_by_the_watchdog_within_the_timeout(tmp_path, world):
    _need(world)
    timeout = 15
    cfg = _cfg(tmp_path, "hang", hang_rank=1, hang_step=3, hang_timeout=timeout, steps=8, save_steps=0)
    t0 = time.time()
    proc = _run(_torchrun(world, cfg), timeout=300)
    wall = time.time() - t0
    assert proc.returncode != 0, _tail(proc)
    marker = Path(cfg["out"]) / "injected"
    assert marker.exists(), _tail(proc)
    injected = float(marker.read_text())
    stacks = sorted((Path(cfg["out"]) / "heartbeat").glob("stacks_rank*.txt"))
    assert stacks, _tail(proc)
    latency = {p.name: p.stat().st_mtime - injected for p in stacks}
    assert "no step progress" in proc.stderr and "dumping stacks and aborting" in proc.stderr, _tail(proc)
    assert (Path(cfg["out"]) / "heartbeat" / "stacks_rank1.txt").exists()  # the stalled rank itself
    # detection happens about timeout seconds after the last progress (plus the check period); never much later
    assert all(timeout - 2 <= v <= timeout + 8 for v in latency.values()), latency
    _record(f"hang_{world}gpu", {"timeout_s": timeout, "detect_latency_s": latency, "ranks_dumped": len(stacks),
                                 "job_wall_s": wall})  # fmt: skip


@pytest.mark.gpu
@pytest.mark.multi_gpu
@pytest.mark.weekly  # hang tests wait out real timeouts
def test_collective_timeout_option_aborts_a_hung_collective(tmp_path):
    _need(2)
    cfg = _cfg(tmp_path, "coll", hang_rank=1, hang_step=3, collective_timeout=20, steps=8, save_steps=0)
    t0 = time.time()
    proc = _run(_torchrun(2, cfg), timeout=300)
    wall = time.time() - t0
    marker = Path(cfg["out"]) / "injected"
    assert proc.returncode != 0 and marker.exists(), _tail(proc)
    assert "timeout" in (proc.stdout + proc.stderr).lower(), _tail(proc)
    _record("collective_timeout_2gpu", {"timeout_s": 20, "job_wall_s": wall,
                                        "since_injection_s": time.time() - float(marker.read_text())})  # fmt: skip
    assert wall < 200, "the process group timeout did not stop the job"


@pytest.mark.gpu
@pytest.mark.multi_gpu
@pytest.mark.parametrize("world", WORLDS)
def test_async_checkpoint_blocks_less_than_sync(tmp_path, world):
    _need(world)
    result = {}
    for mode in ("sync", "async"):
        cfg = _cfg(tmp_path, mode, big=True, steps=8, save_steps=2, **{"async": mode == "async"})
        proc = _run(_torchrun(world, cfg))
        assert "FAIL_WORKER_DONE" in proc.stdout, _tail(proc)
        saves = json.loads((Path(cfg["out"]) / "saves.json").read_text())
        blocking = [s["blocking_s"] for s in saves]
        result[mode] = {"blocking_s": blocking, "first_excluded_mean_s": sum(blocking[1:]) / len(blocking[1:]),
                        "total_s": [s.get("total_s") for s in saves]}  # fmt: skip
        size = sum(f.stat().st_size for f in (Path(cfg["out"]) / "step_2").rglob("*") if f.is_file())
        result["checkpoint_bytes"] = size
    _record(f"ckpt_blocking_{world}gpu", result)
    assert result["async"]["first_excluded_mean_s"] < result["sync"]["first_excluded_mean_s"], result
