###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Data sources on GPUs.

* Loader throughput on the real encoded dataset (read only) with a few GPUs: batches/s unthrottled and the data
  stall against a stated target step time. Numbers are printed (``-s``); the test asserts only that every batch arrived with the expected shape (no pass
  criterion on speed was measured or fixed).
* A 2-GPU torchrun run through the real trainer loop with the ``latents`` source on the tiny Wan: a killed rank is
  restarted by the wrapper, and the resumed loss trajectory and each rank's data order equal the uninterrupted run.

The example dataset is skipped when /data/openvid_1m is not mounted.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from ..hardware import require_gpus  # noqa: E402

ROOT = Path(__file__).resolve().parents[6]
HERE = Path(__file__).resolve().parent
REAL = Path("/data/openvid_1m/encoded/wan2.1_t2v_480x832_81f")
# (fixture step time in s, cold). The step times are stated targets, not measurements: a short and a long Wan step.
# cold: the files this rank reads are evicted from the page cache first (posix_fadvise DONTNEED, read-only open).
CASES = [(1.0, False), (3.0, False), (1.0, True)]


def _env():
    return dict(os.environ, PYTHONPATH=f"{ROOT}:{os.environ.get('PYTHONPATH', '')}", PYTHONUNBUFFERED="1")


def _torchrun(worker, world, cfg):
    return [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={world}",
            str(HERE / worker), json.dumps(cfg)]  # fmt: skip


def _run(cmd, timeout=1200):
    return subprocess.run(cmd, env=_env(), capture_output=True, text=True, timeout=timeout, cwd=str(ROOT))


def _tail(proc):
    return "\n".join((proc.stdout + proc.stderr).splitlines()[-25:])


def _record(name, data):
    print(f"RESULT {name} {json.dumps(data)}")


def _need(world):
    require_gpus(world)


@pytest.mark.gpu
@pytest.mark.multi_gpu
@pytest.mark.skipif(
    not (REAL / "train" / "metadata.json").exists(), reason="the example dataset is not mounted"
)
@pytest.mark.parametrize("step_time_s,cold", CASES)
def test_loader_against_a_target_step_time_on_the_real_dataset(tmp_path, step_time_s, cold):
    world = min(8, torch.cuda.device_count())
    cfg = {
        "data": str(REAL),
        "out": str(tmp_path),
        "step_time_s": step_time_s,
        "unthrottled": 24,
        "throttled": 10,
        "evict": cold,
    }
    proc = _run(_torchrun("loader_worker.py", world, cfg))
    assert proc.returncode == 0, _tail(proc)
    rows = [json.loads((tmp_path / f"loader_r{r}.json").read_text()) for r in range(world)]
    assert all(r["shapes"] == [[1, 16, 21, 60, 104]] for r in rows)  # 81 frames at 480x832 (Wan VAE: 4x, 8x)
    rate = min(r["batches_per_s"] for r in rows)
    summary = {
        "gpus": world, "step_time_s": step_time_s,
        "batches_per_s_per_rank_min": rate, "batches_per_s_per_rank_mean": sum(r["batches_per_s"] for r in rows) / world,
        "MB_per_s_per_rank_mean": sum(r["MB_per_s"] for r in rows) / world,
        "required_batches_per_s": 1 / step_time_s, "rate_x_step_time_min": rate * step_time_s,
        "stall_mean_s": max(r["stall_mean_s"] for r in rows), "stall_max_s": max(r["stall_max_s"] for r in rows),
        "index_s": max(r["index_s"] for r in rows), "samples": rows[0]["samples"],
    }  # fmt: skip
    _record(f"loader_real_{world}gpu_step{step_time_s}_{'cold' if cold else 'warm'}", summary)


def _cfg(tmp, name, data, **kw):
    out = Path(tmp) / name
    out.mkdir()
    return {
        "out": str(out),
        "log": str(Path(tmp) / f"{name}.log"),
        "data": data,
        "steps": 12,
        "save_steps": 4,
        **kw,
    }


def _rows(cfg, rank):
    """step -> (loss, prompts); a step logged twice (before the kill and after the resume) keeps the later one."""
    out = {}
    for line in Path(f"{cfg['log']}.r{rank}").read_text().splitlines():
        r = json.loads(line)
        out[r["step"]] = (r["loss"], r["prompts"])
    return out


@pytest.mark.gpu
@pytest.mark.multi_gpu
def test_killed_rank_resumes_with_the_same_data_and_loss(tmp_path):
    _need(2)
    from tests.unit_tests.backends.diffusion.diffusers.data.helpers import write_dataset
    from tests.unit_tests.backends.diffusion.diffusers.fixtures.tiny_models import (
        WAN_CONFIG,
    )

    shapes = (
        [(32, 32, 5)] * 20 + [(32, 16, 5)] * 12 + [(32, 32, 9)] * 12
    )  # 11 steps per epoch on 2 ranks: 14 steps cross an epoch
    data = write_dataset(tmp_path / "data", shapes, text_dim=WAN_CONFIG["text_dim"], text_len=5)
    ref = _cfg(tmp_path, "ref", data, steps=14)
    proc = _run(_torchrun("data_worker.py", 2, ref))
    assert "DATA_WORKER_DONE dp_size=2" in proc.stdout, _tail(proc)
    killed = _cfg(
        tmp_path, "killed", data, steps=14, kill_rank=1, kill_step=6
    )  # step_4 saved; dies after step 6
    wrapped = [sys.executable, "-m", "primus.backends.diffusion.diffusers.resilience.restart", "--output-dir", killed["out"],
               "--max-restarts", "3", "--", *_torchrun("data_worker.py", 2, killed)]  # fmt: skip
    proc = _run(wrapped)
    assert proc.returncode == 0 and (Path(killed["out"]) / "injected").exists(), _tail(proc)
    for rank in (0, 1):
        want, got = _rows(ref, rank), _rows(killed, rank)
        assert sorted(got) == sorted(want) == list(range(1, 15))
        assert [got[s][1] for s in sorted(got)] == [
            want[s][1] for s in sorted(want)
        ]  # the data order, exactly
    rel = max(
        abs(a - b) / abs(b) for (a, _), (b, _) in zip(_rows(killed, 0).values(), _rows(ref, 0).values())
    )
    _record("kill_resume_latents_2gpu", {"max_rel_loss_diff": rel, "steps": 14, "resumed_from_step": 4})
    assert rel < 1e-3, rel
    # the two ranks read different batches of the shared plan
    assert all(a[1] != b[1] for a, b in zip(_rows(ref, 0).values(), _rows(ref, 1).values()))


@pytest.mark.gpu
def test_online_encoding_runs_on_a_side_stream_and_overlaps_the_step():
    """Fake VAE/text encoders on the GPU: the prefetch thread binds the device, encodes on its own stream with a
    dedicated generator, and the batches equal the synchronous ones; the wall time with and without prefetch is
    printed (the overlap is measured, nothing is asserted about its size)."""
    import time

    from primus.backends.diffusion.diffusers.data.config import DataConfig
    from primus.backends.diffusion.diffusers.data.online import OnlineEncodingSource

    dev = "cuda:0"

    class Vae(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Parameter(torch.randn(960, 4096) * 0.03)
            self.w = torch.nn.Parameter(torch.randn(4096, 4096) * 0.02)

        def encode(self, pixels, generator=None):
            a = pixels.flatten(1).to(torch.float32) @ self.proj
            a = a + torch.randn(a.shape, generator=generator, device=a.device)
            for _ in range(ENC_ITERS):
                a = torch.tanh(a @ self.w)
            return a

    class Text:
        def encode(self, prompts):
            e = torch.ones(len(prompts), 4, 8, device=dev)
            return e, torch.ones(len(prompts), 4, dtype=torch.bool, device=dev)

    class Reader:
        shapes = [(8, 8, 5)] * 24

        def read(self, i):
            return {"pixels": torch.full((3, 5, 8, 8), float(i % 7)), "prompt": f"p{i}"}

    torch.cuda.set_device(dev)
    ENC_ITERS = 40
    work = torch.randn(4096, 4096, device=dev)

    def run(prefetch, train_iters=40):
        src = OnlineEncodingSource(
            Reader(),
            Vae().to(dev),
            Text(),
            DataConfig(batch_size=2, prefetch=prefetch, read_threads=1, shuffle=False),
            device=dev,
        )
        torch.manual_seed(0)
        src.vae.proj.data.normal_(0, 0.03), src.vae.w.data.normal_(0, 0.02)
        out, it = [], iter(src)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(12):
            b = next(it)
            x = work
            for _ in range(train_iters):  # the stand-in training step on the default stream
                x = torch.tanh(x @ work * 1e-3)
            torch.cuda.synchronize()
            out.append(b["latents"].clone())
        return time.time() - t0, out

    run(0, 1), run(2, 1)  # warm-up
    t_sync, ref = run(0)
    t_overlap, got = run(2)
    assert all(g.is_cuda for g in got) and all(torch.equal(a, b) for a, b in zip(ref, got))
    _record(
        "online_overlap_gpu", {"seconds_no_prefetch": t_sync, "seconds_prefetch2": t_overlap, "batches": 12}
    )
