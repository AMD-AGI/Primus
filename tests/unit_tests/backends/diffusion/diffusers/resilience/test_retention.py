###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Checkpoint retention: the policy (pure), the safety rules, async saves, a crash and restart, the options."""

import os

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.protocols import ExtensionPoints  # noqa: E402
from primus.backends.diffusion.diffusers.resilience import (  # noqa: E402
    config,
    retention,
)
from primus.backends.diffusion.diffusers.resilience.checkpoint import (  # noqa: E402
    AsyncCheckpointCallback,
)
from primus.backends.diffusion.diffusers.resilience.restart import (  # noqa: E402
    quarantine_partial,
)
from tests.unit_tests.backends.diffusion.diffusers.resilience.helpers import (  # noqa: E402
    build_loop,
    make_batch,
)


def _make(out, step, complete=True):
    d = out / f"step_{step}"
    d.mkdir(parents=True)
    (d / "data.bin").write_bytes(b"x")
    if complete:
        (d / "COMPLETE").write_text("{}")
    return str(d)


def _names(out):
    return sorted(os.listdir(out), key=lambda n: (len(n), n))


def test_policy_keeps_newest_n_and_every_m():
    complete = [(s, f"/o/step_{s}") for s in (1, 2, 3, 4, 5, 6)]
    assert retention.select_deletions(complete, 0) == []
    assert retention.select_deletions(complete, 2) == [f"/o/step_{s}" for s in (1, 2, 3, 4)]
    assert retention.select_deletions(complete, 2, 3) == [f"/o/step_{s}" for s in (1, 2, 4)]
    assert retention.select_deletions(complete, 2, 0, protect=["/o/step_2"]) == [
        f"/o/step_{s}" for s in (1, 3, 4)
    ]
    assert retention.select_deletions(complete, 10) == []


def test_prune_never_touches_incomplete_partial_or_the_newest_complete(tmp_path):
    for s in (1, 2, 3):
        _make(tmp_path, s)
    _make(tmp_path, 4, complete=False)  # an in-flight (or crashed) save, newer than every complete one
    (tmp_path / "step_0.partial").mkdir()
    (tmp_path / "unrelated").mkdir()
    (tmp_path / "step_7.deleting").mkdir()  # leftover of an interrupted deletion
    deleted = retention.prune(str(tmp_path), keep_last_n=1)
    assert sorted(os.path.basename(p) for p in deleted) == ["step_1", "step_2"]
    assert _names(tmp_path) == ["step_3", "step_4", "unrelated", "step_0.partial"]


def test_prune_keep_all_is_a_no_op(tmp_path):
    for s in (1, 2):
        _make(tmp_path, s)
    assert retention.prune(str(tmp_path), keep_last_n=0) == []
    assert _names(tmp_path) == ["step_1", "step_2"]


def test_a_failed_deletion_is_reported_not_raised(tmp_path, monkeypatch):
    for s in (1, 2, 3):
        _make(tmp_path, s)
    monkeypatch.setattr(retention.shutil, "rmtree", lambda *a, **k: (_ for _ in ()).throw(OSError("busy")))
    assert retention.prune(str(tmp_path), keep_last_n=1) == []
    # the renamed directory has no step_N name any more, so no loader can pick a half-deleted checkpoint
    assert retention.complete_checkpoints(str(tmp_path)) == [(3, str(tmp_path / "step_3"))]


def test_options_default_keep_all_and_validate(fresh_options):
    c = config.ResilienceConfig.from_options()
    assert c.keep_last_n == 0 and c.keep_every_n_steps == 0
    options.load({config.SECTION: {"keep_last_n": 3, "keep_every_n_steps": 100}})
    c = config.ResilienceConfig.from_options()
    assert (c.keep_last_n, c.keep_every_n_steps) == (3, 100)
    for bad in ({"keep_last_n": -1}, {"keep_every_n_steps": 10}):
        options.load({config.SECTION: bad})
        with pytest.raises(ValueError):
            config.ResilienceConfig.from_options()


def _async_ext():
    ext = ExtensionPoints()
    ext.add_step_callback(AsyncCheckpointCallback(True, log=lambda m: None))
    return ext


def test_loop_default_keeps_every_checkpoint(tmp_path):
    build_loop(3, out=tmp_path, save_steps=1, ext=_async_ext()).run(resume=False)
    assert [n for n in _names(tmp_path) if n.startswith("step_")] == ["step_1", "step_2", "step_3"]


@pytest.mark.parametrize("async_on", [False, True])
def test_loop_keeps_last_n_and_every_m(tmp_path, async_on):
    ext = _async_ext() if async_on else ExtensionPoints()
    loop = build_loop(6, out=tmp_path, save_steps=1, ext=ext, keep_last_n=2, keep_every_n_steps=3)
    loop.run(resume=False)
    kept = [n for n in os.listdir(tmp_path) if n.startswith("step_")]
    assert sorted(kept) == ["step_3", "step_5", "step_6"]
    assert all(os.path.exists(tmp_path / n / "COMPLETE") for n in kept)  # nothing half written survives
    assert not any(n.endswith(".deleting") for n in os.listdir(tmp_path))


def test_in_flight_async_save_is_not_deleted_and_latest_complete_stays(tmp_path):
    loop = build_loop(2, out=tmp_path, save_steps=0, ext=_async_ext(), keep_last_n=1)
    loop.run(resume=False)  # step_2, complete
    for s in (10, 11):
        loop.step = s
        loop.engine.save_checkpoint(
            str(tmp_path / f"step_{s}"), global_step=s, async_save=True
        )  # waits for the last
    # step_11 is in flight (no COMPLETE); step_10 is the newest complete and must stay, older ones go
    assert not os.path.exists(tmp_path / "step_11" / "COMPLETE")
    loop.last_checkpoint = str(tmp_path / "step_11")
    deleted = loop.prune_checkpoints()
    assert [os.path.basename(p) for p in deleted] == ["step_2"]
    assert os.path.isdir(tmp_path / "step_11") and os.path.exists(tmp_path / "step_10" / "COMPLETE")
    loop.wait_for_saves()
    assert os.path.exists(tmp_path / "step_11" / "COMPLETE")


def test_crash_during_async_save_then_restart_keeps_the_latest_complete(tmp_path):
    class Boom(Exception):
        pass

    def make(i):
        if i == 5:  # the crash: micro-batch 5 = step 6, after step 5's async save was started
            raise Boom
        return make_batch(i)

    crashed = build_loop(8, out=tmp_path, save_steps=1, ext=_async_ext(), make=make, keep_last_n=2)
    with pytest.raises(Boom):
        crashed.run(resume=False)
    # the loop does not wait for a pending save on an error: the newest directory may lack COMPLETE
    on_disk = sorted(n for n in os.listdir(tmp_path) if n.startswith("step_"))
    complete = [n for n in on_disk if os.path.exists(tmp_path / n / "COMPLETE")]
    assert complete and int(complete[-1].split("_")[1]) >= 4
    newest_complete = complete[-1]
    assert len(complete) <= 3  # keep_last_n=2 plus at most the one completed late

    quarantine_partial(str(tmp_path))  # what the restart wrapper does before relaunching
    assert os.path.isdir(tmp_path / newest_complete)

    resumed = build_loop(8, out=tmp_path, save_steps=1, ext=_async_ext(), keep_last_n=2)
    assert resumed.run(resume=True)
    assert resumed.step == 8
    final = sorted(n for n in os.listdir(tmp_path) if n.startswith("step_") and "." not in n)
    assert final == ["step_7", "step_8"]
    assert all(os.path.exists(tmp_path / n / "COMPLETE") for n in final)


# -- final export dtype -------------------------------------------------------------------------------------------


def _stored_dtypes(path):
    from safetensors import safe_open

    out = set()
    for f in sorted(path.glob("*.safetensors")):
        with safe_open(str(f), "pt") as sf:
            out |= {sf.get_slice(k).get_dtype() for k in sf.keys()}
    return out


def test_final_save_pretrained_dtype_option(tmp_path, fresh_options):
    eng = build_loop(1).engine
    eng.save_pretrained(str(tmp_path / "keep"))  # unset: the stored dtype
    assert _stored_dtypes(tmp_path / "keep") == {"F32"}
    eng.save_pretrained(str(tmp_path / "explicit"), dtype=torch.bfloat16)
    assert _stored_dtypes(tmp_path / "explicit") == {"BF16"}
    options.load({"primus_diffusion_export": {"dtype": "bfloat16"}})
    eng.save_pretrained(str(tmp_path / "option"))
    assert _stored_dtypes(tmp_path / "option") == {"BF16"}
    assert next(eng.module.parameters()).dtype == torch.float32  # training state untouched


def test_lora_save_pretrained_dtype(tmp_path, fresh_options):
    from primus.backends.diffusion.diffusers.engine import (
        DiffusersEngine,
        EngineConfig,
        LoraConfig,
    )
    from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm

    eng = DiffusersEngine(tm.tiny_wan(), EngineConfig(lora=LoraConfig(rank=2)))
    eng.initialize()
    eng.save_pretrained(str(tmp_path / "a"), dtype=torch.bfloat16)
    for name in ("adapter_model.safetensors", "pytorch_lora_weights.safetensors"):
        assert _stored_dtypes_of(tmp_path / "a" / name) == {"BF16"}
    eng.save_pretrained(str(tmp_path / "b"))
    assert _stored_dtypes_of(tmp_path / "b" / "pytorch_lora_weights.safetensors") == {"F32"}


def _stored_dtypes_of(file):
    from safetensors import safe_open

    with safe_open(str(file), "pt") as sf:
        return {sf.get_slice(k).get_dtype() for k in sf.keys()}


# -- one trajectory per directory ---------------------------------------------------------------------------------


def test_prune_max_step_leaves_newer_checkpoints_alone(tmp_path):
    for s in (1, 2, 3, 500):
        _make(tmp_path, s)
    deleted = retention.prune(str(tmp_path), keep_last_n=1, max_step=3)
    assert sorted(os.path.basename(p) for p in deleted) == ["step_1", "step_2"]
    assert _names(tmp_path) == ["step_3", "step_500"]
    assert (
        retention.prune(str(tmp_path), keep_last_n=1, max_step=0) == []
    )  # nothing at or below: nothing goes


def test_stale_newer_checkpoint_in_a_reused_output_dir_is_kept_and_warned_about(tmp_path, caplog):
    _make(tmp_path, 500)  # an earlier run's later checkpoint
    loop = build_loop(3, out=tmp_path, save_steps=1, keep_last_n=1)
    with caplog.at_level("WARNING"):
        loop.run(resume=False)
    assert any("beyond the current step" in r.message and "step_500" in r.message for r in caplog.records)
    assert os.path.exists(tmp_path / "step_500" / "COMPLETE")  # not deleted, not counted as the newest
    kept = [n for n in _names(tmp_path) if n.startswith("step_")]
    assert kept == ["step_3", "step_500"], kept  # this run's own newest survives, older own ones are pruned


def test_two_runs_sharing_a_directory_do_not_delete_each_others_newer_checkpoints(tmp_path, caplog):
    build_loop(4, out=tmp_path, save_steps=1, keep_last_n=0).run(resume=False)  # run A: step_1..step_4
    with caplog.at_level("WARNING"):
        build_loop(2, out=tmp_path, save_steps=1, keep_last_n=1, seed=99).run(
            resume=False
        )  # run B restarts at 0
    assert any("beyond the current step" in r.message for r in caplog.records)
    for s in (3, 4):  # A's newer trajectory is intact and loadable
        assert os.path.exists(tmp_path / f"step_{s}" / "COMPLETE")


def test_engine_max_ckpt_to_keep_is_refused_not_ignored(tmp_path):
    eng = build_loop(1).engine
    with pytest.raises(ValueError, match="keep_last_n"):
        eng.save_checkpoint(str(tmp_path / "step_1"), max_ckpt_to_keep=2)


def test_prune_runs_inside_the_busy_window(tmp_path, monkeypatch):
    seen = []
    loop = build_loop(2, out=tmp_path, save_steps=1, keep_last_n=1)
    real = loop.prune_checkpoints
    monkeypatch.setattr(loop, "prune_checkpoints", lambda: (seen.append(loop.busy_depth), real())[1])
    loop.run(resume=False)
    assert seen and all(d > 0 for d in seen)  # a stall watchdog does not trip during a slow delete or barrier
