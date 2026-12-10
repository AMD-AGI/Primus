###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Regression tests for the checkpoint / resume / stop paths: each one fails when its fix is reverted."""

import os
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.engine import (  # noqa: E402
    DiffusersEngine,
    EngineConfig,
)
from primus.backends.diffusion.diffusers.protocols import (  # noqa: E402
    BaseStepCallback,
    ExtensionPoints,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)
from tests.unit_tests.backends.diffusion.diffusers.resilience.helpers import (  # noqa: E402
    build_loop,
)
from tests.unit_tests.backends.diffusion.diffusers.sync_free.test_loop_sync_free import (  # noqa: E402
    engine as sync_free_engine,
)
from tests.unit_tests.backends.diffusion.diffusers.sync_free.test_pipeline import (  # noqa: E402
    LagEvents,
)


def _engine(impl="torch", ext=None):
    eng = DiffusersEngine(
        tm.tiny_wan(0), EngineConfig(lr=3e-3, optimizer_impl=impl), extension_points=ext or ExtensionPoints()
    )
    eng.initialize()
    return eng


def _trained(tmp_path, steps=2, **kw):
    ext = ExtensionPoints()
    eng = _engine(ext=ext, **kw)
    loop = build_loop(steps, out=tmp_path, save_steps=steps, ext=ext, engine=eng)
    loop.run(resume=False)
    return eng, tmp_path / f"step_{steps}"


# ------------------------------------------------------------------ save_checkpoint(global_step=None)
def test_an_omitted_global_step_records_the_loop_step(tmp_path):
    eng, _ = _trained(tmp_path / "run", steps=3)
    path = tmp_path / "api"
    eng.save_checkpoint(str(path))
    meta = torch.load(path / "trainer_state.pt", weights_only=False)
    assert eng.global_step == 3 and meta["global_step"] == 3 and meta["engine_step"] == 3
    # skipped steps count in the loop's step, which is what resume reads
    eng.skipped_steps = 2
    eng.save_checkpoint(str(tmp_path / "skips"))
    meta = torch.load(tmp_path / "skips" / "trainer_state.pt", weights_only=False)
    assert meta["global_step"] == 5 and meta["engine_step"] == 3 and meta["skipped_steps"] == 2
    eng.skipped_steps = 0
    eng.save_checkpoint(str(tmp_path / "explicit"), global_step=11)
    assert torch.load(tmp_path / "explicit" / "trainer_state.pt", weights_only=False)["global_step"] == 11


# ------------------------------------------------------------------ resume on more data-parallel ranks
def _pmesh(dp_rank, dp_size=2):
    return SimpleNamespace(
        dp_rank=dp_rank,
        rank=dp_rank,
        dp_size=dp_size,
        dims=SimpleNamespace(cp=1, is_mp_src=lambda rank: True),
        dp_group=None,
    )


def test_a_new_data_parallel_rank_does_not_inherit_rank_zeros_noise_generator(tmp_path, monkeypatch):
    eng, _ = _trained(tmp_path / "run")
    providers = {"rng": {"generator": torch.Generator().manual_seed(1).get_state()}, "data": {"position": 3}}
    path = str(tmp_path / "ckpt")
    monkeypatch.setattr(DiffusersEngine, "_pmesh", staticmethod(lambda: _pmesh(0, dp_size=1)))
    eng.save_checkpoint(path, global_step=2, extra_state={"providers": providers})
    assert os.path.exists(os.path.join(path, "providers_dp0.pt"))
    assert not os.path.exists(os.path.join(path, "providers_dp1.pt"))

    own = eng.load_checkpoint(path)  # rank 0 reads its own file back whole
    assert set(own["extra"]["providers"]) == {"rng", "data"}

    monkeypatch.setattr(DiffusersEngine, "_pmesh", staticmethod(lambda: _pmesh(1)))
    new_rank = eng.load_checkpoint(path)  # rank 1 never wrote one: it must keep its own generator
    assert set(new_rank["extra"]["providers"]) == {"data"}
    assert new_rank["extra"]["providers"]["data"] == {
        "position": 3
    }  # the data position is still taken (remapped)


def test_a_checkpoint_written_without_a_mesh_still_gives_a_new_dp_rank_its_own_generator(
    tmp_path, monkeypatch
):
    eng, ckpt = _trained(tmp_path)  # no mesh: dp_size 1 recorded, no providers_dp files at all
    assert not list(ckpt.glob("providers_dp*.pt"))
    monkeypatch.setattr(DiffusersEngine, "_pmesh", staticmethod(lambda: _pmesh(1)))
    meta = eng.load_checkpoint(str(ckpt))
    assert "rng" not in meta["extra"]["providers"]


def test_a_single_process_checkpoint_keeps_its_generator_state(tmp_path):
    eng, ckpt = _trained(
        tmp_path
    )  # no parallel mesh: no providers_dp files, rank 0's extra is the only state
    meta = eng.load_checkpoint(str(ckpt))
    assert "rng" in meta["extra"]["providers"]


# ------------------------------------------------------------------ zero1 resume re-asserts optimizer.impl
def test_a_zero1_resume_reasserts_the_configured_optimizer_impl(tmp_path, monkeypatch):
    eng, ckpt = _trained(tmp_path)
    assert eng.optimizer_impl == "torch"

    def fake_load_zero1(self, local_path):
        for g in self.optimizer.param_groups:  # what Optimizer.load_state_dict does with the saved groups
            g["fused"], g["foreach"] = True, True

    monkeypatch.setattr(DiffusersEngine, "_is_zero1", lambda self: True)
    monkeypatch.setattr(DiffusersEngine, "_load_zero1", fake_load_zero1)
    eng.load_checkpoint(str(ckpt))
    assert all(g["fused"] is None and g["foreach"] is None for g in eng.optimizer.param_groups)


# ------------------------------------------------------------------ a finished run relaunched
def test_relaunching_a_finished_run_does_not_rewrite_its_final_checkpoint(tmp_path):
    ext = ExtensionPoints()
    build_loop(5, out=tmp_path, save_steps=2, ext=ext, engine=_engine(ext=ext)).run(resume=False)
    final = tmp_path / "step_5"
    assert (final / "COMPLETE").exists()  # 5 is not a multiple of save_steps: the final save wrote it

    ext2 = ExtensionPoints()
    eng2 = _engine(ext=ext2)
    saves = []
    real = eng2.save_checkpoint
    eng2.save_checkpoint = lambda path, **kw: saves.append(path) or real(path, **kw)
    loop2 = build_loop(5, out=tmp_path, save_steps=2, ext=ext2, engine=eng2, keep_last_n=1)
    loop2.run(resume=True)
    assert loop2.step == 5
    assert saves == []  # step_5 is the resume point: it is not saved again (COMPLETE is never removed)
    assert (final / "COMPLETE").exists()


# ------------------------------------------------------------------ sync-free stop branch and a late rollback
class _Scripted:
    """Decides once per listed step: ``{3: "stop", 4: "rollback"}``."""

    needs_loss = True

    def __init__(self, decisions):
        self.decisions = dict(decisions)

    def check(self, trainer, step, loss):
        return self.decisions.pop(step, None)


def test_a_stop_at_a_save_boundary_does_not_save_weights_a_late_rollback_rejects(tmp_path):
    ext = ExtensionPoints()
    ext.add_step_guard(_Scripted({3: "stop", 4: "rollback"}))
    saved = []

    class Saves(BaseStepCallback):
        def on_checkpoint(self, trainer, step, path):
            saved.append((step, trainer.rollbacks))

    ext.add_step_callback(Saves())
    lp = build_loop(
        6,
        out=tmp_path,
        save_steps=2,
        ext=ext,
        engine=sync_free_engine(True, ext),
        sync_free=True,
        lagged_event=LagEvents(),
    )
    lp.run(resume=False)
    # step 3's stop arrives when step 4 is done (a save boundary); flushing there reads step 4's loss, which the
    # guard rejects: step 4's weights must not be saved before the rollback
    assert lp.rollbacks == 1
    assert (4, 0) not in saved
    # the stop outranks the rollback: the run ends at the restored step and does not train on to ``steps``
    assert lp.stopped
    assert lp.step == 2
