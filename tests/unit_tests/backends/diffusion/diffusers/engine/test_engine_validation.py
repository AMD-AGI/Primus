###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Engine config and setup checks: scheduler type, the gradient clip value, a multi-rank engine without a mesh, which rank writes the
exported weights, checkpoint files that hold only tensors and plain values."""

import json
import os
import pickle
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.distributed.state import (  # noqa: E402
    set_parallel_mesh,
)
from primus.backends.diffusion.diffusers.engine import (  # noqa: E402
    DiffusersEngine,
    EngineConfig,
    objective_loss,
)
from primus.backends.diffusion.diffusers.objectives.flow_matching import (  # noqa: E402
    FlowMatchingObjective,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)


def _engine(initialize=True):
    eng = DiffusersEngine(tm.tiny_wan(0), EngineConfig(lr=1e-3))
    if initialize:
        eng.initialize()
    return eng


# ---------------------------------------------------------------- lr_scheduler section
def test_unknown_scheduler_type_is_refused_when_the_config_is_read():
    with pytest.raises(ValueError, match=r"lr_scheduler\.type must be one of .*'cosine'"):
        EngineConfig.from_sections({"lr_scheduler": {"type": "cosine"}})


def test_null_warmup_steps_means_no_warmup():
    cfg = EngineConfig.from_sections({"lr_scheduler": {"type": "linear_warmup", "warmup_steps": None}})
    assert (cfg.lr_scheduler, cfg.warmup_steps) == ("linear_warmup", 0)
    cfg = EngineConfig.from_sections({"lr_scheduler": {"type": "linear_warmup", "warmup_steps": 8}})
    assert cfg.warmup_steps == 8
    assert EngineConfig.from_sections({}).lr_scheduler == "constant"


@pytest.mark.parametrize("sched", ["constant", None])
def test_warmup_steps_with_a_scheduler_that_ignores_them_is_refused(sched):
    """``lr_scheduler: {warmup_steps: 1600}`` with the default ``constant`` type trained at the full learning rate
    from step 1, without a word: the warmup was accepted and dropped."""
    section = {"warmup_steps": 1600} if sched is None else {"type": sched, "warmup_steps": 1600}
    with pytest.raises(ValueError, match=r"warmup_steps is 1600.*linear_warmup"):
        EngineConfig.from_sections({"lr_scheduler": section})
    with pytest.raises(ValueError, match=r"warmup_steps is 1600.*linear_warmup"):
        EngineConfig(lr_scheduler="constant", warmup_steps=1600)


def test_warmup_steps_are_accepted_where_they_are_used():
    cfg = EngineConfig.from_sections({"lr_scheduler": {"type": "linear_warmup", "warmup_steps": 1600}})
    assert (cfg.lr_scheduler, cfg.warmup_steps) == ("linear_warmup", 1600)
    for section in ({}, {"type": "constant"}, {"type": "constant", "warmup_steps": 0}):
        assert EngineConfig.from_sections({"lr_scheduler": section}).warmup_steps == 0


# ---------------------------------------------------------------- optimizer.max_grad_norm
@pytest.mark.parametrize("bad", [0.0, 0, -1.0, float("nan")])
def test_a_max_grad_norm_that_is_not_positive_is_refused(bad):
    """``clip_grad_norm_(params, 0)`` multiplies every gradient by 0 (and a negative value reverses them) while the
    logged norm, taken before the clip, looks healthy: only ``null`` turns the clip off."""
    with pytest.raises(ValueError, match=r"max_grad_norm must be > 0, or null"):
        EngineConfig(lr=1e-3, max_grad_norm=bad)
    with pytest.raises(ValueError, match=r"max_grad_norm must be > 0, or null"):
        EngineConfig.from_sections({"optimizer": {"max_grad_norm": bad}})


def test_a_positive_or_null_max_grad_norm_trains():
    assert EngineConfig.from_sections({"optimizer": {"max_grad_norm": None}}).max_grad_norm is None
    assert EngineConfig.from_sections({}).max_grad_norm == 1.0
    for value in (None, 1e-3, 1.0):
        eng = DiffusersEngine(tm.tiny_wan(0), EngineConfig(lr=1e-3, max_grad_norm=value))
        eng.initialize()
        w0 = [p.detach().clone() for p in eng.module.parameters()]
        x0, _, cond = tm.wan_batch()
        eng.train_batch(
            {"latents": x0, "conditioning": cond},
            objective_loss(FlowMatchingObjective(), torch.Generator().manual_seed(0)),
        )
        assert any(not torch.equal(a, p.detach()) for a, p in zip(w0, eng.module.parameters())), value


# ---------------------------------------------------------------- several ranks, no mesh
@pytest.fixture
def two_ranks(monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda *a, **kw: 2)


def test_two_ranks_without_a_mesh_are_refused_before_anything_is_built(two_ranks):
    eng = _engine(initialize=False)
    with pytest.raises(ValueError, match=r"2 ranks but no parallel mesh.*build_mesh.*set_parallel_mesh"):
        eng.initialize()
    assert eng.optimizer is None  # nothing was built


def test_two_ranks_with_a_mesh_pass_the_check(two_ranks):
    set_parallel_mesh(SimpleNamespace())  # the autouse fixture in conftest.py clears it after the test
    _engine(initialize=False)._require_mesh_when_distributed()


def test_one_rank_needs_no_mesh(monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda *a, **kw: 1)
    _engine(initialize=False)._require_mesh_when_distributed()


@pytest.mark.parametrize("rank", [0, 1])
def test_with_two_ranks_only_rank_0_writes_the_export(two_ranks, monkeypatch, tmp_path, rank):
    # Replicas that are not wrapped by the DDP hook (no gathered state either) used to write too: the second
    # writer truncated config.json while the first was reading it back.
    barriers = []
    monkeypatch.setattr(torch.distributed, "get_rank", lambda *a, **kw: rank)
    monkeypatch.setattr(torch.distributed, "barrier", lambda *a, **kw: barriers.append(rank))
    out = tmp_path / "final"
    _engine(initialize=False).save_pretrained(str(out))
    # one barrier per rank: rank 1 waits at the top, rank 0 releases it after writing
    assert barriers == [rank]
    if rank == 1:
        assert not out.exists()
    else:
        with open(out / "config.json") as f:
            config = json.load(f)
        assert config["_class_name"] == "WanTransformer3DModel"  # the stock class, not the Primus subclass
        assert (out / "primus_wan.json").exists()


# ---------------------------------------------------------------- checkpoint files
class _Unpicklable:
    """A class a checkpoint written by someone else could smuggle in."""


def test_resume_does_not_unpickle_objects_from_the_checkpoint_directory(tmp_path):
    eng = _engine()
    path = str(tmp_path / "step_1")
    eng.save_checkpoint(path, global_step=1)
    assert eng.load_checkpoint(path)["global_step"] == 1  # the engine's own files load
    torch.save({"global_step": 1, "payload": _Unpicklable()}, os.path.join(path, "trainer_state.pt"))
    with pytest.raises(pickle.UnpicklingError, match="weights_only"):
        eng.load_checkpoint(path)
