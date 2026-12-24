###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Engine config and setup checks: scheduler type, a multi-rank engine without a mesh, which rank writes the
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
