###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``parallelism.sp_size > 1`` is refused at setup unless a ``context_parallel`` build hook is registered: the models
declare ``cp=True``, but without the hook nothing splits the sequence, so the ranks of a CP group run the same full step
and FSDP, which divides by the data-parallel size only, sums their identical gradients (CPU)."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers import components  # noqa: E402
from primus.backends.diffusion.diffusers.args import DiffusersArgBuilder  # noqa: E402
from primus.backends.diffusion.diffusers.protocols import extension_points  # noqa: E402
from primus.backends.diffusion.diffusers.trainer import DiffusersTrainer  # noqa: E402


@pytest.fixture
def without_cp_hook(fresh_options, monkeypatch):
    """The registry as on a build that has no context-parallel component (this branch alone)."""
    components.load_all()
    hooks = [h for h in extension_points.model_build_hooks if h.name != "context_parallel"]
    monkeypatch.setattr(extension_points, "model_build_hooks", hooks)


def _args(**parallelism):
    return SimpleNamespace(sections={"parallelism": parallelism})


@pytest.mark.parametrize("sp_size", [2, 4])
def test_sp_size_above_one_is_refused_without_the_hook(without_cp_hook, sp_size):
    with pytest.raises(ValueError, match=rf"sp_size is {sp_size}.*no context-parallel component"):
        DiffusersTrainer._validate_context_parallel(_args(sp_size=sp_size))


@pytest.mark.parametrize("parallelism", [{}, {"sp_size": 1}, {"sp_size": None}, {"dp_replicate": 2}])
def test_no_context_parallelism_needs_no_hook(without_cp_hook, parallelism):
    DiffusersTrainer._validate_context_parallel(_args(**parallelism))


def test_sp_size_above_one_is_accepted_once_the_hook_is_registered(without_cp_hook, monkeypatch):
    hooks = [*extension_points.model_build_hooks, SimpleNamespace(name="context_parallel", order=0)]
    monkeypatch.setattr(extension_points, "model_build_hooks", hooks)
    DiffusersTrainer._validate_context_parallel(_args(sp_size=2))


def test_setup_refuses_sp_size_above_one_before_it_builds_the_mesh(without_cp_hook, monkeypatch):
    monkeypatch.setattr(
        components, "load_all", lambda: None
    )  # the fixture loaded them; a build that has the hook
    # would not get here, and one that lost it would fail the registration check before this one
    builder = DiffusersArgBuilder()
    builder.update(
        {
            "model": {"name": "wan", "impl": "diffusers", "config": {}},
            "training": {"steps": 1, "output_dir": "unused"},
            "data": {"source": "latents", "path": "unused"},
            "parallelism": {"sp_size": 2},
        }
    )
    trainer = DiffusersTrainer.__new__(DiffusersTrainer)  # skip the Primus runtime constructor
    trainer.backend_args, trainer.loop, trainer.engine = builder.finalize(), None, None
    with pytest.raises(ValueError, match="no context-parallel component"):
        trainer.setup()
