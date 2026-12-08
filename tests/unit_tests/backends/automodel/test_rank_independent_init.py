###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Unit tests for the rank-independent model initialization.

The stub tests pin the wrapper's behaviour: ranks seeded differently build the
same weights, and the generators come back as they were. The contract tests
check the real recipe still builds through the name the wrapper replaces, and
are skipped when AutoModel is not installed.
"""

import importlib.util
import inspect
import sys
import types

import pytest
import torch

from primus.backends.automodel.distributed import rank_independent_init as init

MODULE_PATH = "nemo_automodel.recipes.diffusion.train"
SEED = 42

requires_automodel = pytest.mark.skipif(
    importlib.util.find_spec("nemo_automodel") is None, reason="AutoModel is not installed"
)


@pytest.fixture
def stub_recipe(monkeypatch):
    """A stub recipe module whose pipeline build draws its "weights" from the global generator."""
    module = types.ModuleType(MODULE_PATH)
    calls = []

    def build_diffusion_pipeline(*, model_id, **kwargs):
        calls.append((model_id, kwargs))
        return torch.randn(8), "mesh"

    module.build_diffusion_pipeline = build_diffusion_pipeline
    parts = MODULE_PATH.split(".")
    for i in range(1, len(parts)):
        name = ".".join(parts[:i])
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    monkeypatch.setitem(sys.modules, MODULE_PATH, module)
    monkeypatch.setattr(sys.modules[".".join(parts[:-1])], parts[-1], module, raising=False)
    return module, calls


def _build_as_rank(module, rank):
    """What the recipe does on one rank: seed with ``seed + rank``, then build."""
    torch.manual_seed(SEED + rank)
    weights, _ = module.build_diffusion_pipeline(model_id="m")
    return weights


class TestInitialWeights:
    def test_the_unpatched_build_depends_on_the_rank(self, stub_recipe):
        module, _ = stub_recipe
        assert not torch.equal(_build_as_rank(module, 0), _build_as_rank(module, 1))

    def test_every_rank_builds_the_same_weights(self, stub_recipe):
        module, _ = stub_recipe
        assert init.install(SEED) is True
        weights = [_build_as_rank(module, rank) for rank in range(4)]
        for other in weights[1:]:
            assert torch.equal(weights[0], other)

    def test_the_weights_are_those_of_the_seed_alone(self, stub_recipe):
        module, _ = stub_recipe
        init.install(SEED)
        expected = torch.randn(8, generator=torch.Generator().manual_seed(SEED))
        assert torch.equal(_build_as_rank(module, 3), expected)

    def test_the_rank_stream_after_the_build_is_restored(self, stub_recipe):
        """What the recipe draws after the build continues the per-rank stream from before it."""
        module, _ = stub_recipe
        init.install(SEED)
        _build_as_rank(module, 2)
        after = torch.randn(4)
        torch.manual_seed(SEED + 2)
        assert torch.equal(after, torch.randn(4))


class TestInstall:
    def test_arguments_and_result_pass_through(self, stub_recipe):
        module, calls = stub_recipe
        init.install(SEED)
        _, mesh = module.build_diffusion_pipeline(model_id="m", finetune_mode=False)
        assert mesh == "mesh"
        assert calls == [("m", {"finetune_mode": False})]

    def test_idempotent(self, stub_recipe):
        module, calls = stub_recipe
        init.install(SEED)
        wrapped = module.build_diffusion_pipeline
        assert init.install(SEED) is True
        assert module.build_diffusion_pipeline is wrapped
        module.build_diffusion_pipeline(model_id="m")
        assert len(calls) == 1

    def test_missing_build_is_reported(self, stub_recipe, caplog):
        module, _ = stub_recipe
        del module.build_diffusion_pipeline
        assert init.install(SEED) is False
        assert "may depend on the world size" in caplog.text


@requires_automodel
class TestContract:
    def test_the_recipe_builds_through_the_module_name(self):
        import nemo_automodel.recipes.diffusion.train as recipe

        assert callable(getattr(recipe, "build_diffusion_pipeline", None))
        assert "build_diffusion_pipeline(" in inspect.getsource(recipe.TrainDiffusionRecipe.setup)

    def test_the_recipe_still_seeds_by_rank_before_the_build(self):
        """If upstream stops seeding by rank, this patch can go."""
        import nemo_automodel.recipes.diffusion.train as recipe

        source = inspect.getsource(recipe.TrainDiffusionRecipe.setup)
        assert "ranked=True" in source
        assert source.index("ranked=True") < source.index("build_diffusion_pipeline(")
