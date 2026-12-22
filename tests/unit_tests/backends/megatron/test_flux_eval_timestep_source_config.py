###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
The Flux trainer's ``eval_timestep_source`` key: read at startup, validated, and
handed to the forward step. The two sources themselves are covered in
``diffusion/training/test_eval_timestep_source.py``.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from primus.backends.megatron.flux_pretrain_trainer import FluxPretrainTrainer
from primus.backends.megatron.training.diffusion.forward_step import (
    DATASET_TIMESTEPS,
    EQUIDISTANT_TIMESTEPS,
)

FORWARD_STEP = "primus.backends.megatron.training.diffusion.forward_step.flux_forward_step_func"


def _build_trainer(monkeypatch, **overrides):
    """A FluxPretrainTrainer with the Megatron base class stubbed out."""

    def dummy_init(self, backend_args=None):
        self.backend_args = backend_args

    monkeypatch.setattr(
        "primus.backends.megatron.megatron_base_trainer.MegatronBaseTrainer.__init__", dummy_init
    )
    for module in ("flux_pretrain_trainer", "diffusion_trainer"):
        monkeypatch.setattr(f"primus.backends.megatron.{module}.log_rank_0", lambda *args, **kwargs: None)
    backend_args = SimpleNamespace(
        guidance_embed=False,
        guidance_scale=3.5,
        num_train_timesteps=1000,
        scheduler_shift=1.0,
        use_dynamic_shifting=False,
        **overrides,
    )
    return FluxPretrainTrainer(backend_args=backend_args)


class TestEvalTimestepSourceKey:
    def test_an_absent_key_keeps_injected_timesteps(self, monkeypatch):
        """Recipes that never set the key keep the behaviour they had."""
        assert _build_trainer(monkeypatch).eval_timestep_source == EQUIDISTANT_TIMESTEPS

    @pytest.mark.parametrize("source", [DATASET_TIMESTEPS, EQUIDISTANT_TIMESTEPS])
    def test_both_sources_are_accepted(self, monkeypatch, source):
        assert _build_trainer(monkeypatch, eval_timestep_source=source).eval_timestep_source == source

    @pytest.mark.parametrize("source", ["", "Dataset", "datset", None, 8])
    def test_anything_else_fails_at_startup(self, monkeypatch, source):
        """A typo must not wait for the first evaluation to surface."""
        with pytest.raises(ValueError, match="eval_timestep_source must be one of"):
            _build_trainer(monkeypatch, eval_timestep_source=source)


class TestForwardStepReceivesTheSource:
    @staticmethod
    def _forward_step_kwargs(trainer, training):
        recorded = []

        def recording_func(*args, **kwargs):
            recorded.append(dict(kwargs))
            t = torch.zeros(1)
            return t, t, t, None, {}, False

        trainer._scheduler = object()  # the property would otherwise build a real one
        trainer._training_rng_seeded = True  # skips the per-rank seeding, which needs Megatron's args
        trainer.runtime_state = SimpleNamespace(update_metrics=lambda metrics: None)
        model = Mock()
        model.training = training
        with patch(FORWARD_STEP, side_effect=recording_func):
            trainer.forward_step(data_iterator=None, model=model)
        return recorded[-1]

    @pytest.mark.parametrize("training", [True, False])
    def test_the_configured_source_reaches_the_forward_step(self, monkeypatch, training):
        trainer = _build_trainer(monkeypatch, eval_timestep_source=DATASET_TIMESTEPS)

        assert self._forward_step_kwargs(trainer, training)["eval_timestep_source"] == DATASET_TIMESTEPS

    def test_a_trainer_that_never_set_it_passes_the_default(self, monkeypatch):
        trainer = _build_trainer(monkeypatch)
        del trainer.eval_timestep_source

        assert self._forward_step_kwargs(trainer, True)["eval_timestep_source"] == EQUIDISTANT_TIMESTEPS


class TestShippedMlperfRecipes:
    """Every Flux recipe that turns on mlperf_mode must be able to pass the mlperf_mode guard."""

    RECIPES = sorted(
        (Path(__file__).resolve().parents[4] / "examples/megatron/configs/MI355X/diffusion").glob(
            "flux_*_mlperf.yaml"
        )
    )

    def test_the_recipes_are_found(self):
        assert self.RECIPES

    @pytest.mark.parametrize("recipe", RECIPES, ids=lambda path: path.name)
    def test_the_recipe_reads_the_dataset_timesteps(self, recipe):
        import yaml

        overrides = yaml.safe_load(recipe.read_text())["modules"]["pre_trainer"]["overrides"]

        assert overrides["mlperf_mode"] is True
        assert overrides["eval_timestep_source"] == DATASET_TIMESTEPS
