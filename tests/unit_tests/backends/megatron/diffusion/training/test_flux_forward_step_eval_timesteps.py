# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# See LICENSE for license information.

"""``flux_forward_step_func`` wires ``eval_timestep_source`` and eval mode into validation timesteps.

``test_eval_timestep_source.py`` drives ``resolve_validation_timesteps`` directly and
``test_flux_eval_timestep_source_config.py`` mocks the forward function, so neither would notice
the forward step passing the wrong source, or deciding validation from the wrong thing. These tests
run the real ``flux_forward_step_func`` on CPU with fakes for the CUDA moves and the model, and
stop it at the latent preparation, which is where the validation timesteps arrive.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from primus.backends.megatron.training.diffusion import forward_step as fwd_mod
from primus.backends.megatron.training.diffusion.forward_step import (
    DATASET_TIMESTEPS,
    EQUIDISTANT_TIMESTEPS,
    flux_forward_step_func,
)

BATCH = 4


class _Stop(Exception):
    """Raised by the stand-in for the latent preparation, to end the step once it has been reached."""


def _batch(**extra):
    return {
        "latents": torch.zeros(BATCH, 16, 4, 4),
        "prompt_embeds": torch.zeros(BATCH, 8, 16),
        "pooled_prompt_embeds": torch.zeros(BATCH, 16),
        **extra,
    }


@pytest.fixture
def run(monkeypatch):
    """Run the real forward step on a CPU; returns what reached the latent preparation."""
    real_to = torch.Tensor.to

    def to(self, *args, **kwargs):
        if kwargs.get("device") == "cuda":
            kwargs = {k: v for k, v in kwargs.items() if k not in ("device", "non_blocking")}
        return real_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", to)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)

    reached = {}

    def prepare(**kwargs):
        reached.update(kwargs)
        raise _Stop

    monkeypatch.setattr(fwd_mod, "_eager_prepare_flux_latents", prepare)

    def call(batch, *, training, **kwargs):
        model = SimpleNamespace(
            training=training,
            config=SimpleNamespace(
                bf16=True, fp16=False, params_dtype=torch.bfloat16, apply_rope_fusion=False
            ),
        )
        with patch("megatron.core.parallel_state.get_tensor_model_parallel_world_size", return_value=1):
            try:
                flux_forward_step_func(iter([batch]), model, scheduler=object(), **kwargs)
            except _Stop:
                # The stand-in for latent preparation raises _Stop to end the forward path there.
                pass
        return reached

    call.reached = reached
    return call


def test_dataset_source_without_a_timestep_field_raises_before_any_latents_are_prepared(run):
    with pytest.raises(ValueError, match="eval_timestep_source='dataset'"):
        run(_batch(), training=False, eval_timestep_source=DATASET_TIMESTEPS)

    assert run.reached == {}


def test_dataset_source_uses_the_batch_timesteps_not_injected_ones(run):
    reached = run(
        _batch(timestep=torch.tensor([3, 3, 5, 5])), training=False, eval_timestep_source=DATASET_TIMESTEPS
    )

    assert reached["pregenerated_timesteps"].tolist() == [3 / 8, 3 / 8, 5 / 8, 5 / 8]


def test_equidistant_source_injects_the_positional_timesteps(run):
    reached = run(_batch(), training=False, eval_timestep_source=EQUIDISTANT_TIMESTEPS)

    assert reached["pregenerated_timesteps"].float().tolist() == [0.0, 1 / 8, 2 / 8, 3 / 8]


def test_the_source_defaults_to_equidistant_and_a_batch_field_wins_under_either(run):
    default = run(_batch(), training=False)
    assert default["pregenerated_timesteps"].float().tolist() == [0.0, 1 / 8, 2 / 8, 3 / 8]

    with_field = run(_batch(timestep=torch.tensor([7, 7, 7, 7])), training=False)
    assert with_field["pregenerated_timesteps"].tolist() == [7 / 8] * BATCH


def test_a_training_batch_is_not_validation_even_with_a_timestep_field(run):
    """Validation follows eval mode: the field neither makes a training batch one nor is replaced in it."""
    reached = run(
        _batch(timestep=torch.tensor([3, 3, 5, 5])), training=True, eval_timestep_source=DATASET_TIMESTEPS
    )

    assert reached["pregenerated_timesteps"] is None


def test_a_training_batch_without_a_timestep_field_is_not_refused_under_dataset(run):
    reached = run(_batch(), training=True, eval_timestep_source=DATASET_TIMESTEPS)

    assert reached["pregenerated_timesteps"] is None
