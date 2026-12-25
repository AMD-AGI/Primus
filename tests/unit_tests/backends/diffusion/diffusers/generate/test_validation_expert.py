###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Validation sampling with a timestep-expert model (Wan 2.2 A14B: one expert per noise range) is refused. The sampler
runs the whole schedule, and one expert alone denoises the part of it that belongs to the other (CPU, tiny Wan)."""

import types

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers import components, options  # noqa: E402
from primus.backends.diffusion.diffusers.engine import (  # noqa: E402
    DiffusersEngine,
    EngineConfig,
)
from primus.backends.diffusion.diffusers.generate.validation import (  # noqa: E402
    SECTION,
    ValidationSampler,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)


def _trainer(window, every_n_steps=2):
    components.load_all()
    options.load({SECTION: {"every_n_steps": every_n_steps}})
    options.validate()
    engine = DiffusersEngine(tm.tiny_wan(0), EngineConfig(device="cpu"))
    engine.initialize()
    # what a timestep-expert model reports (``PrimusModel.sigma_window``): its own noise range, or None for all of [0, 1]
    engine._base_model().sigma_window = lambda: window
    return types.SimpleNamespace(engine=engine)


@pytest.mark.parametrize("window", [(0.0, 0.875), (0.875, 1.0)])
def test_a_timestep_expert_is_refused_before_the_first_step(fresh_options, window):
    with pytest.raises(ValueError, match=r"not supported with a timestep-expert model.*every_n_steps: 0"):
        ValidationSampler().on_train_begin(_trainer(window))


def test_a_model_that_covers_the_whole_range_is_accepted(fresh_options):
    ValidationSampler().on_train_begin(_trainer(None))


def test_an_expert_is_not_refused_while_validation_is_off(fresh_options):
    ValidationSampler().on_train_begin(_trainer((0.0, 0.875), every_n_steps=0))
