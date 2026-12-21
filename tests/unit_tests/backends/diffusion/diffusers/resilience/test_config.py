###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Resilience options: declared, validated, defaults off, and the collective timeout reaches the trainer."""

from datetime import timedelta

import pytest

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.resilience import config


def test_declared_keys_validate(fresh_options):
    options.load({config.SECTION: {"async_checkpoint": True, "spike_factor": 3, "hang_timeout_s": 60}})
    assert options.undeclared() == []


def test_misspelled_key_fails_validation(fresh_options):
    options.load({config.SECTION: {"async_checkpoints": True}})
    assert options.undeclared() == [config.SECTION + ".async_checkpoints"]


def test_defaults_are_off(fresh_options):
    c = config.ResilienceConfig.from_options()
    assert (
        not c.async_checkpoint and c.hang_timeout_s == 0 and c.spike_factor == 0 and c.straggler_interval == 0
    )
    assert config.collective_timeout() is None


def test_values_and_collective_timeout(fresh_options):
    options.load(
        {config.SECTION: {"async_checkpoint": "true", "collective_timeout_s": 120, "spike_action": "rollback",
                          "spike_factor": 4}}
    )  # fmt: skip
    c = config.ResilienceConfig.from_options()
    assert c.async_checkpoint and c.spike_action == "rollback" and c.spike_factor == 4.0
    assert config.collective_timeout() == timedelta(seconds=120)


def test_bad_values_raise(fresh_options):
    options.load({config.SECTION: {"spike_action": "ignore"}})
    with pytest.raises(ValueError):
        config.ResilienceConfig.from_options()
    options.load({config.SECTION: {"spike_factor": 0.5}})
    with pytest.raises(ValueError):
        config.ResilienceConfig.from_options()
