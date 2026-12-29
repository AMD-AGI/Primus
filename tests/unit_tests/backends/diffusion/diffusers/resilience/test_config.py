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


def test_defaults_cap_consecutive_skips(fresh_options):
    assert config.ResilienceConfig.from_options().max_consecutive_skips == 20
    options.load({config.SECTION: {"max_consecutive_skips": 0}})
    assert config.ResilienceConfig.from_options().max_consecutive_skips == 0  # 0 = no cap


@pytest.mark.parametrize(
    "key, value",
    [
        ("hang_timeout_s", -1),
        ("straggler_interval", -5),
        ("heartbeat_interval_s", 0),
        ("heartbeat_interval_s", -2),
        ("spike_window", 0),
        ("spike_window", -3),
        ("spike_min_steps", -1),
        ("max_rollbacks", -1),
        ("max_consecutive_skips", -1),
    ],
)
def test_out_of_range_values_are_refused(fresh_options, key, value):
    options.load({config.SECTION: {key: value}})
    with pytest.raises(ValueError, match=config.SECTION + "." + key):
        config.ResilienceConfig.from_options()


def test_zero_is_accepted_for_the_timeouts_and_counts(fresh_options):
    zero = {"hang_timeout_s": 0, "straggler_interval": 0, "spike_min_steps": 0, "max_rollbacks": 0}
    options.load({config.SECTION: zero})
    c = config.ResilienceConfig.from_options()
    assert (c.hang_timeout_s, c.straggler_interval, c.spike_min_steps, c.max_rollbacks) == (0, 0, 0, 0)


def test_bad_values_raise(fresh_options):
    options.load({config.SECTION: {"spike_action": "ignore"}})
    with pytest.raises(ValueError):
        config.ResilienceConfig.from_options()
    options.load({config.SECTION: {"spike_factor": 0.5}})
    with pytest.raises(ValueError):
        config.ResilienceConfig.from_options()


def test_a_spike_window_below_the_warmup_is_refused(fresh_options):
    """The median would never be taken: the guard would catch only non-finite losses while reporting itself on."""
    options.load({config.SECTION: {"spike_factor": 3, "spike_window": 5}})  # spike_min_steps defaults to 10
    with pytest.raises(ValueError, match=r"spike_window 5 .*spike_min_steps 10"):
        config.ResilienceConfig.from_options()
    options.load({config.SECTION: {"spike_factor": 3, "spike_window": 5, "spike_min_steps": 5}})
    assert (
        config.ResilienceConfig.from_options().spike_window == 5
    )  # equal: the window fills at the warm-up's end
    options.load({config.SECTION: {"spike_factor": 3, "spike_window": 1, "spike_min_steps": 0}})
    assert config.ResilienceConfig.from_options().spike_min_steps == 0  # no warm-up: any window will do
    options.load({config.SECTION: {"spike_window": 5}})  # the guard is off: nothing to refuse
    assert config.ResilienceConfig.from_options().spike_factor == 0
