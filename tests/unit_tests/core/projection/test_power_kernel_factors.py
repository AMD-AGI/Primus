###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""A replacement kernel's time and power factors, and what the cap solve makes of them."""

from __future__ import annotations

import pytest

from primus.core.projection.power import (
    ParametricPowerModel,
    Phase,
    PowerConfig,
    resolve_power_profile,
)
from primus.core.projection.power.kernel_factors import (
    KernelFactor,
    apply_kernel_factors,
    factor_from_capped_runs,
)
from primus.core.projection.power.specs import REFERENCE_ACTIVITY


def _phases():
    return [
        Phase(name="matrix", time_ms=10.0, clock_sensitivity=1.0, **REFERENCE_ACTIVITY),
        Phase(name="vector", time_ms=4.0, busy=1.0, hbm=0.6, clock_sensitivity=0.3),
    ]


def test_no_factors_leave_the_phases_alone():
    assert apply_kernel_factors(_phases(), []) == _phases()


def test_a_faster_kernel_shortens_only_its_share():
    out = apply_kernel_factors(_phases(), [KernelFactor("matrix", share=0.5, time_ratio=0.5)])
    assert out[0].time_ms == pytest.approx(7.5)
    assert out[0].power_factor == pytest.approx(1.0)
    assert out[1] == _phases()[1]


def test_power_factor_is_time_weighted_over_old_and_new_work():
    out = apply_kernel_factors(
        _phases(), [KernelFactor("matrix", share=0.5, time_ratio=1.0, power_ratio=0.8)]
    )
    assert out[0].time_ms == pytest.approx(10.0)
    assert out[0].power_factor == pytest.approx(0.9)


def test_an_equally_fast_lower_power_kernel_shortens_a_capped_iteration():
    """Below the reference load's power, the saving is converted into clock; at no cap it changes nothing."""
    model = ParametricPowerModel(resolve_power_profile("mi355x"))
    base = _phases()
    lean = apply_kernel_factors(base, [KernelFactor("matrix", share=0.6, time_ratio=1.0, power_ratio=0.8)])
    uncapped = (model.solve(base, cap_w=10_000), model.solve(lean, cap_w=10_000))
    assert uncapped[1].iteration_ms == pytest.approx(uncapped[0].iteration_ms)
    assert uncapped[1].energy_per_iteration_j < uncapped[0].energy_per_iteration_j
    capped = (model.solve(base, cap_w=1000), model.solve(lean, cap_w=1000))
    assert capped[1].iteration_ms < capped[0].iteration_ms


def test_capped_runs_charge_a_kernel_for_the_clock_it_lost():
    old = {"time_ms": 1.0, "power_w": 1400.0, "clock_mhz": 2000.0}
    same_clock = factor_from_capped_runs(new=dict(old), old=old, idle_w=300.0, alpha=2.0)
    assert same_clock == pytest.approx({"time_ratio": 1.0, "power_ratio": 1.0})
    # Same power at the cap, but it only held 90% of the clock: more power per unit of clock, and faster at equal clock.
    hungry = factor_from_capped_runs(
        new={"time_ms": 1.0 / 0.9, "power_w": 1400.0, "clock_mhz": 1800.0}, old=old, idle_w=300.0, alpha=2.0
    )
    assert hungry["time_ratio"] == pytest.approx(1.0)
    assert hungry["power_ratio"] == pytest.approx(1 / 0.81)


def test_kernel_factors_load_from_the_power_config():
    cfg = PowerConfig.from_dict(
        {
            "power": {
                "kernel_factors": [{"phase": "vector", "share": 0.2, "time_ratio": 0.6, "power_ratio": 0.9}]
            }
        }
    )
    assert cfg.kernel_factors == [KernelFactor("vector", 0.2, 0.6, 0.9)]
