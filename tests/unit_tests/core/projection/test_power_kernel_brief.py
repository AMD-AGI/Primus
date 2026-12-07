###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Per-case ceilings and power regimes a training kernel campaign starts from."""

from __future__ import annotations

import pytest

from primus.core.projection.power import kernel_brief as kb
from primus.core.projection.power.specs import (
    POWER_PROFILE_DIR_ENV,
    resolve_power_profile,
)


@pytest.fixture(autouse=True)
def _no_private_profiles(monkeypatch):
    monkeypatch.delenv(POWER_PROFILE_DIR_ENV, raising=False)


def _gemm(case_id, m, n, k):
    return kb.KernelCase(case_id, flops=2.0 * m * n * k, bytes=2.0 * (m * k + n * k + m * n))


def _chars(cases, cap_w=None):
    return kb.characterize(cases, resolve_power_profile("mi355x"), lambda dtype: 2500.0, 8000.0, cap_w)


def test_training_gemms_are_power_capped_and_norms_are_memory_bound():
    gemm, norm = _chars(
        [
            _gemm("gateup", 16384, 24576, 4096),
            kb.KernelCase("norm", 0.0, 4 * 16384 * 4096 * 2.0, matrix=False),
        ]
    )
    assert gemm.regime == kb.POWER_CAPPED and gemm.power_ratio >= kb.NEAR_LIMIT
    assert norm.regime == "memory" and norm.clock_fraction == pytest.approx(1.0)


def test_the_objective_follows_where_the_time_goes():
    capped = kb.KernelCase(
        "gemm", 2.0 * 16384 * 24576 * 4096, 2.0 * (16384 * 4096 + 24576 * 4096), weight=9.0
    )
    memory = kb.KernelCase("norm", 0.0, 1e9, matrix=False, weight=1.0)
    assert kb.choose_objective(_chars([capped, memory])) == "sustained"
    assert kb.choose_objective(_chars([kb.KernelCase("norm", 0.0, 1e9, matrix=False)])) == "edp"


def test_a_lower_cap_raises_the_sustained_ceiling():
    case = _gemm("gateup", 16384, 24576, 4096)
    (tbp,) = _chars([case])
    (low,) = _chars([case], cap_w=1000.0)
    assert low.clock_fraction < tbp.clock_fraction
    assert low.cost("sustained") > tbp.cost("sustained")
    assert kb.ceiling_document([low], "sustained", "test")["units"] == "ms"
