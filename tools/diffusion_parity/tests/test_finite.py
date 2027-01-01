###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The finiteness rule shared by the parity tools: a non-finite metric is never dropped from a worst case (pure Python).
The verdicts that use it are tested with their tool: ``test_parity_gate.py``, ``test_wan_trajectory.py`` and
``test_flux_parity.py``."""

import math

import pytest
from diffusion_parity import finite

NAN, INF = float("nan"), float("inf")


def test_the_builtins_drop_a_nan_and_the_helpers_keep_it():
    assert max(0.0, NAN) == 0.0 and min(1.0, NAN) == 1.0  # what the verdicts used to do
    assert max([1.0, NAN]) == 1.0
    assert math.isnan(finite.worst_max(0.0, NAN)) and math.isnan(finite.worst_min(1.0, NAN))
    assert math.isnan(finite.worst_max(1.0, 2.0, NAN, 3.0)) and math.isnan(finite.worst_max(NAN, 1.0))
    assert finite.worst_max(1.0, INF) == INF and finite.worst_min(1.0, -INF) == -INF


def test_the_helpers_are_max_and_min_of_finite_values():
    assert finite.worst_max(0.5, 2.0, 1.0) == 2.0 and finite.worst_min(0.5, 2.0, 1.0) == 0.5
    assert finite.worst_max(3) == 3


def test_is_finite_and_nonfinite_names():
    assert finite.is_finite(1) and finite.is_finite(0.0) and finite.is_finite(-2.5)
    assert not any(finite.is_finite(x) for x in (NAN, INF, -INF, None, "x"))
    assert finite.nonfinite({"a": 1.0, "b": NAN, "c": [0.1, INF], "d": [0.1, 0.2]}) == ["b", "c"]
    pytest.importorskip("torch")
    import torch

    assert finite.is_finite(torch.tensor(1.5)) and not finite.is_finite(torch.tensor(float("nan")))
