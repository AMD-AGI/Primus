###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

import pytest

torch = pytest.importorskip("torch")

from primus.backends.diffusion.diffusers.objectives.timesteps import (  # noqa: E402
    TimestepSampler,
)


@pytest.mark.parametrize("scheme", ["uniform", "logit_normal", "mode", "shifted"])
def test_range_and_determinism(scheme):
    s = TimestepSampler(scheme=scheme, shift=3.0 if scheme == "shifted" else 1.0)
    a = s.sample(256, torch.Generator().manual_seed(1))
    b = s.sample(256, torch.Generator().manual_seed(1))
    assert torch.equal(a, b)
    assert a.shape == (256,) and a.min() >= 0 and a.max() <= 1


def test_shift_moves_sigma_up():
    g = lambda: torch.Generator().manual_seed(0)  # noqa: E731
    base = TimestepSampler(scheme="uniform").sample(4096, g()).mean()
    shifted = TimestepSampler(scheme="shifted", shift=3.0).sample(4096, g()).mean()
    assert shifted > base + 0.1
    assert abs(float(base) - 0.5) < 0.03


def test_logit_normal_concentrates_mid():
    x = TimestepSampler(scheme="logit_normal").sample(4096, torch.Generator().manual_seed(0))
    assert 0.45 < float(x.mean()) < 0.55 and float(((x > 0.9) | (x < 0.1)).float().mean()) < 0.25


def test_clamp_and_validation():
    x = TimestepSampler(scheme="uniform", sigma_min=0.2, sigma_max=0.8).sample(
        512, torch.Generator().manual_seed(0)
    )
    assert x.min() >= 0.2 and x.max() <= 0.8
    with pytest.raises(ValueError):
        TimestepSampler(scheme="nope")
    with pytest.raises(ValueError):
        TimestepSampler(shift=0)
