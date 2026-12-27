###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``FlowMatchingObjective(weighting="bsmntw")``: the loss is weighted by the grid weight of the drawn index.

The objective takes the grid and a sampler that records ``last_index`` from its caller, so these tests use a small
explicit grid and a recording sampler.
"""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from primus.backends.diffusion.diffusers.objectives.flow_matching import (  # noqa: E402
    FlowMatchingObjective,
)
from primus.backends.diffusion.diffusers.objectives.timesteps import (  # noqa: E402
    TimestepSampler,
)

_WEIGHTS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
_INDEX = torch.tensor([3, 6])


class _GridSampler(TimestepSampler):
    """Draws as the stock sampler and records which grid points it used."""

    last_index = None

    def sample(self, n, generator=None, **kw):
        self.last_index = _INDEX[:n]
        return super().sample(n, generator, **kw)


class _ZeroModel:
    """Predicts zero, so the per-element loss is the squared target."""

    def predict(self, xt, sigma, conditioning, guidance=None):
        return torch.zeros_like(xt)


def _grid(weights=_WEIGHTS):
    return SimpleNamespace(weights=weights, weights_at=lambda index: weights[index])


def _batch():
    return {"latents": torch.randn(2, 4, 3, generator=torch.Generator().manual_seed(5)), "conditioning": {}}


def test_loss_is_weighted_by_the_grid_weight_of_the_drawn_index():
    batch = _batch()
    obj = FlowMatchingObjective(_GridSampler(), weighting="bsmntw", weight_grid=_grid())
    got = obj.compute_loss(_ZeroModel(), batch, generator=torch.Generator().manual_seed(1)).loss
    _, _, target = obj.noise_batch(batch, torch.Generator().manual_seed(1))
    expected = (target.float() ** 2 * _WEIGHTS[_INDEX].view(2, 1, 1)).mean()
    torch.testing.assert_close(got, expected)
    plain = FlowMatchingObjective(_GridSampler()).compute_loss(
        _ZeroModel(), batch, generator=torch.Generator().manual_seed(1)
    )
    assert not torch.allclose(got, plain.loss)  # the weights change the loss


def test_bsmntw_needs_a_grid_with_weights():
    with pytest.raises(ValueError, match="needs a weight_grid with weights"):
        FlowMatchingObjective(_GridSampler(), weighting="bsmntw")
    with pytest.raises(ValueError, match="needs a weight_grid with weights"):
        FlowMatchingObjective(_GridSampler(), weighting="bsmntw", weight_grid=_grid(None))


def test_bsmntw_refuses_the_stock_sampler_at_construction():
    assert not hasattr(TimestepSampler(), "last_index")
    with pytest.raises(ValueError, match="needs a grid sampler"):
        FlowMatchingObjective(TimestepSampler(), weighting="bsmntw", weight_grid=_grid())
    with pytest.raises(ValueError, match="needs a grid sampler"):
        FlowMatchingObjective(weighting="bsmntw", weight_grid=_grid())  # the default sampler is the stock one
