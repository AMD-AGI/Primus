###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Every CPU-generator draw reaches the device through pinned memory with ``non_blocking=True``.

A pageable ``.to("cuda")`` synchronizes the stream. There is no GPU here, so the CUDA branch of ``to_device_async`` is
exercised with the target device kept on the CPU (``_is_cuda`` forced True): the test records ``pin_memory`` and the
``non_blocking`` flag of every copy, and compares the values bitwise with the pageable path drawn from an identical
generator. The GPU side (no sync warning remains) is the 1-GPU census of the review's protocol.
"""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.models.flux import (  # noqa: E402
    objective as flux_obj,
)
from primus.backends.diffusion.diffusers.objectives import h2d  # noqa: E402
from primus.backends.diffusion.diffusers.objectives.flow_matching import (  # noqa: E402
    FlowMatchingObjective,
)
from primus.backends.diffusion.diffusers.objectives.profiles import (  # noqa: E402
    GridSampler,
    wan_reference_grid,
)
from primus.backends.diffusion.diffusers.objectives.timesteps import (  # noqa: E402
    TimestepSampler,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)


def gen(seed=5):
    return torch.Generator().manual_seed(seed)


@pytest.fixture
def async_copies(monkeypatch):
    """Pretend the target is CUDA: record pinned sources and the ``non_blocking`` flag of every H2D-style copy."""
    log = {"pinned": 0, "to": []}
    orig_to, orig_pin = torch.Tensor.to, torch.Tensor.pin_memory

    def pin(self, *a, **k):
        log["pinned"] += 1
        return self  # no accelerator: pinning would raise on this box

    def to(self, *a, **k):
        if (
            log.get("armed") and a and isinstance(a[0], (torch.device, str))
        ):  # a device move, not a dtype cast
            log["to"].append(k.get("non_blocking", False))
        return orig_to(self, *a, **k)

    monkeypatch.setattr(h2d, "_is_cuda", lambda device: device is not None)
    monkeypatch.setattr(torch.Tensor, "pin_memory", pin)
    monkeypatch.setattr(torch.Tensor, "to", to)
    log["armed"] = True
    yield log
    log["armed"] = False
    monkeypatch.setattr(torch.Tensor, "pin_memory", orig_pin)


def test_the_flux_noise_draw_is_pinned_non_blocking_and_bitwise_the_pageable_draw(async_copies, monkeypatch):
    like = torch.zeros(2, 4, 3, 3, dtype=torch.bfloat16)
    got = flux_obj._randn_like(like, gen())
    assert async_copies["pinned"] == 1 and async_copies["to"] == [True]
    monkeypatch.setattr(h2d, "_is_cuda", lambda device: False)
    assert torch.equal(got, flux_obj._randn_like(like, gen()))


def test_the_flux_training_timesteps_are_pinned_non_blocking_and_bitwise(async_copies, monkeypatch):
    obj, like = flux_obj.FluxMLPerfObjective(torch.bfloat16), torch.zeros(5, 1, 1, 1, dtype=torch.bfloat16)
    got = obj.timesteps({}, like, True, gen())
    assert async_copies["pinned"] == 1 and async_copies["to"] == [True] and got.dtype == torch.bfloat16
    monkeypatch.setattr(h2d, "_is_cuda", lambda device: False)
    assert torch.equal(got, obj.timesteps({}, like, True, gen()))


def test_the_flux_posterior_sample_is_pinned_non_blocking_and_bitwise(async_copies, monkeypatch):
    obj = flux_obj.FluxMLPerfObjective(torch.float32)
    like = torch.zeros(2, 4, 3, 3)
    mean, logvar = torch.randn_like(like), torch.randn_like(like)
    a = obj.sample_labels(mean, logvar, gen())
    assert async_copies["pinned"] == 1
    monkeypatch.setattr(h2d, "_is_cuda", lambda device: False)
    assert torch.equal(a, obj.sample_labels(mean, logvar, gen()))


def test_the_generic_noise_and_sigma_are_pinned_non_blocking_and_bitwise(async_copies, monkeypatch):
    x0, _, cond = tm.wan_batch(seed=0)
    batch = {"latents": x0, "conditioning": cond}
    obj = FlowMatchingObjective(TimestepSampler(scheme="logit_normal"))
    xt, sigma, target = obj.noise_batch(batch, gen())
    assert async_copies["pinned"] == 2 and async_copies["to"] == [True, True]  # noise, sigma
    monkeypatch.setattr(h2d, "_is_cuda", lambda device: False)
    for a, b in zip((xt, sigma, target), obj.noise_batch(batch, gen())):
        assert torch.equal(a, b)


@pytest.mark.parametrize("scheme", ["uniform", "logit_normal", "mode", "shifted"])
def test_the_timestep_sampler_is_pinned_non_blocking_and_bitwise(async_copies, monkeypatch, scheme):
    s = TimestepSampler(scheme=scheme)
    got = s.sample(6, gen(), device=torch.device("cpu"))
    assert async_copies["pinned"] == 1 and async_copies["to"] == [True]
    monkeypatch.setattr(h2d, "_is_cuda", lambda device: False)
    assert torch.equal(got, s.sample(6, gen(), device=torch.device("cpu")))


def test_the_grid_sampler_is_pinned_non_blocking_and_bitwise(async_copies, monkeypatch):
    s = GridSampler(wan_reference_grid(), 5.0)
    got = s.sample(6, gen(), device=torch.device("cpu"))
    assert async_copies["pinned"] == 1 and True in async_copies["to"]
    monkeypatch.setattr(h2d, "_is_cuda", lambda device: False)
    assert torch.equal(got, s.sample(6, gen(), device=torch.device("cpu")))


def test_a_cpu_target_and_a_deviceless_call_keep_the_plain_path(monkeypatch):
    t = torch.arange(4.0)
    assert h2d.to_device_async(t, None) is t
    assert h2d.to_device_async(t, torch.device("cpu"), torch.float64).dtype == torch.float64


def test_a_training_micro_batch_makes_exactly_three_async_copies_and_the_same_loss(async_copies, monkeypatch):
    # the review's "three times per micro-batch": posterior noise, the objective's noise, the timesteps
    from tests.unit_tests.backends.diffusion.diffusers.models.flux.test_flux_objective import (
        batch,
        model,
    )

    m, obj, b = model().train(), flux_obj.FluxMLPerfObjective(torch.float32), batch()
    loss = obj.compute_loss(m, b, generator=gen(1)).loss
    assert async_copies["pinned"] == 3 and async_copies["to"].count(True) == 3
    monkeypatch.setattr(h2d, "_is_cuda", lambda device: False)
    assert torch.equal(loss, obj.compute_loss(m, b, generator=gen(1)).loss)
