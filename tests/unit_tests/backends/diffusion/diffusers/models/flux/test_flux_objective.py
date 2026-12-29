###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``flux_mlperf`` objective without the native model: inputs it needs, RNG use, eval timesteps, gradients (CPU, tiny).
Native-vs-hf loss parity is in ``parity/test_flux_loss_parity.py``."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers import models  # noqa: E402
from primus.backends.diffusion.diffusers.models.flux.model import (  # noqa: E402
    PrimusFluxTransformer,
)
from primus.backends.diffusion.diffusers.models.flux.objective import (  # noqa: E402
    FluxMLPerfObjective,
)
from primus.backends.diffusion.diffusers.objectives.factory import (  # noqa: E402
    build_objective,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)

B, C, H = 4, 4, 8


def batch(seed=0, timestep=True):
    g = torch.Generator().manual_seed(seed)
    f = lambda *s: torch.randn(*s, generator=g).to(torch.bfloat16)  # noqa: E731
    out = {
        "latents": torch.zeros(
            B, 16, 16, dtype=torch.bfloat16
        ),  # the posterior mean, packed: must be ignored
        "mean": f(B, C, H, H),
        "logvar": f(B, C, H, H) * 0.5,
        "conditioning": {"encoder_hidden_states": f(B, 6, 32), "pooled_projections": f(B, 16)},
    }
    if timestep:
        out["timestep"] = torch.tensor([0, 1, 4, 7])
    return out


def model():
    torch.manual_seed(0)
    m = PrimusFluxTransformer(**tm.FLUX_CONFIG)
    with torch.no_grad():
        for p in m.parameters():
            p.mul_(5.0)  # non-trivial output
    return m


def test_registered_and_built_by_name():
    models.load_all()
    obj = build_objective("flux_mlperf", engine=None, sampler=None, weighting="none")
    assert isinstance(obj, FluxMLPerfObjective) and obj.dtype == torch.bfloat16


@pytest.mark.parametrize(
    "key, value",
    [
        ("profile", "generic"),
        ("timestep_draw", "per_sample"),
        ("timestep_scheme", "uniform"),
        ("shift", 3.0),
        ("logit_mean", 0.0),
        ("logit_std", 1.0),
        ("weighting", "bsmntw"),
    ],
)
def test_timestep_options_are_refused_not_ignored(fresh_options, key, value):
    """The objective draws t ~ U(0, 1) whatever these say: with or without MLPerf mode, setting one is an error."""
    models.load_all()
    fresh_options.load({"primus_diffusion_objective": {"name": "flux_mlperf", key: value}})
    with pytest.raises(ValueError, match=key):
        build_objective("flux_mlperf", engine=None, sampler=None, weighting="none")
    fresh_options.load({"primus_diffusion_objective": {"name": "flux_mlperf"}})
    assert isinstance(build_objective("flux_mlperf", engine=None, sampler=None), FluxMLPerfObjective)


def test_needs_mean_and_logvar_and_ignores_latents():
    m, obj = model().eval(), FluxMLPerfObjective(torch.float32)
    b = batch()
    for key in ("mean", "logvar"):
        with pytest.raises(ValueError, match=f"missing .*{key}"):
            obj.compute_loss(m, {k: v for k, v in b.items() if k != key})
    # `latents` (the posterior mean) is never read: changing it changes nothing
    a = obj.compute_loss(m, b, generator=torch.Generator().manual_seed(1)).loss
    c = obj.compute_loss(
        m, {**b, "latents": torch.randn(B, 16, 16)}, generator=torch.Generator().manual_seed(1)
    ).loss
    assert torch.equal(a, c)


def test_the_loss_is_a_posterior_sample_not_the_mean():
    m, obj = model().eval(), FluxMLPerfObjective(torch.float32)
    b = batch()
    sample = obj.sample_labels(b["mean"], b["logvar"], torch.Generator().manual_seed(0))
    mean_only = (b["mean"].float() - 0.1159) * 0.3611
    assert not torch.equal(sample, mean_only) and (sample - mean_only).abs().mean() > 1e-3


def test_eval_timesteps_are_id_over_eight_and_validated():
    obj, like = FluxMLPerfObjective(), torch.zeros(B, 1, 1, 1, dtype=torch.bfloat16)
    ids = torch.arange(8)
    t = obj.timesteps({"timestep": ids}, torch.zeros(8, 1), False)
    assert t.dtype == torch.bfloat16 and t.tolist() == [i / 8 for i in range(8)]
    with pytest.raises(ValueError, match="requires per-sample integer `timestep`"):
        obj.timesteps({}, like, False)
    for bad in (torch.tensor([0, 1, 2, 8]), torch.tensor([-1, 0, 1, 2]), torch.tensor([0, 1, 2])):
        with pytest.raises(ValueError, match=r"one integer value in \[0, 7\] per sample"):
            obj.timesteps({"timestep": bad}, like, False)


def test_eval_timesteps_on_the_device_are_not_read_back():
    """``infer_batch`` has moved the batch to the device when the objective runs, and the data source has checked the range
    on the host: a value check on the device would be a blocking read on every evaluation batch. A meta tensor cannot be
    read, so a read raises here; the number of timesteps is still checked (it is the shape)."""
    obj = FluxMLPerfObjective()
    like = torch.empty(B, 1, 1, 1, dtype=torch.bfloat16, device="meta")
    t = obj.timesteps({"timestep": torch.empty(B, dtype=torch.int64, device="meta")}, like, False)
    assert t.shape == (B,) and t.device.type == "meta" and t.dtype == torch.bfloat16
    with pytest.raises(ValueError, match=r"one integer value in \[0, 7\] per sample"):
        obj.timesteps({"timestep": torch.empty(B - 1, dtype=torch.int64, device="meta")}, like, False)


def test_training_ignores_the_batch_timestep_and_eval_does_not_draw_t():
    obj, like = FluxMLPerfObjective(), torch.zeros(B, 1, dtype=torch.bfloat16)
    g1, g2 = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
    a = obj.timesteps({"timestep": torch.zeros(B, dtype=torch.long)}, like, True, g1)
    b = obj.timesteps({}, like, True, g2)
    assert torch.equal(a, b) and ((a >= 0) & (a <= 1)).all()
    g = torch.Generator().manual_seed(3)
    state = g.get_state()
    obj.timesteps({"timestep": torch.arange(B)}, like, False, g)
    assert torch.equal(g.get_state(), state)  # an evaluation timestep consumes no random numbers


def test_generator_path_leaves_the_global_rngs_alone_and_none_uses_them():
    m, obj = model().eval(), FluxMLPerfObjective(torch.float32)
    b = batch()
    torch.manual_seed(9)
    state = torch.random.get_rng_state().clone()
    obj.compute_loss(m, b, generator=torch.Generator().manual_seed(1))
    assert torch.equal(torch.random.get_rng_state(), state)
    obj.compute_loss(m, b)  # generator=None: native's global RNG
    assert not torch.equal(torch.random.get_rng_state(), state)


def test_same_generator_state_same_loss_and_consumption_order():
    m, obj = model().train(), FluxMLPerfObjective(torch.float32)
    b = batch()
    g = torch.Generator().manual_seed(2)
    first = obj.compute_loss(m, b, generator=g).loss
    after_one = g.get_state()
    second = obj.compute_loss(m, b, generator=g).loss
    assert not torch.equal(first, second)  # fresh noise each call
    again = torch.Generator().manual_seed(2)
    assert torch.equal(obj.compute_loss(m, b, generator=again).loss, first)
    assert torch.equal(again.get_state(), after_one)


def test_backward_reaches_every_parameter():
    m, obj = model().train(), FluxMLPerfObjective(torch.float32)
    obj.compute_loss(m, batch(), generator=torch.Generator().manual_seed(0)).loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
