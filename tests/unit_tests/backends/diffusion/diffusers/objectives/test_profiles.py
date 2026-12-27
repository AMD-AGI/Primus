###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Objective profiles (``primus_diffusion_objective.profile``): the Wan reference recipe against the native
functions (read-only imports; the pinned values below were produced by them), the default unchanged, validation."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.objectives.flow_matching import (  # noqa: E402
    FlowMatchingObjective,
)
from primus.backends.diffusion.diffusers.objectives.profiles import (  # noqa: E402
    GridSampler,
    resolve_profile,
    wan_reference_grid,
)
from primus.backends.diffusion.diffusers.objectives.timesteps import (  # noqa: E402
    TimestepSampler,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)

# Pinned from the native functions (schedulers/flow_match.py, utils/sampling.py) on CPU, fixed seeds.
PIN_T2V_IDX_SEED0 = [44, 239, 933, 760]  # torch.manual_seed(0); torch.randint(0, 1000, (4,))
PIN_T2V_SIGMAS = [1.0, 0.9997997879981995, 0.8333333134651184, 0.004980080295354128]  # grid[[0, 1, 500, 999]]
PIN_T2V_WEIGHTS = [0.0, 0.0012814514338970184, 1.0248620510101318, 0.031879015266895294]


def _native_scheduler():
    try:
        from primus.backends.diffusion.schedulers.flow_match import (
            FlowMatchScheduler as sched_cls,
        )
    except Exception as exc:  # native backend not importable here
        pytest.skip(f"native backend unavailable: {exc}")
    s = sched_cls(shift=5, sigma_min=0.0, extra_one_step=True)  # as trainers/base.py builds it
    s.set_timesteps(1000, training=True)
    return s


# ------------------------------------------------------------------------------------------- pinned (no native)
def test_pinned_grids_and_samplers():
    g = wan_reference_grid()
    assert g.sigmas[[0, 1, 500, 999]].tolist() == PIN_T2V_SIGMAS
    assert g.weights[[0, 1, 500, 999]].tolist() == PIN_T2V_WEIGHTS
    assert float(g.weights.mean()) == pytest.approx(1.0, abs=1e-6)
    sig = GridSampler(g, 5.0).sample(4, torch.Generator().manual_seed(0))
    assert sig.tolist() == g.sigmas[PIN_T2V_IDX_SEED0].tolist()


# ------------------------------------------------------------------------------------------- vs native
def test_t2v_grid_and_weights_equal_native_scheduler():
    s, g = _native_scheduler(), wan_reference_grid()
    assert torch.equal(s.sigmas, g.sigmas)
    assert torch.equal(s.timesteps, g.timesteps)
    assert torch.equal(s.linear_timesteps_weights, g.weights)


@pytest.mark.parametrize("seed", [0, 1, 7, 123])
def test_samplers_equal_native_for_fixed_seeds(seed):
    s = _native_scheduler()
    torch.manual_seed(seed)
    idx = torch.randint(0, 1000, (4,))  # native _select_timestep draws randint(0, N); one per batch there
    got = GridSampler(wan_reference_grid(), 5.0).sample(4, torch.Generator().manual_seed(seed))
    assert torch.equal(got, s.sigmas[idx])


def _batch(b=1, dtype=torch.float16, seed=0):
    x0, _, cond = tm.wan_batch(batch_size=b, seed=seed)
    return {"latents": x0.to(dtype), "conditioning": cond}


class _Zero:
    """predict returns zeros, so the loss is mean(target^2) (times the weight)."""

    def predict(self, latents, timestep, conditioning, guidance=None):
        return torch.zeros_like(latents)


@pytest.mark.parametrize("seed", [0, 1, 3, 7, 123])
def test_wan_reference_noise_loss_weight_equal_native_formulas(seed):
    s = _native_scheduler()
    batch = _batch(1)
    x0 = batch["latents"].float()  # native casts the latents to the fp32 DiT dtype
    torch.manual_seed(seed)  # native draws timestep, then noise, from the global CPU generator
    idx = torch.randint(0, 1000, (1,))
    t = s.timesteps[idx].float()
    noise = torch.randn(x0.shape, dtype=torch.float32)
    want_xt, want_target = s.add_noise(x0, noise, timestep=t), s.training_target(x0, noise, t)
    want_loss = torch.nn.functional.mse_loss(torch.zeros_like(x0), want_target) * s.training_weight(t)

    p = resolve_profile("wan_reference")
    obj = FlowMatchingObjective(
        p.sampler,
        weighting=p.weighting,
        noise_dtype=p.noise_dtype,
        sigma_first=p.sigma_first,
        weight_grid=p.weight_grid,
    )
    gen = torch.Generator().manual_seed(seed)
    xt, sigma, target = obj.noise_batch(batch, gen)
    assert xt.dtype == target.dtype == torch.float32
    assert torch.equal(xt, want_xt) and torch.equal(target, want_target)
    assert torch.equal(sigma * 1000, t)  # the timestep native feeds the DiT
    loss = obj.compute_loss(_Zero(), batch, generator=torch.Generator().manual_seed(seed)).loss
    torch.testing.assert_close(loss, want_loss, rtol=1e-6, atol=0)


# ------------------------------------------------------------------------------------------- timestep scale
@pytest.mark.parametrize("scale, factor", [(None, 1000.0), (1.0, 1.0), (1000.0, 1000.0)])
def test_wan_model_feeds_sigma_times_scale(scale, factor):
    model = tm.tiny_wan()
    if scale is not None:
        model.timestep_scale = scale
    seen = {}

    def fake_forward(**kw):
        seen["t"] = kw["timestep"]
        return (kw["hidden_states"],)

    model.forward = fake_forward
    sigma = torch.tensor([0.25, 0.5])
    x0, _, cond = tm.wan_batch(batch_size=2)
    model.predict(x0, sigma, cond)
    assert torch.equal(seen["t"], sigma * factor)


# ------------------------------------------------------------------------------------------- default unchanged
# noise_batch of the earlier generic objective (before the profile split): logit_normal shift 3, tm.wan_batch(2, seed=0) cast to the
# dtype, Generator().manual_seed(2): sigma and the double sums of xt and target.
EARLIER_GENERIC_SIGMA = [0.45422494411468506, 0.7299953699111938]
EARLIER_GENERIC_SUMS = {
    torch.float16: (13.025847911834717, 7.0792236328125),
    torch.float32: (13.027788203209639, 7.070029117166996),
}


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_generic_profile_is_the_pre_profile_behaviour(dtype):
    p = resolve_profile("generic", scheme="logit_normal", shift=3.0)
    assert (p.weighting, p.noise_dtype, p.timestep_scale, p.sigma_first, p.weight_grid) == (
        "none",
        "latent",
        None,
        False,
        None,
    )
    assert resolve_profile().sampler == TimestepSampler(scheme="logit_normal", shift=1.0)
    obj = FlowMatchingObjective(p.sampler, weighting=p.weighting, noise_dtype=p.noise_dtype)
    xt, sigma, target = obj.noise_batch(_batch(2, dtype), torch.Generator().manual_seed(2))
    assert sigma.tolist() == EARLIER_GENERIC_SIGMA
    assert xt.dtype == target.dtype == dtype  # latent dtype, as before
    assert (xt.double().sum().item(), target.double().sum().item()) == EARLIER_GENERIC_SUMS[dtype]


# ------------------------------------------------------------------------------------------- per-batch draw
def test_wan_reference_draws_one_timestep_per_batch_like_native():
    s = _native_scheduler()
    p = resolve_profile("wan_reference")
    assert p.sampler.per_batch
    torch.manual_seed(4)
    idx = torch.randint(0, 1000, (1,))  # native: one index for the whole micro-batch
    sig = p.sampler.sample(3, torch.Generator().manual_seed(4))
    assert torch.equal(sig, s.sigmas[idx].expand(3))
    assert p.sampler.last_index.tolist() == idx.expand(3).tolist()
    # one weight for the batch, as native's training_weight(timestep)
    batch = _batch(3)
    obj = FlowMatchingObjective(
        p.sampler, weighting="bsmntw", noise_dtype="float32", sigma_first=True, weight_grid=p.weight_grid
    )
    loss = obj.compute_loss(_Zero(), batch, generator=torch.Generator().manual_seed(4)).loss
    t = s.timesteps[idx].float()
    _, _, target = obj.noise_batch(batch, torch.Generator().manual_seed(4))
    want = torch.nn.functional.mse_loss(torch.zeros_like(target), target) * s.training_weight(t)
    torch.testing.assert_close(loss, want, rtol=1e-5, atol=0)


def test_per_sample_draw_stays_available_and_differs_for_a_batch():
    p = resolve_profile("wan_reference", timestep_draw="per_sample")
    sig = p.sampler.sample(8, torch.Generator().manual_seed(0))
    assert not p.sampler.per_batch and len(set(sig.tolist())) > 1


# ------------------------------------------------------------------------------------------- validation
@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"profile": "nativ"}, "is unknown; choose from"),
        ({"profile": "native_t2v"}, "did you mean 'wan_reference'"),
        ({"profile": "hf_default"}, "did you mean 'generic'"),
        ({"profile": "wan_reference", "weighting": "none"}, "fixes weighting"),
        (
            {"profile": "wan_reference", "scheme": "uniform", "logit_std": 2.0},
            "fixes timestep_scheme, logit_std",
        ),
        ({"profile": "native_amdb"}, "native_amdb was removed"),
        ({"profile": "wan_reference", "shift": -1.0}, "shift must be positive"),
        (
            {"profile": "generic", "weighting": "bsmntw"},
            "needs the native T2V grid; use profile: wan_reference",
        ),
    ],
)
def test_resolve_profile_rejects(kwargs, match):
    with pytest.raises(ValueError, match=match):
        resolve_profile(**kwargs)


def test_native_profiles_defaults_and_shift_override():
    assert resolve_profile("wan_reference").sampler.shift == 5.0
    p = resolve_profile("wan_reference", shift=3.0)
    assert torch.equal(p.weight_grid.sigmas, wan_reference_grid(shift=3.0).sigmas)
    assert (p.weighting, p.noise_dtype, p.timestep_scale) == ("bsmntw", "float32", 1000.0)


def test_objective_rejects_bsmntw_without_grid_and_bad_dtype():
    with pytest.raises(ValueError, match="needs a weight_grid"):
        FlowMatchingObjective(weighting="bsmntw")
    with pytest.raises(ValueError, match="unknown noise_dtype"):
        FlowMatchingObjective(noise_dtype="bf16")
