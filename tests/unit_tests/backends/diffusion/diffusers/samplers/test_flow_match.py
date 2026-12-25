###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from diffusers import FlowMatchEulerDiscreteScheduler  # noqa: E402

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.protocols import Sampler  # noqa: E402
from primus.backends.diffusion.diffusers.samplers.config import (  # noqa: E402
    SamplerConfig,
)
from primus.backends.diffusion.diffusers.samplers.flow_match import (  # noqa: E402
    FlowMatchSampler,
    make_sigmas,
    sde_step,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)

# Wan: an Euler substitute with the released flow_shift (Wan 2.1 ships UniPC, whose step spacing differs; the
# sampler is not claimed to match that configuration). Qwen-Image: the released FlowMatchEuler config.
WAN_SCHEDULER = dict(num_train_timesteps=1000, shift=5.0)
QWEN_SCHEDULER = dict(
    num_train_timesteps=1000, base_image_seq_len=256, max_image_seq_len=8192, base_shift=0.5, max_shift=0.9,
    shift=1.0, shift_terminal=0.02, time_shift_type="exponential", use_dynamic_shifting=True,
)  # fmt: skip


# ----------------------------------------------------------------------------- schedule
@pytest.mark.parametrize("shift", [1.0, 3.0, 5.0])
@pytest.mark.parametrize("steps", [4, 10])
def test_sigmas_equal_the_pipeline_scheduler(shift, steps):
    sch = FlowMatchEulerDiscreteScheduler(shift=shift)
    sch.set_timesteps(steps, device="cpu")
    got = make_sigmas(steps, SamplerConfig(shift=shift))
    assert got.shape == (steps + 1,) and got[-1] == 0 and got[0] == pytest.approx(1.0)
    torch.testing.assert_close(got, sch.sigmas.float())
    assert (got[1:] < got[:-1]).all()


def test_linspace_schedule_with_dynamic_shifting_equals_the_qwen_pipeline_call():
    steps, mu = 6, 0.8
    sch = FlowMatchEulerDiscreteScheduler.from_config(QWEN_SCHEDULER)
    sch.set_timesteps(steps, device="cpu", sigmas=np.linspace(1.0, 1 / steps, steps), mu=mu)
    got = make_sigmas(steps, SamplerConfig(sigma_schedule="linspace"), QWEN_SCHEDULER, mu=mu)
    torch.testing.assert_close(got, sch.sigmas.float())


# ----------------------------------------------------------------------------- ODE vs the diffusers loop
def _wan_pair(seed=0):
    from diffusers import WanTransformer3DModel

    m = tm.tiny_wan(seed).eval()
    stock = WanTransformer3DModel(**tm.WAN_CONFIG).eval()
    stock.load_state_dict(m.state_dict())
    return m, stock


def _wan_pipeline_loop(stock, x, cond, steps, neg=None, scale=None):
    """The WanPipeline denoising loop (flow-matching Euler variant), calling the stock transformer."""
    sch = FlowMatchEulerDiscreteScheduler.from_config(WAN_SCHEDULER)
    sch.set_timesteps(steps, device="cpu")
    for t in sch.timesteps:
        tt = t.expand(x.shape[0]).to(x.device)
        v = stock(
            hidden_states=x,
            timestep=tt,
            encoder_hidden_states=cond["encoder_hidden_states"],
            return_dict=False,
        )[0]
        if neg is not None:
            u = stock(
                hidden_states=x,
                timestep=tt,
                encoder_hidden_states=neg["encoder_hidden_states"],
                return_dict=False,
            )[0]
            v = u + scale * (v - u)
        x = sch.step(v, t, x, return_dict=False)[0]
    return x


@pytest.mark.parametrize("cfg", [False, True])
def test_ode_matches_the_wan_pipeline_loop_with_euler(cfg):
    m, stock = _wan_pair()
    x0, _, cond = tm.wan_batch()
    neg = tm.wan_batch(seed=5)[2] if cfg else None
    sampler = FlowMatchSampler(SamplerConfig(kind="ode"), scheduler_config=WAN_SCHEDULER)
    with torch.no_grad():
        want = _wan_pipeline_loop(stock, x0.clone(), cond, 5, neg, 4.0)
        got = sampler.sample(
            m.predict,
            x0.clone(),
            cond,
            num_steps=5,
            negative_conditioning=neg,
            guidance_scale=4.0 if cfg else None,
        ).latents
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def _qwen_pipeline_loop(stock, x, cond, steps, mu, neg=None, scale=None):
    """QwenImagePipeline: linspace sigmas + dynamic shift, timestep/1000 into the transformer, two forward
    passes for true CFG combined with a norm rescale to the conditional prediction."""
    sch = FlowMatchEulerDiscreteScheduler.from_config(QWEN_SCHEDULER)
    sch.set_timesteps(steps, device="cpu", sigmas=np.linspace(1.0, 1 / steps, steps), mu=mu)

    def call(c, xx, tt):
        return stock(
            hidden_states=xx, timestep=tt / 1000, encoder_hidden_states=c["encoder_hidden_states"],
            encoder_hidden_states_mask=c["encoder_hidden_states_mask"], img_shapes=c["img_shapes"], return_dict=False,
        )[0]  # fmt: skip

    for t in sch.timesteps:
        tt = t.expand(x.shape[0]).to(x.device, x.dtype)
        v = call(cond, x, tt)
        if neg is not None:
            u = call(neg, x, tt)
            comb = u + scale * (v - u)
            v = comb * (torch.norm(v, dim=-1, keepdim=True) / torch.norm(comb, dim=-1, keepdim=True))
        x = sch.step(v, t, x, return_dict=False)[0]
    return x


def _qwen_pair(seed=0):
    from diffusers import QwenImageTransformer2DModel

    m = tm.tiny_qwen_image(seed).eval()
    stock = QwenImageTransformer2DModel(**tm.QWEN_CONFIG).eval()
    stock.load_state_dict(m.state_dict())
    return m, stock


@pytest.mark.parametrize("cfg", [False, True])
def test_ode_matches_the_qwen_image_pipeline_loop(cfg):
    m, stock = _qwen_pair()
    x0, _, cond = tm.qwen_batch()
    neg = None
    if cfg:  # a shorter negative prompt: the one-batch CFG pads it and masks the padding
        _, _, neg = tm.qwen_batch(seed=3)
        neg = dict(neg, encoder_hidden_states=neg["encoder_hidden_states"][:, :4],
                   encoder_hidden_states_mask=neg["encoder_hidden_states_mask"][:, :4])  # fmt: skip
    sampler = FlowMatchSampler(
        SamplerConfig(kind="ode", sigma_schedule="linspace", cfg_renorm=True), QWEN_SCHEDULER, mu=0.8
    )
    with torch.no_grad():
        want = _qwen_pipeline_loop(stock, x0.clone(), cond, 5, 0.8, neg, 3.0)
        got = sampler.sample(
            m.predict,
            x0.clone(),
            cond,
            num_steps=5,
            negative_conditioning=neg,
            guidance_scale=3.0 if cfg else None,
        ).latents
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)


def test_guidance_scale_one_or_none_is_no_cfg_and_missing_negative_raises():
    m, _ = _wan_pair()
    x0, _, cond = tm.wan_batch()
    s = FlowMatchSampler(SamplerConfig())
    with torch.no_grad():
        a = s.sample(m.predict, x0, cond, num_steps=3).latents
        b = s.sample(m.predict, x0, cond, num_steps=3, guidance_scale=1.0).latents
        assert torch.equal(a, b)
        with pytest.raises(ValueError, match="negative_conditioning"):
            s.sample(m.predict, x0, cond, num_steps=3, guidance_scale=2.0)


def test_cfg_runs_both_branches_in_one_forward():
    m, _ = _wan_pair()
    x0, _, cond = tm.wan_batch()
    calls = []

    def spy(x, t, c, g=None):
        calls.append(x.shape[0])
        return m.predict(x, t, c, g)

    with torch.no_grad():
        FlowMatchSampler(SamplerConfig()).sample(
            spy, x0, cond, num_steps=3, negative_conditioning=tm.wan_batch(seed=9)[2], guidance_scale=2.0
        )
    assert calls == [4, 4, 4]  # 2 samples x (cond + negative), once per step


# ----------------------------------------------------------------------------- SDE
def _reference_sde_step(x, v, sigma, sigma_prev, sigma_max, noise_level, noise):
    """Flow-GRPO's step written out with torch.distributions as the independent log-prob computation."""
    std = math.sqrt(sigma / (1 - (sigma_max if sigma == 1 else sigma))) * noise_level
    dt = sigma_prev - sigma
    mean = x * (1 + std**2 / (2 * sigma) * dt) + v * (1 + std**2 * (1 - sigma) / (2 * sigma)) * dt
    scale = std * math.sqrt(-dt)
    prev = mean + scale * noise
    lp = torch.distributions.Normal(mean, scale).log_prob(prev)
    return prev, mean, lp.flatten(1).mean(1)


@pytest.mark.parametrize("sigma,sigma_prev", [(1.0, 0.8), (0.8, 0.5), (0.3, 0.0)])
def test_sde_step_matches_an_independent_reference(sigma, sigma_prev):
    g = torch.Generator().manual_seed(0)
    x, v, eps = (torch.randn(3, 4, 5, generator=g) for _ in range(3))
    t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    res = sde_step(x, v, t(sigma), t(sigma_prev), t(0.9), noise_level=0.7, noise=eps)
    prev, mean, lp = _reference_sde_step(x, v, sigma, sigma_prev, 0.9, 0.7, eps)
    torch.testing.assert_close(res.prev_sample_mean, mean, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(res.prev_sample, prev, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(res.log_prob, lp, rtol=1e-4, atol=1e-5)


def test_sde_step_is_a_proper_gaussian_density():
    """The log-probability integrates correctly: with the normalizer it is the Normal density, without it only the
    quadratic term; 'sum' is mean times the number of elements."""
    x, v = torch.randn(2, 6), torch.randn(2, 6)
    t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    prev = torch.randn(2, 6)
    args = (x, v, t(0.6), t(0.4), t(0.9))
    full = sde_step(*args, prev_sample=prev)
    no_norm = sde_step(*args, prev_sample=prev, normalizer=False)
    summed = sde_step(*args, prev_sample=prev, reduction="sum")
    scale = full.std_dev * math.sqrt(0.2)
    normal = torch.distributions.Normal(full.prev_sample_mean, scale).log_prob(prev)
    torch.testing.assert_close(full.log_prob, normal.mean(1), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(summed.log_prob, normal.sum(1), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(
        no_norm.log_prob, (-((prev - full.prev_sample_mean) ** 2) / (2 * scale**2)).mean(1)
    )


def test_sde_requires_noise_or_prev_sample():
    x = torch.randn(1, 2)
    t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    with pytest.raises(ValueError, match="noise"):
        sde_step(x, x, t(0.5), t(0.4), t(0.9))


def test_cps_step_mean_and_logprob():
    x, v, eps = torch.randn(2, 4), torch.randn(2, 4), torch.randn(2, 4)
    t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    res = sde_step(x, v, t(0.6), t(0.4), t(0.9), noise_level=0.5, sde_type="cps", noise=eps)
    std = 0.4 * math.sin(0.5 * math.pi / 2)
    mean = (x - 0.6 * v) * 0.6 + (x + v * 0.4) * math.sqrt(0.4**2 - std**2)
    torch.testing.assert_close(res.prev_sample_mean, mean, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(res.prev_sample, mean + std * eps, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(res.log_prob, (-((std * eps) ** 2)).mean(1), rtol=1e-4, atol=1e-6)


def test_sampler_sde_trajectory_records_and_replay_reproduces_log_probs():
    m, _ = _wan_pair()
    x0, _, cond = tm.wan_batch()
    sampler = FlowMatchSampler(SamplerConfig(kind="sde", noise_level=0.7), scheduler_config=WAN_SCHEDULER)
    assert isinstance(sampler, Sampler)
    gen = torch.Generator().manual_seed(1)
    with torch.no_grad():
        out = sampler.sample(m.predict, x0.clone(), cond, num_steps=4, generator=gen, record_trajectory=True)
        traj = out.trajectory
        assert len(traj.latents) == 5 and len(traj.timesteps) == 4 and len(traj.log_probs) == 4
        assert torch.equal(traj.latents[0], x0.float()) and torch.equal(traj.latents[-1], out.latents.float())
        assert traj.timesteps[0].shape == (2,) and float(traj.timesteps[0][0]) == pytest.approx(1.0)
        replay = sampler.replay_log_probs(m.predict, traj, cond)
    assert replay.shape == (2, 4)
    torch.testing.assert_close(replay, torch.stack(traj.log_probs, dim=1), rtol=1e-4, atol=1e-4)
    # same seed -> same trajectory; another seed -> another
    with torch.no_grad():
        again = sampler.sample(
            m.predict, x0.clone(), cond, num_steps=4, generator=torch.Generator().manual_seed(1)
        )
        other = sampler.sample(
            m.predict, x0.clone(), cond, num_steps=4, generator=torch.Generator().manual_seed(2)
        )
    assert torch.equal(again.latents, out.latents) and not torch.equal(other.latents, out.latents)


def test_replay_is_differentiable_and_moves_with_the_policy():
    m, _ = _wan_pair()
    x0, _, cond = tm.wan_batch()
    sampler = FlowMatchSampler(SamplerConfig(kind="sde"))
    with torch.no_grad():
        traj = sampler.sample(
            m.predict,
            x0,
            cond,
            num_steps=3,
            generator=torch.Generator().manual_seed(0),
            record_trajectory=True,
        ).trajectory
    lp = sampler.replay_log_probs(m.predict, traj, cond)
    lp.sum().backward()
    assert sum(float(p.grad.abs().sum()) for p in m.parameters() if p.grad is not None) > 0
    other = tm.tiny_wan(seed=1).eval()
    with torch.no_grad():
        moved = sampler.replay_log_probs(other.predict, traj, cond)
    assert not torch.allclose(moved, torch.stack(traj.log_probs, dim=1))


def test_replay_with_cfg_matches_sampling_with_cfg():
    m, _ = _wan_pair()
    x0, _, cond = tm.wan_batch()
    neg = tm.wan_batch(seed=4)[2]
    sampler = FlowMatchSampler(SamplerConfig(kind="sde", guidance_scale=3.0))
    with torch.no_grad():
        traj = sampler.sample(
            m.predict, x0, cond, num_steps=3, negative_conditioning=neg,
            generator=torch.Generator().manual_seed(0), record_trajectory=True,
        ).trajectory  # fmt: skip
        replay = sampler.replay_log_probs(m.predict, traj, cond, negative_conditioning=neg)
    torch.testing.assert_close(replay, torch.stack(traj.log_probs, dim=1), rtol=1e-4, atol=1e-4)


def test_ode_trajectory_has_no_log_probs_and_cannot_replay():
    m, _ = _wan_pair()
    x0, _, cond = tm.wan_batch()
    sampler = FlowMatchSampler(SamplerConfig(kind="ode"))
    with torch.no_grad():
        traj = sampler.sample(m.predict, x0, cond, num_steps=3, record_trajectory=True).trajectory
        assert traj.log_probs is None
        with pytest.raises(ValueError, match="SDE"):
            sampler.replay_log_probs(m.predict, traj, cond)


def test_qwen_packed_latents_sde_replay():
    m, _ = _qwen_pair()
    x0, _, cond = tm.qwen_batch()
    sampler = FlowMatchSampler(SamplerConfig(kind="sde", sigma_schedule="linspace"), QWEN_SCHEDULER, mu=0.8)
    with torch.no_grad():
        traj = sampler.sample(
            m.predict,
            x0,
            cond,
            num_steps=3,
            generator=torch.Generator().manual_seed(0),
            record_trajectory=True,
        ).trajectory
        replay = sampler.replay_log_probs(m.predict, traj, cond)
    torch.testing.assert_close(replay, torch.stack(traj.log_probs, dim=1), rtol=1e-4, atol=1e-4)


# ----------------------------------------------------------------------------- options
def test_options_load_validate_and_defaults(fresh_options):
    import primus.backends.diffusion.diffusers.samplers.config as sc

    assert sc.SamplerConfig.from_options() == sc.SamplerConfig()
    options.load(
        {
            "primus_diffusion_sampler": {
                "kind": "sde",
                "noise_level": 0.5,
                "cfg_renorm": True,
                "guidance_scale": 4,
            }
        }
    )
    options.validate()
    cfg = sc.SamplerConfig.from_options()
    assert cfg.kind == "sde" and cfg.noise_level == 0.5 and cfg.cfg_renorm and cfg.guidance_scale == 4.0
    options.load({"primus_diffusion_sampler": {"noise_levle": 0.5}})
    with pytest.raises(ValueError, match="noise_levle"):
        options.validate()


@pytest.mark.parametrize(
    "kw", [dict(kind="euler"), dict(sde_type="x"), dict(shift=0), dict(noise_level=-1), dict(logprob_reduction="max"),
           dict(sde_type="cps", noise_level=2.0), dict(sigma_schedule="cos")],
)  # fmt: skip
def test_config_rejects_bad_values(kw):
    with pytest.raises(ValueError):
        SamplerConfig(**kw)


def test_factory_builds_the_registered_sampler(fresh_options):
    from primus.backends.diffusion.diffusers import components
    from primus.backends.diffusion.diffusers.samplers.factory import build_sampler

    assert "samplers" in components.load_all()
    fresh_options.load({"primus_diffusion_sampler": {"kind": "sde"}})
    s = build_sampler("flow_match")
    assert isinstance(s, FlowMatchSampler) and s.config.kind == "sde"
    with pytest.raises(ValueError, match="unknown sampler"):
        build_sampler("nope")


# ----------------------------------------------------------------------------- engine
def test_engine_flowgrpo_step_with_the_real_sampler():
    """Rollout with the SDE sampler, ratio 1 at the old policy, a policy-gradient step moves the LoRA weights and
    the new policy's log-probabilities of the same trajectory change."""
    from primus.backends.diffusion.diffusers.engine import (
        DiffusersEngine,
        EngineConfig,
        LoraConfig,
    )

    sampler = FlowMatchSampler(SamplerConfig(kind="sde", noise_level=0.7), scheduler_config=WAN_SCHEDULER)
    eng = DiffusersEngine(tm.tiny_wan(), EngineConfig(lr=1e-2, lora=LoraConfig(rank=4)), sampler=sampler)
    eng.initialize()
    x0, _, cond = tm.wan_batch()
    with eng.eval_mode(), torch.no_grad():
        traj = sampler.sample(
            eng.module.predict, torch.randn_like(x0), cond, num_steps=3,
            generator=torch.Generator().manual_seed(0), record_trajectory=True,
        ).trajectory  # fmt: skip
        old = eng.compute_log_probs(traj, cond)
    torch.testing.assert_close(old, torch.stack(traj.log_probs, dim=1), rtol=1e-4, atol=1e-4)
    adv = torch.tensor([1.0, -1.0])

    def pg_loss(outputs, batch):
        lp = eng.compute_log_probs(batch["trajectory"], batch["conditioning"])
        ratio = torch.exp(lp - batch["old"])
        return -(ratio.mean(1) * adv).mean(), {}

    for _ in range(3):
        out = eng.train_batch({"trajectory": traj, "conditioning": cond, "old": old}, pg_loss)
    assert out["metrics"]["grad_norm"] > 0
    with torch.no_grad():
        new = eng.compute_log_probs(traj, cond)
    assert not torch.allclose(new, old)


# ----------------------------------------------------------------------------- review fixes
def test_non_euler_scheduler_configs_are_rejected():
    with pytest.raises(ValueError, match="UniPCMultistepScheduler"):
        make_sigmas(4, SamplerConfig(), {"_class_name": "UniPCMultistepScheduler", "flow_shift": 5.0})
    make_sigmas(4, SamplerConfig(), {"_class_name": "FlowMatchEulerDiscreteScheduler", "shift": 3.0})


def test_zero_noise_level_rejected_for_the_sde():
    with pytest.raises(ValueError, match="noise_level"):
        SamplerConfig(kind="sde", noise_level=0.0)
    SamplerConfig(kind="ode", noise_level=0.0)
    SamplerConfig(kind="sde", sde_type="cps", noise_level=0.0)
    t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    with pytest.raises(ValueError, match="noise_level"):
        sde_step(
            torch.zeros(1, 2),
            torch.zeros(1, 2),
            t(0.5),
            t(0.4),
            t(0.9),
            noise_level=0.0,
            noise=torch.zeros(1, 2),
        )


def test_trajectory_records_its_settings_and_replay_uses_them():
    m, _ = _wan_pair()
    x0, _, cond = tm.wan_batch()
    neg = tm.wan_batch(seed=4)[2]
    rec = FlowMatchSampler(
        SamplerConfig(kind="sde", logprob_reduction="sum", logprob_normalizer=False, guidance_scale=3.0)
    )
    traj = rec.sample(
        m.predict, x0, cond, num_steps=3, negative_conditioning=neg,
        generator=torch.Generator().manual_seed(0), record_trajectory=True,
    ).trajectory  # fmt: skip
    ex = traj.extras
    assert (
        ex["logprob_reduction"] == "sum" and ex["logprob_normalizer"] is False and ex["guidance_scale"] == 3.0
    )
    # a replay sampler with other defaults still scores the trajectory as it was recorded
    other = FlowMatchSampler(SamplerConfig(kind="sde"))
    with torch.no_grad():
        replay = other.replay_log_probs(m.predict, traj, cond, negative_conditioning=neg)
        with pytest.raises(ValueError, match="differs"):
            other.replay_log_probs(m.predict, traj, cond, negative_conditioning=neg, guidance_scale=5.0)
    torch.testing.assert_close(replay, torch.stack(traj.log_probs, dim=1), rtol=1e-4, atol=1e-4)


def test_sample_runs_without_grad_and_records_detached_states():
    m, _ = _wan_pair()
    x0, _, cond = tm.wan_batch()
    out = FlowMatchSampler(SamplerConfig(kind="sde")).sample(
        m.predict, x0.requires_grad_(True), cond, num_steps=2, record_trajectory=True
    )
    assert not out.latents.requires_grad
    assert all(not t.requires_grad for t in out.trajectory.latents + out.trajectory.log_probs)


def test_engine_sample_uses_the_engines_sampler():
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig

    eng = DiffusersEngine(tm.tiny_wan(), EngineConfig(), sampler=FlowMatchSampler(SamplerConfig(kind="sde")))
    eng.initialize()
    x0, _, cond = tm.wan_batch()
    out = eng.sample(torch.randn_like(x0), cond, num_steps=2, record_trajectory=True)
    assert out.trajectory.log_probs is not None and eng.module.training  # mode restored
    with pytest.raises(NotImplementedError):
        DiffusersEngine(tm.tiny_wan(), EngineConfig()).sample(x0, cond, num_steps=1)


# ----------------------------------------------------------------------------- VeRL-Omni oracle
@pytest.mark.parametrize("sde_type,noise_level", [("sde", 0.7), ("sde", 0.3), ("cps", 0.6)])
def test_sde_steps_match_the_verl_omni_scheduler(sde_type, noise_level):
    """Step by step against the vendored VeRL-Omni scheduler (Apache 2.0, test oracle only): mean, std, sample and
    log-probability on a real shifted schedule, with the same noise."""
    from tests.unit_tests.backends.diffusion.diffusers.samplers.verl_flow_match_sde_oracle import (
        FlowMatchSDEDiscreteScheduler,
    )

    steps = 6
    oracle = FlowMatchSDEDiscreteScheduler(shift=3.0)
    oracle.set_timesteps(steps, device="cpu")
    sigmas = make_sigmas(steps, SamplerConfig(shift=3.0))
    g = torch.Generator().manual_seed(0)
    for i in range(steps):
        x, v = torch.randn(2, 3, 5, generator=g), torch.randn(2, 3, 5, generator=g)
        oracle._step_index = i
        seed = 100 + i
        want = oracle.sample_previous_step(
            sample=x, model_output=v, generator=torch.Generator().manual_seed(seed),
            noise_level=noise_level, sde_type=sde_type,
        )  # fmt: skip
        eps = torch.randn(x.shape, generator=torch.Generator().manual_seed(seed))
        got = sde_step(
            x, v, sigmas[i], sigmas[i + 1], sigmas[1], noise_level=noise_level, sde_type=sde_type, noise=eps
        )
        torch.testing.assert_close(got.prev_sample, want[0], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(got.log_prob, want[1], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(got.prev_sample_mean, want[2], rtol=1e-6, atol=1e-6)


def test_qwen_adapter_none_masks_with_different_prompt_lengths_match_separate_calls():
    """The adapter turns all-ones masks into None; the one-batch CFG must still mask the padded negative prompt and
    equal two separate pipeline-style calls."""
    from primus.backends.diffusion.diffusers.models.qwen_image.conditioning import (
        QwenImageConditioningAdapter,
    )
    from primus.backends.diffusion.diffusers.models.qwen_image.model import (
        PrimusQwenImageTransformer,
    )

    torch.manual_seed(0)
    m = PrimusQwenImageTransformer(**tm.QWEN_CONFIG).eval()  # the model with real pack_latents
    adapter = QwenImageConditioningAdapter(
        pack_fn=m.pack_latents, text_dim=tm.QWEN_CONFIG["joint_attention_dim"]
    )
    g = torch.Generator().manual_seed(0)
    lat = torch.randn(2, 4, 1, 8, 8, generator=g)

    def cond_of(length):
        raw = {"latents": lat, "prompt_embeds": torch.randn(2, length, tm.QWEN_CONFIG["joint_attention_dim"], generator=g),
               "prompt_embeds_mask": torch.ones(2, length, dtype=torch.long)}  # fmt: skip
        return adapter.adapt(raw)[1]

    cond, neg = cond_of(6), cond_of(3)
    assert cond["encoder_hidden_states_mask"] is None and neg["encoder_hidden_states_mask"] is None
    x = m.pack_latents(lat)
    sampler = FlowMatchSampler(SamplerConfig(kind="ode", sigma_schedule="linspace"), QWEN_SCHEDULER, mu=0.8)
    scale = 3.0
    with torch.no_grad():
        got = sampler.sample(
            m.predict, x, cond, num_steps=2, negative_conditioning=neg, guidance_scale=scale
        ).latents
        sigma = sampler.sigmas(2)
        want = x.clone()
        for i in range(2):  # two separate, unpadded calls per step, as the pipeline does
            t = sigma[i].expand(2)
            v = m.predict(want, t, cond)
            u = m.predict(want, t, neg)
            want = want + (sigma[i + 1] - sigma[i]) * (u + scale * (v - u))
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
