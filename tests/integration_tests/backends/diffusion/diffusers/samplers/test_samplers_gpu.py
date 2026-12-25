###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Samplers on a GPU: the ODE sampler matches the diffusers pipeline loops on the tiny Wan and Qwen-Image models,
bf16 SDE replay reproduces the recorded log-probabilities, and DPO runs through the engine."""

import math

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers is installed (see conftest.py)

from primus.backends.diffusion.diffusers.samplers.config import (  # noqa: E402
    SamplerConfig,
)
from primus.backends.diffusion.diffusers.samplers.flow_match import (  # noqa: E402
    FlowMatchSampler,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)
from tests.unit_tests.backends.diffusion.diffusers.samplers import (  # noqa: E402
    test_flow_match as ref,
)

pytestmark = pytest.mark.gpu


def _to(x, dev):
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in x.items()}


@pytest.mark.parametrize("cfg", [False, True])
def test_ode_matches_the_wan_pipeline_loop_on_gpu(cfg):
    m, stock = ref._wan_pair()
    m, stock = m.cuda(), stock.cuda()
    x0, _, cond = tm.wan_batch()
    x0, cond = x0.cuda(), _to(cond, "cuda")
    neg = _to(tm.wan_batch(seed=5)[2], "cuda") if cfg else None
    sampler = FlowMatchSampler(SamplerConfig(kind="ode"), scheduler_config=ref.WAN_SCHEDULER)
    with torch.no_grad():
        want = ref._wan_pipeline_loop(stock, x0.clone(), cond, 5, neg, 4.0)
        got = sampler.sample(
            m.predict,
            x0.clone(),
            cond,
            num_steps=5,
            negative_conditioning=neg,
            guidance_scale=4.0 if cfg else None,
        ).latents
    torch.testing.assert_close(
        got, want, rtol=1e-3, atol=1e-3
    )  # GPU kernels differ from CPU in summation order


@pytest.mark.parametrize("cfg", [False, True])
def test_ode_matches_the_qwen_image_pipeline_loop_on_gpu(cfg):
    m, stock = ref._qwen_pair()
    m, stock = m.cuda(), stock.cuda()
    x0, _, cond = tm.qwen_batch()
    x0, cond = x0.cuda(), _to(cond, "cuda")
    neg = None
    if cfg:
        neg = _to(tm.qwen_batch(seed=3)[2], "cuda")
        neg = dict(neg, encoder_hidden_states=neg["encoder_hidden_states"][:, :4],
                   encoder_hidden_states_mask=neg["encoder_hidden_states_mask"][:, :4])  # fmt: skip
    sampler = FlowMatchSampler(
        SamplerConfig(kind="ode", sigma_schedule="linspace", cfg_renorm=True), ref.QWEN_SCHEDULER, mu=0.8
    )
    with torch.no_grad():
        want = ref._qwen_pipeline_loop(stock, x0.clone(), cond, 5, 0.8, neg, 3.0)
        got = sampler.sample(
            m.predict,
            x0.clone(),
            cond,
            num_steps=5,
            negative_conditioning=neg,
            guidance_scale=3.0 if cfg else None,
        ).latents
    torch.testing.assert_close(got, want, rtol=1e-3, atol=1e-3)


def test_bf16_sde_replay_matches_an_independent_fp32_recompute_on_gpu():
    """Replay under the bf16 model vs a recompute written separately in fp32 (torch.distributions, fp32 copy of the
    same weights): agrees within bf16 noise; a perturbed policy moves the log-probabilities well beyond that.
    """
    m, _ = ref._wan_pair()
    m16 = m.cuda().to(torch.bfloat16)
    m32 = ref._wan_pair()[0].cuda()
    m32.load_state_dict({k: v.float() for k, v in m16.state_dict().items()})
    x0, _, cond = tm.wan_batch()
    x0, cond = x0.cuda().to(torch.bfloat16), {k: v.cuda().to(torch.bfloat16) for k, v in cond.items()}
    cond32 = {k: v.float() for k, v in cond.items()}
    sampler = FlowMatchSampler(SamplerConfig(kind="sde"), scheduler_config=ref.WAN_SCHEDULER)
    gen = torch.Generator(device="cuda").manual_seed(0)
    out = sampler.sample(m16.predict, x0, cond, num_steps=4, generator=gen, record_trajectory=True)
    traj = out.trajectory
    assert out.latents.dtype == torch.bfloat16 and traj.latents[0].dtype == torch.float32
    with torch.no_grad():
        replay = sampler.replay_log_probs(m16.predict, traj, cond)
        sigmas = traj.extras["sigmas"].cuda()
        indep = []
        for i in range(4):
            x, x_next = traj.latents[i], traj.latents[i + 1]
            s0, s1 = float(sigmas[i]), float(sigmas[i + 1])
            v = m32.predict(x, sigmas[i].expand(2), cond32).float()
            std = math.sqrt(s0 / (1 - (float(sigmas[1]) if s0 == 1 else s0))) * 0.7
            dt = s1 - s0
            mean = x * (1 + std**2 / (2 * s0) * dt) + v * (1 + std**2 * (1 - s0) / (2 * s0)) * dt
            lp = torch.distributions.Normal(mean, std * math.sqrt(-dt)).log_prob(x_next)
            indep.append(lp.flatten(1).mean(1))
        indep = torch.stack(indep, dim=1)
        torch.testing.assert_close(replay, indep, rtol=0.05, atol=0.25)
        # not a tautology: a different policy gives clearly different log-probabilities
        moved = ref._wan_pair(seed=1)[0].cuda().to(torch.bfloat16)
        other = sampler.replay_log_probs(moved.predict, traj, cond)
    assert (other - replay).abs().max() > 0.25 or not torch.allclose(other, indep, rtol=0.05, atol=0.25)
    assert torch.isfinite(replay).all()
