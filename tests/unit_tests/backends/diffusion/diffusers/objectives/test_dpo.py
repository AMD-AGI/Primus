###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

import math

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.engine import (  # noqa: E402
    DiffusersEngine,
    EngineConfig,
    LoraConfig,
)
from primus.backends.diffusion.diffusers.objectives.dpo import (  # noqa: E402
    DPOObjective,
)
from primus.backends.diffusion.diffusers.objectives.timesteps import (  # noqa: E402
    TimestepSampler,
)
from primus.backends.diffusion.diffusers.protocols import Objective  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)


class FixedModel:
    """predict returns a fixed tensor per call (policy and reference are separate instances)."""

    def __init__(self, fn):
        self.fn = fn
        self.calls = 0

    def predict(self, x, t, cond, guidance=None):
        self.calls += 1
        return self.fn(x, t, cond)


def _pair_batch(bsz=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    x_w = torch.randn(bsz, 3, 4, generator=g)
    x_l = torch.randn(bsz, 3, 4, generator=g)
    return {"latents": x_w, "rejected_latents": x_l, "conditioning": {"c": torch.randn(bsz, 2, generator=g)}}


def _noise_and_sigma(batch, seed, sampler):
    gen = torch.Generator().manual_seed(seed)
    noise = torch.randn(batch["latents"].shape, generator=gen)
    sigma = sampler.sample(batch["latents"].shape[0], gen)
    return noise, sigma


def test_loss_on_known_values_equals_the_closed_form():
    """Policy and reference are exact functions of the batch, so the loss follows from the definition."""
    sampler = TimestepSampler(scheme="uniform")
    batch = _pair_batch()
    noise, sigma = _noise_and_sigma(batch, 7, sampler)  # the same draws compute_loss makes from this seed
    sb = sigma.view(-1, 1, 1)
    target_w, target_l = noise - batch["latents"], noise - batch["rejected_latents"]

    # policy predicts the chosen target exactly and is off by 1 on the rejected one; reference is off by 2 and 0
    def policy(x, t, c):
        return torch.cat([target_w, target_l + 1.0], dim=0)

    def ref(x, t, c):
        return torch.cat([target_w + 2.0, target_l], dim=0)

    beta = 0.5
    obj = DPOObjective(beta=beta, sampler=sampler, reference_model=FixedModel(ref))
    out = obj.compute_loss(FixedModel(policy), batch, generator=torch.Generator().manual_seed(7))
    # err_w=0, err_l=1, ref_w=4, ref_l=0  ->  (0-1) - (4-0) = -5  ->  z = -0.5*beta*(-5)
    z = -beta * (-1.0 - 4.0)
    assert out.loss.item() == pytest.approx(-math.log(1 / (1 + math.exp(-z))), rel=1e-5)
    assert out.metrics["implicit_acc"] == 1.0 and out.metrics["reward_margin"] == pytest.approx(z, rel=1e-5)
    assert out.metrics["model_diff"] == pytest.approx(-1.0, rel=1e-5) and out.metrics[
        "ref_diff"
    ] == pytest.approx(4.0, rel=1e-5)
    assert sb.shape == (2, 1, 1)


def test_policy_equal_to_reference_gives_log2_and_zero_margin():
    sampler = TimestepSampler(scheme="uniform")
    m = tm.tiny_wan().eval()
    x0, _, cond = tm.wan_batch()
    batch = {"latents": x0, "rejected_latents": torch.randn_like(x0), "conditioning": cond}
    obj = DPOObjective(beta=500.0, sampler=sampler, reference_model=m)
    out = obj.compute_loss(m, batch, generator=torch.Generator().manual_seed(0))
    assert out.loss.item() == pytest.approx(math.log(2), abs=1e-6)
    assert out.metrics["reward_margin"] == pytest.approx(0.0, abs=1e-6) and out.metrics["implicit_acc"] == 0.0


def test_label_smoothing_and_beta_scaling():
    sampler = TimestepSampler(scheme="uniform")
    batch = _pair_batch(bsz=1)  # one sample: the mean margin is that sample's z
    pol = lambda x, t, c: torch.zeros_like(x)  # noqa: E731
    ref = lambda x, t, c: torch.ones_like(x)  # noqa: E731
    gen = lambda: torch.Generator().manual_seed(3)  # noqa: E731
    base = DPOObjective(1.0, sampler, reference_model=FixedModel(ref)).compute_loss(
        FixedModel(pol), batch, generator=gen()
    )
    smooth = DPOObjective(1.0, sampler, reference_model=FixedModel(ref), label_smoothing=0.2).compute_loss(
        FixedModel(pol), batch, generator=gen()
    )
    z = base.metrics["reward_margin"]
    want = -(0.8) * math.log(1 / (1 + math.exp(-z))) - 0.2 * math.log(1 / (1 + math.exp(z)))
    assert smooth.loss.item() == pytest.approx(want, rel=1e-4)
    big = DPOObjective(100.0, sampler, reference_model=FixedModel(ref)).compute_loss(
        FixedModel(pol), batch, generator=gen()
    )
    assert big.metrics["reward_margin"] == pytest.approx(100 * z, rel=1e-4)


def test_mask_restricts_the_error_and_runs_one_forward_each():
    """Inside the mask the policy is exact on the chosen sample and off by 1 on the rejected one, the reference is off by
    2 and by 0; outside it both are far off. The loss then follows from the masked errors alone (0, 1, 4, 0), and a mask
    that is ignored would put the errors outside it into every term."""
    sampler = TimestepSampler(scheme="uniform")
    batch = _pair_batch()
    mask = torch.zeros(2, 3, 4)
    mask[:, :1] = 1  # 4 of the 12 elements of each sample
    batch["loss_mask"] = mask
    noise, _ = _noise_and_sigma(batch, 0, sampler)  # the draws compute_loss makes from this seed
    target = torch.cat([noise - batch["latents"], noise - batch["rejected_latents"]], dim=0)
    inside = torch.cat([mask, mask], dim=0).bool()  # stacked [chosen; rejected], as the objective stacks it

    def off_by(chosen, rejected, outside):
        per_sample = torch.tensor([chosen] * 2 + [rejected] * 2).view(4, 1, 1)
        return torch.where(inside, per_sample, torch.full_like(target, outside))

    pol = FixedModel(lambda x, t, c: target + off_by(0.0, 1.0, 100.0))
    ref = FixedModel(lambda x, t, c: target + off_by(2.0, 0.0, 50.0))
    beta = 0.5
    out = DPOObjective(beta, sampler, reference_model=ref).compute_loss(
        pol, batch, generator=torch.Generator().manual_seed(0)
    )
    assert pol.calls == 1 and ref.calls == 1  # chosen and rejected stacked in one batch
    # (err_w - err_l) - (ref_w - ref_l) = (0 - 1) - (4 - 0) = -5, so z = -beta * (-5)
    z = beta * 5.0
    assert out.metrics["model_diff"] == pytest.approx(-1.0, rel=1e-4)
    assert out.metrics["ref_diff"] == pytest.approx(4.0, rel=1e-4)
    assert out.loss.item() == pytest.approx(-math.log(1 / (1 + math.exp(-z))), rel=1e-4)


def test_gradient_only_through_the_policy():
    sampler = TimestepSampler(scheme="uniform")
    x0, _, cond = tm.wan_batch()
    # a seeded draw, not the global RNG: at beta 1000 some global-RNG states give a margin that saturates
    # the sigmoid (loss 0, every gradient exactly 0)
    rejected = torch.randn(x0.shape, generator=torch.Generator().manual_seed(1))
    batch = {"latents": x0, "rejected_latents": rejected, "conditioning": cond}
    policy, ref = tm.tiny_wan(0), tm.tiny_wan(1).eval()
    ref.requires_grad_(False)
    obj = DPOObjective(beta=1000.0, sampler=sampler, reference_model=ref)
    assert isinstance(obj, Objective)
    obj.compute_loss(policy, batch, generator=torch.Generator().manual_seed(0)).loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.parameters())
    assert all(p.grad is None for p in ref.parameters())


def test_constructor_validation():
    ref = FixedModel(lambda x, t, c: x)
    with pytest.raises(ValueError, match="exactly one"):
        DPOObjective(1.0)
    with pytest.raises(ValueError, match="exactly one"):
        DPOObjective(1.0, reference_model=ref, reference_context=lambda: None)
    with pytest.raises(ValueError, match="beta"):
        DPOObjective(0.0, reference_model=ref)
    with pytest.raises(ValueError, match="label_smoothing"):
        DPOObjective(1.0, reference_model=ref, label_smoothing=0.5)
    with pytest.raises(ValueError, match="differ in shape"):
        DPOObjective(1.0, reference_model=ref).compute_loss(
            ref, {"latents": torch.zeros(1, 2), "rejected_latents": torch.zeros(1, 3), "conditioning": {}}
        )


# ----------------------------------------------------------------------------- with the engine
def _engine(lora=True, seed=0):
    eng = DiffusersEngine(
        tm.tiny_wan(seed), EngineConfig(lr=1e-2, lora=LoraConfig(rank=4) if lora else LoraConfig())
    )
    eng.initialize()
    return eng


def _dpo_batch():
    x0, _, cond = tm.wan_batch()
    return {"latents": x0, "rejected_latents": torch.randn_like(x0), "conditioning": cond}


def test_lora_off_reference_is_the_frozen_base_and_training_raises_the_margin():
    from primus.backends.diffusion.diffusers.engine import objective_loss

    eng = _engine()
    obj = DPOObjective.from_engine(eng, beta=2000.0, sampler=TimestepSampler(scheme="uniform"))
    batch = _dpo_batch()
    # LoRA B starts at zero, so policy == reference: loss log 2
    first = eng.infer_batch(batch, objective_loss(obj, torch.Generator().manual_seed(0)))
    assert first["loss"] == pytest.approx(math.log(2), abs=1e-5)
    base_before = {n: p.clone() for n, p in eng.module.named_parameters() if "lora" not in n}
    losses = []
    for step in range(15):
        out = eng.train_batch(
            batch, objective_loss(obj, torch.Generator().manual_seed(0))
        )  # same draws each step
        losses.append(out["loss"])
    assert losses[-1] < losses[0] - 0.05, losses
    for n, p in eng.module.named_parameters():
        if "lora" not in n:
            assert torch.equal(p, base_before[n])  # the reference (base) never moved


def test_frozen_role_reference_and_from_engine_errors():
    eng = _engine(lora=False)
    with pytest.raises(ValueError, match="lora_off"):
        DPOObjective.from_engine(eng, reference="lora_off")
    with pytest.raises(ValueError, match="no frozen role"):
        DPOObjective.from_engine(eng, reference="frozen")
    eng.add_frozen_role("reference")
    obj = DPOObjective.from_engine(
        eng, reference="frozen", beta=1000.0, sampler=TimestepSampler(scheme="uniform")
    )
    out = obj.compute_loss(eng.module, _dpo_batch(), generator=torch.Generator().manual_seed(0))
    assert out.loss.item() == pytest.approx(math.log(2), abs=1e-5)  # the role is a copy of the policy
    with pytest.raises(ValueError, match="reference"):
        DPOObjective.from_engine(eng, reference="bogus")


def test_options(fresh_options):
    import primus.backends.diffusion.diffusers.objectives.dpo as dpo

    options.load({"primus_diffusion_dpo": {"beta": 123, "label_smoothing": 0.1, "reference": "frozen"}})
    options.validate()
    eng = _engine(lora=False)
    eng.add_frozen_role("reference")
    obj = dpo.DPOObjective.from_engine(eng)
    assert (
        obj.beta == 123
        and obj.label_smoothing == 0.1
        and obj.reference_model is eng.frozen_roles["reference"]
    )
    options.load({"primus_diffusion_dpo": {"betta": 1}})
    with pytest.raises(ValueError, match="betta"):
        options.validate()


def test_registered_by_name(fresh_options):
    from primus.backends.diffusion.diffusers import components
    from primus.backends.diffusion.diffusers.objectives.factory import build_objective

    components.load_all()
    obj = build_objective("dpo", engine=_engine(), beta=10.0)
    assert isinstance(obj, DPOObjective) and obj.beta == 10.0
    with pytest.raises(ValueError, match="unknown objective"):
        build_objective("nope")


def test_loss_matches_an_independent_per_pair_formulation():
    """Written differently from the objective: separate unstacked forwards, explicit loops, the HF script's logits
    ``beta * (ref_diff - model_diff)`` with ``loss = -logsigmoid(logits)``."""
    import torch.nn.functional as F

    sampler = TimestepSampler(scheme="uniform")
    policy, ref = tm.tiny_wan(0).eval(), tm.tiny_wan(1).eval()
    x0, _, cond = tm.wan_batch()
    batch = {"latents": x0, "rejected_latents": torch.randn_like(x0), "conditioning": cond}
    beta = 700.0
    out = DPOObjective(beta=beta, sampler=sampler, reference_model=ref).compute_loss(
        policy, batch, generator=torch.Generator().manual_seed(11)
    )
    gen = torch.Generator().manual_seed(11)
    noise = torch.randn(x0.shape, generator=gen)
    sigma = sampler.sample(2, gen)
    losses = []
    for i in range(2):
        errs = {}
        for name, model in (("pol", policy), ("ref", ref)):
            for side, x in (("w", batch["latents"][i : i + 1]), ("l", batch["rejected_latents"][i : i + 1])):
                s_ = sigma[i]
                xt = (1 - s_) * x + s_ * noise[i : i + 1]
                c = {"encoder_hidden_states": cond["encoder_hidden_states"][i : i + 1]}
                with torch.no_grad():
                    pred = model.predict(xt, sigma[i : i + 1], c)
                errs[name, side] = F.mse_loss(pred, noise[i : i + 1] - x)
        logits = beta * ((errs["ref", "w"] - errs["ref", "l"]) - (errs["pol", "w"] - errs["pol", "l"]))
        losses.append(-F.logsigmoid(logits))
    assert out.loss.item() == pytest.approx(float(sum(losses) / 2), rel=1e-4)
