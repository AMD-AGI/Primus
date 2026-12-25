###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.objectives.flow_matching import (  # noqa: E402
    FlowMatchingObjective,
)
from primus.backends.diffusion.diffusers.objectives.timesteps import (  # noqa: E402
    TimestepSampler,
)
from primus.backends.diffusion.diffusers.protocols import Objective  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)


def _batch(seed=0):
    x0, _, cond = tm.wan_batch(seed=seed)
    return {"latents": x0, "conditioning": cond}


def test_protocol_and_backward():
    obj = FlowMatchingObjective()
    assert isinstance(obj, Objective)
    model = tm.tiny_wan()
    out = obj.compute_loss(model, _batch(), generator=torch.Generator().manual_seed(0))
    assert torch.isfinite(out.loss) and out.metrics["loss"] == pytest.approx(float(out.loss))
    out.loss.backward()
    assert all(p.grad is not None for p in model.parameters())


def test_same_generator_same_loss():
    obj, model = FlowMatchingObjective(), tm.tiny_wan()
    a = obj.compute_loss(model, _batch(), generator=torch.Generator().manual_seed(3)).loss
    b = obj.compute_loss(model, _batch(), generator=torch.Generator().manual_seed(3)).loss
    assert torch.equal(a, b)


def test_noise_batch_is_linear_path():
    obj = FlowMatchingObjective(TimestepSampler(scheme="uniform"))
    batch = _batch()
    xt, sigma, target = obj.noise_batch(batch, torch.Generator().manual_seed(0))
    x0 = batch["latents"]
    noise = target + x0
    sb = sigma.view(-1, 1, 1, 1, 1)
    torch.testing.assert_close(xt, (1 - sb) * x0 + sb * noise)


def test_weighting_and_mask():
    model = tm.tiny_wan()
    g = lambda: torch.Generator().manual_seed(5)  # noqa: E731
    plain = FlowMatchingObjective().compute_loss(model, _batch(), generator=g()).loss
    weighted = (
        FlowMatchingObjective(weighting="shift_linear").compute_loss(model, _batch(), generator=g()).loss
    )
    assert weighted > plain  # weights are >= 1
    batch = _batch()
    batch["loss_mask"] = torch.zeros(2, 1, 2, 4, 4)  # broadcastable to latents [2,4,2,4,4]
    batch["loss_mask"][0] = 1.0
    masked = FlowMatchingObjective().compute_loss(model, batch, generator=g()).loss
    assert torch.isfinite(masked) and not torch.equal(masked, plain)
    with pytest.raises(ValueError):
        FlowMatchingObjective(weighting="bogus")


def test_loss_mask_must_broadcast():
    batch = _batch()
    batch["loss_mask"] = torch.ones(2, 2)  # a per-frame [B,F] mask is ambiguous; callers shape it explicitly
    with pytest.raises(ValueError, match="does not broadcast"):
        FlowMatchingObjective().compute_loss(tm.tiny_wan(), batch, generator=torch.Generator().manual_seed(0))


def test_sigma_stays_fp32_for_bf16_latents():
    batch = _batch()
    batch["latents"] = batch["latents"].bfloat16()
    xt, sigma, target = FlowMatchingObjective().noise_batch(batch, torch.Generator().manual_seed(0))
    assert sigma.dtype == torch.float32 and xt.dtype == torch.bfloat16 and target.dtype == torch.bfloat16


def test_weight_shift_follows_sampler():
    assert FlowMatchingObjective(TimestepSampler(shift=2.5), weighting="shift_linear").weight_shift == 2.5


def test_registered_objectives_declare_their_stages():
    from primus.backends.diffusion.diffusers import components
    from primus.backends.diffusion.diffusers.models import load_all
    from primus.backends.diffusion.diffusers.objectives.factory import (
        DEFAULT_STAGES,
        objective_stages,
    )

    load_all()
    components.load_all()
    assert objective_stages("dpo") == ("posttrain",)
    assert set(objective_stages("flow_matching")) == {"pretrain", "sft", "posttrain"}
    assert "pretrain" in objective_stages("flux_mlperf")
    assert objective_stages("not-registered") == DEFAULT_STAGES
