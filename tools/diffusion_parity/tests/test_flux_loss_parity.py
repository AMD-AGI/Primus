###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""P3: the ``flux_mlperf`` objective against the native ``FluxFlowMatchTrainPipeline.compute_loss`` (CPU, tiny).

Native draws from the global RNG; the hf objective from the generator it is given. Seeding the global RNG and a CPU
``torch.Generator`` with the same seed makes both draw the same numbers in the same order (posterior eps, noise, t), so
the bf16 sample chain, the timesteps and the loss can be compared bitwise, and with real tiny models in fp32 to rounding.
Prompt dropout is not involved: both variants receive the same batch (dropout lives in the data source)."""

import types

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("triton")  # the native layers module imports triton at import time

from diffusion_parity import flux as parity  # noqa: E402

from primus.backends.diffusion.diffusers.models.flux import convert  # noqa: E402
from primus.backends.diffusion.diffusers.models.flux.model import (  # noqa: E402
    PrimusFluxTransformer,
)
from primus.backends.diffusion.diffusers.models.flux.objective import (  # noqa: E402
    FluxMLPerfObjective,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)

parity.assert_native_flags_off()
from primus.backends.diffusion.models.flux.train_pipeline import (  # noqa: E402
    FluxFlowMatchTrainPipeline,
)
from primus.backends.diffusion.models.flux.utils import (  # noqa: E402
    generate_latent_from_mean_logvar,
    pack_latents,
)

B, C, H, L, D, CLIP = 4, 4, 8, 6, 32, 16  # the tiny Flux: 16 packed channels = 4 * 2 * 2, a 4x4 token grid


def raw_batch(dtype=torch.bfloat16, seed=0, with_timestep=False):
    g = torch.Generator().manual_seed(seed)
    f = lambda *s: torch.randn(*s, generator=g).to(dtype)  # noqa: E731
    out = {
        "t5_encodings": f(B, L, D),
        "clip_encodings": f(B, CLIP),
        "mean": f(B, C, H, H),
        "logvar": f(B, C, H, H) * 0.5,
    }
    if with_timestep:
        out["timestep"] = torch.tensor([0, 3, 5, 7])
    return out


def hf_batch(raw):
    """The batch the flux_precomputed source yields (``latents`` is the posterior mean and must be ignored)."""
    return {
        **{k: raw[k] for k in ("mean", "logvar") + (("timestep",) if "timestep" in raw else ())},
        "latents": torch.zeros(1),
        "requires_posterior_sampling": True,
        "conditioning": {
            "encoder_hidden_states": raw["t5_encodings"],
            "pooled_projections": raw["clip_encodings"],
        },
    }


class StubDit(torch.nn.Module):
    """Records what the model receives; returns 0.5 * img, so the loss is mean((0.5 * img - (noise - labels))^2): the
    sign of the target, the noise and the label all change it (a zero output made the loss insensitive to the target's
    sign)."""

    def __init__(self, dtype):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1, dtype=dtype))
        self.seen = None

    def forward(self, img, img_ids, txt, txt_ids, y, timesteps, guidance=None):
        self.seen = dict(img=img.detach().clone(), t=timesteps.detach().clone(), txt=txt, y=y)
        return 0.5 * img + 0 * self.p


class HfStub(StubDit):
    training = True

    def pack_latents(self, x):
        return pack_latents(x)

    def predict(self, latents, timestep, conditioning, guidance=None):
        self.seen = dict(
            img=latents.detach().clone(),
            t=timestep.detach().clone(),
            txt=conditioning["encoder_hidden_states"],
            y=conditioning["pooled_projections"],
        )
        return 0.5 * latents + 0 * self.p


def native_loss(dit, raw, dtype, seed, training):
    dit.train(training)
    torch.manual_seed(seed)
    return FluxFlowMatchTrainPipeline().compute_loss(
        dit=dit, batch=dict(raw), model_config=types.SimpleNamespace(guidance=None), compute_dtype=dtype
    )["loss"]


def hf_loss(model, raw, dtype, seed, training):
    model.train(training)
    gen = torch.Generator().manual_seed(seed)
    return FluxMLPerfObjective(dtype).compute_loss(model, hf_batch(raw), generator=gen).loss


@pytest.mark.parametrize("seed", [0, 1, 7])
def test_posterior_sample_and_normalization_are_bitwise_native(seed):
    raw = raw_batch()
    torch.manual_seed(seed)
    native = (generate_latent_from_mean_logvar(raw["mean"], raw["logvar"]) - 0.1159) * 0.3611
    gen = torch.Generator().manual_seed(seed)
    got = FluxMLPerfObjective().sample_labels(raw["mean"], raw["logvar"], gen)
    assert got.dtype == torch.bfloat16 and torch.equal(got, native)
    # the global-RNG path (generator=None) is native's own call
    torch.manual_seed(seed)
    assert torch.equal(FluxMLPerfObjective().sample_labels(raw["mean"], raw["logvar"]), native)
    # the test can tell the order: (x - s) * c rewritten as x * c - s * c rounds differently in bf16
    torch.manual_seed(seed)
    x = generate_latent_from_mean_logvar(raw["mean"], raw["logvar"])
    assert not torch.equal(x * 0.3611 - 0.1159 * 0.3611, native)


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_model_inputs_and_loss_are_bitwise_native(training, dtype):
    raw = raw_batch(dtype, with_timestep=True)
    nat, hf = StubDit(dtype), HfStub(dtype)
    ln = native_loss(nat, raw, dtype, 3, training)
    lh = hf_loss(hf, raw, dtype, 3, training)
    for key in ("img", "t", "txt", "y"):
        assert nat.seen[key].dtype == hf.seen[key].dtype and torch.equal(nat.seen[key], hf.seen[key]), key
    assert torch.equal(ln, lh)
    if not training:  # t = id / 8 from the float32 division, cast to the compute dtype
        assert hf.seen["t"].tolist() == [0.0, 0.375, 0.625, 0.875]


def test_train_timesteps_are_float32_cpu_draws_cast_to_the_compute_dtype():
    raw = raw_batch()
    hf = HfStub(torch.bfloat16)
    hf_loss(hf, raw, torch.bfloat16, 5, True)
    g = torch.Generator().manual_seed(5)
    torch.randn(B, C, H, H, generator=g, dtype=torch.bfloat16)  # eps
    torch.randn(B, C, H, H, generator=g, dtype=torch.bfloat16)  # noise
    want = torch.rand(B, generator=g, dtype=torch.float32).to(torch.bfloat16)
    assert hf.seen["t"].dtype == torch.bfloat16 and torch.equal(hf.seen["t"], want)


def _models(dtype):
    torch.manual_seed(0)
    m = PrimusFluxTransformer(**tm.FLUX_CONFIG)
    m.set_qk_norm_eps(None)
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.2)
    m = m.to(dtype)
    return m, parity.build_native_from_diffusers(m)


@pytest.mark.parametrize("training", [True, False], ids=["train", "eval_t_id_over_8"])
def test_p3_loss_matches_the_native_pipeline_with_real_tiny_models_fp32(training):
    model, native = _models(torch.float32)
    raw = raw_batch(torch.float32, with_timestep=True)
    with parity.pinned_attention(), parity.fp32_attention():
        ln = native_loss(native, raw, torch.float32, 11, training)
        lh = hf_loss(model, raw, torch.float32, 11, training)
    rel = abs(float(ln.detach()) - float(lh.detach())) / abs(float(ln.detach()))
    print(
        f"P3 fp32 {'train' if training else 'eval'}: native={float(ln.detach()):.9g} hf={float(lh.detach()):.9g} rel={rel:.3e}"
    )
    assert rel < 1e-5, rel
    # gradients: the same loss graph, so every parameter's gradient agrees (native fused tensors split to diffusers keys)
    for mod in (model, native):
        mod.zero_grad(set_to_none=True)
    with parity.pinned_attention(), parity.fp32_attention():
        native_loss(native, raw, torch.float32, 11, True).backward()
        hf_loss(model, raw, torch.float32, 11, True).backward()
    ng = convert.native_to_diffusers({k: p.grad for k, p in native.named_parameters() if p.grad is not None})
    hg = {k: p.grad for k, p in model.named_parameters()}
    assert set(ng) == set(hg) and all(g is not None for g in hg.values())
    worst = 0.0
    for k, g in hg.items():
        denom = float(ng[k].norm()) or 1.0
        worst = max(worst, float((g - ng[k]).norm()) / denom)
    print(f"P3 fp32 gradients: worst per-tensor relative difference {worst:.3e} over {len(hg)} tensors")
    assert worst < 1e-4, worst
    assert sum(float(g.norm()) for g in hg.values()) > 0.0  # not vacuous


@pytest.mark.parametrize("training", [True, False], ids=["train", "eval_t_id_over_8"])
def test_p3_loss_with_real_tiny_models_bf16(training):
    model, native = _models(torch.bfloat16)
    raw = raw_batch(torch.bfloat16, with_timestep=True)
    with parity.pinned_attention():
        ln = native_loss(native, raw, torch.bfloat16, 13, training)
        lh = hf_loss(model, raw, torch.bfloat16, 13, training)
    rel = abs(float(ln.detach()) - float(lh.detach())) / abs(float(ln.detach()))
    print(
        f"P3 bf16 {'train' if training else 'eval'}: native={float(ln.detach()):.9g} hf={float(lh.detach()):.9g} rel={rel:.3e}"
    )
    assert rel < 2e-3, rel  # two bf16 implementations (fused vs unfused weights) differ by rounding noise
