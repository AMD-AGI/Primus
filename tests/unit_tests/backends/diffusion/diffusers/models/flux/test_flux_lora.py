###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""LoRA on the real ``PrimusFluxTransformer`` (CPU, tiny): adapter-only training, adapter-off reference, the
diffusers-format adapter export loaded by a stock ``FluxTransformer2DModel``, and the capability request."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("peft")

from diffusers import FluxTransformer2DModel  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from primus.backends.diffusion.diffusers import registry  # noqa: E402
from primus.backends.diffusion.diffusers.engine import (  # noqa: E402
    DiffusersEngine,
    EngineConfig,
    LoraConfig,
)
from primus.backends.diffusion.diffusers.export.exporter import (  # noqa: E402
    export_tensors,
)
from primus.backends.diffusion.diffusers.models.flux.model import (  # noqa: E402
    PrimusFluxTransformer,
    flux_ids,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)


def _model(seed=0):
    torch.manual_seed(seed)
    return PrimusFluxTransformer(**tm.FLUX_CONFIG).eval()


def _engine(**lora):
    eng = DiffusersEngine(_model(), EngineConfig(lr=1e-2, lora=LoraConfig(rank=4, **lora)))
    eng.initialize()
    return eng


def _perturb(eng):
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for n, p in eng.module.named_parameters():
            if "lora_B" in n:
                p.copy_(torch.randn(p.shape, generator=g) * 0.1)


def test_flux_declares_lora_and_the_request_validates():
    assert PrimusFluxTransformer.capabilities.lora
    registry.validate_requests(_model(), {"lora": True})


def test_lora_trains_only_the_adapter_and_the_reference_is_adapter_off():
    eng = _engine()
    trainable = [n for n, p in eng.module.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n in trainable)
    latents, t, cond = tm.flux_batch()
    base = _model()
    with torch.no_grad():
        ref = base.predict(latents, t, cond)
        # B starts at zero: the fresh adapter is the identity
        torch.testing.assert_close(eng.module.predict(latents, t, cond), ref)
    _perturb(eng)
    with torch.no_grad():
        policy = eng.module.predict(latents, t, cond)
        assert not torch.allclose(policy, ref, atol=1e-3)
        with eng.disable_adapter():  # the LoRA-off reference policy
            torch.testing.assert_close(eng.module.predict(latents, t, cond), ref)
    # one optimizer step changes only adapter weights
    before = {n: p.detach().clone() for n, p in eng.module.named_parameters()}
    eng.optimizer_zero_grad()
    target = torch.randn_like(policy)

    def loss_fn(outputs, batch):
        return torch.nn.functional.mse_loss(outputs.prediction.float(), batch["target"]), {}

    eng.forward_backward_batch(
        {"noisy_latents": latents, "timesteps": t, "conditioning": cond, "target": target}, loss_fn
    )
    eng.optimizer_step()
    moved = [n for n, p in eng.module.named_parameters() if not torch.equal(p, before[n])]
    assert moved and all("lora_" in n for n in moved)


def test_lora_only_export_loads_in_stock_flux_with_identical_outputs(tmp_path):
    eng = _engine()
    _perturb(eng)
    lora = dict(export_tensors(eng.module, lora_only=True))
    assert lora and all(n.startswith("transformer.") and (".lora_A." in n or ".lora_B." in n) for n in lora)
    assert not any("base_layer" in n or "default" in n for n in lora)
    save_file({k: v.contiguous() for k, v in lora.items()}, str(tmp_path / "w.safetensors"))
    stock = FluxTransformer2DModel(**tm.FLUX_CONFIG).eval()
    stock.load_state_dict(_model().state_dict())
    stock.load_lora_adapter(str(tmp_path), weight_name="w.safetensors", prefix="transformer")
    latents, t, cond = tm.flux_batch()
    with torch.no_grad():
        policy = eng.module.predict(latents, t, cond)
        img_ids, txt_ids = flux_ids(4, 4, cond["encoder_hidden_states"].shape[1], latents.device)
        got = stock(
            hidden_states=latents,
            timestep=t,
            pooled_projections=cond["pooled_projections"],
            encoder_hidden_states=cond["encoder_hidden_states"],
            img_ids=img_ids,
            txt_ids=txt_ids,
            return_dict=False,
        )[0]
    torch.testing.assert_close(got, policy, rtol=1e-4, atol=1e-5)


def test_lora_run_full_export_is_the_unmerged_base_with_stock_names():
    eng = _engine()
    _perturb(eng)
    base = dict(export_tensors(eng.module, lora_only=False))
    stock_state = _model().state_dict()
    assert set(base) == set(stock_state) and all(torch.equal(base[k], stock_state[k]) for k in base)
