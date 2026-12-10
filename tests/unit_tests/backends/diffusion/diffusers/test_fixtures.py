###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""The fixtures themselves: forward/backward on CPU, registry, and a falling reference loss."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures.reference_loop import (  # noqa: E402
    run_reference_loop,
)


@pytest.mark.parametrize(
    "make_model, make_batch",
    [(tm.tiny_wan, tm.wan_batch), (tm.tiny_qwen_image, tm.qwen_batch)],
    ids=["wan", "qwen_image"],
)
def test_forward_backward_cpu(make_model, make_batch):
    model = make_model()
    latents, timestep, cond = make_batch()
    out = model.predict(latents, timestep, cond)
    assert out.shape == latents.shape
    out.float().pow(2).mean().backward()
    for name, p in model.named_parameters():
        if name.startswith(model.GRAD_FREE_PREFIXES):
            assert p.grad is None, name
        else:
            assert p.grad is not None and torch.isfinite(p.grad).all(), name


@pytest.mark.parametrize("make_model", [tm.tiny_wan, tm.tiny_qwen_image], ids=["wan", "qwen_image"])
def test_hooks(make_model):
    model = make_model()
    units = model.fsdp_wrap_units()
    assert len(units) == 2 and model.activation_checkpoint_units() == units
    assert model.capabilities.cp and model.capabilities.lora
    assert model.export_map() is None
    assert model.cp_plan() is not None  # stock diffusers _cp_plan is exposed through the hook


def test_registered_lookup(registered_tiny_models):
    reg = registered_tiny_models
    assert reg.lookup(tm.tiny_wan()).name == "tiny-wan"
    assert reg.lookup(tm.TinyQwenImage).name == "tiny-qwen-image"
    reg.validate_requests(tm.tiny_wan(), {"cp": 2, "fp8": True, "mx": True})
    with pytest.raises(reg.RegistryError, match="mx"):
        reg.validate_requests(tm.tiny_qwen_image(), {"mx": True})


def test_quant_filter_selects_block_linears():
    model = tm.tiny_wan()
    flt = model.quant_filters()
    names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and flt.matches(n)]
    assert names and all(n.startswith("blocks.") for n in names)


@pytest.mark.parametrize(
    "make_model, make_batch",
    [(tm.tiny_wan, tm.wan_batch), (tm.tiny_qwen_image, tm.qwen_batch)],
    ids=["wan", "qwen_image"],
)
def test_reference_loop_loss_falls(make_model, make_batch):
    model = make_model()
    losses = run_reference_loop(model, lambda step: make_batch(seed=0), steps=30, lr=1e-3)
    assert sum(losses[-5:]) / 5 < sum(losses[:5]) / 5


def test_save_load_roundtrip_stock_diffusers(tmp_path):
    from diffusers import WanTransformer3DModel

    model = tm.tiny_wan()
    model.save_pretrained(tmp_path)
    stock = WanTransformer3DModel.from_pretrained(tmp_path)
    reloaded = tm.TinyWan.load({"load_from_pretrained_path": str(tmp_path)})  # the default loader hook
    latents, t, cond = tm.wan_batch()
    with torch.no_grad():
        a = model.predict(latents, t, cond)
        torch.testing.assert_close(a, reloaded.predict(latents, t, cond))
        b = stock(
            hidden_states=latents,
            timestep=t * 1000,
            encoder_hidden_states=cond["encoder_hidden_states"],
            return_dict=False,
        )[0]
    torch.testing.assert_close(a, b)


def test_qwen_roundtrip_stock_diffusers(tmp_path):
    from diffusers import QwenImageTransformer2DModel

    model = tm.tiny_qwen_image()
    model.save_pretrained(tmp_path)
    stock = QwenImageTransformer2DModel.from_pretrained(tmp_path)
    latents, t, c = tm.qwen_batch()
    with torch.no_grad():
        a = model.predict(latents, t, c)
        b = stock(
            hidden_states=latents,
            timestep=t,
            encoder_hidden_states=c["encoder_hidden_states"],
            encoder_hidden_states_mask=c["encoder_hidden_states_mask"],
            img_shapes=c["img_shapes"],
            return_dict=False,
        )[0]
    torch.testing.assert_close(a, b)


def test_latent_hook_defaults_are_identity():
    x = torch.randn(1, 4, 2, 4, 4)
    m = tm.tiny_wan()
    assert m.normalize_latents(x) is x and m.pack_latents(x) is x
    assert m.unpack_latents(x, {}) is x and m.denormalize_latents(x) is x
    with pytest.raises(NotImplementedError):
        m.conditioning_adapter()
