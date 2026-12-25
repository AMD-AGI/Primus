###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""The fixtures themselves: forward/backward on CPU, registry, and a falling reference loss."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.models.qwen_image.model import (  # noqa: E402
    PrimusQwenImageTransformer,
)
from primus.backends.diffusion.diffusers.models.wan.model import (  # noqa: E402
    PrimusWanTransformer,
)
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


HOOKS = (
    "predict", "normalize_latents", "denormalize_latents", "pack_latents", "unpack_latents",
    "conditioning_adapter", "fsdp_wrap_units", "activation_checkpoint_units", "cp_plan", "quant_filters",
    "export_map", "flops_per_sample", "load", "capabilities",
)  # fmt: skip


@pytest.mark.parametrize(
    "fixture_cls, real_cls",
    [(tm.TinyWan, PrimusWanTransformer), (tm.TinyQwenImage, PrimusQwenImageTransformer)],
    ids=["wan", "qwen_image"],
)
def test_fixtures_are_the_real_classes_with_no_hook_overridden(fixture_cls, real_cls):
    """The fixtures must not re-implement a hook: the distributed, resilience, MFU and export tests then run the
    production hooks. (Test-only attributes such as GRAD_FREE_PREFIXES are the only additions.)"""
    assert issubclass(fixture_cls, real_cls)
    assert [h for h in HOOKS if h in vars(fixture_cls)] == []
    assert set(vars(fixture_cls)) - {"__module__", "__doc__", "__qualname__", "__firstlineno__",
                                      "__static_attributes__", "GRAD_FREE_PREFIXES"} == set()  # fmt: skip


@pytest.mark.parametrize(
    "make_model, cp", [(tm.tiny_wan, True), (tm.tiny_qwen_image, True)], ids=["wan", "qwen_image"]
)
def test_hooks(make_model, cp):
    model = make_model()
    units = model.fsdp_wrap_units()
    assert len(units) == 2 and model.activation_checkpoint_units() == units
    assert model.capabilities.cp is cp  # Qwen-Image offers cp (tests/qwen_image/test_cp_qwen_image.py)
    assert model.capabilities.lora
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


def test_wan_latent_hooks_are_the_real_ones():
    """The tiny config has 4 latent channels, but the hooks' VAE statistics are those of the 16-channel Wan VAE:
    they are checked on 16-channel latents, and the 4-channel case must fail loudly, not pass through."""
    m = tm.tiny_wan()
    x = torch.randn(1, 16, 2, 4, 4)
    n = m.normalize_latents(x)
    assert not torch.allclose(n, x)
    torch.testing.assert_close(m.denormalize_latents(n), x)
    assert m.pack_latents(x) is x and m.unpack_latents(x, {}) is x  # video latents are not packed
    with pytest.raises(ValueError, match="no latent statistics"):
        m.normalize_latents(torch.randn(1, 4, 2, 4, 4))
    adapter = m.conditioning_adapter()
    assert (
        adapter.text_dim == tm.WAN_CONFIG["text_dim"]
        and adapter.text_len == 512
        and adapter.normalize_fn is None
    )
    assert m.conditioning_adapter(normalize_latents=True).normalize_fn == m.normalize_latents


def test_qwen_latent_hooks_are_the_real_ones():
    m = tm.tiny_qwen_image()
    x = torch.randn(2, 16, 1, 8, 6)
    n = m.normalize_latents(x)
    torch.testing.assert_close(m.denormalize_latents(n), x)
    packed = m.pack_latents(x)
    assert packed.shape == (2, 12, 64)
    torch.testing.assert_close(m.unpack_latents(packed, {"img_shapes": [[(1, 4, 3)]] * 2}), x)
    batch = {
        "latents": torch.randn(2, 16, 1, 8, 8),
        "prompt_embeds": torch.randn(2, 6, tm.QWEN_CONFIG["joint_attention_dim"]),
    }
    adapter = m.conditioning_adapter()
    lat, cond = adapter.adapt(batch)
    assert lat.shape == (2, 16, 64) and cond["img_shapes"] == [[(1, 4, 4)]] * 2
