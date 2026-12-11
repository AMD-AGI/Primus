###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Wan on the diffusers path: hooks, registry, conditioning (CPU, tiny); the native block parity lives in tools/diffusion_parity."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers import registry  # noqa: E402
from primus.backends.diffusion.diffusers.models.wan.conditioning import (  # noqa: E402
    WanConditioningAdapter,
)
from primus.backends.diffusion.diffusers.models.wan.model import (  # noqa: E402
    PrimusWanTransformer,
)
from tests.unit_tests.backends.diffusion.diffusers.models import (  # noqa: E402
    checkpoint_edit as ckpt,
)

CFG = dict(
    patch_size=(1, 2, 2),
    num_attention_heads=2,
    attention_head_dim=16,
    in_channels=4,
    out_channels=4,
    text_dim=16,
    freq_dim=16,
    ffn_dim=32,
    num_layers=2,
)
TEXT_LEN = 8


def tiny(dtype=torch.float32, seed=0):
    torch.manual_seed(seed)
    return PrimusWanTransformer(**CFG).to(dtype)


def inputs(dtype=torch.float32, b=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn(b, 4, 2, 4, 4, generator=g).to(dtype),
        torch.rand(b, generator=g),
        torch.randn(b, 5, 16, generator=g).to(dtype),
    )


def test_registered_and_hooks():
    assert registry.get_by_name("wan").primus_cls is PrimusWanTransformer
    m = tiny()
    assert len(m.fsdp_wrap_units()) == 2 and m.cp_plan() is not None
    registry.validate_requests(m, {"cp": 2, "fp8": True, "mx": True, "lora": True})
    flt = m.quant_filters()
    names = [n for n, mod in m.named_modules() if isinstance(mod, torch.nn.Linear) and flt.matches(n)]
    assert names and all(n.startswith("blocks.") and "norm" not in n for n in names)
    assert not flt.matches("proj_out") and not flt.matches("condition_embedder.text_embedder.linear_1")


def test_predict_shape_and_timestep_scaling():
    m = tiny()
    x, t, text = inputs()
    cond = {"encoder_hidden_states": text}
    out = m.predict(x, t, cond)
    assert out.shape == x.shape
    stock = m(hidden_states=x, timestep=t * 1000, encoder_hidden_states=text, return_dict=False)[0]
    torch.testing.assert_close(out, stock)


def test_conditioning_adapter_pads_and_masks():
    ad = WanConditioningAdapter(text_len=8, text_dim=16)
    x, _, text = inputs()
    mask = torch.tensor([[1, 1, 1, 0, 0]] * 2)
    lat, cond = ad.adapt({"latents": x, "text_embeds": text, "text_mask": mask})
    assert lat is x and cond["encoder_hidden_states"].shape == (2, 8, 16)
    assert cond["encoder_hidden_states"][:, 3:].abs().sum() == 0
    with pytest.raises(ValueError, match="exceeds"):
        ad.adapt({"latents": x, "text_embeds": torch.zeros(2, 9, 16)})
    with pytest.raises(ValueError, match="width"):
        ad.adapt({"latents": x, "text_embeds": torch.zeros(2, 3, 7)})
    assert tiny().conditioning_adapter().text_len == 512


def test_latent_normalization_hooks_and_adapter():
    m = tiny()
    z = torch.zeros(1, 16, 1, 2, 2)
    n = m.normalize_latents(z)
    assert n[0, 0, 0, 0, 0] == pytest.approx(0.7571 / 2.8184, rel=1e-3)
    assert torch.allclose(m.denormalize_latents(n), z, atol=1e-6)
    ad = m.conditioning_adapter(normalize_latents=True)
    lat, _ = ad.adapt({"latents": z, "text_embeds": torch.zeros(1, 1, m.config.text_dim)})
    assert torch.equal(lat, n)
    assert m.normalize_latents(z)[0, 15, 0, 0, 0] == pytest.approx(
        0.2921 / 1.9160, rel=1e-3
    )  # AutoencoderKLWan
    with pytest.raises(ValueError, match="no latent statistics"):
        m.normalize_latents(torch.zeros(1, 48, 1, 2, 2))
    assert m.conditioning_adapter().normalize_fn is None


def test_checkpoint_loads_in_stock_diffusers(tmp_path):
    from diffusers import WanTransformer3DModel

    m = tiny()
    m.save_pretrained(tmp_path)
    stock = WanTransformer3DModel.from_pretrained(tmp_path)
    x, t, text = inputs()
    with torch.no_grad():
        a = m.predict(x, t, {"encoder_hidden_states": text})
        b = stock(hidden_states=x, timestep=t * 1000, encoder_hidden_states=text, return_dict=False)[0]
    torch.testing.assert_close(a, b)
    loaded = PrimusWanTransformer.load({"load_from_pretrained_path": str(tmp_path)})
    with torch.no_grad():
        torch.testing.assert_close(loaded.predict(x, t, {"encoder_hidden_states": text}), a)


@pytest.mark.parametrize("layout", ["single", "sharded"])
def test_load_refuses_a_missing_or_an_unexpected_key(tmp_path, layout):
    from diffusers import WanTransformer3DModel

    stock = WanTransformer3DModel(**CFG)
    ckpt.check_strict_load(
        lambda path: PrimusWanTransformer.load({"load_from_pretrained_path": path}), stock, tmp_path, layout
    )


def test_load_uses_transformer_subfolder_for_pipeline_dirs(tmp_path):
    m = tiny()
    m.save_pretrained(tmp_path / "transformer")
    (tmp_path / "model_index.json").write_text("{}")
    loaded = PrimusWanTransformer.load({"load_from_pretrained_path": str(tmp_path)})
    assert loaded.config.num_layers == 2
    with pytest.raises(ValueError, match="required"):
        PrimusWanTransformer.load({})


def test_trains_through_the_engine():
    from primus.backends.diffusion.diffusers.engine import (
        DiffusersEngine,
        EngineConfig,
        objective_loss,
    )
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )
    from primus.backends.diffusion.diffusers.protocols import ExtensionPoints

    eng = DiffusersEngine(tiny(), EngineConfig(lr=3e-3), extension_points=ExtensionPoints())
    eng.initialize()
    x, _, text = inputs()
    lat, cond = eng.module.conditioning_adapter().adapt({"latents": x, "text_embeds": text})
    batch = {"latents": lat, "conditioning": cond}
    losses = [
        eng.train_batch(batch, objective_loss(FlowMatchingObjective(), torch.Generator().manual_seed(0)))[
            "loss"
        ]
        for _ in range(15)
    ]
    assert losses[-1] < 0.9 * losses[0]


def test_raw_posterior_latents_option_is_removed():
    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.data import (  # noqa: F401
        config as _data_config,
    )

    options.reset_for_tests()
    try:
        options.load({"primus_diffusion_data": {"raw_posterior_latents": True}})
        with pytest.raises(ValueError, match="raw_posterior_latents.*removed"):
            options.validate()
    finally:
        options.reset_for_tests()


# ---- context parallelism: sequence and head divisibility at real Wan shapes ----------------------------------


def _pretend_cp(model, ulysses=2, ring=1):
    """What ``enable_parallelism`` records on the model, without a process group."""
    from types import SimpleNamespace

    cfg = SimpleNamespace(ulysses_degree=ulysses, ring_degree=ring)
    model._parallel_config = SimpleNamespace(context_parallel_config=cfg)
    return model


def _latents(frames, height, width):
    """Latent shape of a ``frames``-frame ``height`` x ``width`` video: ``(f-1)/4+1`` frames, ``/8`` spatial."""
    return torch.empty(1, 4, (frames - 1) // 4 + 1, height // 8, width // 8)


@pytest.mark.parametrize(
    "frames,height,width,tokens,cp,accepted",
    [
        (81, 480, 832, 32_760, 8, True),
        (81, 480, 832, 32_760, 16, False),
        (81, 720, 1280, 75_600, 16, True),
        (81, 720, 1280, 75_600, 8, True),
        (81, 720, 1280, 75_600, 32, False),
    ],
    ids=["480p81f-cp8", "480p81f-cp16", "720p81f-cp16", "720p81f-cp8", "720p81f-cp32"],
)
def test_wan_video_tokens_against_the_cp_degree(frames, height, width, tokens, cp, accepted):
    from primus.backends.diffusion.diffusers.attention import cp as cpmod

    m = _pretend_cp(tiny(), ulysses=cp)
    latents = _latents(frames, height, width)
    assert m.video_tokens(latents) == tokens
    if accepted:
        cpmod.require_even_split(m, video_tokens=m.video_tokens(latents))
        return
    cond = {"encoder_hidden_states": torch.randn(1, TEXT_LEN, CFG["text_dim"])}
    with pytest.raises(cpmod.ContextParallelUnsupported, match=rf"video_tokens={tokens} .*divisible by {cp}"):
        m.predict(latents, torch.rand(1), cond)  # refused before the forward runs


def test_wan_ring_and_ulysses_degrees_multiply_in_the_sequence_check():
    """2D CP: the sequence splits over ulysses x ring ranks."""
    from primus.backends.diffusion.diffusers.attention import cp as cpmod

    m = _pretend_cp(tiny(), ulysses=8, ring=2)
    cond = {"encoder_hidden_states": torch.randn(1, TEXT_LEN, CFG["text_dim"])}
    with pytest.raises(cpmod.ContextParallelUnsupported, match=r"video_tokens=32760 .*divisible by 16"):
        m.predict(_latents(81, 480, 832), torch.rand(1), cond)


def test_wan_without_cp_any_token_count_runs():
    m = tiny()
    cond = {"encoder_hidden_states": torch.randn(1, TEXT_LEN, CFG["text_dim"])}
    out = m.predict(torch.randn(1, 4, 1, 6, 6), torch.rand(1), cond)  # 9 tokens
    assert out.shape == (1, 4, 1, 6, 6)


@pytest.mark.parametrize(
    "ulysses,divides", [(2, True), (4, True), (5, True), (8, True), (16, False), (3, False)]
)
def test_ulysses_degree_against_a_forty_head_wan(monkeypatch, ulysses, divides):
    """Wan 14B and A14B have 40 heads: Ulysses 8 fits, 16 does not (the head check runs before any mesh)."""
    from primus.backends.diffusion.diffusers.attention import cp as cpmod

    cfg = {**CFG, "num_attention_heads": 40, "attention_head_dim": 2, "num_layers": 1}
    m = PrimusWanTransformer(**cfg)

    def past_the_head_check(*args, **kwargs):
        raise RuntimeError("reached the mesh")

    monkeypatch.setattr(cpmod, "_parallel_root_mesh", past_the_head_check)
    if divides:
        with pytest.raises(RuntimeError, match="reached the mesh"):
            cpmod.enable_context_parallel(m, ulysses)
    else:
        with pytest.raises(
            cpmod.ContextParallelUnsupported,
            match=rf"Ulysses degree \({ulysses}\) must divide .*heads \(40\)",
        ):
            cpmod.enable_context_parallel(m, ulysses)
