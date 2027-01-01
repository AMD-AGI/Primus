###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Qwen-Image on the diffusers path: hooks, packing, conditioning, stock-diffusers parity, training (CPU, tiny)."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("peft")

from diffusers import QwenImageTransformer2DModel  # noqa: E402
from diffusers.pipelines.qwenimage.pipeline_qwenimage import (  # noqa: E402
    QwenImagePipeline,
)

from primus.backends.diffusion.diffusers import registry  # noqa: E402
from primus.backends.diffusion.diffusers.args import DiffusersArgBuilder  # noqa: E402
from primus.backends.diffusion.diffusers.models.qwen_image.model import (  # noqa: E402
    PrimusQwenImageTransformer,
)
from primus.backends.diffusion.diffusers.trainer import (  # noqa: E402
    CallableSource,
    DiffusersTrainer,
    data_source,
    register_data_source,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)

CFG = tm.QWEN_CONFIG


def tiny(seed=0):
    torch.manual_seed(seed)
    return PrimusQwenImageTransformer(**CFG)


def raw_batch(b=2, seed=0, h=8, w=8):
    """A dataset batch: VAE latents [B,16->4,1,H,W] (out_channels=4 in the tiny config), text, mask."""
    g = torch.Generator().manual_seed(seed)
    ch = CFG["out_channels"]
    return {
        "latents": torch.randn(b, ch, 1, h, w, generator=g),
        "prompt_embeds": torch.randn(b, 6, CFG["joint_attention_dim"], generator=g),
        "prompt_embeds_mask": torch.ones(b, 6, dtype=torch.long),
    }


def test_registered_and_hooks():
    assert registry.get_by_name("qwen_image").primus_cls is PrimusQwenImageTransformer
    m = tiny()
    assert len(m.fsdp_wrap_units()) == CFG["num_layers"]
    registry.validate_requests(m, {"fp8": True, "lora": True})
    for unsupported in ({"mx": True}, {"ep": 2}):  # cp is declared (tests/qwen_image/test_cp_qwen_image.py)
        with pytest.raises(registry.RegistryError):
            registry.validate_requests(m, unsupported)
    flt = m.quant_filters()
    names = [n for n, mod in m.named_modules() if isinstance(mod, torch.nn.Linear) and flt.matches(n)]
    assert names and all(n.startswith("transformer_blocks.") for n in names)
    assert not any("_mod" in n or "norm" in n for n in names)
    assert not flt.matches("proj_out") and not flt.matches("img_in")


def test_pack_matches_the_pipeline_and_roundtrips():
    m = tiny()
    x = torch.randn(2, 4, 1, 8, 6)
    packed = m.pack_latents(x)
    ref = QwenImagePipeline._pack_latents(x.squeeze(2), 2, 4, 8, 6)
    assert torch.equal(packed, ref) and packed.shape == (2, 12, 16)
    cond = {"img_shapes": [[(1, 4, 3)]] * 2}
    assert torch.equal(m.unpack_latents(packed, cond), x)
    # the pipeline's own unpack agrees (vae_scale_factor 8: image 64x48 -> latent 8x6)
    assert torch.equal(QwenImagePipeline._unpack_latents(packed, 64, 48, 8), x)
    with pytest.raises(ValueError, match="even"):
        m.pack_latents(torch.randn(1, 4, 1, 3, 4))


def test_normalize_roundtrip_and_stats():
    m = tiny()
    z = torch.zeros(1, 16, 1, 2, 2)
    n = m.normalize_latents(z)
    assert n[0, 15, 0, 0, 0] == pytest.approx(0.2921 / 1.9160, rel=1e-3)  # AutoencoderKLQwenImage's last std
    assert torch.allclose(m.denormalize_latents(n), z, atol=1e-6)
    with pytest.raises(ValueError, match="no latent statistics"):
        m.normalize_latents(torch.zeros(1, 4, 1, 2, 2))


def test_conditioning_adapter():
    m = tiny()
    batch = raw_batch(h=8, w=6)
    lat, cond = m.conditioning_adapter().adapt(batch)
    assert lat.shape == (2, 12, 16) and cond["img_shapes"] == [[(1, 4, 3)]] * 2
    assert cond["encoder_hidden_states_mask"] is None  # all valid -> no mask, as the pipeline does
    padded = {**batch, "prompt_embeds_mask": torch.tensor([[1, 1, 1, 0, 0, 0]] * 2)}
    _, cond = m.conditioning_adapter().adapt(padded)
    assert torch.equal(cond["encoder_hidden_states_mask"], padded["prompt_embeds_mask"])
    del batch["prompt_embeds_mask"]
    _, cond = m.conditioning_adapter().adapt({**batch, "latents": batch["latents"].squeeze(2)})
    assert cond["encoder_hidden_states_mask"] is None
    with pytest.raises(ValueError, match="width"):
        m.conditioning_adapter().adapt({**batch, "prompt_embeds": torch.zeros(2, 6, 3)})
    big = {**raw_batch(), "latents": torch.zeros(1, 16, 1, 4, 4)}
    tm_adapter = PrimusQwenImageTransformer(**{**CFG, "out_channels": 16}).conditioning_adapter(True)
    lat_n, _ = tm_adapter.adapt({**big, "prompt_embeds": big["prompt_embeds"][:1]})
    assert tm_adapter.normalize_fn is not None and lat_n.shape == (1, 4, 64)


def test_predict_matches_stock_diffusers():
    m = tiny().eval()
    stock = QwenImageTransformer2DModel(**CFG).eval()
    stock.load_state_dict(m.state_dict())
    x, t, cond = tm.qwen_batch()
    with torch.no_grad():
        got = m.predict(x, t, cond)
        want = stock(
            hidden_states=x,
            timestep=t,
            encoder_hidden_states=cond["encoder_hidden_states"],
            encoder_hidden_states_mask=cond["encoder_hidden_states_mask"],
            img_shapes=cond["img_shapes"],
            return_dict=False,
        )[0]
    assert torch.equal(got, want)  # timestep goes through unscaled, as the pipeline feeds it
    assert got.shape == x.shape[:2] + (CFG["patch_size"] ** 2 * CFG["out_channels"],)


def test_checkpoint_loads_in_stock_diffusers(tmp_path):
    m = tiny().eval()
    m.save_pretrained(tmp_path / "ckpt")
    stock = QwenImageTransformer2DModel.from_pretrained(tmp_path / "ckpt").eval()
    primus = PrimusQwenImageTransformer.load({"load_from_pretrained_path": str(tmp_path / "ckpt")}).eval()
    x, t, cond = tm.qwen_batch()
    with torch.no_grad():
        a = stock(
            hidden_states=x,
            timestep=t,
            encoder_hidden_states=cond["encoder_hidden_states"],
            encoder_hidden_states_mask=cond["encoder_hidden_states_mask"],
            img_shapes=cond["img_shapes"],
            return_dict=False,
        )[0]
        assert torch.equal(a, primus.predict(x, t, cond)) and torch.equal(a, m.predict(x, t, cond))


def test_load_picks_the_transformer_subfolder_of_a_pipeline_dir(tmp_path):
    m = tiny()
    m.save_pretrained(tmp_path / "pipe" / "transformer")
    (tmp_path / "pipe" / "model_index.json").write_text("{}")
    loaded = PrimusQwenImageTransformer.load({"load_from_pretrained_path": str(tmp_path / "pipe")})
    assert isinstance(loaded, PrimusQwenImageTransformer)
    with pytest.raises(ValueError, match="required"):
        PrimusQwenImageTransformer.load({})


@pytest.fixture
def qwen_source():
    def factory(model, config):
        adapter = model.conditioning_adapter()
        return CallableSource(
            lambda i: dict(zip(("latents", "conditioning"), adapter.adapt(raw_batch(seed=i % 2))))
        )

    from primus.backends.diffusion.diffusers import components

    components.load_all()  # the real sources register once; the snapshot below must include them
    saved = dict(data_source._SOURCES)
    register_data_source("tiny-qwen", factory)
    yield
    data_source._SOURCES.clear()
    data_source._SOURCES.update(saved)


def test_trains_with_falling_loss_through_the_trainer(tmp_path, fresh_options, qwen_source):
    tiny().save_pretrained(tmp_path / "model")
    params = {
        "model": {
            "name": "qwen_image",
            "impl": "diffusers",
            "config": {"load_from_pretrained_path": str(tmp_path / "model")},
        },
        "training": {"steps": 30, "output_dir": str(tmp_path / "out"), "save_steps": 30},
        "data": {"source": "tiny-qwen"},
        "optimizer": {"lr": 3e-3},
        "primus_diffusion_objective": {"timestep_scheme": "uniform"},
    }
    b = DiffusersArgBuilder()
    b.update(params)
    t = DiffusersTrainer.__new__(DiffusersTrainer)
    t.backend_args, t.loop, t.engine = b.finalize(), None, None
    t.setup()
    t.init()
    t.train()
    losses = [h["loss"] if isinstance(h, dict) else h for h in t.loop.history]
    assert len(losses) == 30 and all(map(lambda v: v == v, losses))
    assert sum(losses[-10:]) < sum(losses[:10])
    stock = QwenImageTransformer2DModel.from_pretrained(
        tmp_path / "out" / "final"
    )  # the export loads in stock diffusers
    assert isinstance(stock, QwenImageTransformer2DModel)


def test_unpack_accepts_flat_img_shapes():
    m = tiny()
    x = torch.randn(2, 4, 1, 8, 6)
    assert torch.equal(m.unpack_latents(m.pack_latents(x), {"img_shapes": [(1, 4, 3)] * 2}), x)


def test_mask_none_equals_all_ones_mask():
    m = tiny().eval()
    x, t, cond = tm.qwen_batch()
    with torch.no_grad():
        a = m.predict(x, t, cond)
        b = m.predict(x, t, {**cond, "encoder_hidden_states_mask": None})
    assert torch.allclose(a, b, atol=1e-6)


@pytest.mark.parametrize("flag", ["guidance_embeds", "use_additional_t_cond", "zero_cond_t"])
def test_load_rejects_unsupported_variants(tmp_path, flag):
    cfg = dict(CFG, **{flag: True})
    if flag == "guidance_embeds":
        cfg["guidance_embeds"] = True
    PrimusQwenImageTransformer(**cfg).save_pretrained(tmp_path / flag)
    with pytest.raises(ValueError, match=flag):
        PrimusQwenImageTransformer.load({"load_from_pretrained_path": str(tmp_path / flag)})


def _validation_trainer(model, **section):
    """What ``ValidationSampler.on_train_begin`` reads of a trainer: the engine's mesh and base model."""
    from types import SimpleNamespace

    from primus.backends.diffusion.diffusers import components, options
    from primus.backends.diffusion.diffusers.generate.validation import SECTION

    components.load_all()
    options.load({SECTION: {"every_n_steps": 2, "pipeline_path": "/unused", **section}})
    options.validate()
    return SimpleNamespace(engine=SimpleNamespace(_pmesh=lambda: None, _base_model=lambda: model))


@pytest.mark.parametrize("decode", ["flux", "wan"])
def test_validation_decode_is_refused_at_the_start_for_qwen_image(fresh_options, decode):
    """Qwen-Image has no decode family (``flux`` is FLUX.1's VAE and ``wan`` the Wan pipeline): the run is refused at the
    start, not with a VAE shape error at the first validation sample."""
    from primus.backends.diffusion.diffusers.generate.validation import (
        ValidationSampler,
    )

    with pytest.raises(
        ValueError, match=rf"decode: {decode} is not supported for PrimusQwenImageTransformer.*none"
    ):
        ValidationSampler().on_train_begin(_validation_trainer(tiny(), decode=decode))


def test_validation_without_decode_is_accepted_for_qwen_image(fresh_options):
    from primus.backends.diffusion.diffusers.generate.validation import (
        ValidationSampler,
    )

    ValidationSampler().on_train_begin(_validation_trainer(tiny()))  # latent files only
