###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Mochi-1 on the diffusers path: hooks, timestep/sign convention, conditioning, stock-diffusers parity, refusals, LoRA,
fp8 swap, training through the trainer and export (CPU, tiny random configs; no released weights)."""

import inspect
import re

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("peft")

from diffusers import MochiTransformer3DModel  # noqa: E402

from primus.backends.diffusion.diffusers import registry  # noqa: E402
from primus.backends.diffusion.diffusers.attention import cp as cp_lib  # noqa: E402
from primus.backends.diffusion.diffusers.engine import (  # noqa: E402
    DiffusersEngine,
    EngineConfig,
    LoraConfig,
)
from primus.backends.diffusion.diffusers.metrics import flops as flops_lib  # noqa: E402
from primus.backends.diffusion.diffusers.models.mochi.model import (  # noqa: E402
    LATENTS_MEAN,
    LATENTS_STD,
    PrimusMochiTransformer,
)
from tests.unit_tests.backends.diffusion.diffusers.models import (  # noqa: E402
    breadth_common as bc,
)
from tests.unit_tests.backends.diffusion.diffusers.models import (  # noqa: E402
    checkpoint_edit as ckpt,
)

CFG = dict(
    patch_size=2, num_attention_heads=3, attention_head_dim=16, num_layers=2, pooled_projection_dim=48,
    in_channels=12, text_embed_dim=32, time_embed_dim=16,
)  # fmt: skip


def tiny(seed=0):
    torch.manual_seed(seed)
    return PrimusMochiTransformer(**CFG)


def raw_batch(i=0, b=2, f=2, h=4, w=4, text=5, masked=False):
    g = torch.Generator().manual_seed(i)
    out = {
        "latents": torch.randn(b, CFG["in_channels"], f, h, w, generator=g),
        "prompt_embeds": torch.randn(b, text, CFG["text_embed_dim"], generator=g),
    }
    if masked:
        out["prompt_attention_mask"] = torch.tensor([[1, 1, 1, 0, 0]] * b)
    return out


def batch(model, i=0, **kw):
    x, cond = model.conditioning_adapter().adapt(raw_batch(i, **kw))
    return x, torch.full((x.shape[0],), 0.3), cond


def stock_forward(stock, x, timestep, cond):
    return stock(
        hidden_states=x, encoder_hidden_states=cond["encoder_hidden_states"], timestep=timestep,
        encoder_attention_mask=cond["encoder_attention_mask"], return_dict=False,
    )[0]  # fmt: skip


def test_registered_and_capabilities():
    assert registry.get_by_name("mochi").primus_cls is PrimusMochiTransformer
    assert registry.lookup(MochiTransformer3DModel).name == "mochi"
    m = tiny()
    registry.validate_requests(m, {"lora": True})
    for unsupported in ({"cp": 2}, {"fp8": True}, {"mx": True}, {"tp": 2}, {"ep": 2}):
        with pytest.raises(registry.RegistryError):
            registry.validate_requests(m, unsupported)
    caps = PrimusMochiTransformer.capabilities
    assert caps.lora
    assert not (caps.fp8 or caps.cp or caps.mx or caps.tp or caps.ep or caps.pp or caps.varlen)


def test_fp8_is_withheld_and_a_request_names_the_capability():
    """No gradient check against the real Primus-Turbo FP8 linear has run: ``fp8`` is not declared, so a ``linear: fp8``
    or ``attention.backend: fp8`` request is refused at config validation with the capability named."""
    with pytest.raises(registry.RegistryError, match=r"does not declare support for: fp8 \(declares: lora\)"):
        registry.validate_requests(PrimusMochiTransformer, {"fp8": True})
    with pytest.raises(
        ValueError, match=r"needs capabilities\.fp8=True, which PrimusMochiTransformer does not declare"
    ):
        bc.fp8_swap(tiny(), declare_fp8=False)  # the swap itself refuses too


def test_no_cp_plan_so_context_parallel_is_refused():
    m = tiny()
    assert m.cp_plan() is None
    with pytest.raises(cp_lib.ContextParallelUnsupported, match="does not declare"):
        cp_lib.enable_context_parallel(m, 2)
    with pytest.raises(cp_lib.ContextParallelUnsupported, match="no context-parallel plan"):
        cp_lib.resolve_plan(m)


def test_wrap_and_checkpoint_units():
    m = tiny()
    assert m.fsdp_wrap_units() == list(m.transformer_blocks) and len(m.fsdp_wrap_units()) == CFG["num_layers"]
    assert m.activation_checkpoint_units() == m.fsdp_wrap_units()


def test_predict_matches_stock_with_the_reversed_timestep_and_negated_output():
    m = tiny().eval()
    stock = MochiTransformer3DModel(**CFG).eval()
    stock.load_state_dict(m.state_dict())
    x, t, cond = batch(m)
    with torch.no_grad():
        got = m.predict(x, t, cond)
        want = -stock_forward(stock, x, (1 - t) * 1000, cond)
        other = stock_forward(stock, x, t * 1000, cond)  # the un-reversed convention differs
    assert torch.equal(got, want) and got.shape == x.shape
    assert not torch.allclose(-got, other, atol=1e-4)


def test_timestep_is_per_sample_and_changes_the_output():
    m = tiny().eval()
    x, _, cond = batch(m)
    with torch.no_grad():
        a = m.predict(x, torch.tensor([0.2, 0.8]), cond)
        b = m.predict(x, torch.tensor([0.8, 0.2]), cond)
        c = m.predict(x, torch.tensor([0.2, 0.2]), cond)
    assert torch.allclose(a[0], c[0], atol=1e-5) and not torch.allclose(a[1], c[1], atol=1e-4)
    assert not torch.allclose(a, b)


def test_normalize_roundtrip_and_stats():
    m = tiny()
    z = torch.zeros(1, 12, 1, 2, 2)
    n = m.normalize_latents(z)
    assert n[0, 7, 0, 0, 0] == pytest.approx(0.09346305707025976 / 1.3720942357788521, rel=1e-5)
    assert torch.allclose(m.denormalize_latents(n), z, atol=1e-6)
    x = torch.randn(2, 12, 2, 3, 3)
    assert torch.allclose(m.denormalize_latents(m.normalize_latents(x)), x, atol=1e-5)
    assert len(LATENTS_MEAN) == len(LATENTS_STD) == 12
    with pytest.raises(ValueError, match="no latent statistics"):
        m.normalize_latents(torch.zeros(1, 4, 1, 2, 2))


def test_normalize_applies_the_vae_scaling_factor_as_the_pipeline_does():
    """``(x - mean) * scaling_factor / std``; the pipeline's decode step is ``x * std / scaling_factor + mean``."""
    m = tiny()
    assert m.vae_scaling_factor == 1.0
    x = torch.randn(2, 12, 2, 3, 3)
    mean = torch.tensor(LATENTS_MEAN).view(1, -1, 1, 1, 1)
    std = torch.tensor(LATENTS_STD).view(1, -1, 1, 1, 1)
    plain = m.normalize_latents(x)
    assert torch.allclose(plain, (x - mean) / std, atol=1e-6)
    m.vae_scaling_factor = 1.15258426
    scaled = m.normalize_latents(x)
    assert torch.allclose(scaled, (x - mean) * 1.15258426 / std, atol=1e-5)
    assert torch.allclose(scaled, plain * 1.15258426, atol=1e-5)
    assert torch.allclose(m.denormalize_latents(scaled), x, atol=1e-5)
    assert torch.allclose(m.denormalize_latents(plain), plain * std / 1.15258426 + mean, atol=1e-5)
    # the adapter of a raw-posterior dataset goes through the same scaling
    b = raw_batch()
    normalized, _ = m.conditioning_adapter(normalize_latents=True).adapt(b)
    assert torch.allclose(normalized, m.normalize_latents(b["latents"]))


def test_load_reads_the_vae_scaling_factor_of_a_pipeline_directory(tmp_path):
    pipe = tmp_path / "pipe"
    tiny().save_pretrained(pipe / "transformer")
    (pipe / "model_index.json").write_text("{}")
    path = {"load_from_pretrained_path": str(pipe)}
    assert PrimusMochiTransformer.load(path).vae_scaling_factor == 1.0  # no vae/config.json: the default
    (pipe / "vae").mkdir()
    (pipe / "vae" / "config.json").write_text('{"scaling_factor": 2.0}')
    assert PrimusMochiTransformer.load(path).vae_scaling_factor == 2.0
    (pipe / "vae" / "config.json").write_text("{}")  # a VAE config without the key: the diffusers default
    assert PrimusMochiTransformer.load(path).vae_scaling_factor == 1.0
    # a bare transformer directory has no VAE next to it; random init has none either
    bare = tmp_path / "bare"
    tiny().save_pretrained(bare)
    assert PrimusMochiTransformer.load({"load_from_pretrained_path": str(bare)}).vae_scaling_factor == 1.0
    assert PrimusMochiTransformer.load({"arch": CFG}).vae_scaling_factor == 1.0


def test_latent_stats_equal_the_stock_vae_defaults():
    from diffusers import AutoencoderKLMochi

    params = inspect.signature(AutoencoderKLMochi.__init__).parameters
    assert list(params["latents_mean"].default) == LATENTS_MEAN
    assert list(params["latents_std"].default) == LATENTS_STD


def test_conditioning_adapter():
    m = tiny()
    x, cond = m.conditioning_adapter().adapt(raw_batch())
    assert x.shape == (2, 12, 2, 4, 4) and cond["encoder_attention_mask"].dtype == torch.bool
    assert cond["encoder_attention_mask"].all()  # absent mask: every token valid
    _, cond = m.conditioning_adapter().adapt(raw_batch(masked=True))
    assert cond["encoder_attention_mask"].tolist() == [[True, True, True, False, False]] * 2
    b = raw_batch()
    alias = {**b, "text_mask": torch.ones(2, 5)}
    assert m.conditioning_adapter().adapt(alias)[1]["encoder_attention_mask"].dtype == torch.bool
    img, _ = m.conditioning_adapter().adapt(
        {**b, "latents": b["latents"][:, :, 0]}
    )  # [B, C, H, W]: one frame
    assert img.shape == (2, 12, 1, 4, 4)
    normalized, _ = m.conditioning_adapter(normalize_latents=True).adapt(b)
    assert torch.allclose(normalized, m.normalize_latents(b["latents"]))


def test_conditioning_adapter_refusals():
    ad = tiny().conditioning_adapter()
    with pytest.raises(ValueError, match="Mochi latents"):
        ad.adapt({**raw_batch(), "latents": torch.zeros(2, 4, 2, 4, 4)})
    with pytest.raises(ValueError, match="Mochi latents"):
        ad.adapt({**raw_batch(), "latents": torch.zeros(12, 4)})
    with pytest.raises(ValueError, match="prompt_embeds"):
        ad.adapt({**raw_batch(), "prompt_embeds": torch.zeros(2, 5, 3)})
    with pytest.raises(ValueError, match="mask"):
        ad.adapt({**raw_batch(), "prompt_attention_mask": torch.ones(2, 4)})


def test_masked_text_tokens_do_not_matter():
    m = tiny().eval()
    b = raw_batch(masked=True)
    x, cond = m.conditioning_adapter().adapt(b)
    b2 = {**b, "prompt_embeds": b["prompt_embeds"].clone()}
    b2["prompt_embeds"][:, 3:] = 100.0  # padded positions
    _, cond2 = m.conditioning_adapter().adapt(b2)
    t = torch.full((2,), 0.5)
    with torch.no_grad():
        assert torch.allclose(m.predict(x, t, cond), m.predict(x, t, cond2), atol=1e-4)


def test_gradients_are_finite():
    m = tiny()
    x, t, cond = batch(m)
    bc.assert_grads_finite(m, x, t, cond)


def test_checkpoint_loads_in_stock_diffusers_and_back(tmp_path):
    m = tiny().eval()
    m.save_pretrained(tmp_path / "ckpt")
    stock = MochiTransformer3DModel.from_pretrained(tmp_path / "ckpt").eval()
    primus = PrimusMochiTransformer.load({"load_from_pretrained_path": str(tmp_path / "ckpt")}).eval()
    x, t, cond = batch(m)
    with torch.no_grad():
        a = -stock_forward(stock, x, (1 - t) * 1000, cond)
        assert torch.equal(a, primus.predict(x, t, cond)) and torch.equal(a, m.predict(x, t, cond))
    assert isinstance(primus, PrimusMochiTransformer)


@pytest.mark.parametrize("layout", ["single", "sharded"])
def test_load_refuses_a_missing_or_an_unexpected_key(tmp_path, layout):
    stock = MochiTransformer3DModel(**CFG)
    ckpt.check_strict_load(
        lambda path: PrimusMochiTransformer.load({"load_from_pretrained_path": path}), stock, tmp_path, layout
    )


def test_load_picks_the_transformer_subfolder_and_refuses_bad_config(tmp_path):
    tiny().save_pretrained(tmp_path / "pipe" / "transformer")
    (tmp_path / "pipe" / "model_index.json").write_text("{}")
    assert isinstance(
        PrimusMochiTransformer.load({"load_from_pretrained_path": str(tmp_path / "pipe")}),
        PrimusMochiTransformer,
    )
    with pytest.raises(ValueError, match="load_from_pretrained_path"):
        PrimusMochiTransformer.load({})
    with pytest.raises(ValueError, match="random init"):
        PrimusMochiTransformer.load({"load_from_pretrained_path": "/x", "arch": CFG})
    with pytest.raises(ValueError, match="random init"):
        PrimusMochiTransformer.load({"load_from_pretrained_path": "/x", "seed": 1})


def test_load_random_init_is_seeded():
    a = PrimusMochiTransformer.load({"arch": CFG, "seed": 3}).state_dict()
    b = PrimusMochiTransformer.load({"arch": CFG, "seed": 3}).state_dict()
    c = PrimusMochiTransformer.load({"arch": CFG, "seed": 4}).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a) and any(not torch.equal(a[k], c[k]) for k in a)
    m = PrimusMochiTransformer.load({"arch": CFG}, torch_dtype=torch.bfloat16)
    assert next(m.parameters()).dtype == torch.bfloat16


def test_quant_filters_select_block_linears_only():
    m = tiny()
    expected = {n for n in bc.linears(m) if m.quant_filters().matches(n)}
    swapped, report = bc.fp8_swap(m)
    assert swapped == expected and expected != set(bc.linears(m)) and report.total == len(expected)
    assert all(n.startswith("transformer_blocks.") for n in swapped)
    assert not any("norm" in n for n in swapped)
    for n in ("proj_out", "time_embed.timestep_embedder.linear_1", "time_embed.caption_proj"):
        assert n in bc.linears(m) and n not in swapped
    assert any(".attn1." in n for n in swapped) and any(".ff." in n for n in swapped)
    x, t, cond = batch(m)
    bc.FakeLinear.calls = 0
    m.predict(x, t, cond)
    assert bc.FakeLinear.calls == len(expected)


def test_flops_rules_match_real_modules_and_scale():
    m = tiny()
    x, t, cond = batch(m)
    f = m.flops_per_sample(x, cond)
    assert f > 0 and f == m.flops_per_sample(x, cond)
    x2, _, cond2 = batch(m, f=4)  # twice the video tokens
    assert 1.5 * f < m.flops_per_sample(x2, cond2) < 2 * f
    _, _, cond3 = batch(m, text=11)
    assert m.flops_per_sample(x, cond3) > f
    patterns = re.findall(
        r'\("([^"]+)", (?:1|txt)\)', inspect.getsource(PrimusMochiTransformer.flops_per_sample)
    )
    assert len(patterns) == 10
    names = [n for n, _ in m.named_modules()]
    for pat in patterns:
        assert any(flops_lib._matches(flops_lib._clean(n), pat) for n in names), pat


def test_flops_equal_an_independent_hand_count():
    m = tiny()
    x, t, cond = batch(m, f=2, h=4, w=8, text=5)
    n, txt = 2 * 2 * 4, 5  # frames * (H / 2) * (W / 2)
    total = 0
    for name, mod in m.named_modules():
        if isinstance(mod, torch.nn.Linear):
            pos = n
            if name.startswith("time_embed.timestep_embedder") or name in (
                "time_embed.pooler.to_q",
                "time_embed.pooler.to_out",
            ):
                pos = 1
            elif name in ("time_embed.pooler.to_kv", "time_embed.caption_proj"):
                pos = txt
            elif name == "norm_out.linear" or ".norm1." in name or ".norm1_context." in name:
                pos = 1
            elif ".attn1.add_" in name or "to_add_out" in name or ".ff_context." in name:
                pos = txt
            total += 3 * 2 * mod.in_features * mod.out_features * pos
        elif isinstance(mod, torch.nn.Conv2d):  # the patch embedding: one output position per image token
            total += 3 * 2 * mod.in_channels * 4 * mod.out_channels * n
    total += (
        3 * CFG["num_layers"] * 4 * (n + txt) ** 2 * CFG["num_attention_heads"] * CFG["attention_head_dim"]
    )
    assert m.flops_per_sample(x, cond) == total


def test_lora_trains_only_the_adapter():
    eng = DiffusersEngine(tiny(), EngineConfig(lr=1e-2, lora=LoraConfig(rank=4)))
    eng.initialize()
    trainable = [n for n, p in eng.module.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n in trainable)
    x, t, cond = batch(tiny())
    before = {n: p.detach().clone() for n, p in eng.module.named_parameters()}
    eng.optimizer_zero_grad()

    def loss_fn(outputs, b):
        return torch.nn.functional.mse_loss(outputs.prediction.float(), b["target"]), {}

    eng.forward_backward_batch(
        {"noisy_latents": x, "timesteps": t, "conditioning": cond, "target": torch.randn_like(x)}, loss_fn
    )
    eng.optimizer_step()
    moved = [n for n, p in eng.module.named_parameters() if not torch.equal(p, before[n])]
    assert moved and all("lora_" in n for n in moved)


def test_trains_with_falling_loss_through_the_trainer_and_exports(tmp_path, fresh_options):
    model = tiny()
    losses, trainer, out = bc.run_trainer(tmp_path, "mochi", model, lambda i: raw_batch(i, masked=True))
    assert len(losses) == 30 and all(torch.isfinite(torch.tensor(v)) for v in losses)
    assert sum(losses[-10:]) < sum(losses[:10])
    stock = MochiTransformer3DModel.from_pretrained(out / "final")  # the export loads in stock diffusers
    assert isinstance(stock, MochiTransformer3DModel)
    x, t, cond = batch(model, masked=True)
    with torch.no_grad():
        trained = trainer.engine._base_model().eval().cpu()  # the trainer leaves it on the GPU of a GPU node
        got = -stock_forward(stock.eval(), x, (1 - t) * 1000, cond)
        assert torch.allclose(got, trained.predict(x, t, cond), atol=1e-4)


def test_trains_through_the_in_tree_synthetic_latents_source(tmp_path, fresh_options):
    model = tiny()
    shape = dict(latent_c=12, latent_t=2, latent_h=4, latent_w=4, text_len=5, text_dim=CFG["text_embed_dim"])
    losses, _, _ = bc.run_trainer(tmp_path, "mochi", model, None, steps=3, synthetic=shape)
    assert len(losses) == 3 and all(torch.isfinite(torch.tensor(v)) for v in losses)


def test_attention_backends_other_than_native_are_refused():
    m = tiny()
    for backend in ("flash", "fp8", "_flash_3", "aiter"):
        with pytest.raises(ValueError, match="Mochi-1 cannot use the attention backend"):
            m.set_attention_backend(backend)
    m.set_attention_backend("native")  # the processor's own SDPA: allowed


def test_fp8_attention_request_fails_at_setup(fresh_options, monkeypatch):
    """The trainer turns ``primus_diffusion_attention.backend: fp8`` into an fp8 request plus this hook; on Mochi the
    hook must raise instead of reporting FP8 attention while SDPA runs."""
    from primus.backends.diffusion.diffusers.attention import diffusers_backend as db
    from primus.backends.diffusion.diffusers.attention import turbo

    fresh_options.load({"primus_diffusion_attention": {"backend": "fp8"}})
    monkeypatch.setattr(
        db, "install_turbo_attention", lambda *a, **k: True
    )  # no kernel on CPU: only the seam
    with pytest.raises(ValueError, match="Mochi-1 cannot use the attention backend"):
        turbo.AttentionBuildHook().apply(tiny(), None)


def test_key_unset_records_sdpa_for_mochi_whatever_the_default_is(fresh_options, monkeypatch):
    """Mochi's processor calls torch SDPA directly (``attention_dispatch = False``): with the backend key unset the run
    records ``sdpa`` for it even when the default is ``flash`` and Turbo is usable; a model that dispatches on the
    backend still gets the default."""
    from diffusers.models import attention_dispatch as ad

    from primus.backends.diffusion.diffusers.attention import diffusers_backend as db
    from primus.backends.diffusion.diffusers.attention import turbo

    # a flash default needs the package flag: set it here so the test does not depend on flash_attn being installed
    monkeypatch.setattr(ad, "_CAN_USE_FLASH_ATTN", True, raising=False)
    monkeypatch.setattr(turbo, "DEFAULT_BACKEND", "flash")
    monkeypatch.setattr(db, "check_turbo_attention", lambda fp8=False: None)  # a usable Turbo
    installs = []
    monkeypatch.setattr(db, "install_turbo_attention", lambda *a, **k: installs.append(a) or True)
    m = tiny()
    assert PrimusMochiTransformer.attention_dispatch is False
    assert turbo.configured_backend(m) == turbo.configured_backend(PrimusMochiTransformer) == "sdpa"
    assert turbo.installed_backend(m) == "sdpa"  # before the hook ran: the setup readers agree with the hook
    turbo.AttentionBuildHook().apply(m, None)
    assert turbo.installed_backend() == "sdpa"
    assert installs == []  # nothing installed, no set_attention_backend call
    turbo.reset_installed()
    assert turbo.configured_backend(object()) == "flash"  # no opt-out: the default stands
    turbo.AttentionBuildHook().apply(object(), None)
    assert turbo.installed_backend() == "flash" and len(installs) == 1


def test_explicit_flash_on_mochi_still_fails_loudly(fresh_options, monkeypatch):
    """The opt-out covers the unset key only: an explicit ``backend: flash`` is not silenced."""
    from primus.backends.diffusion.diffusers.attention import diffusers_backend as db
    from primus.backends.diffusion.diffusers.attention import turbo

    fresh_options.load({"primus_diffusion_attention": {"backend": "flash"}})
    # no kernel on CPU: only the seam
    monkeypatch.setattr(db, "install_turbo_attention", lambda *a, **k: True)
    m = tiny()
    assert turbo.configured_backend(m) == "flash"
    with pytest.raises(ValueError, match="Mochi-1 cannot use the attention backend"):
        turbo.AttentionBuildHook().apply(m, None)
    assert turbo._installed is None  # nothing is recorded as installed


def test_adapter_reads_the_in_tree_text_mask_key():
    """The in-tree data sources name the text mask ``text_mask`` (``prompt_attention_mask`` is the diffusers name)."""
    ad = tiny().conditioning_adapter()
    raw = raw_batch()
    mask = torch.tensor([[1, 1, 1, 0, 0]] * 2, dtype=torch.bool)
    _, cond = ad.adapt({**raw, "text_mask": mask})
    assert torch.equal(cond["encoder_attention_mask"], mask)


def test_a_latent_cache_mask_comes_from_the_non_zero_rows_so_raw_padding_rows_count_as_text():
    """The ``latents`` source derives the text mask from the non-zero rows (``collate_text``). A cache that zero-pads its
    prompts gets the right mask. One that kept the encoder's own padding rows, which are not zero, gets an all-true mask
    and the padded positions are attended to; nothing can tell such a row from a real one, so the guide says which
    format a cache must have."""
    from primus.backends.diffusion.diffusers.data.latents import collate_text

    g = torch.Generator().manual_seed(5)
    dim = CFG["text_embed_dim"]
    short, long = torch.randn(3, dim, generator=g), torch.randn(5, dim, generator=g)
    _, mask = collate_text([short, long])  # zero-padded by the collate
    assert mask.tolist() == [[True] * 3 + [False] * 2, [True] * 5]
    raw_padding = torch.cat([short, torch.randn(2, dim, generator=g)])  # the encoder's padding rows: not zero
    _, mask = collate_text([raw_padding, long])
    assert bool(mask.all())
    _, cond = (
        tiny()
        .conditioning_adapter()
        .adapt({**raw_batch(), "text_mask": mask, "prompt_embeds": torch.randn(2, 5, dim, generator=g)})
    )
    assert bool(cond["encoder_attention_mask"].all())


@pytest.mark.parametrize("decode", ["flux", "wan"])
def test_validation_decode_is_refused_at_the_start_for_mochi(fresh_options, decode):
    """Mochi-1 has no decode family (``wan`` is the Wan pipeline, ``flux`` the FLUX.1 one): refused at the start, not at
    the first validation sample."""
    from types import SimpleNamespace

    from primus.backends.diffusion.diffusers import components, options
    from primus.backends.diffusion.diffusers.generate.validation import (
        SECTION,
        ValidationSampler,
    )

    components.load_all()
    options.load({SECTION: {"every_n_steps": 2, "pipeline_path": "/unused", "decode": decode}})
    options.validate()
    trainer = SimpleNamespace(engine=SimpleNamespace(_pmesh=lambda: None, _base_model=lambda: tiny()))
    with pytest.raises(ValueError, match=rf"decode: {decode} is not supported for PrimusMochiTransformer"):
        ValidationSampler().on_train_begin(trainer)
