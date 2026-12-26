###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""FLUX.2 / Klein on the diffusers path: hooks, packing, conditioning, stock-diffusers parity, refusals, LoRA, fp8 swap,
training through the trainer and export (CPU, tiny random configs; no released weights)."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("peft")

from diffusers import Flux2Pipeline, Flux2Transformer2DModel  # noqa: E402

from primus.backends.diffusion.diffusers import registry  # noqa: E402
from primus.backends.diffusion.diffusers.attention import cp as cp_lib  # noqa: E402
from primus.backends.diffusion.diffusers.engine import (  # noqa: E402
    DiffusersEngine,
    EngineConfig,
    LoraConfig,
)
from primus.backends.diffusion.diffusers.metrics import flops as flops_lib  # noqa: E402
from primus.backends.diffusion.diffusers.models.flux2.conditioning import (  # noqa: E402
    flux2_ids,
)
from primus.backends.diffusion.diffusers.models.flux2.model import (  # noqa: E402
    PrimusFlux2Transformer,
)
from tests.unit_tests.backends.diffusion.diffusers.models import (  # noqa: E402
    breadth_common as bc,
)
from tests.unit_tests.backends.diffusion.diffusers.models import (  # noqa: E402
    checkpoint_edit as ckpt,
)

# head_dim 16 = sum(axes_dims_rope); in_channels 16 = 4 * 4 VAE channels
DEV = dict(
    patch_size=1, in_channels=16, num_layers=2, num_single_layers=2, attention_head_dim=16, num_attention_heads=2,
    joint_attention_dim=24, timestep_guidance_channels=32, axes_dims_rope=(4, 4, 4, 4), guidance_embeds=True,
)  # fmt: skip
KLEIN = dict(DEV, guidance_embeds=False, num_layers=1, num_single_layers=2)  # Klein: no guidance embedder


def tiny(cfg=KLEIN, seed=0):
    torch.manual_seed(seed)
    return PrimusFlux2Transformer(**cfg)


def raw_batch(i=0, b=2, h=4, w=6, text=5, ch=16):
    g = torch.Generator().manual_seed(i)
    return {
        "latents": torch.randn(b, ch, h, w, generator=g),
        "prompt_embeds": torch.randn(b, text, DEV["joint_attention_dim"], generator=g),
    }


def batch(model, i=0, **kw):
    x, cond = model.conditioning_adapter().adapt(raw_batch(i, **kw))
    t = torch.full((x.shape[0],), 0.4)
    return x, t, cond


def stock_forward(stock, x, t, cond, guidance=None):
    return stock(
        hidden_states=x, timestep=t, guidance=guidance, encoder_hidden_states=cond["encoder_hidden_states"],
        img_ids=cond["img_ids"], txt_ids=cond["txt_ids"], return_dict=False,
    )[0]  # fmt: skip


def test_registered_and_capabilities():
    assert registry.get_by_name("flux2").primus_cls is PrimusFlux2Transformer
    assert registry.lookup(Flux2Transformer2DModel).name == "flux2"
    m = tiny()
    caps = PrimusFlux2Transformer.capabilities
    assert caps.cp and caps.fp8 and caps.lora and caps.mx and caps.mx_formats == ("mxfp8",)
    registry.validate_requests(m, {"cp": 2, "fp8": True, "mx": True, "mxfp8": True, "lora": True})
    for unsupported in ({"mxfp4": True}, {"mxfp6": True}, {"tp": 2}, {"ep": 2}):
        with pytest.raises(registry.RegistryError):
            registry.validate_requests(m, unsupported)
    assert not (caps.tp or caps.ep or caps.pp or caps.varlen)
    assert not caps.reference_objective_profiles


def test_fp8_and_mxfp8_are_declared_and_the_other_mx_formats_are_not():
    """``fp8`` (the linears) and ``mx`` with ``mx_formats=("mxfp8",)`` (MXFP8 linears only) are declared; the swaps run on
    the model's own capabilities, and a request for another MX format names the format and what the model declares. The
    attention backend ``fp8`` is refused separately (below)."""
    registry.validate_requests(PrimusFlux2Transformer, {"fp8": True})
    registry.validate_requests(
        PrimusFlux2Transformer, {"mx": True, "mxfp8": True}
    )  # what an MXFP8 recipe asks for
    swapped, _ = bc.fp8_swap(tiny(), declare_fp8=False)  # no capability patched in: the declaration is enough
    assert swapped
    for fmt in ("mxfp4", "mxfp6"):
        with pytest.raises(
            registry.RegistryError,
            match=rf"does not declare support for: {fmt} \(mx_formats: mxfp8\) \(declares: cp, fp8, mx \(mxfp8 only\), lora\)",
        ):
            registry.validate_requests(PrimusFlux2Transformer, {"mx": True, "mxfp8": True, fmt: True})


def test_an_mxfp8_recipe_is_accepted_and_an_mxfp4_recipe_is_refused_by_the_precision_hook():
    """Through ``apply_precision``, with the fake backend: an MXFP8 recipe swaps the block linears, and an MXFP4 recipe (as
    ``linear`` or as a group) is refused, naming the format it runs and the one FLUX.2 declares."""
    from primus.backends.diffusion.diffusers import options

    refusal = (
        r"runs MX GEMMs in mxfp4, and capabilities\.mx_formats of PrimusFlux2Transformer declares mxfp8 only"
    )
    try:
        options.load({"primus_diffusion_precision": {"linear": "mxfp8"}})
        report = bc.apply_precision(tiny(), bc.prec.Precision.from_options(), bc.FakeBackend())
        assert report.total > 0
        options.load({"primus_diffusion_precision": {"linear": "mxfp4"}})
        with pytest.raises(ValueError, match=refusal):
            bc.apply_precision(tiny(), bc.prec.Precision.from_options(), bc.FakeBackend())
        options.load({"primus_diffusion_precision": {"linear": "mxfp8", "groups": {"*blocks.0*": "mxfp4"}}})
        with pytest.raises(ValueError, match=refusal):
            bc.apply_precision(tiny(), bc.prec.Precision.from_options(), bc.FakeBackend())
    finally:
        options.reset_for_tests()


def test_the_fp8_attention_backend_is_refused_while_the_fp8_linears_stay_declared(fresh_options, monkeypatch):
    """The capability check passes for ``attention.backend: fp8`` (it asks for ``fp8``, which is declared); the model
    itself refuses it, at load (before any weights are read) and in ``set_attention_backend`` (what the attention build
    hook calls), because no gate has run FP8 attention on FLUX.2."""

    _cp_options(fresh_options, "fp8")
    registry.validate_requests(PrimusFlux2Transformer, {"fp8": True})  # the linears: declared
    for refusing in (
        lambda: PrimusFlux2Transformer.load({"arch": DEV}),
        lambda: tiny().set_attention_backend("flash"),  # the diffusers name the hook passes for Turbo
    ):
        with pytest.raises(
            ValueError, match=r"FLUX.2 does not support primus_diffusion_attention.backend: fp8"
        ) as err:
            refusing()
        assert "backend: flash or sdpa" in str(err.value)


@pytest.mark.parametrize("backend", ["flash", "sdpa", None])
def test_the_other_attention_backends_reach_diffusers_and_load_is_not_refused(
    fresh_options, monkeypatch, backend
):
    from diffusers import Flux2Transformer2DModel

    seen = []
    monkeypatch.setattr(
        Flux2Transformer2DModel, "set_attention_backend", lambda self, name: seen.append(name)
    )
    if backend is None:
        fresh_options.load({})
    else:
        _cp_options(fresh_options, backend)
    assert isinstance(PrimusFlux2Transformer.load({"arch": DEV}), PrimusFlux2Transformer)
    tiny().set_attention_backend("flash")
    assert seen == ["flash"]


def test_wrap_units_cover_every_block():
    m = tiny(DEV)
    units = m.fsdp_wrap_units()
    assert len(units) == DEV["num_layers"] + DEV["num_single_layers"]
    assert units[: DEV["num_layers"]] == list(m.transformer_blocks)
    assert m.activation_checkpoint_units() == units


def test_patchify_pack_match_the_pipeline_and_roundtrip():
    m = tiny()
    vae = torch.randn(2, 4, 8, 6)  # VAE layout: in_channels // 4 channels
    packed = m.pack_latents(vae)
    ref = Flux2Pipeline._pack_latents(Flux2Pipeline._patchify_latents(vae))
    assert packed.shape == (2, 12, 16) and torch.equal(packed, ref)
    grid = m.unpack_latents(packed, {"img_ids": flux2_ids(2, 4, 3, 5)[0]})
    assert grid.shape == (2, 16, 4, 3)
    assert torch.equal(m.unpatchify_latents(grid), vae)
    assert torch.equal(m.unpatchify_latents(grid), Flux2Pipeline._unpatchify_latents(grid))
    # a model-space input (already patchified) is only flattened
    assert torch.equal(m.pack_latents(grid), packed)
    with pytest.raises(ValueError, match="even"):
        m.pack_latents(torch.randn(1, 4, 3, 4))
    with pytest.raises(ValueError, match="neither|fit"):
        m.pack_latents(torch.randn(1, 5, 4, 4))


def test_unpack_grid_sources():
    m = tiny()
    x = torch.randn(1, 6, 16)
    assert m.unpack_latents(x, {"packed_hw": (2, 3)}).shape == (1, 16, 2, 3)
    assert m.unpack_latents(x, {"packed_hw": (3, 2)}).shape == (1, 16, 3, 2)
    with pytest.raises(ValueError, match="square"):
        m.unpack_latents(x, {})
    with pytest.raises(ValueError, match="does not match"):
        m.unpack_latents(x, {"packed_hw": (4, 4)})
    assert m.unpack_latents(torch.randn(1, 9, 16), {}).shape == (1, 16, 3, 3)  # square fallback


def test_unpack_prefers_packed_hw_over_ids():
    m = tiny()
    ids = flux2_ids(1, 2, 3, 4)[0]  # a 2x3 grid
    assert m.unpack_latents(torch.randn(1, 6, 16), {"img_ids": ids}).shape[-2:] == (2, 3)
    assert m.unpack_latents(torch.randn(1, 6, 16), {"img_ids": ids, "packed_hw": (3, 2)}).shape[-2:] == (3, 2)


def test_conditioning_adapter_ids_match_the_pipeline():
    m = tiny()
    lat, cond = m.conditioning_adapter(vae_layout=True).adapt(raw_batch(h=8, w=6, ch=4))  # VAE layout
    assert lat.shape == (2, 12, 16)
    ref_img = Flux2Pipeline._prepare_latent_ids(torch.zeros(2, 16, 4, 3))
    ref_txt = Flux2Pipeline._prepare_text_ids(cond["encoder_hidden_states"])
    assert torch.equal(cond["img_ids"], ref_img) and torch.equal(cond["txt_ids"], ref_txt)
    assert cond["img_ids"].shape == (2, 12, 4) and cond["txt_ids"].shape == (2, 5, 4)
    # a model-space batch: the grid is the latent grid itself
    lat2, cond2 = m.conditioning_adapter().adapt(raw_batch(h=4, w=3, ch=16))
    assert torch.equal(cond2["img_ids"], ref_img) and lat2.shape == (2, 12, 16)


def test_conditioning_adapter_refusals():
    m = tiny()
    ad = m.conditioning_adapter()
    with pytest.raises(ValueError, match="model space"):
        ad.adapt(raw_batch(ch=7))
    with pytest.raises(ValueError, match=r"T == 1"):
        ad.adapt({**raw_batch(), "latents": torch.zeros(2, 16, 2, 4, 4)})
    with pytest.raises(ValueError, match=r"\[B, C, H, W\]"):
        ad.adapt({**raw_batch(), "latents": torch.zeros(2, 16, 4)})
    with pytest.raises(ValueError, match="prompt_embeds"):
        ad.adapt({**raw_batch(), "prompt_embeds": torch.zeros(2, 5, 3)})
    with pytest.raises(ValueError, match="prompt_embeds"):
        ad.adapt({**raw_batch(), "prompt_embeds": torch.zeros(5, 24)})


def test_conditioning_adapter_refuses_a_text_mask_with_padding():
    """The transformer takes no text mask and the stock pipeline always passes the encoder's own 512 rows, so rows that a
    data source zero-padded would be attended to: such a batch is refused and the message asks for the full rows.
    """
    from primus.backends.diffusion.diffusers.data.latents import (
        collate_text,
        finish_batch,
        resolve_adapter,
    )

    m = tiny()
    g = torch.Generator().manual_seed(3)
    dim = DEV["joint_attention_dim"]
    text, mask = collate_text([torch.randn(3, dim, generator=g), torch.randn(5, dim, generator=g)])
    assert not bool(mask.all())  # the short prompt is zero-padded to 5 rows
    padded = {"latents": torch.randn(2, 16, 4, 6, generator=g), "prompt_embeds": text}
    match = r"text mask has padding \(2 of 10 rows.*full 512 rows"
    with pytest.raises(ValueError, match=match):
        m.conditioning_adapter().adapt({**padded, "prompt_embeds_mask": mask})
    with pytest.raises(ValueError, match=match):  # the flat raw dict's own key
        m.conditioning_adapter().adapt({**padded, "text_mask": mask})
    with pytest.raises(
        ValueError, match=match
    ):  # an integer mask (a custom encoder's attention mask) counts the same
        m.conditioning_adapter().adapt({**padded, "prompt_embeds_mask": mask.long()})
    # a mask that is all true (full-length prompts, the synthetic source) or no mask at all is fine
    full = torch.ones(2, 5, dtype=torch.bool)
    lat, cond = m.conditioning_adapter().adapt({**padded, "prompt_embeds_mask": full})
    assert cond["encoder_hidden_states"].shape == (2, 5, dim) and "encoder_hidden_states_mask" not in cond
    m.conditioning_adapter().adapt(padded)
    # through the data sources' path: the flat raw dict finish_batch hands to the model's adapter
    raw = {"latents": padded["latents"], "text_embeds": text, "text_mask": mask}
    with pytest.raises(ValueError, match=match):
        finish_batch(dict(raw), resolve_adapter(m, "auto"))
    assert finish_batch({**raw, "text_mask": full}, resolve_adapter(m, "auto"))["conditioning"]


def test_conditioning_adapter_accepts_masked_out_rows_that_are_not_zero():
    """The ``online`` source passes the encoder's embeddings with the tokenizer attention mask, and an encoder may pad
    with non-zero rows: the stock pipeline passes those 512 rows too, so masked-out rows that are not zero are not
    padding. Only masked-out rows that are all zero (a data source's zero padding) are refused, and they are counted.
    """
    from primus.backends.diffusion.diffusers.data.latents import (
        finish_batch,
        resolve_adapter,
    )

    m = tiny()
    g = torch.Generator().manual_seed(5)
    dim = DEV["joint_attention_dim"]
    text = torch.randn(2, 5, dim, generator=g)  # every row non-zero, as an encoder that pads with real values
    mask = torch.ones(2, 5, dtype=torch.bool)
    mask[0, 3:] = False  # the tokenizer mask: the first prompt has 3 tokens
    raw = {"latents": torch.randn(2, 16, 4, 6, generator=g), "text_embeds": text, "text_mask": mask}
    out = finish_batch(dict(raw), resolve_adapter(m, "auto"))  # the online source's path
    assert out["conditioning"]["encoder_hidden_states"].shape == (2, 5, dim)
    m.conditioning_adapter().adapt({**raw, "prompt_embeds": text, "prompt_embeds_mask": mask.long()})
    zeroed = text.clone()
    zeroed[0, 4] = 0  # one masked-out row that is real zero padding
    with pytest.raises(ValueError, match=r"text mask has padding \(1 of 10 rows"):
        finish_batch({**raw, "text_embeds": zeroed}, resolve_adapter(m, "auto"))


def test_conditioning_adapter_warns_once_about_a_text_length_other_than_512(caplog):
    """A batch of one, or prompts of equal length, give an all-true mask: the padding refusal sees nothing, so a trimmed
    cache would train on another conditioning than inference uses. The adapter warns once about the length instead.
    """
    import logging

    dim = DEV["joint_attention_dim"]
    latents = torch.randn(1, 16, 4, 6)
    name = "primus.backends.diffusion.diffusers.models.flux2.conditioning"
    for mask_kind in ("none", "all_true"):  # a batch of one: nothing to refuse
        ad = tiny().conditioning_adapter()
        raw = {"latents": latents, "prompt_embeds": torch.randn(1, 100, dim)}
        if mask_kind == "all_true":
            raw["prompt_embeds_mask"] = torch.ones(1, 100, dtype=torch.bool)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=name):
            ad.adapt(raw)
            ad.adapt(raw)  # once per adapter
        warned = [r for r in caplog.records if r.name == name and "max_sequence_length 512" in r.getMessage()]
        assert len(warned) == 1 and "100 rows" in warned[0].getMessage()
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=name):
        tiny().conditioning_adapter().adapt(
            {"latents": latents, "prompt_embeds": torch.randn(1, 512, dim)}
        )  # the pipeline's length
        tiny().conditioning_adapter(vae_layout=True).adapt(
            {"latents": torch.randn(1, 4, 4, 6), "prompt_embeds": torch.randn(1, 100, dim)}
        )  # synthetic_latents: random text of a configured length
    assert not [r for r in caplog.records if r.name == name]


def test_vae_layout_latents_are_refused_for_datasets_and_kept_for_synthetic_latents():
    """A VAE-layout tensor (``in_channels // 4`` channels) has not been batch-norm normalized: a dataset that holds it
    is refused instead of trained on silently. The ``synthetic_latents`` source (random values) builds the adapter
    with ``vae_layout=True``."""
    from primus.backends.diffusion.diffusers.data.latents import resolve_adapter

    m = tiny()
    with pytest.raises(ValueError, match=r"VAE layout.*not batch-norm normalized"):
        m.conditioning_adapter().adapt(raw_batch(h=8, w=6, ch=4))
    with pytest.raises(ValueError, match=r"VAE layout"):  # the 5-D form the in-tree sources emit
        raw = raw_batch(h=8, w=6, ch=4)
        m.conditioning_adapter().adapt({**raw, "latents": raw["latents"][:, :, None]})
    lat, cond = m.conditioning_adapter(vae_layout=True).adapt(raw_batch(h=8, w=6, ch=4))
    assert lat.shape == (2, 12, 16) and cond["img_ids"].shape == (2, 12, 4)
    with pytest.raises(ValueError, match=r"not in_channels=16 \(model space\) or in_channels // 4 = 4"):
        m.conditioning_adapter(vae_layout=True).adapt(raw_batch(ch=7))
    # the data sources pick the mode: datasets (latents, online, preference pairs) never accept the VAE layout
    assert resolve_adapter(m, "auto").vae_layout is False
    assert resolve_adapter(m, "auto", synthetic=True).vae_layout is True
    assert resolve_adapter(m, "none", synthetic=True) is None
    with pytest.raises(ValueError, match="VAE layout"):
        resolve_adapter(m, "model").adapt(raw_batch(h=8, w=6, ch=4))

    class OtherModel:  # a model whose adapter has no such mode is built as before
        def conditioning_adapter(self):
            return "adapter"

    assert resolve_adapter(OtherModel(), "auto", synthetic=True) == "adapter"


def test_predict_matches_stock_diffusers_klein_and_dev():
    for cfg, guidance in ((KLEIN, None), (DEV, torch.full((2,), 3.5))):
        m = tiny(cfg).eval()
        stock = Flux2Transformer2DModel(**cfg).eval()
        stock.load_state_dict(m.state_dict())
        x, t, cond = batch(m)
        with torch.no_grad():
            got = m.predict(x, t, cond, guidance=guidance)
            want = stock_forward(stock, x, t, cond, guidance)
        assert torch.equal(got, want) and got.shape == x.shape  # timestep goes through unscaled


def test_guidance_rules():
    dev, klein = tiny(DEV).eval(), tiny(KLEIN).eval()
    x, t, cond = batch(dev)
    with pytest.raises(ValueError, match="guidance"):
        dev.predict(x, t, cond)
    with torch.no_grad():  # a model without a guidance embedder ignores it
        assert torch.equal(
            klein.predict(x, t, cond), klein.predict(x, t, cond, guidance=torch.full((2,), 9.0))
        )
        a = dev.predict(x, t, cond, guidance=torch.full((2,), 1.0))
        b = dev.predict(x, t, cond, guidance=torch.full((2,), 4.0))
    assert not torch.allclose(a, b)


def test_predict_builds_missing_ids_from_the_grid():
    m = tiny().eval()
    x, t, cond = batch(m, h=6, w=6)  # 9 tokens: square
    bare = {"encoder_hidden_states": cond["encoder_hidden_states"]}
    with torch.no_grad():
        assert torch.equal(m.predict(x, t, bare), m.predict(x, t, cond))
        x2, _, cond2 = batch(m, h=4, w=6)
        out = m.predict(x2, t, {"encoder_hidden_states": cond2["encoder_hidden_states"], "packed_hw": (4, 6)})
        assert torch.equal(out, m.predict(x2, t, cond2))
        with pytest.raises(ValueError, match="square"):
            m.predict(x2, t, {"encoder_hidden_states": cond2["encoder_hidden_states"]})


def test_gradients_are_finite():
    for cfg in (KLEIN, DEV):
        m = tiny(cfg)
        x, t, cond = batch(m)
        guidance = torch.full((2,), 3.5) if cfg["guidance_embeds"] else None
        bc.assert_grads_finite(m, x, t, cond, guidance=guidance)


def test_checkpoint_loads_in_stock_diffusers_and_back(tmp_path):
    m = tiny().eval()
    m.save_pretrained(tmp_path / "ckpt")
    stock = Flux2Transformer2DModel.from_pretrained(tmp_path / "ckpt").eval()
    primus = PrimusFlux2Transformer.load({"load_from_pretrained_path": str(tmp_path / "ckpt")}).eval()
    x, t, cond = batch(m)
    with torch.no_grad():
        a = stock_forward(stock, x, t, cond)
        assert torch.equal(a, primus.predict(x, t, cond)) and torch.equal(a, m.predict(x, t, cond))
    assert isinstance(primus, PrimusFlux2Transformer)


@pytest.mark.parametrize("layout", ["single", "sharded"])
def test_load_refuses_a_missing_or_an_unexpected_key(tmp_path, layout):
    stock = Flux2Transformer2DModel(**KLEIN)
    ckpt.check_strict_load(
        lambda path: PrimusFlux2Transformer.load({"load_from_pretrained_path": path}), stock, tmp_path, layout
    )


def test_load_picks_the_transformer_subfolder_of_a_pipeline_dir(tmp_path):
    tiny().save_pretrained(tmp_path / "pipe" / "transformer")
    (tmp_path / "pipe" / "model_index.json").write_text("{}")
    loaded = PrimusFlux2Transformer.load({"load_from_pretrained_path": str(tmp_path / "pipe")})
    assert isinstance(loaded, PrimusFlux2Transformer)


def test_load_random_init_and_refusals():
    a = PrimusFlux2Transformer.load({"arch": KLEIN, "seed": 3})
    b = PrimusFlux2Transformer.load({"arch": KLEIN, "seed": 3})
    c = PrimusFlux2Transformer.load({"arch": KLEIN, "seed": 4})
    sa, sb, sc = a.state_dict(), b.state_dict(), c.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sa) and any(not torch.equal(sa[k], sc[k]) for k in sa)
    assert PrimusFlux2Transformer.load(
        {"arch": KLEIN}, torch_dtype=torch.bfloat16
    ).x_embedder.weight.dtype == (torch.bfloat16)
    with pytest.raises(ValueError, match="load_from_pretrained_path"):
        PrimusFlux2Transformer.load({})
    with pytest.raises(ValueError, match="random init"):
        PrimusFlux2Transformer.load({"load_from_pretrained_path": "/x", "arch": KLEIN})
    with pytest.raises(ValueError, match="random init"):
        PrimusFlux2Transformer.load({"load_from_pretrained_path": "/x", "seed": 1})


def test_cp_plan_is_the_stock_plan_and_matches_the_model():
    m = tiny()
    plan = m.cp_plan()
    assert plan is Flux2Transformer2DModel._cp_plan and cp_lib.resolve_plan(m) is plan
    inputs = plan[""]
    import inspect

    params = set(inspect.signature(Flux2Transformer2DModel.forward).parameters)
    assert set(inputs) <= params  # every split input is a forward argument
    assert {"hidden_states", "encoder_hidden_states", "img_ids", "txt_ids"} == set(inputs)
    assert all(v.split_dim == 1 and v.expected_dims == 3 for v in inputs.values())
    assert dict(m.named_modules())["proj_out"] is not None and "proj_out" in plan
    assert cp_lib.enable_context_parallel(m, 1) is m  # degree 1: no-op


def _cp_options(opts, backend="sdpa", **parallel):
    from primus.backends.diffusion.diffusers.distributed import (  # noqa: F401  (declare the keys)
        ddp,
        fsdp,
    )

    opts.load({"primus_diffusion_attention": {"backend": backend}, "primus_diffusion_parallel": parallel})


@pytest.mark.parametrize("backend", ["sdpa", "flash"])
def test_context_parallel_is_not_refused_for_fp32_blocks_under_bf16_autocast(
    fresh_options, monkeypatch, backend
):
    """fp32 block parameters under bf16 autocast with the native sdpa backend: diffusers' native attention backward re-runs
    SDPA on the saved q, k, v, which fails on their mixed float and bfloat16 dtypes outside autocast. The trainer's
    backward runs inside autocast (``test_the_engine_runs_the_backward_inside_autocast``), so the build hook installs the
    plan for it; the combination trains on 2 GPUs with Ulysses 2."""
    from types import SimpleNamespace

    _cp_options(fresh_options, backend)
    monkeypatch.setattr(cp_lib, "cp_degrees", lambda: (2, 1))
    enabled = []
    monkeypatch.setattr(
        cp_lib, "enable_context_parallel", lambda model, u, r: enabled.append((u, r)) or model
    )
    m = tiny()  # fp32 block parameters
    assert any(p.dtype == torch.float32 for p in m.transformer_blocks.parameters())
    assert cp_lib.ContextParallelBuildHook().apply(m, SimpleNamespace(autocast_dtype=torch.bfloat16)) is m
    assert enabled == [(2, 1)]


def test_the_engine_runs_the_backward_inside_autocast():
    """The reason the sdpa combination above is not refused: ``forward_backward_batch`` calls ``backward`` inside its
    autocast context, so a custom autograd function that re-runs an op in its backward (diffusers' native attention) sees
    autocast on."""
    m = tiny()
    eng = DiffusersEngine(m, EngineConfig(lr=1e-3, autocast_dtype=torch.bfloat16))
    eng.initialize()
    x, t, cond = batch(m)
    seen = []

    def loss_fn(outputs, b):
        loss = outputs.prediction.float().square().mean()
        loss.register_hook(
            lambda grad: seen.append(torch.is_autocast_enabled("cpu"))
        )  # runs at the start of backward
        return loss, {}

    eng.optimizer_zero_grad()
    eng.forward_backward_batch({"noisy_latents": x, "timesteps": t, "conditioning": cond}, loss_fn)
    assert seen == [True]
    eng.optimizer_zero_grad()
    with torch.autocast(
        "cpu", dtype=torch.bfloat16
    ):  # the control: a caller's own loop, backward outside autocast
        loss = loss_fn(eng._forward({"noisy_latents": x, "timesteps": t, "conditioning": cond}), {})[0]
    loss.backward()
    assert seen == [True, False]


class _LogProbSampler:
    """A sampler whose replay hangs off one parameter, so the result has a graph when gradients are on (and none under
    ``no_grad``): only the engine's own checks are under test."""

    def __init__(self):
        self.weight = torch.nn.Parameter(torch.ones(2, 1))

    def replay_log_probs(self, predict, trajectory, conditioning, **kwargs):
        return self.weight * 2


def _rl_engine(fresh_options, monkeypatch, model=None, autocast=torch.bfloat16, ulysses=2):
    """An engine with a sampler and FLUX.2 on the native sdpa backend, context parallelism 2 (the plan is not installed:
    only the degree is read)."""
    _cp_options(fresh_options, "sdpa")
    monkeypatch.setattr(cp_lib, "cp_degrees", lambda: (ulysses, 1))
    monkeypatch.setattr(cp_lib, "enable_context_parallel", lambda m, u, r: m)
    eng = DiffusersEngine(
        model if model is not None else tiny(),
        EngineConfig(lr=1e-3, autocast_dtype=autocast),
        sampler=_LogProbSampler(),
    )
    eng.initialize()
    return eng


_REFUSAL = r"outside autocast.*compute_log_probs.*inside torch.autocast.*backend: flash.*bf16_all_gather"


@pytest.mark.parametrize("call_inside_autocast", [False, True])
def test_compute_log_probs_refuses_a_backward_that_starts_outside_autocast(
    fresh_options, monkeypatch, call_inside_autocast
):
    """What fails on a GPU is the backward (diffusers' native attention backward re-runs SDPA on mixed dtypes), so the
    refusal is made when the backward starts, and the autocast state at the call does not decide it: the usual AMP
    pattern (call inside the block, ``backward()`` after it) is refused too."""
    eng = _rl_engine(fresh_options, monkeypatch)

    def call():
        if not call_inside_autocast:
            return eng.compute_log_probs(None, {})
        with torch.autocast("cpu", dtype=torch.bfloat16):
            return eng.compute_log_probs(None, {})

    log_probs = call()  # the call itself is never refused
    with pytest.raises(ValueError, match=_REFUSAL):
        log_probs.sum().backward()
    assert eng.sampler.weight.grad is None
    log_probs = call()
    # the backward inside autocast is the remedy the message gives
    with torch.autocast("cpu", dtype=torch.bfloat16):
        log_probs.sum().backward()
    assert torch.equal(eng.sampler.weight.grad, torch.full((2, 1), 2.0))


def test_compute_log_probs_without_a_graph_carries_no_refusal(fresh_options, monkeypatch):
    eng = _rl_engine(fresh_options, monkeypatch)
    with torch.no_grad():  # old-policy values: no graph, no backward
        values = eng.compute_log_probs(None, {})
    assert values.shape == (2, 1) and not values.requires_grad


def test_compute_log_probs_inside_train_batch_is_not_refused(fresh_options, monkeypatch):
    """The loss function of ``train_batch`` calls ``compute_log_probs``: the backward is the engine's, inside autocast."""
    m = tiny()
    eng = _rl_engine(fresh_options, monkeypatch, m)
    x, t, cond = batch(m)
    calls = []

    def loss_fn(outputs, b):
        calls.append(eng.compute_log_probs(None, {}).shape)
        return outputs.prediction.float().square().mean() + eng.compute_log_probs(None, {}).sum(), {}

    out = eng.train_batch({"noisy_latents": x, "timesteps": t, "conditioning": cond}, loss_fn)
    assert calls == [(2, 1)] and out["metrics"]["grad_norm"] > 0
    assert eng.sampler.weight.grad is not None  # the log-probabilities took part in the engine's backward


@pytest.mark.parametrize("case", ["flash", "bf16_blocks", "no_autocast", "no_cp"])
def test_compute_log_probs_is_not_refused_where_the_backward_outside_autocast_works(
    fresh_options, monkeypatch, case
):
    from primus.backends.diffusion.diffusers.attention import turbo as attention_turbo

    model = tiny().to(torch.bfloat16) if case == "bf16_blocks" else None
    eng = _rl_engine(
        fresh_options,
        monkeypatch,
        model,
        autocast=None if case == "no_autocast" else torch.bfloat16,
        ulysses=1 if case == "no_cp" else 2,
    )
    if (
        case == "flash"
    ):  # the Primus-Turbo flash backend does not take the native backward (not installable on CPU)
        monkeypatch.setattr(attention_turbo, "_installed", "flash")
    eng.compute_log_probs(None, {}).sum().backward()  # a backward outside autocast
    assert eng.sampler.weight.grad is not None


def test_the_backward_outside_autocast_refusal_is_lifted_by_the_bf16_gather_only_under_fsdp(fresh_options):
    m = tiny()  # fp32 block parameters
    for gather in ("blocks", True):
        _cp_options(fresh_options, "sdpa", bf16_all_gather=gather, sharding="zero3")
        m.check_backward_outside_autocast(2, 1, torch.bfloat16)  # FSDP2 gathers the blocks in bf16
    _cp_options(fresh_options, "sdpa", bf16_all_gather=False, sharding="zero3")
    with pytest.raises(ValueError, match="fp32 block parameters"):
        m.check_backward_outside_autocast(2, 1, torch.bfloat16)
    _cp_options(fresh_options, "sdpa", bf16_all_gather="blocks", sharding="ddp")  # ddp has no gather
    with pytest.raises(ValueError, match="fp32 block parameters"):
        m.check_backward_outside_autocast(2, 1, torch.bfloat16)


def test_quant_filters_exclude_norm_and_modulation_names():
    # The exclude is defensive: no block linear of the stock model carries these names, so name the filter directly.
    f = tiny(DEV).quant_filters()
    assert f.matches("transformer_blocks.0.attn.to_q")
    for n in ("transformer_blocks.0.norm1.linear", "single_transformer_blocks.0.modulation.linear"):
        assert not f.matches(n)


def test_quant_filters_select_block_linears_only():
    m = tiny(DEV)
    expected = {n for n in bc.linears(m) if m.quant_filters().matches(n)}
    swapped, report = bc.fp8_swap(m, declare_fp8=False)
    assert swapped == expected and expected != set(bc.linears(m)) and report.total == len(expected)
    assert all(n.startswith(("transformer_blocks.", "single_transformer_blocks.")) for n in swapped)
    assert any(n.startswith("single_transformer_blocks.") for n in swapped)
    assert any(n.startswith("transformer_blocks.") for n in swapped)
    for n in ("x_embedder", "context_embedder", "proj_out"):
        assert n not in swapped
    assert not any("modulation" in n or "norm" in n for n in swapped)
    x, t, cond = batch(m)
    bc.FakeLinear.calls = 0
    m.predict(x, t, cond, guidance=torch.ones(2))
    assert bc.FakeLinear.calls == len(expected)  # forward runs through the swapped linears


def test_flops_rules_match_real_modules_and_scale():
    m = tiny(DEV)
    x, t, cond = batch(m)
    f = m.flops_per_sample(x, cond)
    assert f > 0 and f == m.flops_per_sample(x, cond)
    x2, _, cond2 = batch(m, h=8, w=6)  # twice the image tokens (24 -> 48), same text
    assert 1.5 * f < m.flops_per_sample(x2, cond2) < 2 * f
    _, _, cond3 = batch(m, text=11)
    assert m.flops_per_sample(x, cond3) > f
    # every rule pattern of the model matches at least one module (a typo would silently count at image tokens)
    import inspect
    import re

    src = inspect.getsource(PrimusFlux2Transformer.flops_per_sample)
    patterns = re.findall(r'\("([^"]+)", (?:1|txt|img \+ txt)\)', src)
    assert len(patterns) == 9
    names = [n for n, _ in m.named_modules()]
    for pat in patterns:
        assert any(flops_lib._matches(flops_lib._clean(n), pat) for n in names), pat


def test_flops_equal_an_independent_hand_count():
    m = tiny(DEV)
    x, t, cond = batch(m, h=4, w=6, text=5)
    n, txt = 24, 5
    total = 0
    for name, mod in m.named_modules():
        if isinstance(mod, torch.nn.Linear):
            pos = n
            if name.startswith(
                ("time_guidance_embed", "double_stream_modulation", "single_stream_modulation", "norm_out")
            ):
                pos = 1
            elif name == "context_embedder" or (
                name.startswith("transformer_blocks.")
                and (".attn.add_" in name or "to_add_out" in name or ".ff_context." in name)
            ):
                pos = txt
            elif name.startswith("single_transformer_blocks."):
                pos = n + txt
            total += 3 * 2 * mod.in_features * mod.out_features * pos
    blocks = DEV["num_layers"] + DEV["num_single_layers"]
    total += 3 * blocks * 4 * (n + txt) ** 2 * DEV["num_attention_heads"] * DEV["attention_head_dim"]
    assert m.flops_per_sample(x, cond) == total


def _engine():
    eng = DiffusersEngine(tiny(), EngineConfig(lr=1e-2, lora=LoraConfig(rank=4)))
    eng.initialize()
    return eng


def test_lora_trains_only_the_adapter():
    eng = _engine()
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
    losses, trainer, out = bc.run_trainer(tmp_path, "flux2", model, lambda i: raw_batch(i))
    assert len(losses) == 30 and all(torch.isfinite(torch.tensor(v)) for v in losses)
    assert sum(losses[-10:]) < sum(losses[:10])
    stock = Flux2Transformer2DModel.from_pretrained(out / "final")  # the export loads in stock diffusers
    assert isinstance(stock, Flux2Transformer2DModel)
    x, t, cond = batch(model)
    with torch.no_grad():
        trained = trainer.engine._base_model().eval().cpu()  # the trainer leaves it on the GPU of a GPU node
        assert torch.allclose(stock_forward(stock.eval(), x, t, cond), trained.predict(x, t, cond), atol=1e-4)


def test_conditioning_adapter_accepts_t1_five_d_latents_like_the_in_tree_sources():
    ad = tiny().conditioning_adapter()
    raw = raw_batch()
    five = {**raw, "latents": raw["latents"][:, :, None]}
    (x4, c4), (x5, c5) = ad.adapt(raw), ad.adapt(five)
    assert torch.equal(x4, x5) and all(torch.equal(c4[k], c5[k]) for k in c4)


@pytest.mark.parametrize(
    "latent_c,latent_hw", [(16, 4), (4, 8)]
)  # model-space grid, and VAE layout (patchified here)
def test_trains_through_the_in_tree_synthetic_latents_source(tmp_path, fresh_options, latent_c, latent_hw):
    model = tiny()
    shape = dict(
        latent_c=latent_c,
        latent_t=1,
        latent_h=latent_hw,
        latent_w=latent_hw,
        text_len=5,
        text_dim=DEV["joint_attention_dim"],
    )
    losses, _, _ = bc.run_trainer(tmp_path, "flux2", model, None, steps=3, synthetic=shape)
    assert len(losses) == 3 and all(torch.isfinite(torch.tensor(v)) for v in losses)


#: transformer/config.json of black-forest-labs/FLUX.2-klein-base-4B (the distilled klein-4B has the same values)
KLEIN_4B = dict(
    num_attention_heads=24, attention_head_dim=128, num_layers=5, num_single_layers=20, joint_attention_dim=7680,
    in_channels=128, mlp_ratio=3.0, axes_dims_rope=(32, 32, 32, 32), rope_theta=2000,
    timestep_guidance_channels=256, guidance_embeds=False,
)  # fmt: skip


def test_released_klein_4b_shape_builds_on_the_meta_device():
    with torch.device("meta"):
        m = PrimusFlux2Transformer.load({"arch": KLEIN_4B})
    assert len(m.transformer_blocks) == 5 and len(m.single_transformer_blocks) == 20
    assert len(m.fsdp_wrap_units()) == 25 and not m.config.guidance_embeds
    assert (
        3e9 < sum(p.numel() for p in m.parameters()) < 5e9
    )  # a 4B-class model (read off the shape, not a checkpoint)
    assert sum(1 for n, p in m.named_parameters() if n.startswith("transformer_blocks.")) > 0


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
def test_validation_decode_is_refused_at_the_start_for_flux2(fresh_options, decode):
    """FLUX.2 has no decode family (``flux`` is the FLUX.1 pipeline): the run is refused at the start, not with a VAE
    shape error at the first validation sample."""
    from primus.backends.diffusion.diffusers.generate.validation import (
        ValidationSampler,
    )

    with pytest.raises(
        ValueError, match=rf"decode: {decode} is not supported for PrimusFlux2Transformer.*none"
    ):
        ValidationSampler().on_train_begin(_validation_trainer(tiny(), decode=decode))


def test_validation_without_decode_is_accepted_for_flux2(fresh_options):
    from primus.backends.diffusion.diffusers.generate.validation import (
        ValidationSampler,
    )

    ValidationSampler().on_train_begin(_validation_trainer(tiny()))  # latent files only


@pytest.mark.parametrize("family", ["wan", "flux"])
def test_validation_decode_is_still_accepted_for_the_models_without_a_declaration(fresh_options, family):
    from primus.backends.diffusion.diffusers.generate.validation import (
        ValidationSampler,
    )
    from primus.backends.diffusion.diffusers.models.flux.model import (
        PrimusFluxTransformer,
    )
    from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm

    model = tm.tiny_wan() if family == "wan" else PrimusFluxTransformer(**tm.FLUX_CONFIG)
    ValidationSampler().on_train_begin(_validation_trainer(model, decode=family))
