###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Flux on the diffusers path without the native model: hooks, packing, converter, stock-diffusers loading, QK-norm
epsilon, init rules, load(), FLOPs (CPU, tiny)."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from diffusers import FluxTransformer2DModel  # noqa: E402
from diffusers.pipelines.flux.pipeline_flux import FluxPipeline  # noqa: E402

from primus.backends.diffusion.diffusers import models, registry  # noqa: E402
from primus.backends.diffusion.diffusers.models.flux import convert  # noqa: E402
from primus.backends.diffusion.diffusers.models.flux.init import (  # noqa: E402
    FluxInitSpec,
    native_init_tensors,
)
from primus.backends.diffusion.diffusers.models.flux.model import (  # noqa: E402
    PrimusFluxTransformer,
    flux_ids,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)
from tests.unit_tests.backends.diffusion.diffusers.models import (  # noqa: E402
    checkpoint_edit as ckpt,
)

CFG = tm.FLUX_CONFIG


def tiny(seed=0, **kw):
    torch.manual_seed(seed)
    return PrimusFluxTransformer(**{**CFG, **kw})


def test_registered_discovered_and_hooks():
    assert "flux" in models.load_all(strict=True)
    assert registry.get_by_name("flux").primus_cls is PrimusFluxTransformer
    assert registry.lookup(FluxTransformer2DModel).primus_cls is PrimusFluxTransformer
    m = tiny()
    assert len(m.fsdp_wrap_units()) == 2 and m.activation_checkpoint_units() == m.fsdp_wrap_units()
    assert m.export_map() is None
    registry.validate_requests(m, {"fp8": True, "mx": True})  # the unfused block linears swap (fake Turbo)
    registry.validate_requests(m, {"lora": True})
    for unsupported in ({"ep": 2},):  # not declared (cp is: tests/flux/test_cp_flux.py)
        with pytest.raises(registry.RegistryError):
            registry.validate_requests(m, unsupported)


def test_predict_forward_backward_and_ids():
    m = tiny()
    latents, t, cond = tm.flux_batch()
    out = m.predict(latents, t, cond)
    assert out.shape == latents.shape
    out.pow(2).mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    # explicit 2-D ids equal the built ones; 3-D ids (as the native path carries) are accepted
    img, txt = flux_ids(4, 4, 6, "cpu")
    with torch.no_grad():
        a = m.predict(latents, t, cond)
        b = m.predict(latents, t, {**cond, "img_ids": img, "txt_ids": txt})
        c = m.predict(
            latents,
            t,
            {**cond, "img_ids": img[None].expand(2, -1, -1), "txt_ids": txt[None].expand(2, -1, -1)},
        )
    assert torch.equal(a, b) and torch.equal(a, c)
    assert torch.equal(img[:, 0], torch.zeros(16)) and img[5].tolist() == [0.0, 1.0, 1.0] and not txt.any()
    with pytest.raises(ValueError, match="square"):
        m.predict(latents[:, :12], t, cond)
    with torch.no_grad():  # a non-square grid works with packed_hw
        m.predict(latents[:, :12], t, {**cond, "packed_hw": (3, 4)})
    with pytest.raises(ValueError, match="guidance"):
        tiny(guidance_embeds=True).predict(latents, t, cond)
    with torch.no_grad():
        assert (
            tiny(guidance_embeds=True).predict(latents, t, cond, guidance=torch.full((2,), 3.5)).shape
            == latents.shape
        )


def test_pack_matches_the_pipeline_and_roundtrips():
    m = tiny()
    x = torch.randn(2, 4, 8, 6)
    packed = m.pack_latents(x)
    assert torch.equal(packed, FluxPipeline._pack_latents(x, 2, 4, 8, 6)) and packed.shape == (2, 12, 16)
    assert torch.equal(m.unpack_latents(packed, {"packed_hw": (4, 3)}), x)
    ids = flux_ids(4, 3, 5, "cpu")[0]
    assert torch.equal(m.unpack_latents(packed, {"img_ids": ids}), x)
    with pytest.raises(ValueError, match="even"):
        m.pack_latents(torch.randn(1, 4, 3, 4))


def test_normalize_roundtrip_and_values():
    m = tiny()
    x = torch.randn(2, 4, 8, 8)
    assert torch.equal(m.normalize_latents(x), (x - 0.1159) * 0.3611)  # native op order
    assert torch.allclose(m.denormalize_latents(m.normalize_latents(x)), x, atol=1e-6)


def test_quant_filters_select_block_linears():
    m = tiny()
    flt = m.quant_filters()
    names = [n for n, mod in m.named_modules() if isinstance(mod, torch.nn.Linear) and flt.matches(n)]
    # 1 double block x 12 + 1 single block x 5
    assert len(names) == 17 and all("blocks." in n for n in names)
    assert not any("norm" in n for n in names)
    for excluded in (
        "proj_out",
        "x_embedder",
        "context_embedder",
        "norm_out.linear",
        "time_text_embed.timestep_embedder.linear_1",
    ):
        assert not flt.matches(excluded)


def test_quant_filters_select_418_linears_of_the_full_size_model_and_only_quantization_is_declared():
    full = dict(
        patch_size=1, in_channels=64, out_channels=None, num_layers=19, num_single_layers=38,
        attention_head_dim=128, num_attention_heads=24, joint_attention_dim=4096,
        pooled_projection_dim=768, guidance_embeds=False, axes_dims_rope=(16, 56, 56),
    )  # fmt: skip
    with torch.device("meta"):  # 12B parameters: shapes only, no memory
        m = PrimusFluxTransformer(**full)
    flt = m.quant_filters()
    names = [n for n, mod in m.named_modules() if isinstance(mod, torch.nn.Linear) and flt.matches(n)]
    assert len(names) == 19 * 12 + 38 * 5 == 418
    assert not any("norm" in n for n in names) and "proj_out" not in names
    caps = PrimusFluxTransformer.capabilities
    assert caps.fp8 and caps.mx
    assert caps.lora and caps.cp  # cp is declared and tested (tests/flux/test_cp_flux.py)


# ---- converter -----------------------------------------------------------------------------------
def _fake_native_state(**kw):
    spec = FluxInitSpec.from_config(tiny(**kw).config)
    torch.manual_seed(1)
    return spec, {k: torch.randn_like(v) for k, v in native_init_tensors(spec, "cpu")}


@pytest.mark.parametrize("guidance", [False, True])
def test_convert_round_trip_is_bit_exact_and_matches_the_model_layout(guidance):
    spec, native = _fake_native_state(guidance_embeds=guidance)
    diff = convert.native_to_diffusers(native)
    m = tiny(guidance_embeds=guidance)
    assert set(diff) == set(m.state_dict())  # exactly the stock keys, nothing missing or extra
    assert all(diff[k].shape == v.shape for k, v in m.state_dict().items())
    back = convert.diffusers_to_native(diff)
    assert list(sorted(back)) == sorted(native) and all(torch.equal(back[k], native[k]) for k in native)
    # splits are copies: no shared storage with the fused source
    assert (
        diff["transformer_blocks.0.attn.to_q.weight"].data_ptr()
        != native["double_blocks.0.img_attn.qkv.weight"].data_ptr()
    )


def test_convert_fused_split_order_and_final_swap():
    spec, native = _fake_native_state()
    diff = convert.native_to_diffusers(native)
    h = spec.hidden
    qkv = native["double_blocks.0.txt_attn.qkv.weight"]
    for i, p in enumerate("qkv"):
        assert torch.equal(diff[f"transformer_blocks.0.attn.add_{p}_proj.weight"], qkv[i * h : (i + 1) * h])
    lin1 = native["single_blocks.0.linear1.weight"]
    assert torch.equal(diff["single_transformer_blocks.0.proj_mlp.weight"], lin1[3 * h :])
    assert torch.equal(
        diff["single_transformer_blocks.0.attn.to_v.bias"],
        native["single_blocks.0.linear1.bias"][2 * h : 3 * h],
    )
    mod = native["final_layer.adaLN_modulation.1.bias"]
    assert torch.equal(
        diff["norm_out.linear.bias"], torch.cat([mod[h:], mod[:h]])
    )  # (shift, scale) -> (scale, shift)


def test_convert_rejects_unknown_keys_and_bad_shapes():
    with pytest.raises(KeyError, match="unknown native"):
        convert.native_to_diffusers({"img_in.weight": torch.zeros(4, 2), "bogus.weight": torch.zeros(1)})
    with pytest.raises(KeyError, match="unknown diffusers"):
        convert.diffusers_to_native({"bogus.weight": torch.zeros(1)})
    with pytest.raises(ValueError, match="rows"):
        convert.convert_native_tensor("double_blocks.0.img_attn.qkv.weight", torch.zeros(5, 2), 2)
    with pytest.raises(KeyError, match="have parts"):  # a q without k and v
        convert.diffusers_to_native({"transformer_blocks.0.attn.to_q.weight": torch.zeros(2, 2)})


def test_convert_accepts_the_bfl_scale_spelling():
    out = convert.convert_native_tensor("single_blocks.3.norm.query_norm.scale", torch.ones(4), 8)
    assert out[0][0] == "single_transformer_blocks.3.attn.norm_q.weight"


# ---- stock diffusers -----------------------------------------------------------------------------
def test_save_pretrained_loads_in_stock_diffusers(tmp_path):
    m = tiny().eval()
    m.save_pretrained(tmp_path / "ckpt")
    stock, info = FluxTransformer2DModel.from_pretrained(tmp_path / "ckpt", output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"] and not info["mismatched_keys"]
    again = PrimusFluxTransformer.load({"load_from_pretrained_path": str(tmp_path / "ckpt")}).eval()
    latents, t, cond = tm.flux_batch()
    img, txt = flux_ids(4, 4, 6, "cpu")
    with torch.no_grad():
        ref = stock.eval()(
            hidden_states=latents, timestep=t, pooled_projections=cond["pooled_projections"],
            encoder_hidden_states=cond["encoder_hidden_states"], img_ids=img, txt_ids=txt, return_dict=False,
        )[0]  # fmt: skip
        assert torch.equal(m.predict(latents, t, cond), ref)
        assert torch.equal(again.predict(latents, t, cond), ref)


@pytest.mark.parametrize("layout", ["single", "sharded"])
def test_load_refuses_a_missing_or_an_unexpected_key(tmp_path, layout):
    stock = FluxTransformer2DModel(**CFG)
    ckpt.check_strict_load(
        lambda path: PrimusFluxTransformer.load({"load_from_pretrained_path": path}), stock, tmp_path, layout
    )


# ---- QK-norm epsilon -----------------------------------------------------------------------------
def _qk_norms(m):
    return [mod for mod in m.modules() if isinstance(mod, torch.nn.RMSNorm)]


def test_qk_norm_eps_option():
    m = tiny()
    norms = _qk_norms(m)
    assert len(norms) == 4 * 1 + 2 * 1 and all(n.eps == 1e-6 for n in norms)  # stock
    m.set_qk_norm_eps(None)
    assert all(n.eps is None for n in norms)
    latents, t, cond = tm.flux_batch()
    with torch.no_grad():  # the bf16 forward runs and is finite
        bf = tiny().bfloat16()
        bf.set_qk_norm_eps(None)
        out = bf.predict(latents.bfloat16(), t.bfloat16(), {k: v.bfloat16() for k, v in cond.items()})
        assert torch.isfinite(out).all()
    assert all(
        n.eps is None
        for n in _qk_norms(
            PrimusFluxTransformer.load({"variant": "schnell", "arch": CFG, "seed": 0, "qk_norm_eps": None})
        )
    )
    assert all(
        n.eps == 1e-6 for n in _qk_norms(PrimusFluxTransformer.load({"arch": CFG, "seed": 0}))
    )  # key absent: stock
    assert all(
        n.eps == 1e-3
        for n in _qk_norms(PrimusFluxTransformer.load({"arch": CFG, "seed": 0, "qk_norm_eps": 1e-3}))
    )


def test_qk_norm_eps_is_not_in_the_exported_config(tmp_path):
    m = PrimusFluxTransformer.load({"arch": CFG, "seed": 0, "qk_norm_eps": None})
    m.save_pretrained(tmp_path / "ckpt")
    assert (
        "qk_norm_eps" not in m.config and "qk_norm_eps" not in (tmp_path / "ckpt" / "config.json").read_text()
    )


# ---- load() and init rules -----------------------------------------------------------------------
def test_load_random_init_is_seeded_and_variants():
    a = PrimusFluxTransformer.load({"arch": CFG, "seed": 7})
    b = PrimusFluxTransformer.load({"arch": CFG, "seed": 7})
    c = PrimusFluxTransformer.load({"arch": CFG, "seed": 8})
    sa, sb, sc = a.state_dict(), b.state_dict(), c.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sa) and not torch.equal(
        sa["x_embedder.weight"], sc["x_embedder.weight"]
    )
    assert not a.config.guidance_embeds
    arch = {k: v for k, v in CFG.items() if k != "guidance_embeds"}  # the variant supplies it
    assert PrimusFluxTransformer.load({"arch": arch, "seed": 0, "variant": "dev"}).config.guidance_embeds
    assert not PrimusFluxTransformer.load(
        {"arch": arch, "seed": 0, "variant": "schnell"}
    ).config.guidance_embeds
    assert (
        PrimusFluxTransformer.load(
            {"arch": CFG, "seed": 0}, torch_dtype=torch.bfloat16
        ).x_embedder.weight.dtype
        == torch.bfloat16
    )
    with pytest.raises(ValueError, match="variant"):
        PrimusFluxTransformer.load({"variant": "pro"})
    with pytest.raises(ValueError, match="init"):
        PrimusFluxTransformer.load({"arch": CFG, "seed": 0, "init": "kaiming"})


def test_load_builds_on_the_callers_device_and_init_device_wins(monkeypatch):
    """A gloo run on a GPU node is on the CPU: the trainer's device is the default of ``init_device``, not the
    visible GPU."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    m = PrimusFluxTransformer.load({"arch": CFG, "seed": 0}, device="cpu")
    assert {p.device.type for p in m.parameters()} == {"cpu"}
    # init_device is the explicit choice: "meta" as the caller's device would not survive the init
    m = PrimusFluxTransformer.load({"arch": CFG, "seed": 0, "init_device": "cpu"}, device="meta")
    assert {p.device.type for p in m.parameters()} == {"cpu"}


def test_torchtitan_init_rules():
    m = PrimusFluxTransformer.load({"arch": CFG, "seed": 3})
    sd = m.state_dict()
    for k, v in sd.items():
        if k.endswith(".bias"):
            assert not v.any(), k
        if "norm1" in k or "norm_out" in k or ".norm.linear" in k or k.startswith("proj_out"):
            assert not v.any(), k  # modulation, norm_out and the final layer start at zero
    assert all((n.weight == 1).all() for n in _qk_norms(m))
    h = 32  # xavier bound on the *fused* shape: fan_in 32, fan_out 3*32 -> sqrt(6 / 128); split parts stay inside it
    bound = (6 / (h + 3 * h)) ** 0.5
    assert sd["transformer_blocks.0.attn.to_q.weight"].abs().max() <= bound
    std = float(sd["time_text_embed.timestep_embedder.linear_1.weight"].std())  # a CUDA tensor is no array
    assert std == pytest.approx(0.02, rel=0.2)


def test_init_needs_a_materialized_model():
    with torch.device("meta"):
        m = PrimusFluxTransformer(**CFG)
    with pytest.raises(ValueError, match="meta"):
        m.init_weights(0)


# ---- FLOPs ---------------------------------------------------------------------------------------
def test_flops_per_sample_matches_a_hand_count():
    m = tiny()
    latents, _, cond = tm.flux_batch()
    img, txt, h, heads, hd = 16, 6, 32, 2, 16
    lin = lambda i, o, n: 2 * i * o * n  # noqa: E731
    fwd = lin(16, h, img) + lin(32, h, txt)  # x_embedder, context_embedder
    fwd += lin(256, h, 1) + lin(h, h, 1) + lin(16, h, 1) + lin(h, h, 1)  # time_text_embed
    fwd += 2 * lin(h, 6 * h, 1)  # norm1, norm1_context
    # double block, image stream: to_q,k,v + to_out + ff (2 linears of 4h); text stream: add_q,k,v + to_add_out + ff_context
    fwd += (4 * lin(h, h, img) + lin(h, 4 * h, img) + lin(4 * h, h, img)) + (
        4 * lin(h, h, txt) + lin(h, 4 * h, txt) + lin(4 * h, h, txt)
    )
    s = (
        img + txt
    )  # single block: norm.linear (1 position), q,k,v + proj_mlp + proj_out over the joint sequence
    fwd += lin(h, 3 * h, 1) + 3 * lin(h, h, s) + lin(h, 4 * h, s) + lin(h + 4 * h, h, s)
    fwd += lin(h, 2 * h, 1) + lin(h, 16, img)  # norm_out, proj_out
    from primus.backends.diffusion.diffusers.metrics import flops as flops_lib

    attn = 2 * flops_lib.attention_flops(s, s, heads, hd)  # one double + one single block
    expected = 3 * fwd + 3 * attn
    assert m.flops_per_sample(latents, cond) == pytest.approx(expected)


def test_eps_none_is_the_fp32_compute_eps_not_finfo_bf16():
    """aten's rms_norm with eps=None uses the epsilon of its fp32 compute dtype (2**-23) for bf16 input, not
    finfo(bf16).eps = 2**-7 (native's ``fused_norm_rope.default_eps`` says the same)."""
    # rows with mean(x^2) ~ 1e-2 make the two candidate epsilons differ by 25 % (the case native's note describes)
    x = (torch.randn(64, 16) * 0.1).bfloat16()
    w = torch.ones(16, dtype=torch.bfloat16)
    none = torch.nn.functional.rms_norm(x, (16,), w, None)
    assert torch.equal(none, torch.nn.functional.rms_norm(x, (16,), w, 2**-23))
    assert not torch.equal(none, torch.nn.functional.rms_norm(x, (16,), w, torch.finfo(torch.bfloat16).eps))
    # and through the model: set_qk_norm_eps(None) == set_qk_norm_eps(2**-23) on a bf16 forward
    latents, t, cond = tm.flux_batch(dtype=torch.bfloat16)
    outs = []
    for eps in (None, 2**-23):
        m = tiny().bfloat16()
        m.set_qk_norm_eps(eps)
        with torch.no_grad():
            outs.append(m.predict(latents, t, cond))
    assert torch.equal(outs[0], outs[1])


# ---- sidecar, rebuild, load guards ---------------------------------------------------------------
@pytest.mark.parametrize("eps", [None, 1e-3, 1e-6])
def test_qk_norm_eps_survives_save_and_load(tmp_path, eps):
    m = PrimusFluxTransformer.load({"arch": CFG, "seed": 0, "qk_norm_eps": eps})
    m.save_pretrained(tmp_path / "ckpt")
    assert (tmp_path / "ckpt" / "primus_flux.json").is_file()
    again = PrimusFluxTransformer.load({"load_from_pretrained_path": str(tmp_path / "ckpt")})
    assert again.qk_norm_eps() == eps and all(n.eps == eps for n in _qk_norms(again))
    # an explicit option wins over the sidecar
    over = PrimusFluxTransformer.load(
        {"load_from_pretrained_path": str(tmp_path / "ckpt"), "qk_norm_eps": 5e-4}
    )
    assert over.qk_norm_eps() == 5e-4
    # pipeline layout: the sidecar sits in the transformer subfolder
    m.save_pretrained(tmp_path / "pipe" / "transformer")
    (tmp_path / "pipe" / "model_index.json").write_text("{}")
    assert (
        PrimusFluxTransformer.load({"load_from_pretrained_path": str(tmp_path / "pipe")}).qk_norm_eps() == eps
    )


def test_rebuild_from_config_keeps_eps_through_the_export_hook():
    """The engine's sharded export rebuilds ``type(base).from_config(base.config)`` on the meta device and calls
    ``copy_runtime_settings``."""
    base = PrimusFluxTransformer.load({"arch": CFG, "seed": 0, "qk_norm_eps": None})
    with torch.device("meta"):
        plain = type(base).from_config(base.config)
    assert plain.qk_norm_eps() == 1e-6  # the rebuild alone loses it
    base.copy_runtime_settings(plain)
    assert plain.qk_norm_eps() is None


def test_load_guards_and_subfolder_rules(tmp_path):
    with pytest.raises(ValueError, match="seed is required"):
        PrimusFluxTransformer.load({"arch": CFG})
    PrimusFluxTransformer.load({"arch": CFG, "init": "default"})  # no seed needed without the torchtitan init
    tiny().save_pretrained(tmp_path / "ckpt")
    for bad in ({"init": "torchtitan"}, {"seed": 1}, {"variant": "schnell"}):
        with pytest.raises(ValueError, match="load_from_pretrained_path"):
            PrimusFluxTransformer.load({"load_from_pretrained_path": str(tmp_path / "ckpt"), **bad})
    # the subfolder rules themselves: models/test_subfolder.py
    assert PrimusFluxTransformer.load({"load_from_pretrained_path": str(tmp_path / "ckpt")}) is not None


def test_convert_strips_wrapper_prefixes():
    spec, native = _fake_native_state()
    wrapped = {}
    for i, (k, v) in enumerate(native.items()):
        wrapped[
            (
                ("model._orig_mod." + k)
                if i % 3 == 0
                else k.replace(".", "._checkpoint_wrapped_module.", 1) if i % 3 == 1 else k
            )
        ] = v
    assert {
        k: v for k, v in convert.native_to_diffusers(wrapped).items()
    }.keys() == convert.native_to_diffusers(native).keys()
    assert all(torch.equal(a, b) for a, b in zip(
        (convert.native_to_diffusers(wrapped)[k] for k in sorted(convert.native_to_diffusers(native))),
        (convert.native_to_diffusers(native)[k] for k in sorted(convert.native_to_diffusers(native))),
    ))  # fmt: skip


def test_classifier_free_guidance_runs_with_2d_flux_ids_and_matches_3d_ids_and_none():
    """A validation conditioning file carries ``flux_ids`` in the 2-D form ``FluxPipeline`` builds. The guided sampler
    batches the conditional and the negative branch; the ids must stay one table for the batch, so the result is the
    one the 3-D form and the ids the model builds itself give."""
    from primus.backends.diffusion.diffusers.samplers.flow_match import (
        FlowMatchSampler,
        SamplerConfig,
    )

    model = tiny().eval()
    g = torch.Generator().manual_seed(1)
    noise = torch.randn(1, 16, 16, generator=g)
    texts = [torch.randn(1, 6, 32, generator=g) for _ in range(2)]
    pooled = [torch.randn(1, 16, generator=g) for _ in range(2)]

    def conditioning(branch, ids):
        cond = {"encoder_hidden_states": texts[branch], "pooled_projections": pooled[branch]}
        if ids != "none":
            img_ids, txt_ids = flux_ids(4, 4, 6, "cpu")
            cond["img_ids"], cond["txt_ids"] = (
                (img_ids, txt_ids) if ids == "2d" else (img_ids[None], txt_ids[None])
            )
        return cond

    def sample(ids):
        return FlowMatchSampler(SamplerConfig()).sample(
            lambda x, t, c: model.predict(x, t, c),
            noise,
            conditioning(0, ids),
            num_steps=2,
            negative_conditioning=conditioning(1, ids),
            guidance_scale=4.0,
        )

    with torch.no_grad():
        want = sample("none").latents
        for ids in ("3d", "2d"):
            torch.testing.assert_close(sample(ids).latents, want, rtol=1e-5, atol=1e-6)
