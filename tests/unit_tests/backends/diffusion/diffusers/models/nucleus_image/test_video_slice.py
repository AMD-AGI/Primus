###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Nucleus-Image video latents and the moe100b slice presets (CPU, no GPU, no weights): the ``[B, C, F, H, W]`` packing and its
inverse, the ``(F, H/2, W/2)`` RoPE positions, the conditioning adapter, the stage glue on a video grid, the sequence-length term of
``pp_block_costs``, and the two ``moe100b`` presets (S 32,760 and 75,600) through the argument builder and a meta build."""

import re
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import yaml  # noqa: E402
from diffusers import NucleusMoEImageTransformer2DModel  # noqa: E402

from primus.backends.diffusion.diffusers.models.nucleus_image.model import (  # noqa: E402
    NucleusConditioningAdapter,
    PrimusNucleusMoEImageTransformer,
)
from primus.backends.diffusion.diffusers.models.qwen_image.conditioning import (  # noqa: E402
    QwenImageConditioningAdapter,
)

ROOT = Path(__file__).resolve().parents[7]
EXAMPLES = ROOT / "examples" / "diffusion" / "configs" / "MI355X"
MODEL_YAML = ROOT / "primus" / "configs" / "models" / "diffusion" / "nucleus_moe_100b_diffusers.yaml"
PRESETS = {  # preset -> (latent [C, F, H, W], tokens)
    "nucleus_moe_100b_diffusers-video_s32760.yaml": ((16, 21, 60, 104), 32_760),
    "nucleus_moe_100b_diffusers-video_s75600.yaml": ((16, 21, 90, 160), 75_600),
}

#: a tiny model: 4 latent channels (in_channels 16 = 4 x 4), head dim 32 = 2 x (8 + 12 + 12) / 2, 6 blocks (0 dense, then MoE)
TINY = dict(
    patch_size=2,
    in_channels=16,
    out_channels=4,
    num_layers=6,
    attention_head_dim=32,
    num_attention_heads=2,
    joint_attention_dim=48,
    axes_dims_rope=(8, 12, 12),
    moe_enabled=True,
    dense_moe_strategy="leave_first_block_dense",
    num_experts=4,
    moe_intermediate_dim=32,
    capacity_factors=2.0,
)


def _tiny(meta=False):
    return PrimusNucleusMoEImageTransformer.load({"arch": dict(TINY), "seed": 3}, torch.float32, meta=meta)


def _video(b, c, f, h, w, seed=0):
    return torch.randn(b, c, f, h, w, generator=torch.Generator().manual_seed(seed))


# ------------------------------------------------------------------------------------------------ packing


def test_pack_unpack_round_trip_for_images_and_videos():
    model = _tiny(meta=True)
    for f in (1, 3, 21):
        x = _video(2, 4, f, 8, 12, seed=f)
        packed = model.pack_latents(x)
        assert packed.shape == (2, f * 4 * 6, 16)
        back = model.unpack_latents(packed, {"img_shapes": [(f, 4, 6)] * 2})
        assert back.shape == x.shape and torch.equal(back, x)


def test_one_frame_packing_is_the_image_packing_of_the_pipeline_bit_for_bit():
    """F = 1 must not change: the stock pipeline's ``_pack_latents`` is the reference."""
    from diffusers import NucleusMoEImagePipeline

    model = _tiny(meta=True)
    x = _video(2, 4, 1, 8, 12)
    ref = NucleusMoEImagePipeline._pack_latents(x[:, :, 0], 2, 4, 8, 12, 2)
    assert torch.equal(model.pack_latents(x), ref)


def test_the_token_order_is_frame_then_row_then_column_with_c_2_2_features():
    model = _tiny(meta=True)
    c, f, h, w = 4, 3, 8, 12
    x = _video(1, c, f, h, w)
    packed = model.pack_latents(x)
    h2, w2 = h // 2, w // 2
    for fi, i, j in [(0, 0, 0), (0, 0, 5), (0, 3, 0), (1, 0, 0), (2, 3, 5), (1, 2, 4)]:
        token = packed[0, (fi * h2 + i) * w2 + j].reshape(c, 2, 2)
        assert torch.equal(token, x[0, :, fi, 2 * i : 2 * i + 2, 2 * j : 2 * j + 2])


@pytest.mark.parametrize("shape,tokens", PRESETS.values(), ids=["s32760", "s75600"])
def test_the_synthetic_video_shapes_pack_to_the_slice_token_counts(shape, tokens):
    c, f, h, w = shape
    model = _tiny(meta=True)
    x = torch.zeros(1, c, f, h, w)
    assert model.pack_latents(x).shape == (1, tokens, 4 * c)
    assert tokens == f * (h // 2) * (w // 2)


def test_packing_refuses_odd_latents():
    with pytest.raises(ValueError, match="even"):
        _tiny(meta=True).pack_latents(torch.zeros(1, 4, 2, 7, 8))


# ------------------------------------------------------------------------------------------------ adapter


def test_the_adapter_keeps_the_frames_in_img_shapes_and_the_qwen_adapter_still_refuses_them():
    model = _tiny(meta=True)
    batch = {"latents": _video(2, 4, 3, 8, 12), "prompt_embeds": torch.zeros(2, 5, 48)}
    adapter = model.conditioning_adapter()
    assert isinstance(adapter, NucleusConditioningAdapter)
    packed, cond = adapter.adapt(batch)
    assert packed.shape == (2, 3 * 4 * 6, 16)
    assert cond["img_shapes"] == [(3, 4, 6)] * 2  # the flat list the Nucleus forward takes
    image, cond1 = adapter.adapt({"latents": _video(2, 4, 1, 8, 12), "prompt_embeds": torch.zeros(2, 5, 48)})
    assert cond1["img_shapes"] == [(1, 4, 6)] * 2
    qwen = QwenImageConditioningAdapter(pack_fn=model.pack_latents, text_dim=48)
    with pytest.raises(ValueError, match="one frame"):
        qwen.adapt(batch)


# ------------------------------------------------------------------------------------------------ RoPE


def _expected_positions(model, f, h2, w2):
    """Independent construction of the rotary table of an ``(F, H/2, W/2)`` grid from the axis frequencies: the frame index on axis 0,
    the row and column centred on zero (``scale_rope``: positions ``-(n - n // 2) .. n // 2 - 1``) on axes 1 and 2.
    """
    theta = 10000.0
    axes = list(model.config.axes_dims_rope)

    def table(dim, positions):
        inv = 1.0 / theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim)
        return torch.polar(
            torch.ones(len(positions), dim // 2, dtype=torch.float64), positions[:, None].double() * inv
        )

    frame = table(axes[0], torch.arange(f))
    row = table(axes[1], torch.arange(h2) - (h2 - h2 // 2))
    col = table(axes[2], torch.arange(w2) - (w2 - w2 // 2))
    out = torch.cat(
        [
            frame[:, None, None, :].expand(f, h2, w2, -1),
            row[None, :, None, :].expand(f, h2, w2, -1),
            col[None, None, :, :].expand(f, h2, w2, -1),
        ],
        dim=-1,
    )
    return out.reshape(f * h2 * w2, -1)


@pytest.mark.parametrize("grid", [(1, 4, 6), (3, 4, 6), (3, 5, 7), (5, 30, 52)])
def test_the_rope_positions_are_the_frame_height_width_grid_in_token_order(grid):
    model = _tiny()
    f, h2, w2 = grid
    vid, txt = model.pos_embed([grid] * 2, max_txt_seq_len=5, device=torch.device("cpu"))
    assert vid.shape == (f * h2 * w2, sum(TINY["axes_dims_rope"]) // 2)
    expected = _expected_positions(model, f, h2, w2)
    assert torch.allclose(vid.to(torch.complex128), expected, atol=1e-6)
    assert txt.shape[0] == 5  # one rotary row per text token


def test_a_token_and_its_grid_cell_get_the_same_rotary_row_after_packing():
    """The rotary row of token ``t`` is the grid cell ``t`` of the packing: marking one latent cell and finding it in the packed
    sequence gives the cell whose positions ``pos_embed`` assigns to that row."""
    model = _tiny()
    c, f, h, w = 4, 3, 8, 12
    h2, w2 = h // 2, w // 2
    vid, _ = model.pos_embed([(f, h2, w2)], max_txt_seq_len=1, device=torch.device("cpu"))
    for fi, i, j in [(0, 0, 0), (1, 2, 3), (2, 3, 5)]:
        x = torch.zeros(1, c, f, h, w)
        x[0, 0, fi, 2 * i, 2 * j] = 1.0
        t = int(model.pack_latents(x)[0, :, 0].argmax())
        assert t == (fi * h2 + i) * w2 + j
        assert torch.allclose(
            vid[t].to(torch.complex128), _expected_positions(model, f, h2, w2)[t], atol=1e-6
        )


# ------------------------------------------------------------------------------------------------ forward on a video grid


def test_the_stock_forward_and_the_composed_stage_glue_agree_on_a_video_grid_bit_for_bit():
    from primus.backends.diffusion.diffusers.distributed.pp import split_blocks

    model = _tiny().eval()
    x = _video(2, 4, 3, 8, 12, seed=7)
    batch = {"latents": x, "prompt_embeds": torch.randn(2, 5, 48)}
    latents, cond = model.conditioning_adapter().adapt(batch)
    sigma = torch.rand(2, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        stock = NucleusMoEImageTransformer2DModel.forward(
            model,
            hidden_states=latents,
            timestep=sigma,
            encoder_hidden_states=cond["encoder_hidden_states"],
            encoder_hidden_states_mask=None,
            img_shapes=cond["img_shapes"],
            return_dict=False,
        )[0]
        plan = model.pp_plan()
        carry = plan.first_args(model, latents, sigma, cond)
        extra = plan.stage_kwargs(model, latents, sigma, cond)
        for k, ids in enumerate(split_blocks(len(model.transformer_blocks), 3)):
            carry = plan.forward(
                model,
                [model.transformer_blocks[i] for i in ids],
                carry,
                tuple(latents.shape),
                k == 0,
                k == 2,
                **extra,
            )
    assert stock.shape == latents.shape and torch.equal(stock, carry)
    unpacked = model.unpack_latents(stock, cond)
    assert unpacked.shape == x.shape  # the prediction folds back to [B, C, F, H, W]


# ------------------------------------------------------------------------------------------------ the cost hook


def test_the_cost_hook_adds_the_attention_term_per_token_to_every_block():
    """Against the length-free count: the attention term ``4 (S + T) inner`` is added, and the per-sample modulation and the text-side
    projections (counted per image token without a length) are re-weighted to ``1 / S`` and ``T / S``; their sizes come from the
    modules' shapes here, not from the hook."""
    model = _tiny(meta=True)
    base = model.pp_block_costs()
    inner = TINY["num_attention_heads"] * TINY["attention_head_dim"]

    def flops(linear):
        return 2.0 * linear.in_features * linear.out_features

    for s, t in [(48, 5), (4096, 64), (32_760, 512)]:
        with_s = model.pp_block_costs(image_tokens=s, text_tokens=t)
        for blk, b0, b1 in zip(model.transformer_blocks, base.blocks, with_s.blocks):
            per_sample = flops(blk.img_mod[1])
            text = flops(blk.encoder_proj) + flops(blk.attn.add_k_proj) + flops(blk.attn.add_v_proj)
            want = b0 + 4.0 * (s + t) * inner - per_sample * (1 - 1 / s) - text * (1 - t / s)
            assert b1 == pytest.approx(want, rel=1e-12)  # QK^T and PV against every image and text key
        assert with_s.a2a_bytes == base.a2a_bytes
        assert with_s.prologue < base.prologue and with_s.epilogue < base.epilogue


def test_the_attention_term_is_quadratic_in_the_clip_and_zero_without_a_length():
    model = _tiny(meta=True)
    inner = TINY["num_attention_heads"] * TINY["attention_head_dim"]

    def per_clip(s):  # FLOPs of a clip of s tokens: s x the per-token cost
        return s * model.pp_block_costs(image_tokens=s, text_tokens=0).blocks[1]

    # the per-token linear cost and the per-sample constant are at most linear in s here, so the second difference is the S^2 term alone
    h = 1000
    second = per_clip(2 * h + h) - 2 * per_clip(2 * h) + per_clip(2 * h - h)
    assert second == pytest.approx(2 * 4.0 * inner * h * h, rel=1e-9)
    assert model.pp_block_costs(image_tokens=None, text_tokens=512).blocks == model.pp_block_costs().blocks


def test_the_cost_hook_reads_the_synthetic_grid_from_the_options(fresh_options):
    model = _tiny(meta=True)
    base = model.pp_block_costs()
    fresh_options.load(
        {
            "primus_diffusion_data": {
                "synthetic": dict(latent_c=4, latent_t=3, latent_h=8, latent_w=12, text_len=5, text_dim=48)
            }
        }
    )
    got = model.pp_block_costs()
    assert got.blocks == model.pp_block_costs(image_tokens=3 * 4 * 6, text_tokens=5).blocks != base.blocks


def test_the_cost_hook_resolves_the_image_and_the_text_length_on_their_own(fresh_options):
    """One length given, the other from the synthetic source: the missing text length is the source's ``text_len`` (0 without a
    source), the missing image length is the source's grid. Neither is zeroed because the other was passed."""
    model = _tiny(meta=True)
    assert (
        model.pp_block_costs(image_tokens=48).blocks
        == model.pp_block_costs(image_tokens=48, text_tokens=0).blocks
    )
    fresh_options.load(
        {
            "primus_diffusion_data": {
                "synthetic": dict(latent_c=4, latent_t=3, latent_h=8, latent_w=12, text_len=5, text_dim=48)
            }
        }
    )
    image_only = model.pp_block_costs(image_tokens=48).blocks
    assert image_only == model.pp_block_costs(image_tokens=48, text_tokens=5).blocks
    assert image_only != model.pp_block_costs(image_tokens=48, text_tokens=0).blocks
    assert (
        model.pp_block_costs(text_tokens=7).blocks
        == model.pp_block_costs(image_tokens=3 * 4 * 6, text_tokens=7).blocks
    )


def test_the_attention_share_of_a_moe100b_block_grows_with_the_sequence_and_matches_the_arithmetic():
    """On the real moe100b shapes (meta): per-token attention FLOPs 4 x (S + 512) x 6144 against the block's linear + expert FLOPs."""
    cfg = yaml.safe_load(MODEL_YAML.read_text())["model"]["config"]
    model = PrimusNucleusMoEImageTransformer.load(cfg, torch.float32, meta=True)
    shares = []
    for s in (4_096, 32_760, 75_600):
        blocks = model.pp_block_costs(image_tokens=s, text_tokens=512).blocks
        attn = 4.0 * (s + 512) * 6144
        assert blocks[10] > attn and blocks[0] > attn
        shares.append(attn / blocks[10])
    assert (
        shares == sorted(shares)
        and 0.05 < shares[0] < 0.2
        and 0.45 < shares[1] < 0.55
        and 0.65 < shares[2] < 0.72
    )


# ------------------------------------------------------------------------------------------------ the presets


def _resolve(obj):
    if isinstance(obj, str):
        return re.sub(r"\$\{[A-Z_0-9]+:([^}]*)\}", r"\1", obj)
    if isinstance(obj, dict):
        return {k: _resolve(v) for k, v in obj.items()}
    return obj


def _overrides(name):
    return _resolve(yaml.safe_load((EXAMPLES / name).read_text())["modules"]["pre_trainer"]["overrides"])


def test_the_two_presets_differ_only_in_the_latent_and_the_run_name():
    a, b = (_overrides(n) for n in PRESETS)
    strip = lambda o: {  # noqa: E731
        k: v for k, v in o.items() if k not in ("primus_diffusion_data", "training")
    }
    assert strip(a) == strip(b)
    for name, (shape, tokens) in PRESETS.items():
        syn = _overrides(name)["primus_diffusion_data"]["synthetic"]
        assert [syn["latent_c"], syn["latent_t"], syn["latent_h"], syn["latent_w"]] == list(shape)
        assert (syn["text_len"], syn["text_dim"]) == (512, 3584)
        assert syn["latent_t"] * (syn["latent_h"] // 2) * (syn["latent_w"] // 2) == tokens


@pytest.mark.parametrize("bf16_gather", [None, "blocks"])  # "blocks": the GPU memory screen the header names
@pytest.mark.parametrize("name", sorted(PRESETS))
def test_the_presets_load_and_pass_the_setup_checks_on_eight_gpus(
    fresh_options, monkeypatch, name, bf16_gather
):
    from primus.backends.diffusion.diffusers import components, options
    from primus.backends.diffusion.diffusers.args import DiffusersArgBuilder
    from primus.backends.diffusion.diffusers.data.synthetic import SyntheticConfig
    from primus.backends.diffusion.diffusers.distributed import ep_token_choice
    from primus.backends.diffusion.diffusers.perf import policy as pp
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    ov = _overrides(name)
    for k in ("steps", "gradient_accumulation_steps", "save_steps", "seed"):
        ov["training"][k] = int(ov["training"][k])
    # the memory screen of the header, next to the file's router_dtype: float32 (it does not apply to the token-choice router)
    if bf16_gather:
        ov["primus_diffusion_parallel"]["bf16_all_gather"] = bf16_gather
    builder = DiffusersArgBuilder()
    builder.update({**ov, "model": yaml.safe_load(MODEL_YAML.read_text())["model"]})
    args = builder.finalize()
    components.load_all()
    options.validate()
    pp.validate()
    monkeypatch.setenv("WORLD_SIZE", "8")
    # grouped_mm needs Primus-Turbo's grouped_gemm, which imports only on a GPU host: the setup refusal for it is not under test here
    monkeypatch.setattr(ep_token_choice, "require_grouped_mm", lambda: None)
    trainer = DiffusersTrainer.__new__(DiffusersTrainer)
    trainer._validate_ep(args)
    DiffusersTrainer._validate_run_options(args)
    assert options.get("primus_diffusion_moe.router") == "token_choice"
    assert options.get("primus_diffusion_moe.router_dtype") == "float32"
    assert options.get("primus_diffusion_parallel.bf16_all_gather") == bf16_gather
    assert options.get("primus_diffusion_moe.top_k") == 6
    assert options.get("primus_diffusion_moe.shared_expert") is True
    assert args.sections["parallelism"]["ep_size"] == 8
    cfg = SyntheticConfig.from_mapping(options.get("primus_diffusion_data.synthetic"))
    assert cfg.tokens_per_sample() == PRESETS[name][1]


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_the_presets_build_on_meta_at_tiny_width_and_cost_the_preset_sequence(fresh_options, name):
    """The preset's block structure (3 dense + MoE + 1 dense, top-6 + 1 shared token-choice) at a tiny width, with the preset's data
    options loaded: the cost hook reads the preset's grid."""
    arch = dict(yaml.safe_load(MODEL_YAML.read_text())["model"]["config"]["arch"])
    arch.update(  # width only: the structure (40 blocks, strategy, router) is the preset's
        num_attention_heads=2,
        attention_head_dim=32,
        axes_dims_rope=(8, 12, 12),
        joint_attention_dim=48,
        num_experts=8,
        moe_intermediate_dim=32,
        num_layers=10,
    )
    model = PrimusNucleusMoEImageTransformer.load({"arch": arch, "seed": 1}, torch.float32, meta=True)
    ov = _overrides(name)
    model.to_token_choice(top_k=ov["primus_diffusion_moe"]["top_k"], shared_expert=True)
    assert all(p.device.type == "meta" for p in model.parameters())
    moe = [hasattr(block.img_mlp, "gate") for block in model.transformer_blocks]
    kinds = ["moe" if m else "dense" for m in moe]
    assert kinds == ["dense"] * 3 + ["moe"] * 6 + ["dense"]
    syn = dict(ov["primus_diffusion_data"]["synthetic"])
    syn["text_dim"] = 48
    fresh_options.load({"primus_diffusion_data": {"synthetic": syn}})
    tokens = PRESETS[name][1]
    got = model.pp_block_costs().blocks
    assert got == model.pp_block_costs(image_tokens=tokens, text_tokens=512).blocks
    assert got[0] > model.pp_block_costs(image_tokens=1, text_tokens=0).blocks[0]


def test_the_moe100b_model_preset_matches_the_plan_on_the_meta_device():
    cfg = yaml.safe_load(MODEL_YAML.read_text())["model"]["config"]
    model = PrimusNucleusMoEImageTransformer.load(cfg, torch.float32, meta=True)
    n = sum(p.numel() for p in model.parameters())
    assert 105.0e9 < n < 106.5e9  # about 105.7B by arithmetic
    assert all(p.device.type == "meta" for p in model.parameters())
    assert (len(model.transformer_blocks), model.inner_dim) == (40, 6144)
    layers = model.ep_plan()
    assert len(layers) == 36 and layers[0].experts.num_experts == 64


def test_the_moe100b_block_linear_cost_counts_each_layer_at_its_real_multiplicity():
    """Closed form on the moe100b shapes (d 6144, top-6 + shared, mi 2048, 64 experts, 512 text tokens of width 3584): about
    0.835 GF per image token; the per-sample modulation and the text-side layers add only a few MF."""
    cfg = yaml.safe_load(MODEL_YAML.read_text())["model"]["config"]
    model = PrimusNucleusMoEImageTransformer.load(cfg, torch.float32, meta=True)
    d, mi, e, s, t, txt = 6144, 2048, 64, 32_760, 512, 3584
    closed = 2 * (4 * d * d + (6 + 1) * 3 * d * mi + d * e)
    text = (2 * txt * d + 2 * 2 * d * d) * t / s  # encoder_proj + add_k + add_v over the text tokens
    sample = 2 * d * 6 * d / s  # img_mod: one Linear(d, 6 d) per sample
    got = model.pp_block_costs(image_tokens=s, text_tokens=t).blocks[10] - 4.0 * (s + t) * d
    assert got == pytest.approx(closed + text + sample, rel=0.01)
    assert 0.80e9 < got < 0.87e9
    model.to_token_choice(
        top_k=6, shared_expert=True
    )  # the swapped layers keep their routed-expert FLOPs in the count
    swapped = model.pp_block_costs(image_tokens=s, text_tokens=t).blocks[10] - 4.0 * (s + t) * d
    assert swapped == pytest.approx(closed + text + sample, rel=0.01)
    # the old per-token count charged ``img_mod`` and the text layers to every image token: 1.33 GF
    assert model.pp_block_costs().blocks[10] > 1.2e9


def test_the_prologue_and_epilogue_count_the_per_sample_layers_once_per_sample():
    cfg = yaml.safe_load(MODEL_YAML.read_text())["model"]["config"]
    model = PrimusNucleusMoEImageTransformer.load(cfg, torch.float32, meta=True)
    legacy = model.pp_block_costs()
    known = model.pp_block_costs(image_tokens=32_760, text_tokens=512)
    assert legacy.prologue > 0.5e9  # time_text_embed per token: the inflated count
    assert known.prologue < 0.01 * legacy.prologue
    assert known.epilogue < legacy.epilogue


def test_one_training_step_on_a_video_latent_gives_a_finite_loss(tmp_path, fresh_options):
    """Trainer loop + flow-matching objective on a synthetic video latent (``latent_t: 3``) of a tiny Nucleus model."""
    from primus.backends.diffusion.diffusers import components, models
    from primus.backends.diffusion.diffusers.args import DiffusersArgBuilder
    from primus.backends.diffusion.diffusers.trainer import DiffusersTrainer

    models.load_all()
    components.load_all()
    b = DiffusersArgBuilder()
    b.update(
        {
            "model": {"name": "nucleus_moe", "impl": "diffusers", "config": {"arch": dict(TINY), "seed": 3}},
            "training": {"steps": 1, "output_dir": str(tmp_path / "out"), "save_steps": 0},
            "data": {"source": "synthetic_latents"},
            "optimizer": {"lr": 1e-3},
            "primus_diffusion_data": {
                "batch_size": 2,
                "synthetic": dict(latent_c=4, latent_t=3, latent_h=8, latent_w=12, text_len=5, text_dim=48),
            },
            "primus_diffusion_objective": {"name": "flow_matching", "timestep_scheme": "uniform"},
            "primus_diffusion_attention": {"backend": "sdpa"},
        }
    )
    t = DiffusersTrainer.__new__(DiffusersTrainer)  # skip the Primus runtime constructor
    t.backend_args, t.loop, t.engine = b.finalize(), None, None
    t.setup()
    t.init()
    t.train()
    assert len(t.loop.history) == 1 and torch.isfinite(torch.tensor(float(t.loop.history[0]["loss"])))
