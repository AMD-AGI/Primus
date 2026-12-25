###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Nucleus-Image Ulysses context parallelism, single-process rungs (CPU, no weights): the plan and the capability (R0), the refusals
(R0), the joint-key-order invariance of attention (R1), the CP-local carry signature helper (R4, static half), the moe100b and
nucleus32 presets at ``sp_size: 8`` (R6) and the pipeline x context-parallel refusal (R7). The multi-process rungs (R2-R5) are in
``test_nucleus_cp.py``."""

from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import yaml  # noqa: E402
from diffusers.models._modeling_parallel import (  # noqa: E402
    ContextParallelInput,
    ContextParallelOutput,
)

from primus.backends.diffusion.diffusers.attention import cp as cpmod  # noqa: E402
from primus.backends.diffusion.diffusers.models.nucleus_image.model import (  # noqa: E402
    PrimusNucleusMoEImageTransformer,
    nucleus_cp_carry_meta,
)

ROOT = Path(__file__).resolve().parents[7]
EXAMPLES = ROOT / "examples" / "diffusion" / "configs" / "MI355X"
MODELS = ROOT / "primus" / "configs" / "models" / "diffusion"

TINY = dict(
    patch_size=2,
    in_channels=16,
    out_channels=4,
    num_layers=3,
    attention_head_dim=32,
    num_attention_heads=4,
    joint_attention_dim=48,
    axes_dims_rope=(8, 12, 12),
    moe_enabled=True,
    dense_moe_strategy="leave_first_block_dense",
    num_experts=4,
    moe_intermediate_dim=32,
    capacity_factors=2.0,
)
GRID = (3, 4, 6)  # (F, H/2, W/2): 72 image tokens
TEXT = 6


def _tiny(meta=False):
    return PrimusNucleusMoEImageTransformer.load({"arch": dict(TINY), "seed": 3}, torch.float32, meta=meta)


def _under_cp(model, ulysses, ring=1):
    """What ``enable_context_parallel`` records on the model (the attribute the refusals read), without a process group."""
    cfg = SimpleNamespace(ulysses_degree=ulysses, ring_degree=ring)
    model._parallel_config = SimpleNamespace(context_parallel_config=cfg)
    return model


# ------------------------------------------------------------------------------------------------ R0: plan and capability


def test_the_plan_is_the_qwen_image_plan_without_the_qwen_only_keys_and_with_the_text_split_at_every_block():
    plan = _tiny(meta=True).cp_plan()
    assert plan == {
        "transformer_blocks.0": {
            "hidden_states": ContextParallelInput(split_dim=1, expected_dims=3, split_output=False),
        },
        # a Nucleus block returns only the image stream: every block is handed the full text, so every block splits it
        "transformer_blocks.*": {
            "encoder_hidden_states": ContextParallelInput(split_dim=1, expected_dims=3, split_output=False),
        },
        "pos_embed": {
            0: ContextParallelInput(split_dim=0, expected_dims=2, split_output=True),
            1: ContextParallelInput(split_dim=0, expected_dims=2, split_output=True),
        },
        "proj_out": ContextParallelOutput(gather_dim=1, expected_dims=3),
    }
    flat = repr(plan)
    assert "modulate_index" not in flat and "encoder_hidden_states_mask" not in flat and "temb" not in flat
    assert "transformer_blocks.0" in plan and "transformer_blocks.*" in plan


def test_the_capability_is_declared_with_the_others_kept():
    caps = PrimusNucleusMoEImageTransformer.capabilities
    assert caps.cp and caps.ep and caps.pp and "token_choice" in caps.ep_routers


def test_the_cp_plan_names_exist_on_the_model():
    model = _tiny(meta=True)
    names = dict(model.named_modules())
    assert "transformer_blocks.0" in names and "pos_embed" in names and "proj_out" in names


def _call_check(model, tokens, text):
    latents = torch.empty(1, tokens, 16, device="meta")
    cond = {"encoder_hidden_states": torch.empty(1, text, 48, device="meta"), "img_shapes": [(1, 1, tokens)]}
    model._check_cp_inputs(latents, cond)
    return cond


def test_no_check_without_context_parallelism():
    _call_check(_tiny(meta=True), 7, 5)  # an odd clip is fine at cp 1


def test_32760_tokens_are_refused_at_cp16_and_75600_at_cp32_but_not_at_cp8():
    model = _tiny(meta=True)
    with pytest.raises(cpmod.ContextParallelUnsupported, match=r"image_tokens=32760 is not divisible by 16"):
        _call_check(_under_cp(model, 16), 32_760, 512)
    with pytest.raises(cpmod.ContextParallelUnsupported, match=r"image_tokens=75600 is not divisible by 32"):
        _call_check(_under_cp(model, 32), 75_600, 512)
    _call_check(_under_cp(model, 8), 32_760, 512)
    _call_check(_under_cp(model, 8), 75_600, 512)


def test_a_text_length_that_does_not_divide_is_refused_not_padded():
    with pytest.raises(cpmod.ContextParallelUnsupported, match=r"text_tokens=6 is not divisible by 4"):
        _call_check(_under_cp(_tiny(meta=True), 4), 72, 6)


def test_a_text_mask_is_refused_under_cp():
    model = _under_cp(_tiny(meta=True), 2)
    latents = torch.empty(1, 72, 16, device="meta")
    cond = {
        "encoder_hidden_states": torch.empty(1, 6, 48, device="meta"),
        "encoder_hidden_states_mask": torch.ones(1, 6, dtype=torch.long, device="meta"),
        "img_shapes": [GRID],
    }
    with pytest.raises(cpmod.ContextParallelUnsupported, match="takes no text mask"):
        model._check_cp_inputs(latents, cond)


def test_a_mask_is_fine_without_cp():
    model = _tiny(meta=True)
    cond = {
        "encoder_hidden_states": torch.empty(1, 6, 48, device="meta"),
        "encoder_hidden_states_mask": torch.ones(1, 6, dtype=torch.long, device="meta"),
        "img_shapes": [GRID],
    }
    model._check_cp_inputs(torch.empty(1, 72, 16, device="meta"), cond)


def test_ring_is_refused_when_context_parallelism_is_enabled_and_when_running():
    model = _tiny(meta=True)
    with pytest.raises(cpmod.ContextParallelUnsupported, match="ring context parallelism is not supported"):
        cpmod.enable_context_parallel(model, 2, 2)
    with pytest.raises(cpmod.ContextParallelUnsupported, match="ring context parallelism is not supported"):
        _call_check(_under_cp(model, 2, ring=2), 72, 6)


def test_the_ulysses_degree_must_divide_the_heads():
    with pytest.raises(cpmod.ContextParallelUnsupported, match="must divide the number of attention heads"):
        cpmod.enable_context_parallel(_tiny(meta=True), 3, 1)  # 4 heads


def test_expert_choice_with_cp_stays_refused(fresh_options):
    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.distributed.ep import validate_ep

    options.load({"primus_diffusion_moe": {"router": "expert_choice"}})
    with pytest.raises(ValueError, match="expert-choice routing picks the top tokens"):
        validate_ep(2, "zero3", 1, 2, False, False, world_size=2)
    options.load({"primus_diffusion_moe": {"router": "token_choice"}})
    validate_ep(2, "zero3", 1, 2, False, False, world_size=2)  # token choice x CP is allowed


# ------------------------------------------------------------------------------------------------ R1: key order


def test_attention_is_invariant_to_the_ulysses_joint_key_order(monkeypatch):
    """Ulysses all-gathers the keys as ``[img0; txt0; img1; txt1]``; the stock order is ``[img; txt]``. Attention without a mask must
    not care (max relative difference, fp32)."""
    from diffusers.models.transformers import transformer_nucleusmoe_image as T

    torch.manual_seed(0)
    model = _tiny().eval()
    b, s, t, cp = 2, 72, TEXT, 2
    block = model.transformer_blocks[1]  # a MoE block: the whole block is run
    hidden = torch.randn(b, s, model.inner_dim)
    text = torch.randn(b, t, TINY["joint_attention_dim"])
    temb = torch.randn(b, model.inner_dim)
    rot = model.pos_embed([GRID] * b, max_txt_seq_len=t, device=hidden.device)
    stock = T.dispatch_attention_fn
    perm = torch.cat(
        [
            torch.cat([torch.arange(s // cp) + r * (s // cp), s + torch.arange(t // cp) + r * (t // cp)])
            for r in range(cp)
        ]
    )
    assert sorted(perm.tolist()) == list(range(s + t)) and perm.tolist() != list(range(s + t))

    calls = []

    def permuted(q, k, v, **kw):
        calls.append(k.shape)
        return stock(q, k[:, perm], v[:, perm], **kw)

    with torch.no_grad():
        ref = block(hidden_states=hidden, encoder_hidden_states=text, temb=temb, image_rotary_emb=rot)
        monkeypatch.setattr(T, "dispatch_attention_fn", permuted)
        got = block(hidden_states=hidden, encoder_hidden_states=text, temb=temb, image_rotary_emb=rot)
    assert calls == [
        (b, s + t, TINY["num_attention_heads"], TINY["attention_head_dim"])
    ]  # the permuted path ran
    rel = float((got - ref).abs().max() / ref.abs().max())
    print(f"R1 permuted-key attention, max rel error {rel:.3g}")
    assert rel <= 1e-6, rel
    assert not torch.equal(got, torch.zeros_like(got))


# ------------------------------------------------------------------------------------------------ carry signature


def test_the_carry_meta_is_the_stage_boundary_carry_cp_local_hidden_full_text_and_unsplit_temb():
    model = _tiny(meta=True)
    meta = nucleus_cp_carry_meta(model, [GRID] * 2, TEXT, 2, torch.bfloat16)
    inner = TINY["num_attention_heads"] * TINY["attention_head_dim"]
    assert meta == (
        ((2, 36, inner), torch.bfloat16),
        ((2, TEXT, TINY["joint_attention_dim"]), torch.bfloat16),  # the full text: each block splits it again
        ((2, inner), torch.bfloat16),
    )
    four = nucleus_cp_carry_meta(model, [GRID] * 2, 8, 4, torch.float32)
    assert four[1][0] == (2, 8, TINY["joint_attention_dim"]) and four[0][0] == (2, 18, inner)
    full = nucleus_cp_carry_meta(model, [GRID] * 2, TEXT, 1, torch.float32)
    assert [shape for shape, _ in full] == [
        (2, 72, inner),
        (2, TEXT, TINY["joint_attention_dim"]),
        (2, inner),
    ]


def test_the_carry_meta_refuses_what_does_not_split():
    model = _tiny(meta=True)
    with pytest.raises(ValueError, match="text_tokens=6 is not divisible by 4"):
        nucleus_cp_carry_meta(model, [GRID], TEXT, 4, torch.float32)
    with pytest.raises(ValueError, match="image_tokens=72 is not divisible by 5"):
        nucleus_cp_carry_meta(model, [GRID], 10, 5, torch.float32)
    with pytest.raises(ValueError, match="cp must be"):
        nucleus_cp_carry_meta(model, [GRID], TEXT, 0, torch.float32)


def test_the_carry_meta_has_the_slice_runner_signature_format():
    """A tuple of ``((shape tuple), dtype)``: the format ``slice_runner.carry_meta_from_prologue`` returns (checked against the stage
    glue on a full model: the carry of a prologue-only stage 0 is the unsplit signature)."""
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        nucleus_stage_forward,
    )

    model = _tiny()
    b = 2
    latents = torch.randn(b, 72, 16)
    text = torch.randn(b, TEXT, TINY["joint_attention_dim"])
    with torch.no_grad():
        out = nucleus_stage_forward(
            model, [], (latents, torch.rand(b), text), (b, 72, 16), True, False, img_shapes=[GRID] * b
        )
    got = tuple((tuple(x.shape), x.dtype) for x in out)
    assert got == nucleus_cp_carry_meta(model, [GRID] * b, TEXT, 1, torch.float32)


# ------------------------------------------------------------------------------------------------ R6: presets at sp_size 8

P1 = "nucleus_moe_32b_diffusers-video_s32760_ep8_cp8.yaml"
VIDEO_PRESETS = {
    "nucleus_moe_100b_diffusers-video_s32760.yaml": 32_760,
    "nucleus_moe_100b_diffusers-video_s75600.yaml": 75_600,
    P1: 32_760,
}


def _resolve(obj):
    import re

    if isinstance(obj, str):
        return re.sub(r"\$\{[A-Z_0-9]+:([^}]*)\}", r"\1", obj)
    if isinstance(obj, dict):
        return {k: _resolve(v) for k, v in obj.items()}
    return obj


@pytest.mark.parametrize("bf16_gather", [None, "blocks"])  # "blocks": the GPU memory screen the header names
@pytest.mark.parametrize("name", sorted(VIDEO_PRESETS))
def test_the_video_presets_pass_the_setup_checks_at_cp8_ep8_on_eight_ranks(
    fresh_options, monkeypatch, name, bf16_gather
):
    from primus.backends.diffusion.diffusers import components, options
    from primus.backends.diffusion.diffusers.args import DiffusersArgBuilder
    from primus.backends.diffusion.diffusers.distributed import ep_token_choice
    from primus.backends.diffusion.diffusers.distributed.mesh import resolve_dims
    from primus.backends.diffusion.diffusers.perf import policy as pp
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    node = yaml.safe_load((EXAMPLES / name).read_text())["modules"]["pre_trainer"]
    ov = _resolve(node["overrides"])
    for k in ("steps", "gradient_accumulation_steps", "save_steps", "seed"):
        ov["training"][k] = int(ov["training"][k])
    # the memory screen of the header, next to the file's router_dtype: float32 (it does not apply to the token-choice router)
    if bf16_gather:
        ov["primus_diffusion_parallel"]["bf16_all_gather"] = bf16_gather
    model = yaml.safe_load((MODELS / node["model"]).read_text())["model"]
    builder = DiffusersArgBuilder()
    builder.update({**ov, "model": model})
    args = builder.finalize()
    components.load_all()
    options.validate()
    pp.validate()
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setattr(
        ep_token_choice, "require_grouped_mm", lambda: None
    )  # Turbo's grouped_gemm imports only on a GPU host
    trainer = DiffusersTrainer.__new__(DiffusersTrainer)
    trainer._validate_ep(args)
    DiffusersTrainer._validate_run_options(args)
    par = args.sections["parallelism"]
    assert (par["sp_size"], par["ep_size"]) == (8, 8)
    assert options.get("primus_diffusion_moe.router_dtype") == "float32"
    assert options.get("primus_diffusion_parallel.bf16_all_gather") == bf16_gather
    dims = resolve_dims(8, ep=8, cp=8)
    assert dims.cp == 8 and dims.dp_shard * dims.cp == 8 and (dims.dp_shard * dims.cp) % 8 == 0
    syn = options.get("primus_diffusion_data.synthetic")
    tokens = syn["latent_t"] * (syn["latent_h"] // 2) * (syn["latent_w"] // 2)
    assert tokens == VIDEO_PRESETS[name]
    heads = model["config"]["arch"]["num_attention_heads"]
    assert heads % 8 == 0  # Ulysses 8 divides the heads
    m = _under_cp(PrimusNucleusMoEImageTransformer.__new__(PrimusNucleusMoEImageTransformer), 8)
    cpmod.require_even_split(
        m, image_tokens=tokens, text_tokens=syn["text_len"]
    )  # the clip's image tokens and its text tokens split by 8


# ------------------------------------------------------------------------------------------------ R7: PP x CP


def test_pipeline_with_context_parallelism_is_accepted_for_nucleus_through_its_declaration_only():
    """The refusal of PP x CP is lifted for a model that declares ``Capabilities.pp_cp`` (Nucleus does: ``test_pp_cp_unit.py`` and
    ``test_pp_cp_cpu.py`` hold the evidence), and stays for the call that does not pass the declaration."""
    from primus.backends.diffusion.diffusers.distributed.pp import validate_pp

    caps = PrimusNucleusMoEImageTransformer.capabilities
    assert (
        caps.pp and caps.cp and caps.pp_cp
    )  # the model takes pipeline stages, context parallelism and both together
    with pytest.raises(ValueError, match=r"is refused with context parallelism \(parallelism.sp_size 2\)"):
        validate_pp(2, "zero3", 2, 1, lora=False, quantized=False, grad_accum=4)
    validate_pp(2, "zero3", 2, 1, lora=False, quantized=False, grad_accum=4, pp_cp=caps.pp_cp)


# ------------------------------------------------------------------------------------------------ the diffusers version gate


@pytest.fixture
def restore_ulysses_backward():
    from diffusers.models import attention_dispatch as ad

    cls = ad.TemplatedUlyssesAttention
    orig = cls.__dict__[
        "backward"
    ]  # possibly the patched one: an earlier test or run in this process may have applied it

    def stock_stand_in(
        ctx, grad_out, *args
    ):  # an unmarked backward, so "not yet patched" holds whatever ran before
        raise NotImplementedError

    cls.backward = staticmethod(stock_stand_in)
    yield cls
    cls.backward = orig


@pytest.mark.parametrize(
    "version,applies",
    [
        ("0.43.0", True),
        ("0.43.2", True),
        ("0.43.0.dev0", True),
        ("0.42.1", False),
        ("0.44.0", False),
        ("1.0.0", False),
    ],
)
def test_the_ulysses_backward_patch_applies_on_diffusers_0_43_only(
    monkeypatch, restore_ulysses_backward, version, applies
):
    cls = restore_ulysses_backward
    before = cls.backward
    monkeypatch.setattr(cpmod, "diffusers_version", lambda: version)
    assert cpmod.ulysses_backward_patch_applies() is applies
    assert cpmod.fix_ulysses_backward_for_unequal_kv() is applies
    assert (cls.backward is before) is (not applies)  # another version keeps diffusers' own backward


@pytest.mark.parametrize("version", ["0.42.1", "0.44.0"])
def test_unequal_kv_cp_is_refused_on_another_diffusers_and_names_the_pin(
    monkeypatch, restore_ulysses_backward, version
):
    model = _tiny(meta=True)
    assert model.cp_unequal_kv
    monkeypatch.setattr(cpmod, "diffusers_version", lambda: version)
    before = restore_ulysses_backward.backward
    with pytest.raises(
        cpmod.ContextParallelUnsupported, match=rf"diffusers {version} Ulysses backward only handles equal"
    ):
        cpmod.enable_context_parallel(model, 2, 1)
    assert restore_ulysses_backward.backward is before


def test_equal_kv_models_need_no_patch_and_are_not_refused_on_another_diffusers(
    monkeypatch, restore_ulysses_backward
):
    """Only a model with ``cp_unequal_kv`` is refused: the gate does not stop Wan / Qwen-Image / Flux on a different diffusers."""
    from primus.backends.diffusion.diffusers.interface import PrimusDiffusionModel

    assert PrimusDiffusionModel.cp_unequal_kv is False
    monkeypatch.setattr(cpmod, "diffusers_version", lambda: "0.44.0")
    calls = []
    model = _tiny(meta=True)
    model.cp_unequal_kv = False
    monkeypatch.setattr(model, "enable_parallelism", lambda **kw: calls.append(kw), raising=False)
    monkeypatch.setattr(cpmod, "_parallel_root_mesh", lambda u, r: None)
    before = restore_ulysses_backward.backward
    cpmod.enable_context_parallel(model, 2, 1)
    assert len(calls) == 1 and restore_ulysses_backward.backward is before


@pytest.mark.parametrize("unequal", [False, True])
def test_the_ulysses_backward_is_replaced_only_for_a_model_with_unequal_kv(
    monkeypatch, restore_ulysses_backward, unequal
):
    """On diffusers 0.43 every CP run reaches diffusers' Ulysses class; only a model whose keys differ in length from its queries
    gets the replacement backward, the equal-length models (Flux, Qwen-Image, Wan) keep diffusers' own."""
    monkeypatch.setattr(cpmod, "diffusers_version", lambda: "0.43.0")
    model = _tiny(meta=True)
    model.cp_unequal_kv = unequal
    monkeypatch.setattr(model, "enable_parallelism", lambda **kw: None, raising=False)
    monkeypatch.setattr(cpmod, "_parallel_root_mesh", lambda u, r: None)
    before = restore_ulysses_backward.backward
    cpmod.enable_context_parallel(model, 2, 1)
    assert (restore_ulysses_backward.backward is before) is (not unequal)


def test_the_model_base_declares_the_degree_check_as_a_no_op():
    from primus.backends.diffusion.diffusers.interface import PrimusDiffusionModel

    assert PrimusDiffusionModel.check_cp_degrees(object(), 8, 4) is None


def test_the_nucleus32_model_preset_matches_the_plan_on_the_meta_device():
    cfg = yaml.safe_load((MODELS / "nucleus_moe_32b_diffusers.yaml").read_text())["model"]["config"]
    model = PrimusNucleusMoEImageTransformer.load(cfg, torch.float32, meta=True)
    n = sum(p.numel() for p in model.parameters())
    assert abs(n / 31.6e9 - 1) < 0.01, n  # 31.593B by arithmetic (the YAML says about 31.6B)
    assert (len(model.transformer_blocks), model.inner_dim) == (32, 2048)
