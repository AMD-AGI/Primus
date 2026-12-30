###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_flux.fused_qkv`` (CPU, tiny Flux): fused ``to_qkv`` (every attention) and ``to_added_qkv`` (double
blocks' text stream).

Covers the structure, the weight round trip (bitwise), forward / gradient agreement with the unfused model (fp32
rounding), export and ``save_pretrained`` under stock diffusers names, the resume guard, FLOPs, the refusals and the
build hook."""

import copy

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("diffusers")

from diffusers import FluxTransformer2DModel  # noqa: E402

from primus.backends.diffusion.diffusers import models, options  # noqa: E402
from primus.backends.diffusion.diffusers.distributed.projection_fusion import (  # noqa: E402
    PROJECTION_FUSION_HOOK_ORDER,
    ProjectionFusionBuildHook,
)
from primus.backends.diffusion.diffusers.export.exporter import (  # noqa: E402
    export_tensors,
)
from primus.backends.diffusion.diffusers.models.flux import fused_qkv  # noqa: E402
from primus.backends.diffusion.diffusers.models.flux.model import (  # noqa: E402
    PrimusFluxTransformer,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)

FLUX = "primus_diffusion_flux"
CFG = {**tm.FLUX_CONFIG, "num_layers": 2, "num_single_layers": 2}


def flux(seed=0, fused=False):
    torch.manual_seed(seed)
    model = PrimusFluxTransformer(**CFG)
    if fused:
        model.fuse_qkv_for_training()
    return model


def grads_by_stock_name(model, fused_model=None):
    out = {}
    split = (fused_model or model).export_splits() or {}
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        if name in split:
            out.update(dict(fused_qkv.split_rows(p.grad, split[name])))
        else:
            out[name] = p.grad.clone()
    return out


@pytest.fixture
def load(fresh_options):
    def setter(**sections):
        options.load(sections)

    return setter


def test_option_is_declared_and_off_by_default(fresh_options):
    options.load({})
    assert fused_qkv.option() is False
    options.load({FLUX: {"fused_qkv": True}})
    options.validate()  # a declared key
    assert fused_qkv.option() is True


def test_off_leaves_the_model_untouched(load):
    load()
    hook = ProjectionFusionBuildHook()
    model = flux()
    assert hook.applies(model, None) is False
    assert model.export_splits() is None and model.runtime_state() == {}
    assert not any(hasattr(b.attn, "to_qkv") for b in model.transformer_blocks)


def test_fusion_structure():
    plain, model = flux(), flux(fused=True)
    assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in plain.parameters())
    inner = CFG["num_attention_heads"] * CFG["attention_head_dim"]
    for block in model.transformer_blocks:  # double: image and text stream
        a = block.attn
        assert a.fused_projections and a.to_qkv.weight.shape == (3 * inner, inner)
        assert a.to_added_qkv.weight.shape == (3 * inner, inner)
        assert not any(
            hasattr(a, n) for n in ("to_q", "to_k", "to_v", "add_q_proj", "add_k_proj", "add_v_proj")
        )
    for block in model.single_transformer_blocks:  # single: image stream only
        a = block.attn
        assert a.fused_projections and a.to_qkv.weight.shape == (3 * inner, inner)
        assert not hasattr(a, "to_added_qkv") and not hasattr(a, "to_q")

    # each fused module takes the slot of the first original it replaces (parameter order: same place, fewer tensors)
    def children(attn):
        return [n for n, _ in attn.named_children()]

    def fused_order(
        names,
    ):  # the unfused order with to_q -> to_qkv, add_q_proj -> to_added_qkv, the other halves gone
        slot = {"to_q": "to_qkv", "add_q_proj": "to_added_qkv"}
        return [slot.get(n, n) for n in names if n not in ("to_k", "to_v", "add_k_proj", "add_v_proj")]

    double, single = children(model.transformer_blocks[0].attn), children(
        model.single_transformer_blocks[0].attn
    )
    assert double == fused_order(children(plain.transformer_blocks[0].attn))
    assert single == fused_order(children(plain.single_transformer_blocks[0].attn))
    assert double[double.index("norm_k") + 1] == "to_qkv"
    assert double[double.index("norm_added_k") + 1] == "to_added_qkv"
    assert single[single.index("norm_k") + 1] == "to_qkv"


def test_idempotent_and_partial_fusion_refused():
    model = flux(fused=True)
    assert model.fuse_qkv_for_training() == 4
    partial = flux()
    fused_qkv.fuse_attention(partial.transformer_blocks[0].attn)
    with pytest.raises(ValueError, match="partially fused"):
        partial.fuse_qkv_for_training()


def test_weights_round_trip_bitwise():
    plain, model = flux(seed=3), flux(seed=3, fused=True)
    got = dict(export_tensors(model))
    want = plain.state_dict()
    assert set(got) == set(want) and not any("to_qkv" in k or "to_added_qkv" in k for k in got)
    assert all(torch.equal(got[k], want[k]) for k in want)
    for t in got.values():
        assert t.untyped_storage().nbytes() == t.nbytes and t.storage_offset() == 0  # cloned, not a view


def test_forward_and_gradients_match_the_unfused_model():
    plain, model = flux(seed=4), flux(seed=4, fused=True)
    latents, t, cond = tm.flux_batch()
    a, b = plain.predict(latents, t, cond), model.predict(latents, t, cond)
    torch.testing.assert_close(b, a, rtol=1e-5, atol=1e-6)
    a.pow(2).mean().backward()
    b.pow(2).mean().backward()
    want, got = grads_by_stock_name(plain), grads_by_stock_name(model)
    assert set(got) == set(want)
    for k in want:
        torch.testing.assert_close(got[k], want[k], rtol=1e-4, atol=1e-6, msg=k)


def test_fused_qkv_matches_the_unfused_model_under_bf16_autocast():
    """The default precision of the trainer (FP32 master weights under BF16 autocast): ``fused_qkv`` is plain PyTorch, so
    it needs neither BF16 parameters nor a guard; fused and unfused agree to BF16 rounding, forward and gradients.
    """
    plain, model = flux(seed=4), flux(seed=4, fused=True)
    latents, t, cond = tm.flux_batch()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        a, b = plain.predict(latents, t, cond), model.predict(latents, t, cond)
    assert a.dtype == b.dtype == torch.bfloat16
    a.float().pow(2).mean().backward()
    b.float().pow(2).mean().backward()

    def close(got, want):
        return (got.float() - want.float()).norm() <= 0.05 * want.float().norm() + 1e-6

    assert close(b, a)
    want, got = grads_by_stock_name(plain), grads_by_stock_name(model)
    assert set(got) == set(want)
    assert all(p.dtype == torch.float32 for p in model.parameters())  # the masters stay FP32
    assert all(close(got[k], want[k]) for k in want), [k for k in want if not close(got[k], want[k])]


def test_bitwise_weights_with_bias_and_row_layout():
    model = flux(seed=5, fused=True)
    plain = flux(seed=5)
    a, p = model.transformer_blocks[0].attn, plain.transformer_blocks[0].attn
    rows = a.to_qkv.weight.shape[0] // 3
    for i, name in enumerate(("to_q", "to_k", "to_v")):
        assert torch.equal(a.to_qkv.weight[i * rows : (i + 1) * rows], getattr(p, name).weight)
        assert torch.equal(a.to_qkv.bias[i * rows : (i + 1) * rows], getattr(p, name).bias)
    for i, name in enumerate(("add_q_proj", "add_k_proj", "add_v_proj")):
        assert torch.equal(a.to_added_qkv.weight[i * rows : (i + 1) * rows], getattr(p, name).weight)


def test_save_pretrained_writes_stock_names_and_loads_in_stock_diffusers(tmp_path):
    plain, model = flux(seed=6), flux(seed=6, fused=True)
    model.save_pretrained(tmp_path)
    stock = FluxTransformer2DModel.from_pretrained(tmp_path)
    latents, t, cond = tm.flux_batch()
    with torch.no_grad():
        want = plain.predict(latents, t, cond)
        got = stock(
            hidden_states=latents, timestep=t, pooled_projections=cond["pooled_projections"],
            encoder_hidden_states=cond["encoder_hidden_states"],
            img_ids=models.flux.model.flux_ids(4, 4, 6, "cpu")[0], txt_ids=models.flux.model.flux_ids(4, 4, 6, "cpu")[1],
            return_dict=False,
        )[0]  # fmt: skip
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
    assert getattr(model, "_primus_fused_qkv", False)  # the model itself stays fused


def test_resume_guard():
    plain, fused = flux(), flux(fused=True)
    assert plain.runtime_state() == {} and fused.runtime_state() == {"flux_fused_qkv": True}
    plain.check_resume_state(plain.runtime_state())
    plain.check_resume_state(None)
    fused.check_resume_state(fused.runtime_state())
    with pytest.raises(ValueError, match="fused_qkv=true, this run has false"):
        plain.check_resume_state(fused.runtime_state())
    with pytest.raises(ValueError, match="fused_qkv=false, this run has true"):
        fused.check_resume_state({})


def test_flops_do_not_change():
    plain, fused = flux(), flux(fused=True)
    latents, _, cond = tm.flux_batch()
    assert fused.flops_per_sample(latents, cond) == plain.flops_per_sample(latents, cond)


def test_refusals(load):
    # a quantized / wrapped projection
    model = flux()

    class Wrapped(torch.nn.Linear):
        pass

    lin = model.transformer_blocks[0].attn.to_k
    wrapped = Wrapped(lin.in_features, lin.out_features)
    model.transformer_blocks[0].attn.to_k = wrapped
    with pytest.raises(ValueError, match="not a plain nn.Linear"):
        model.fuse_qkv_for_training()
    assert not hasattr(model.transformer_blocks[0].attn, "to_qkv")  # nothing half-fused
    # a different attention processor
    model = flux()

    class Other(type(model.transformer_blocks[0].attn.processor)):
        pass

    model.transformer_blocks[1].attn.set_processor(Other())
    with pytest.raises(ValueError, match="FluxAttnProcessor"):
        model.fuse_qkv_for_training()
    assert not hasattr(model.transformer_blocks[0].attn, "to_qkv")
    # a frozen / mixed requires_grad projection
    model = flux()
    model.single_transformer_blocks[0].attn.to_v.weight.requires_grad_(False)
    with pytest.raises(ValueError, match="requires_grad"):
        model.fuse_qkv_for_training()
    # already fused by diffusers
    model = flux()
    model.transformer_blocks[0].attn.fused_projections = True
    with pytest.raises(ValueError, match="already fused"):
        model.fuse_qkv_for_training()
    # precision groups name the stock projections
    load(primus_diffusion_precision={"groups": {"qkv": "mxfp4"}})
    with pytest.raises(ValueError, match="precision.groups"):
        flux().fuse_qkv_for_training()


def test_hook_order_lora_and_wrong_family(load):
    hook = ProjectionFusionBuildHook()
    assert hook.order == PROJECTION_FUSION_HOOK_ORDER == 150
    load(**{FLUX: {"fused_qkv": True}})
    model = flux()
    assert hook.applies(model, None) is True
    assert hook.apply(model, None) is model and model.runtime_state() == {"flux_fused_qkv": True}
    load(**{FLUX: {"fused_qkv": True}, "primus_diffusion_lora": {"rank": 4}})
    with pytest.raises(ValueError, match="primus_diffusion_flux.fused_qkv is not supported with LoRA"):
        hook.apply(flux(), None)
    # the Flux key on a model of another family
    load(**{FLUX: {"fused_qkv": True}})
    with pytest.raises(
        ValueError, match="primus_diffusion_flux.fused_qkv: Linear has no fuse_qkv_for_training"
    ):
        hook.apply(torch.nn.Linear(2, 2), None)  # a model without a fusion of its own


def test_deepcopy_keeps_the_fused_state():
    model = flux(seed=7, fused=True)
    clone = copy.deepcopy(model)
    assert clone.export_splits() == model.export_splits()
    latents, t, cond = tm.flux_batch()
    torch.testing.assert_close(clone.predict(latents, t, cond), model.predict(latents, t, cond))


def test_quantized_precision_and_unequal_projections_are_refused(load):
    load(primus_diffusion_precision={"linear": "fp8"})
    with pytest.raises(ValueError, match="quantized precision"):
        flux().fuse_qkv_for_training()
    load()
    model = flux()
    attn = model.single_transformer_blocks[0].attn
    attn.to_k = torch.nn.Linear(attn.to_k.in_features, attn.to_k.out_features // 2)
    with pytest.raises(ValueError, match="out_features"):
        model.fuse_qkv_for_training()
    assert not hasattr(model.transformer_blocks[0].attn, "to_qkv")  # nothing half-fused


def test_engine_save_pretrained_and_resume_guard(tmp_path):
    """Engine level (as the Wan test): files carry stock names, a DCP resume needs the same fused_qkv value."""
    pytest.importorskip("peft")
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )
    from primus.backends.diffusion.diffusers.protocols import ExtensionPoints
    from primus.backends.diffusion.diffusers.trainer import CallableSource, TrainerLoop

    def batch(i):
        latents, _, cond = tm.flux_batch(seed=i % 4)
        return {"latents": latents, "conditioning": cond}

    def build(fused):
        eng = DiffusersEngine(
            flux(seed=11, fused=fused), EngineConfig(lr=3e-3), extension_points=ExtensionPoints()
        )
        eng.initialize()
        return eng

    def loop(eng, steps, out=None, save_steps=0, resume=True):
        runner = TrainerLoop(
            eng, FlowMatchingObjective(), CallableSource(batch), steps=steps, save_steps=save_steps,
            output_dir=out, seed=7,
        )  # fmt: skip
        return runner.run(resume=resume)

    eng = build(True)
    loop(eng, 2)
    eng.save_pretrained(str(tmp_path / "hf"))
    stock = FluxTransformer2DModel.from_pretrained(tmp_path / "hf")
    live = eng.module.stock_state_dict(eng.module.state_dict())
    assert set(stock.state_dict()) == set(live) and not any("to_qkv" in k for k in live)
    assert all(torch.equal(stock.state_dict()[k], v) for k, v in live.items())
    out = str(tmp_path / "ckpt")
    full = loop(build(True), 4)
    loop(build(True), 2, out=out, save_steps=2, resume=False)
    tail = loop(build(True), 4, out=out, resume=True)
    assert [m["loss"] for m in tail] == [m["loss"] for m in full[2:]]
    with pytest.raises(ValueError, match="fused_qkv=true, this run has false"):
        loop(build(False), 4, out=out, resume=True)
