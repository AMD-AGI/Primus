###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_wan.fused_qkv`` (CPU, tiny Wan): fused self-attention ``to_qkv`` and cross-attention ``to_kv``.

Covers the structure, the weight round trip (bitwise), forward / gradient / AdamW agreement with the unfused model (to
fp32 rounding), export and ``save_pretrained`` under stock diffusers names, the resume guard, FLOPs, K3 (one kept qkv
output per block), the refusals, the build hook order, and the quantization swap on the fused linears."""

import copy
import logging

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("diffusers")

from diffusers import WanTransformer3DModel  # noqa: E402

from primus.backends.automodel.models.wan import (  # noqa: E402,F401  (registers the op)
    kept_linear,
)
from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.compile import hook as chook  # noqa: E402
from primus.backends.diffusion.diffusers.compile.config import (  # noqa: E402
    CompileConfig,
)
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    fsdp,
    selective_ac,
)
from primus.backends.diffusion.diffusers.distributed.projection_fusion import (  # noqa: E402
    PROJECTION_FUSION_HOOK_ORDER,
    ProjectionFusionBuildHook,
)
from primus.backends.diffusion.diffusers.export.exporter import (  # noqa: E402
    export_tensors,
)
from primus.backends.diffusion.diffusers.models.wan import fused_qkv  # noqa: E402
from primus.backends.diffusion.diffusers.models.wan.a14b import (  # noqa: E402
    HIGH_NOISE,
    PrimusWan22A14BTransformer,
)
from primus.backends.diffusion.diffusers.models.wan.model import (  # noqa: E402
    PrimusWanTransformer,
)
from primus.backends.diffusion.diffusers.protocols import ExtensionPoints  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.distributed.test_kept_turbo_ops import (  # noqa: E402,F401; fixture: Turbo's op, or the in-repo CPU fake
    ffn_down_turbo,
)

WAN = "primus_diffusion_wan"
SEC = "primus_diffusion_parallel"
CFG = dict(
    patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=16, in_channels=4, out_channels=4,
    text_dim=16, freq_dim=16, ffn_dim=48, num_layers=3,
)  # fmt: skip
DIM = 32


def wan(layers=None, ffn_dim=None, seed=0, fused=False, cls=PrimusWanTransformer):
    torch.manual_seed(seed)
    cfg = dict(CFG)
    if layers:
        cfg["num_layers"] = layers
    if ffn_dim:
        cfg["ffn_dim"] = ffn_dim
    model = cls(**cfg)
    if cls is PrimusWan22A14BTransformer:
        model.configure_stage(HIGH_NOISE, 0.875)
    if fused:
        model.fuse_qkv_for_training()
    return model


def inputs():
    g = torch.Generator().manual_seed(1)
    return torch.randn(1, 4, 2, 4, 4, generator=g), torch.randn(1, 5, 16, generator=g)


def forward(model, dtype=None):
    lat, txt = inputs()
    kw = dict(hidden_states=lat, timestep=torch.tensor([10.0]), encoder_hidden_states=txt, return_dict=False)
    if dtype is None:
        return model(**kw)[0]
    with torch.autocast("cpu", dtype=dtype):
        return model(**kw)[0]


def grads_by_name(model, fused_model=None):
    """``{stock name: grad}``; a fused model's gradients are split back by row."""
    out = {}
    split = (fused_model or model).export_splits() or {}
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        if name in split:
            out.update({n: g for n, g in fused_qkv.split_rows(p.grad, split[name])})
        else:
            out[name] = p.grad.clone()
    return out


@pytest.fixture
def load(fresh_options):
    def setter(**sections):
        options.load(sections)

    return setter


# ---- 1: option declared, default off --------------------------------------------------------------------------


def test_option_is_declared_and_off_by_default(fresh_options):
    options.load({})
    assert fused_qkv.option() is False
    options.load({WAN: {"fused_qkv": True}})
    options.validate()  # a declared key
    assert fused_qkv.option() is True


def test_off_leaves_the_model_untouched(load):
    load()
    hook = ProjectionFusionBuildHook()
    model = wan()
    names = [n for n, _ in model.named_parameters()]
    assert hook.applies(model, None) is False
    assert [n for n, _ in wan().named_parameters()] == names
    assert model.export_splits() is None and model.runtime_state() == {}
    assert model.ac_qkv_linears_per_block() == 3 and len(model.ac_qkv_linears()) == 3 * CFG["num_layers"]
    assert not any(hasattr(b.attn1, "to_qkv") for b in model.blocks)


# ---- 2: structure ----------------------------------------------------------------------------------------------


def test_fusion_structure():
    plain, model = wan(), wan(fused=True)
    assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in plain.parameters())
    for block in model.blocks:
        a1, a2 = block.attn1, block.attn2
        assert a1.to_qkv.weight.shape == (3 * DIM, DIM) and a1.to_qkv.bias.shape == (3 * DIM,)
        assert a2.to_kv.weight.shape == (2 * DIM, DIM)
        for gone in ("to_q", "to_k", "to_v"):
            assert gone not in a1._modules and not hasattr(a1, gone)
        for gone in ("to_k", "to_v"):
            assert gone not in a2._modules and not hasattr(a2, gone)
        assert "to_q" in a2._modules  # the cross-attention query stays
        assert a1.fused_projections is True and a2.fused_projections is True
        assert a1._primus_fused_sizes == (DIM, DIM, DIM) and a2._primus_fused_sizes == (DIM, DIM)
        # the fused module takes the first original's slot: same order, fewer tensors
        assert list(a1._modules)[0] == "to_qkv"
        assert list(a2._modules)[:2] == ["to_q", "to_kv"]
    fused_order = [n for n, _ in model.named_parameters()]
    assert fused_order.index("blocks.0.attn1.to_qkv.weight") < fused_order.index(
        "blocks.0.attn1.norm_q.weight"
    )
    assert fused_order.index("blocks.0.attn2.to_q.weight") < fused_order.index("blocks.0.attn2.to_kv.weight")


def test_fusion_is_idempotent_and_deepcopy_forwards_the_same():
    model = wan(fused=True)
    before = [(n, p.data_ptr()) for n, p in model.named_parameters()]
    assert model.fuse_qkv_for_training() == CFG["num_layers"]  # a second call is a no-op
    assert before == [(n, p.data_ptr()) for n, p in model.named_parameters()]
    clone = copy.deepcopy(model)
    with torch.no_grad():
        assert torch.equal(forward(model), forward(clone))


# ---- 3: weight round trip --------------------------------------------------------------------------------------


def test_split_back_is_bitwise_the_unfused_state():
    plain, model = wan(seed=3), wan(seed=3, fused=True)
    want = plain.state_dict()
    got = model.stock_state_dict(model.state_dict())
    assert set(got) == set(want)
    assert all(torch.equal(got[k], want[k]) for k in want)
    assert not any("to_qkv" in k or "to_kv" in k for k in got)
    # the split rows own their storage (safetensors refuses views of one tensor)
    pieces = [k for k in got if ".to_q." in k or ".to_k." in k or ".to_v." in k]
    assert pieces and all(got[k].untyped_storage().nbytes() == got[k].nbytes for k in pieces)


# ---- 4: forward ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_forward_matches_unfused_fp32(load, compiled):
    load(primus_diffusion_compile={"enable": compiled})
    plain, model = wan(seed=4), wan(seed=4, fused=True)
    if compiled:
        for m in (plain, model):
            chook.apply_compile(m, CompileConfig(enable=True, backend="inductor", fullgraph=True))
    with torch.no_grad():
        a, b = forward(plain), forward(model)
    torch.testing.assert_close(b, a, rtol=1e-5, atol=1e-6)
    print("fused forward bitwise equal to unfused:", torch.equal(a, b))  # reported, not asserted


def test_forward_with_ffn_down_fused_matches(load, ffn_down_turbo):
    """fused qkv composes with the fused FFN-down block (its forward calls ``block.attn1(...)``)."""
    load(**{SEC: {"activation_checkpointing": True}, WAN: {"ffn_down_fused": True}})
    a, b = wan(seed=5), wan(seed=5, fused=True)
    for m in (a, b):
        fsdp.apply_activation_checkpointing(m)
    assert all(getattr(blk, "_primus_ffn_down_fused", False) for blk in b.blocks)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        torch.testing.assert_close(forward(b).float(), forward(a).float(), rtol=2e-2, atol=2e-2)
    assert ffn_down_turbo["down"] > 0


# ---- 5/6: gradients and AdamW ----------------------------------------------------------------------------------


def _step(model, dtype=None):
    model.zero_grad()
    forward(model, dtype).float().square().sum().backward()


def test_gradients_and_one_adamw_step_match_unfused_fp32():
    plain, model = wan(seed=6), wan(seed=6, fused=True)
    _step(plain)
    _step(model)
    ga, gb = grads_by_name(plain), grads_by_name(model)
    assert set(ga) == set(gb) and len(ga) > 20
    for k in ga:
        torch.testing.assert_close(gb[k], ga[k], rtol=1e-5, atol=1e-6)
    opts = [torch.optim.AdamW(m.parameters(), lr=1e-2) for m in (plain, model)]
    for o in opts:
        o.step()
    sa = plain.state_dict()
    sb = model.stock_state_dict(model.state_dict())
    for k in sa:
        torch.testing.assert_close(sb[k], sa[k], rtol=1e-5, atol=1e-6)


def test_bf16_autocast_over_fp32_masters():
    plain, model = wan(seed=7), wan(seed=7, fused=True)
    _step(plain, torch.bfloat16)
    _step(model, torch.bfloat16)
    ga, gb = grads_by_name(plain), grads_by_name(model)
    assert all(p.dtype == torch.float32 for p in model.parameters())
    assert all(p.grad is not None and p.grad.dtype == torch.float32 for p in model.parameters())
    for (
        k
    ) in ga:  # bf16 noise: per-tensor relative L2 error, not elementwise (a bias gradient has tiny entries)
        err = float((gb[k] - ga[k]).norm() / ga[k].norm().clamp_min(1e-12))
        assert err < 3e-2, (k, err)


# ---- 7: export -------------------------------------------------------------------------------------------------


def test_export_tensors_yield_stock_names_and_own_their_storage(tmp_path):
    plain, model = wan(seed=8), wan(seed=8, fused=True)
    got = {}
    for name, t in export_tensors(model):
        assert (
            t.untyped_storage().nbytes() == t.nbytes and t.storage_offset() == 0
        ), name  # cloned, not a view
        got[name] = t
    want = plain.state_dict()
    assert set(got) == set(want) and not any("to_qkv" in k or "to_kv" in k for k in got)
    assert all(torch.equal(got[k], want[k]) for k in want)
    from safetensors.torch import load_file, save_file

    save_file(got, str(tmp_path / "w.safetensors"))  # safetensors refuses tensors that share storage
    stock = WanTransformer3DModel(**CFG)
    stock.load_state_dict(load_file(str(tmp_path / "w.safetensors")), strict=True)


def test_export_composes_with_export_map():
    class Renamed(PrimusWanTransformer):
        def export_map(self):
            return {
                "blocks.0.attn1.to_k.weight": "blocks.0.attn1.key.weight",
                "proj_out.weight": "out.weight",
            }

    torch.manual_seed(0)
    model = Renamed(**CFG)
    model.fuse_qkv_for_training()
    names = {n for n, _ in export_tensors(model)}
    assert "blocks.0.attn1.key.weight" in names and "blocks.0.attn1.to_k.weight" not in names
    assert "out.weight" in names and "blocks.0.attn1.to_q.weight" in names


def test_export_casts_and_skips_nothing():
    model = wan(fused=True)
    tensors = dict(export_tensors(model, dtype=torch.bfloat16))
    assert len(tensors) == len(wan().state_dict())
    assert all(t.dtype == torch.bfloat16 for t in tensors.values() if t.is_floating_point())


def test_wrapped_blocks_still_split():
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        checkpoint_wrapper,
    )

    model = wan(seed=9, fused=True)
    want = dict(export_tensors(model))
    model.blocks[1] = checkpoint_wrapper(model.blocks[1])
    got = dict(export_tensors(model))
    assert set(got) == set(want) and all(torch.equal(got[k], want[k]) for k in want)
    stock = model.stock_state_dict(model.state_dict())
    assert (
        "blocks.1.attn1.to_q.weight" in stock
        or "blocks.1._checkpoint_wrapped_module.attn1.to_q.weight" in stock
    )


# ---- 8: PrimusWanTransformer.save_pretrained ------------------------------------------------------------------


def test_model_save_pretrained_writes_stock_names_and_sidecar(tmp_path):
    plain, model = wan(seed=10), wan(seed=10, fused=True)
    model.timestep_scale = 500.0
    model.save_pretrained(tmp_path)
    assert (tmp_path / "primus_wan.json").exists()
    assert '"timestep_scale": 500.0' in (tmp_path / "primus_wan.json").read_text()
    saved = WanTransformer3DModel.from_pretrained(tmp_path).state_dict()
    want = plain.state_dict()
    assert set(saved) == set(want) and all(torch.equal(saved[k], want[k]) for k in want)
    assert hasattr(model.blocks[0].attn1, "to_qkv")  # the live model is untouched


def test_model_save_pretrained_refuses_a_dtensor_like_weight(tmp_path, monkeypatch):
    model = wan(fused=True)
    monkeypatch.setattr(fused_qkv, "_is_dtensor", lambda t: True)  # a stand-in for a Shard(0) DTensor weight
    with pytest.raises(ValueError, match="DiffusersEngine.save_pretrained"):
        model.save_pretrained(tmp_path)

    class FakeDTensor:
        def full_tensor(self):
            return None

    assert fused_qkv._is_dtensor(FakeDTensor())  # the duck-type the refusal relies on


def test_stock_state_dict_consumes_its_input_and_leaves_no_fused_reference():
    import weakref

    model = wan(seed=11, fused=True)
    want = wan(seed=11).state_dict()
    state = model.state_dict()
    refs = {}
    for k, v in list(state.items()):
        if "to_qkv" in k or "to_kv" in k:
            state[k] = v = v.detach().clone()  # a tensor only `state` references
            refs[k] = weakref.ref(v)
        del v
    assert refs
    out = model.stock_state_dict(state)
    assert state == {}  # consumed
    assert all(r() is None for r in refs.values())  # the fused sources are gone
    assert set(out) == set(want) and all(torch.equal(out[k], want[k]) for k in want)


def test_stock_state_dict_cleans_wrapper_prefixes_of_passed_through_keys():
    model = wan(seed=12, fused=True)
    state = {
        k.replace("blocks.1.", "blocks.1._checkpoint_wrapped_module."): v
        for k, v in model.state_dict().items()
    }
    assert any("_checkpoint_wrapped_module." in k for k in state)
    out = model.stock_state_dict(state)
    assert not any("_checkpoint_wrapped_module" in k for k in out)
    assert set(out) == set(wan(seed=12).state_dict())


# ---- 9: resume guard -------------------------------------------------------------------------------------------


def test_resume_guard_records_and_checks_fused_state():
    fused, plain = wan(fused=True), wan()
    assert plain.runtime_state() == {}  # unfused checkpoints stay byte-identical to before
    assert fused.runtime_state() == {"wan_fused_qkv": True}
    fused.check_resume_state(fused.runtime_state())
    plain.check_resume_state(plain.runtime_state())
    plain.check_resume_state(None)  # a checkpoint that predates the hook: unfused, accepted
    plain.check_resume_state({})
    with pytest.raises(ValueError, match="fused_qkv=true, this run has false"):
        plain.check_resume_state(fused.runtime_state())
    with pytest.raises(ValueError, match="fused_qkv=false, this run has true"):
        fused.check_resume_state(plain.runtime_state())
    with pytest.raises(ValueError, match="fused_qkv=false, this run has true"):
        fused.check_resume_state(None)


def test_a14b_merges_both_records():
    fused = wan(fused=True, cls=PrimusWan22A14BTransformer)
    state = fused.runtime_state()
    assert state["wan_fused_qkv"] is True and state["wan22_stage"] == HIGH_NOISE
    fused.check_resume_state(state)
    plain = wan(cls=PrimusWan22A14BTransformer)
    assert "wan_fused_qkv" not in plain.runtime_state()
    with pytest.raises(ValueError, match="fused_qkv"):
        plain.check_resume_state(state)
    with pytest.raises(ValueError, match="fused_qkv"):
        fused.check_resume_state(plain.runtime_state())
    with pytest.raises(ValueError, match="expert"):  # the stage record is still checked
        fused.check_resume_state({"wan_fused_qkv": True})


# ---- 10: FLOPs -------------------------------------------------------------------------------------------------


def test_flops_per_sample_equal_fused_and_unfused():
    plain, model = wan(), wan(fused=True)
    lat, txt = inputs()
    cond = {"encoder_hidden_states": txt}
    assert model.flops_per_sample(lat, cond) == plain.flops_per_sample(lat, cond) > 0
    rules = [name for name, _ in model._flops_rules(lat, cond)[0]]
    assert "blocks.*.attn2.to_kv" in rules


# ---- 11: K3 with fused -----------------------------------------------------------------------------------------


@pytest.fixture
def spy(monkeypatch):
    import torch.utils.checkpoint as ckpt

    kept = []
    real = ckpt.create_selective_checkpoint_contexts

    def wrapped(policy, *a, **k):
        def recording(ctx, func, *args, **kwargs):
            decision = policy(ctx, func, *args, **kwargs)
            if decision == ckpt.CheckpointPolicy.MUST_SAVE and not ctx.is_recompute:
                kept.append((str(func), tuple(args[1].shape) if len(args) > 1 else None))
            return decision

        return real(recording, *a, **k)

    monkeypatch.setattr(ckpt, "create_selective_checkpoint_contexts", wrapped)
    return kept


def test_ac_qkv_linears_are_fused_aware():
    model = wan(fused=True)
    lins = model.ac_qkv_linears()
    assert model.ac_qkv_linears_per_block() == 1
    assert lins == [b.attn1.to_qkv for b in model.blocks]


def test_k3_keeps_one_qkv_output_per_block_and_gradients_equal_full_ac(load, spy, caplog):
    caplog.set_level(logging.INFO)
    n = CFG["num_layers"]
    load(**{SEC: {"activation_checkpointing": True, "keep_qkv_outputs": True}})
    model = fsdp.apply_activation_checkpointing(wan(fused=True))
    routed = [name for name, m in model.named_modules() if getattr(m, "_primus_ac_routed", False)]
    assert len(routed) == n and all(name.endswith("attn1.to_qkv") for name in routed)
    _step(model)
    assert (
        spy == [("primus_automodel.kept_linear.default", (3 * DIM, DIM))] * n
    )  # one per block, nothing else
    grads = [p.grad.clone() for p in model.parameters()]
    _step(model)  # the second forward reports the first one
    text = " ".join(r.getMessage() for r in caplog.records)
    assert f"{n} qkv output(s) over {n} block(s)" in text
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    load(**{SEC: {"activation_checkpointing": True}})
    ref = fsdp.apply_activation_checkpointing(wan(fused=True))
    _step(ref)
    reference = [p.grad.clone() for p in ref.parameters()]
    assert len(grads) == len(reference) > 10 and all(torch.equal(g, r) for g, r in zip(grads, reference))


@pytest.mark.parametrize("cls", [PrimusWanTransformer, PrimusWan22A14BTransformer])
def test_k3_with_attention_keep_keeps_both_and_gradients_equal_full_ac(load, spy, caplog, cls):
    """The K3 + fused GPU configuration: attention keep, qkv keep and fused_qkv together (fusion through the hook)."""
    caplog.set_level(logging.INFO)
    n = CFG["num_layers"]
    keep = {"activation_checkpointing": True, "keep_self_attention_outputs": True, "keep_qkv_outputs": True}
    load(**{SEC: keep, WAN: {"fused_qkv": True}})
    model = fsdp.apply_activation_checkpointing(ProjectionFusionBuildHook().apply(wan(cls=cls), None))
    _step(model)
    attention = [k for k, _ in spy if "scaled_dot_product" in k]
    qkv = [s for k, s in spy if "kept_linear" in k]
    assert len(attention) == n and qkv == [(3 * DIM, DIM)] * n and len(spy) == 2 * n, spy
    grads = [p.grad.clone() for p in model.parameters()]
    _step(model)  # the second forward reports the first one
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    load(**{SEC: {"activation_checkpointing": True}, WAN: {"fused_qkv": True}})
    ref = fsdp.apply_activation_checkpointing(ProjectionFusionBuildHook().apply(wan(cls=cls), None))
    _step(ref)
    reference = [p.grad.clone() for p in ref.parameters()]
    assert len(grads) == len(reference) > 10 and all(torch.equal(g, r) for g, r in zip(grads, reference))


def test_k3_skip_last_blocks_slices_by_blocks(load, spy):
    load(**{SEC: {"activation_checkpointing": True, "keep_qkv_outputs": True,
                  "activation_checkpointing_skip_last_blocks": 1}})  # fmt: skip
    model = fsdp.apply_activation_checkpointing(wan(layers=4, fused=True))
    flags = [getattr(b.attn1.to_qkv, "_primus_ac_routed", False) for b in model.blocks]
    assert flags == [True, True, True, False]
    _step(model)
    assert len(spy) == 3


def test_k3_collision_with_ffn_up_is_refused_for_fused(load):
    load(**{SEC: {"activation_checkpointing": True, "keep_qkv_outputs": True, "keep_ffn_up_outputs": True}})
    with pytest.raises(ValueError, match="same shape"):
        fsdp.apply_activation_checkpointing(wan(ffn_dim=3 * DIM, fused=True))


def test_k3_with_ffn_up_counts_each_kind(load, spy):
    n = CFG["num_layers"]
    load(**{SEC: {"activation_checkpointing": True, "keep_qkv_outputs": True, "keep_ffn_up_outputs": True}})
    model = fsdp.apply_activation_checkpointing(wan(fused=True))
    _step(model)
    assert sorted(s for _, s in spy) == sorted([(3 * DIM, DIM)] * n + [(CFG["ffn_dim"], DIM)] * n)


def test_selective_ac_defaults_to_three_per_block_for_a_model_without_the_method(load, spy):
    """A model without ``ac_qkv_linears_per_block`` keeps the old three-per-block contract."""
    import types

    load(**{SEC: {"activation_checkpointing": True, "keep_qkv_outputs": True}})
    stub = types.SimpleNamespace(ac_qkv_linears=wan().ac_qkv_linears)  # no ac_qkv_linears_per_block
    ctx = selective_ac.prepare(stub, False, False, keep_qkv=True)
    assert ctx.qkv_per_block == 3
    ctx = selective_ac.prepare(wan(fused=True), False, False, keep_qkv=True)
    assert ctx.qkv_per_block == 1


# ---- 12: refusals ----------------------------------------------------------------------------------------------


def test_lora_is_refused_by_option_check_and_hook(load):
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer
    from tests.unit_tests.backends.diffusion.diffusers.distributed.test_kept_turbo_ops import (
        _trainer_args,
    )

    load(**{WAN: {"fused_qkv": True}, "primus_diffusion_lora": {"rank": 4}})
    with pytest.raises(ValueError, match="not supported with LoRA"):
        DiffusersTrainer._validate_run_options(_trainer_args())
    with pytest.raises(ValueError, match="not supported with LoRA"):
        ProjectionFusionBuildHook().apply(wan(), None)
    load(**{WAN: {"fused_qkv": True}})  # without LoRA the setup check passes
    DiffusersTrainer._validate_run_options(_trainer_args())


def test_engine_lora_rank_alone_is_refused_by_the_hook(load):
    from types import SimpleNamespace

    load(**{WAN: {"fused_qkv": True}})  # primus_diffusion_lora.rank unset
    model = wan()
    with pytest.raises(ValueError, match="not supported with LoRA"):
        ProjectionFusionBuildHook().apply(model, SimpleNamespace(lora=SimpleNamespace(rank=4)))
    assert not hasattr(model.blocks[0].attn1, "to_qkv")
    ProjectionFusionBuildHook().apply(model, SimpleNamespace(lora=SimpleNamespace(rank=0)))  # rank 0 fuses
    assert hasattr(model.blocks[0].attn1, "to_qkv")


def test_each_projection_fusion_key_serves_only_its_own_model_family(load):
    """A fusion key serves only its own model family; the hook refuses the other and names the right one."""
    from primus.backends.diffusion.diffusers.distributed.projection_fusion import (
        FLUX_KEY,
        KEYS,
        WAN_KEY,
        active_key,
    )

    class FluxLike(torch.nn.Module):
        projection_fusion_key = FLUX_KEY

        def fuse_qkv_for_training(self):
            raise AssertionError("a model of another family must not be fused")

    assert KEYS == (FLUX_KEY, WAN_KEY) and WAN_KEY == fused_qkv.KEY
    assert PrimusWanTransformer.projection_fusion_key == WAN_KEY
    assert PrimusWan22A14BTransformer.projection_fusion_key == WAN_KEY
    load(**{WAN: {"fused_qkv": True}})
    assert active_key() == WAN_KEY and ProjectionFusionBuildHook().applies(wan(), None)
    wan_on_flux = f"{WAN_KEY} is set but the model is FluxLike.*serves with {FLUX_KEY}"
    with pytest.raises(ValueError, match=wan_on_flux):
        ProjectionFusionBuildHook().apply(FluxLike(), None)
    load(**{"primus_diffusion_flux": {"fused_qkv": True}})
    model = wan()
    assert active_key() == FLUX_KEY and ProjectionFusionBuildHook().applies(model, None)
    flux_on_wan = f"{FLUX_KEY} is set but the model is PrimusWanTransformer.*serves with {WAN_KEY}"
    with pytest.raises(ValueError, match=flux_on_wan):
        ProjectionFusionBuildHook().apply(model, None)
    assert not hasattr(model.blocks[0].attn1, "to_qkv")


def test_diffusers_fuse_projections_model_is_refused_untouched():
    model = wan()
    model.blocks[1].attn1.fuse_projections()  # diffusers' own fusion keeps the originals
    assert model.blocks[1].attn1.fused_projections
    with pytest.raises(ValueError, match="already fused"):
        model.fuse_qkv_for_training()
    assert not hasattr(model.blocks[0].attn1, "to_qkv")  # block 0 untouched
    assert hasattr(model.blocks[0].attn1, "to_q")


def test_dtensor_weight_is_refused(monkeypatch):
    monkeypatch.setattr(fused_qkv, "_is_dtensor", lambda t: True)
    model = wan()
    with pytest.raises(ValueError, match="DTensor"):
        model.fuse_qkv_for_training()
    assert not hasattr(model.blocks[0].attn1, "to_qkv")  # nothing half-fused


def test_non_plain_linear_is_refused():
    class Sub(torch.nn.Linear):
        pass

    model = wan()
    old = model.blocks[1].attn2.to_v
    model.blocks[1].attn2.to_v = Sub(old.in_features, old.out_features)
    with pytest.raises(ValueError, match="block 1 attn2.to_v is Sub"):
        model.fuse_qkv_for_training()
    assert not any(hasattr(b.attn1, "to_qkv") for b in model.blocks)  # checked before any block is touched


def test_i2v_added_kv_is_refused():
    torch.manual_seed(0)
    model = PrimusWanTransformer(**CFG, image_dim=16, added_kv_proj_dim=DIM)
    with pytest.raises(ValueError, match="added_kv_proj_dim"):
        model.fuse_qkv_for_training()


def test_partially_fused_is_refused():
    model = wan()
    fused_qkv.fuse_attention(model.blocks[0].attn1, "block 0 attn1")
    with pytest.raises(ValueError, match="partially fused"):
        model.fuse_qkv_for_training()
    with pytest.raises(ValueError, match="already fused"):
        fused_qkv.fuse_attention(model.blocks[0].attn1)


def test_mismatched_bias_or_dtype_is_refused():
    model = wan()
    model.blocks[0].attn1.to_k.bias = None
    with pytest.raises(ValueError, match="differ in having a bias"):
        model.fuse_qkv_for_training()
    model = wan()
    model.blocks[0].attn1.to_k.to(torch.bfloat16)
    with pytest.raises(ValueError, match="differ in in_features, dtype"):
        model.fuse_qkv_for_training()


def test_bias_is_fused():
    model = wan(fused=True)
    plain = wan()
    assert torch.equal(
        model.blocks[0].attn1.to_qkv.bias,
        torch.cat(
            [
                plain.blocks[0].attn1.to_q.bias,
                plain.blocks[0].attn1.to_k.bias,
                plain.blocks[0].attn1.to_v.bias,
            ]
        ),
    )
    assert torch.equal(
        model.blocks[0].attn2.to_kv.bias,
        torch.cat([plain.blocks[0].attn2.to_k.bias, plain.blocks[0].attn2.to_v.bias]),
    )
    assert model.blocks[0].attn1.to_qkv.bias.requires_grad


def test_concatenation_order_is_q_k_v_and_k_v():
    plain, model = wan(seed=11), wan(seed=11, fused=True)
    a, b = plain.blocks[2].attn1, model.blocks[2].attn1
    w = b.to_qkv.weight
    assert torch.equal(w[:DIM], a.to_q.weight) and torch.equal(w[DIM : 2 * DIM], a.to_k.weight)
    assert torch.equal(w[2 * DIM :], a.to_v.weight)
    kv = model.blocks[2].attn2.to_kv.weight
    assert torch.equal(kv[:DIM], plain.blocks[2].attn2.to_k.weight)
    assert torch.equal(kv[DIM:], plain.blocks[2].attn2.to_v.weight)


def test_model_without_fuse_method_is_refused():
    class NoFuse:
        pass

    with pytest.raises(ValueError, match="has no fuse_qkv_for_training"):
        ProjectionFusionBuildHook().apply(NoFuse(), None)


# ---- 13: hook order, quantization ------------------------------------------------------------------------------


def test_hook_is_registered_at_order_150_and_sorts_before_quantization():
    from primus.backends.diffusion.diffusers import components
    from primus.backends.diffusion.diffusers.protocols import extension_points

    components.load_all()
    hooks = {h.name: h.order for h in extension_points.model_build_hooks}
    assert hooks["projection_fusion"] == PROJECTION_FUSION_HOOK_ORDER == 150
    assert hooks["attention"] < hooks["projection_fusion"] < hooks["quantization"]


def test_fusion_then_quantization_swaps_one_linear_per_fused_projection(load):
    from primus.backends.diffusion.diffusers.quantization.hook import (
        QuantizationBuildHook,
    )
    from tests.unit_tests.backends.diffusion.diffusers.quantization.test_quantization import (
        FakeBackend,
        FakeLinear,
    )

    load(**{WAN: {"fused_qkv": True}, "primus_diffusion_precision": {"linear": "fp8"}})
    ext = ExtensionPoints()
    for hook in (
        QuantizationBuildHook(FakeBackend()),
        ProjectionFusionBuildHook(),
    ):  # registered out of order
        ext.add_model_build_hook(hook)
    assert [h.name for h in ext.model_build_hooks] == ["projection_fusion", "quantization"]
    model = wan()
    for hook in ext.model_build_hooks:
        if hook.applies(model, None):
            model = hook.apply(model, None)
    block = model.blocks[0]
    assert isinstance(block.attn1.to_qkv, FakeLinear) and isinstance(block.attn2.to_kv, FakeLinear)
    assert type(block.attn1.norm_q) is torch.nn.RMSNorm  # norms stay
    assert block.attn1.to_qkv.weight.shape == (3 * DIM, DIM)
