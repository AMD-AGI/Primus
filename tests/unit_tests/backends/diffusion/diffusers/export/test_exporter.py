###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("peft")

from diffusers import QwenImageTransformer2DModel, WanTransformer3DModel  # noqa: E402

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.engine import (  # noqa: E402
    DiffusersEngine,
    EngineConfig,
    LoraConfig,
)
from primus.backends.diffusion.diffusers.export.config import ExportConfig  # noqa: E402
from primus.backends.diffusion.diffusers.export.exporter import (  # noqa: E402
    DiffusersWeightExporter,
    export_tensors,
)
from primus.backends.diffusion.diffusers.export.names import (  # noqa: E402
    base_weight_name,
    clean_name,
)
from primus.backends.diffusion.diffusers.protocols import WeightExporter  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)


def _wan_out(model, x, t, cond):
    return model(
        hidden_states=x,
        timestep=t * 1000,
        encoder_hidden_states=cond["encoder_hidden_states"],
        return_dict=False,
    )[0]


def _qwen_out(model, x, t, cond):
    return model(
        hidden_states=x, timestep=t, encoder_hidden_states=cond["encoder_hidden_states"],
        encoder_hidden_states_mask=cond["encoder_hidden_states_mask"], img_shapes=cond["img_shapes"], return_dict=False,
    )[0]  # fmt: skip


CASES = {
    "wan": (tm.tiny_wan, WanTransformer3DModel, tm.WAN_CONFIG, tm.wan_batch, _wan_out),
    "qwen": (tm.tiny_qwen_image, QwenImageTransformer2DModel, tm.QWEN_CONFIG, tm.qwen_batch, _qwen_out),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_full_export_reloads_in_stock_diffusers_with_identical_outputs(case):
    make, stock_cls, cfg, batch, out = CASES[case]
    model = make(3).eval()
    exported = dict(export_tensors(model))
    assert set(exported) == set(stock_cls(**cfg).state_dict())  # diffusers names, nothing extra or missing
    stock = stock_cls(**cfg).eval()
    stock.load_state_dict(exported)
    x, t, cond = batch()
    with torch.no_grad():
        torch.testing.assert_close(out(stock, x, t, cond), out(model, x, t, cond), rtol=0, atol=0)


def test_export_through_save_pretrained_path_agrees(tmp_path):
    """The tensors are the ones diffusers' own save_pretrained writes."""
    model = tm.tiny_wan(1)
    model.save_pretrained(tmp_path)
    saved = WanTransformer3DModel.from_pretrained(tmp_path).state_dict()
    for name, tensor in export_tensors(model):
        assert torch.equal(tensor, saved[name]), name


def test_exporter_is_a_weight_exporter_and_casts_and_moves():
    model = tm.tiny_wan()
    exporter = DiffusersWeightExporter(dtype=torch.bfloat16)
    assert isinstance(exporter, WeightExporter)
    tensors = dict(exporter.export(model))
    assert all(t.dtype == torch.bfloat16 for t in tensors.values() if t.is_floating_point())
    assert len(tensors) == len(model.state_dict())
    assert all(not t.requires_grad for t in tensors.values())
    with pytest.raises(ValueError, match="LoRA"):
        list(exporter.export(model, lora_only=True))


def test_export_is_lazy_and_yields_detached_views_of_current_weights():
    model = tm.tiny_wan()
    gen = export_tensors(model)
    name, t = next(gen)
    with torch.no_grad():
        dict(model.named_parameters())[name].add_(1.0)
    assert torch.equal(t, dict(model.named_parameters())[name])  # no copy for an unsharded weight


def test_export_map_renames():
    class Renamed(tm.TinyWan):
        def export_map(self):
            return {"proj_out.weight": "out_projection.weight"}

    model = Renamed(**tm.WAN_CONFIG)
    names = [n for n, _ in export_tensors(model)]
    assert "out_projection.weight" in names and "proj_out.weight" not in names


def test_wrapper_prefixes_are_removed():
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        checkpoint_wrapper,
    )

    model = tm.tiny_wan(2)
    want = {n: p.clone() for n, p in export_tensors(model)}
    model.blocks[0] = checkpoint_wrapper(model.blocks[0])
    got = dict(export_tensors(model))
    assert set(got) == set(want) and all(torch.equal(got[k], want[k]) for k in want)
    assert clean_name("blocks.0._checkpoint_wrapped_module.attn1.to_q.weight") == "blocks.0.attn1.to_q.weight"
    assert (
        base_weight_name("base_model.model.blocks.0.attn1.to_q.base_layer.weight")
        == "blocks.0.attn1.to_q.weight"
    )


# ----------------------------------------------------------------------------- LoRA
def _lora_engine(seed=0):
    eng = DiffusersEngine(tm.tiny_wan(seed), EngineConfig(lr=1e-2, lora=LoraConfig(rank=4)))
    eng.initialize()
    return eng


def _perturb_adapter(eng):
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for n, p in eng.module.named_parameters():
            if "lora_B" in n:
                p.copy_(torch.randn(p.shape, generator=g) * 0.1)


def test_lora_only_export_loads_in_stock_with_identical_outputs(tmp_path):
    from safetensors.torch import save_file

    eng = _lora_engine()
    _perturb_adapter(eng)
    lora = dict(export_tensors(eng.module, lora_only=True))
    assert lora and all(n.startswith("transformer.") and (".lora_A." in n or ".lora_B." in n) for n in lora)
    assert not any("base_layer" in n or "default" in n for n in lora)
    save_file({k: v.contiguous() for k, v in lora.items()}, str(tmp_path / "w.safetensors"))
    stock = WanTransformer3DModel(**tm.WAN_CONFIG).eval()
    stock.load_state_dict(tm.tiny_wan(0).state_dict())
    stock.load_lora_adapter(str(tmp_path), weight_name="w.safetensors", prefix="transformer")
    x, t, cond = tm.wan_batch()
    with torch.no_grad():
        policy = eng.module.predict(x, t, cond)
        got = _wan_out(stock, x, t, cond)
        base = tm.tiny_wan(0).eval().predict(x, t, cond)
    torch.testing.assert_close(got, policy, rtol=1e-4, atol=1e-5)
    assert not torch.allclose(policy, base, atol=1e-3)  # the adapter does something


def test_lora_run_full_export_is_the_unmerged_base_with_stock_names():
    eng = _lora_engine()
    _perturb_adapter(eng)
    base = dict(export_tensors(eng.module, lora_only=False))
    stock_state = tm.tiny_wan(0).state_dict()
    assert set(base) == set(stock_state) and all(torch.equal(base[k], stock_state[k]) for k in base)


def test_engine_get_per_tensor_param_delegates():
    eng = _lora_engine()
    tensors, cfg = eng.get_per_tensor_param()
    names = [n for n, _ in tensors]
    assert cfg["r"] == 4 and names and all("lora_" in n for n in names)
    tensors, _ = eng.get_per_tensor_param(lora_only=False)
    assert not any("lora_" in n for n, _ in tensors)
    full = DiffusersEngine(tm.tiny_wan(), EngineConfig())
    full.initialize()
    tensors, cfg = full.get_per_tensor_param(dtype=torch.bfloat16)
    assert cfg is None and all(t.dtype == torch.bfloat16 for _, t in tensors)


# ----------------------------------------------------------------------------- options
def test_options(fresh_options):
    from primus.backends.diffusion.diffusers import components
    from primus.backends.diffusion.diffusers.export.register import (
        exporter_from_options,
    )

    assert "export" in components.load_all()
    assert ExportConfig.from_options() == ExportConfig()
    options.load({"primus_diffusion_export": {"dtype": "bfloat16", "to_cpu": True, "lora_only": False}})
    options.validate()
    cfg = ExportConfig.from_options()
    assert (
        cfg.dtype == "bfloat16"
        and cfg.to_cpu
        and cfg.lora_only is False
        and cfg.torch_dtype() is torch.bfloat16
    )
    exp = exporter_from_options()
    assert exp.dtype is torch.bfloat16 and exp.to_cpu
    options.load({"primus_diffusion_export": {"dtyp": "bfloat16"}})
    with pytest.raises(ValueError, match="dtyp"):
        options.validate()
    with pytest.raises(ValueError, match="dtype"):
        ExportConfig(dtype="int8")


def test_exporter_default_agrees_with_the_engine_default():
    """lora_only=None means the adapter for a LoRA model, everything otherwise, in both entry points."""
    eng = _lora_engine()
    via_exporter = [n for n, _ in DiffusersWeightExporter().export(eng.module)]
    via_engine = [n for n, _ in eng.get_per_tensor_param()[0]]
    assert via_exporter == via_engine and all("lora_" in n for n in via_engine)
    assert not any("lora_" in n for n, _ in DiffusersWeightExporter().export(tm.tiny_wan()))


def test_yaml_export_options_take_effect_in_the_engine(fresh_options):
    from primus.backends.diffusion.diffusers import components

    components.load_all()
    full = DiffusersEngine(tm.tiny_wan(), EngineConfig())
    full.initialize()
    fresh_options.load({"primus_diffusion_export": {"dtype": "bfloat16"}})
    assert all(t.dtype == torch.bfloat16 for _, t in full.get_per_tensor_param()[0])
    assert all(t.dtype == torch.float32 for _, t in full.get_per_tensor_param(dtype=torch.float32)[0])
    eng = _lora_engine()
    fresh_options.load({"primus_diffusion_export": {"lora_only": False}})
    tensors, cfg = eng.get_per_tensor_param()
    assert cfg is None and not any("lora_" in n for n, _ in tensors)
    fresh_options.load({})
    tensors, cfg = eng.get_per_tensor_param()
    assert cfg["r"] == 4 and all("lora_" in n for n, _ in tensors)


def test_base_sync_done_false_yields_the_base_weights_and_layered_summon_is_accepted():
    eng = _lora_engine()
    tensors, cfg = eng.get_per_tensor_param(base_sync_done=False, layered_summon=True)
    names = [n for n, _ in tensors]
    assert cfg is None and set(names) == set(tm.tiny_wan(0).state_dict())


def test_rank0_only_off_distributed_yields_everything():
    names = [n for n, _ in export_tensors(tm.tiny_wan(), rank0_only=True)]
    assert len(names) == len(tm.tiny_wan().state_dict())


def test_export_map_applies_to_lora_names_and_modules_to_save_is_refused():
    class Renamed(tm.TinyWan):
        def export_map(self):
            return {"proj_out.weight": "out_projection.weight"}

    from peft import LoraConfig as PeftLoraConfig
    from peft import get_peft_model

    model = get_peft_model(Renamed(**tm.WAN_CONFIG), PeftLoraConfig(r=2, target_modules=["proj_out", "to_q"]))
    names = [n for n, _ in export_tensors(model, lora_only=True)]
    assert any(n.startswith("transformer.out_projection.lora_A") for n in names)
    assert not any("proj_out" in n for n in names)
    stock = get_peft_model(
        tm.TinyWan(**tm.WAN_CONFIG),
        PeftLoraConfig(r=2, target_modules=["to_q"], modules_to_save=["proj_out"]),
    )
    with pytest.raises(NotImplementedError, match="modules_to_save"):
        list(export_tensors(stock, lora_only=True))
