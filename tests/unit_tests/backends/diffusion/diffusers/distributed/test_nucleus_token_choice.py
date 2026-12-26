###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Token-choice MoE for Nucleus-Image, single process: the layer swap (parameters, preset, ``top_k``, shared expert, refusals), the YAML
keys, the build hook, the aux-loss scale of the engines and of the callback. The multi-process cases are ``test_pp_token_choice_cpu.py``."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from diffusers.models.transformers.transformer_nucleusmoe_image import (  # noqa: E402
    NucleusMoELayer,
)

from primus.backends.diffusion.diffusers.distributed import ep  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ep_token_choice as tc,
)
from primus.backends.diffusion.diffusers.models.nucleus_image import (  # noqa: E402
    token_choice as ntc,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ep_worker,
)

TC = {"router": "token_choice"}


def _load(**sections):
    from primus.backends.diffusion.diffusers import components, options

    components.load_all()
    options.load(sections)
    options.validate()


def _model():
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer,
    )

    return PrimusNucleusMoEImageTransformer.load({"arch": dict(ep_worker.ARCH), "seed": 0})


# ---------------------------------------------------------------- the swap


def test_the_swap_keeps_the_parameter_objects_and_names_and_adds_only_the_bias_buffer():
    model = _model()
    before = {n: p for n, p in model.named_parameters()}
    keys = set(model.state_dict())
    model.to_token_choice()
    after = {n: p for n, p in model.named_parameters()}
    assert set(after) == set(before) and all(after[n] is before[n] for n in before)
    new = set(model.state_dict()) - keys
    assert new == {
        f"transformer_blocks.{i}.img_mlp.gate.e_score_correction_bias" for i in range(1, ep_worker.LAYERS)
    }
    layers = tc.token_choice_moes(model)
    assert len(layers) == ep_worker.LAYERS - 1 and all(
        isinstance(m, ntc.NucleusTokenChoiceMoE) for m in layers
    )
    assert not any(isinstance(m, NucleusMoELayer) for m in model.modules())
    assert model.ep_plan() == layers  # the swapped layers stay in the plan
    assert all(isinstance(m.experts, tc.TokenChoiceExperts) and m.experts.backend == "loop" for m in layers)
    model.to_token_choice()  # idempotent
    assert tc.token_choice_moes(model) == layers


def test_the_preset_is_deepseek_v3_style_and_top_k_and_shared_expert_override():
    model = _model()
    scale = model.transformer_blocks[1].img_mlp.route_scale
    model.to_token_choice(top_k=3)
    for m in tc.token_choice_moes(model):
        cfg = m.gate.cfg
        assert (cfg.score_func, cfg.top_k, cfg.norm_topk_prob, cfg.route_scale) == ("sigmoid", 3, True, scale)
        assert (cfg.aux_loss_coeff, cfg.bias_update_factor) == (0.0, 1e-3)
        assert m.shared_expert is not None and m.gate.weight.shape == (ep_worker.EXPERTS, 2 * 64)
        assert m.gate.e_score_correction_bias.dtype == torch.float32
    default = _model()
    default.to_token_choice()
    assert tc.token_choice_moes(default)[0].gate.cfg.top_k == 8 == ntc.PRESET["top_k"]
    none = _model()
    none.to_token_choice(shared_expert=False)
    assert all(m.shared_expert is None for m in tc.token_choice_moes(none))
    assert not any("shared_expert" in n for n in none.state_dict())


def test_the_swap_refuses_top_k_above_the_number_of_experts():
    with pytest.raises(ValueError, match=r"top_k 9 must be in \[1, num_experts 8\]"):
        _model().to_token_choice(top_k=9)
    _model().to_token_choice(top_k=8)  # accepted: every expert


@torch.no_grad()
def test_the_swapped_layer_equals_a_per_token_reference():
    """Router on cat([temb, unmodulated]), sigmoid top-k, renormalised, scaled; experts and shared expert on the modulated state."""
    import torch.nn.functional as F

    torch.manual_seed(1)
    model = _model()
    layer = model.transformer_blocks[1].img_mlp
    for p in layer.parameters():
        torch.nn.init.normal_(p, std=0.2)
    model.to_token_choice(top_k=3)
    bs, slen, dim = 2, 5, 64
    mod, unmod, temb = torch.randn(bs, slen, dim), torch.randn(bs, slen, dim), torch.randn(bs, dim)
    got = layer(mod, unmod, timestep=temb)
    gate_in = torch.cat([temb.unsqueeze(1).expand(-1, slen, -1), unmod], dim=-1).reshape(-1, 2 * dim)
    scores = torch.sigmoid(gate_in @ layer.gate.weight.T)
    top = scores.topk(3, dim=-1)
    w = top.values / top.values.sum(-1, keepdim=True) * layer.cfg.route_scale
    x = mod.reshape(-1, dim)
    want = layer.shared_expert(mod).reshape(-1, dim)
    for t in range(x.shape[0]):
        for k in range(3):
            e = int(top.indices[t, k])
            h = x[t] @ layer.experts.gate_up_proj[e]
            gate, up = h.chunk(2)
            want[t] = want[t] + w[t, k] * ((F.silu(gate) * up) @ layer.experts.down_proj[e])
    assert torch.allclose(got.reshape(-1, dim), want, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------- the keys and the hook


def test_top_k_and_shared_expert_are_token_choice_keys(fresh_options):
    _load(primus_diffusion_moe={**TC, "top_k": 4, "shared_expert": False})
    cfg = ep.EpConfig.from_options()
    assert (cfg.top_k, cfg.shared_expert) == (4, False)
    _load(primus_diffusion_moe=TC)
    cfg = ep.EpConfig.from_options()
    assert (cfg.top_k, cfg.shared_expert) == (None, True)
    for key, value in (("top_k", 4), ("shared_expert", False)):
        _load(primus_diffusion_moe={key: value})
        with pytest.raises(ValueError, match="need primus_diffusion_moe.router: token_choice"):
            ep.EpConfig.from_options()
    _load(primus_diffusion_moe={**TC, "top_k": 0})
    with pytest.raises(ValueError, match="top_k must be >= 1"):
        ep.EpConfig.from_options()


def test_the_nucleus_model_declares_token_choice_and_the_registry_accepts_it():
    from primus.backends.diffusion.diffusers import registry
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer as M,
    )

    assert M.capabilities.ep_routers == ("expert_choice", "token_choice") and M.capabilities.pp
    registry.validate_requests(M, {"ep_router": "token_choice", "pp": 2})


def test_the_swap_hook_applies_to_token_choice_only_and_runs_before_the_other_moe_hooks(fresh_options):
    _load()
    hook = ep.TokenChoiceSwapBuildHook()
    model = _model()
    assert not hook.applies(model, None)
    _load(primus_diffusion_moe={**TC, "top_k": 2, "shared_expert": False})
    assert hook.applies(model, None) and not hook.applies(torch.nn.Linear(2, 2), None)
    hook.apply(model, None)
    layers = tc.token_choice_moes(model)
    assert [m.gate.cfg.top_k for m in layers] == [2] * 3 and all(m.shared_expert is None for m in layers)
    orders = {
        h.name: h.order
        for h in (ep.Fp32RouterBuildHook(), ep.BmmExpertsBuildHook(), ep.TokenChoiceBackendHook())
    }
    assert hook.order < min(orders.values())
    # the YAML wins over the preset
    _load(primus_diffusion_moe={**TC, "aux_loss_coeff": 0.3, "bias_update_factor": 0.2})
    ep.TokenChoiceBackendHook().apply(model, None)
    assert {(m.gate.cfg.aux_loss_coeff, m.gate.cfg.bias_update_factor) for m in layers} == {(0.3, 0.2)}
    from primus.backends.diffusion.diffusers import components
    from primus.backends.diffusion.diffusers.protocols import extension_points

    components.load_all()
    names = [h.name for h in sorted(extension_points.model_build_hooks, key=lambda h: h.order)]
    assert names.index("token_choice_layer_swap") < names.index("moe_router_fp32")


def test_expert_choice_keeps_the_stock_layers(fresh_options):
    _load()
    model = _model()
    assert not ep.TokenChoiceSwapBuildHook().applies(model, None)
    assert all(isinstance(m, NucleusMoELayer) for m in model.ep_plan())


# ---------------------------------------------------------------- the aux-loss scale


def test_the_engines_aux_loss_scale_is_one_over_grad_accum_and_the_pipelines_is_the_schedule_factor():
    from primus.backends.diffusion.diffusers.distributed.pp import PipelineEngine
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine

    assert DiffusersEngine.aux_loss_scale(object(), 4) == 0.25
    for micro, accum, want in ((4, 4, 1.0), (2, 2, 1.0), (4, 8, 0.5)):
        eng = PipelineEngine.__new__(PipelineEngine)
        eng._microbatches = micro
        assert PipelineEngine.aux_loss_scale(eng, accum) == want
        # the net weight after the schedule's division by M is the single-process weight 1 / accum
        assert PipelineEngine.aux_loss_scale(eng, accum) / micro == pytest.approx(1.0 / accum)


def test_the_callback_sets_the_engines_scale_and_falls_back_to_one_over_grad_accum(fresh_options):
    _load(primus_diffusion_moe={**TC, "aux_loss_coeff": 0.1})
    model = _model()
    model.to_token_choice()
    cb = tc.TokenChoiceCallback()
    engine = SimpleNamespace(module=model, aux_loss_scale=lambda accum: 7.0 / accum)
    trainer = SimpleNamespace(engine=engine, grad_accum=2, sync_free=False)
    cb.on_train_begin(trainer)
    cb.on_step_begin(trainer, 0)
    assert tc.AuxLossAutoScaler.scale == 3.5
    cb.on_step_begin(SimpleNamespace(engine=SimpleNamespace(module=model), grad_accum=4), 1)
    assert tc.AuxLossAutoScaler.scale == 0.25
    tc.set_aux_loss_scale(1.0)


def test_the_export_rebuild_gets_the_same_swap_so_the_gathered_state_loads_strictly():
    """``save_pretrained`` loads the gathered weights into a stock model rebuilt from the config; ``copy_runtime_settings`` swaps it too."""
    for kw in ({}, {"shared_expert": False}):
        base = _model()
        base.to_token_choice(top_k=2, **kw)
        plain = type(base)(**dict(ep_worker.ARCH))
        base.copy_runtime_settings(plain)
        plain.load_state_dict(base.state_dict())  # strict: same keys
        assert tc.token_choice_moes(plain)[0].gate.cfg.top_k == 2
    stock = _model()
    other = type(stock)(**dict(ep_worker.ARCH))
    stock.copy_runtime_settings(other)  # an expert-choice model changes nothing
    assert not tc.token_choice_moes(other)


# ---------------------------------------------------------------- export round trip, marker, init, refusals


def _tc_model(fresh_options=None):
    """A random-init token-choice model with non-zero bias buffers (``router: token_choice`` options must be loaded)."""
    model = _model()
    model.to_token_choice(top_k=2)
    for i, m in enumerate(tc.token_choice_moes(model)):
        m.gate.e_score_correction_bias.copy_(torch.linspace(-0.01, 0.01, ep_worker.EXPERTS) * (i + 1))
    return model


def _loaded(path, **kw):
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer as M,
    )

    return M.load({"load_from_pretrained_path": str(path)}, **kw)


@pytest.mark.parametrize("shared", [True, False])
def test_a_token_choice_export_round_trips_through_load_with_marker_bias_and_weights(
    fresh_options, tmp_path, shared
):
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import TC_MARKER

    _load(primus_diffusion_moe=TC)
    model = _model()
    model.to_token_choice(top_k=2, shared_expert=shared)
    for i, m in enumerate(tc.token_choice_moes(model)):
        m.gate.e_score_correction_bias.copy_(torch.linspace(-0.01, 0.01, ep_worker.EXPERTS) * (i + 1))
    model.save_pretrained(tmp_path)
    import json

    marker = json.load(open(tmp_path / TC_MARKER))
    assert (marker["router"], marker["top_k"], marker["shared_expert"]) == ("token_choice", 2, shared)
    want = model.state_dict()
    got = _loaded(tmp_path)
    assert all(isinstance(m, ntc.NucleusTokenChoiceMoE) for m in tc.token_choice_moes(got))
    assert tc.token_choice_moes(got)[0].gate.cfg.top_k == 2
    assert set(got.state_dict()) == set(want)
    assert all(torch.equal(got.state_dict()[k], want[k]) for k in want)
    # with an expert slice: the local rows of the experts, every other tensor and the bias in full
    for rank in (0, 1):
        part = _loaded(tmp_path, ep_slice=(rank, 2))
        for k, v in part.state_dict().items():
            ref = want[k]
            if k.endswith(("gate_up_proj", "down_proj")):
                n = ref.shape[0] // 2
                ref = ref[rank * n : (rank + 1) * n]
            assert torch.equal(v, ref), (rank, k)


def test_a_token_choice_export_under_the_meta_build_is_refused_when_strict_and_built_in_full_when_auto(
    fresh_options, tmp_path
):
    """A token-choice export under the meta build: the meta build checks the files against the expert-choice module tree and knows no
    bias buffers, so a token-choice export (``TC_MARKER``) under ``build: meta`` is refused, and under ``build: auto`` is built in
    full: the same weights, biases and layer classes as the plain load, with an expert slice too, and no meta model left to
    materialise."""
    from primus.backends.diffusion.diffusers.models.meta_build import META_ATTR

    _load(primus_diffusion_moe=TC)
    model = _tc_model()
    model.save_pretrained(tmp_path)
    with pytest.raises(
        ValueError, match="build: meta does not support a token-choice export.*use build: auto or full"
    ):
        _loaded(tmp_path, meta="meta")
    want = model.state_dict()
    got = _loaded(tmp_path, meta=True)  # auto
    assert getattr(got, META_ATTR, None) is None
    assert all(isinstance(m, ntc.NucleusTokenChoiceMoE) for m in tc.token_choice_moes(got))
    assert set(got.state_dict()) == set(want)
    assert all(torch.equal(got.state_dict()[k], want[k]) for k in want)
    for rank in (0, 1):
        part = _loaded(tmp_path, meta=True, ep_slice=(rank, 2))
        for k, v in part.state_dict().items():
            ref = want[k]
            if k.endswith(("gate_up_proj", "down_proj")):
                n = ref.shape[0] // 2
                ref = ref[rank * n : (rank + 1) * n]
            assert torch.equal(v, ref), (rank, k)


def test_stock_loading_of_a_token_choice_export_loses_the_bias_which_is_why_load_reads_the_marker(
    fresh_options, tmp_path
):
    from diffusers import NucleusMoEImageTransformer2DModel

    _load(primus_diffusion_moe=TC)
    _tc_model().save_pretrained(tmp_path)
    stock = NucleusMoEImageTransformer2DModel.from_pretrained(tmp_path)
    assert not any(
        "e_score_correction_bias" in k for k in stock.state_dict()
    )  # silently the expert-choice model


def test_loading_a_token_choice_export_is_refused_without_the_router_option_and_without_safetensors(
    fresh_options, tmp_path
):
    import json

    from primus.backends.diffusion.diffusers.models.nucleus_image.model import TC_MARKER

    _load(primus_diffusion_moe=TC)
    _tc_model().save_pretrained(tmp_path / "good")
    _load()
    with pytest.raises(
        ValueError, match="is a token-choice export.*set primus_diffusion_moe.router: token_choice"
    ):
        _loaded(tmp_path / "good")
    _load(primus_diffusion_moe=TC)
    _loaded(tmp_path / "good")  # accepted
    (tmp_path / "bare").mkdir()
    import shutil

    shutil.copy(tmp_path / "good" / "config.json", tmp_path / "bare" / "config.json")
    json.dump(
        {"router": "token_choice", "top_k": 2, "shared_expert": True},
        open(tmp_path / "bare" / TC_MARKER, "w"),
    )
    with pytest.raises(ValueError, match="holds no safetensors"):
        _loaded(tmp_path / "bare")
    # the YAML wins over the checkpoint's top_k; a shared_expert that disagrees is refused
    model = _loaded(tmp_path / "good")
    model.to_token_choice(top_k=3)
    assert {m.gate.cfg.top_k for m in tc.token_choice_moes(model)} == {3}
    model.to_token_choice(shared_expert=True)
    with pytest.raises(ValueError, match="disagrees with the token-choice checkpoint"):
        model.to_token_choice(shared_expert=False)


@pytest.mark.parametrize("shared", [True, False])
def test_the_full_load_is_strict_except_for_a_token_choice_export(fresh_options, tmp_path, shared):
    """The same directory: with its marker file the router bias keys (and, without a shared expert, the shared-expert keys)
    are dropped or missing on purpose and ``load`` swaps and reads them back; without the marker it is a stock
    checkpoint that does not match the model, and the full build refuses it, naming the keys."""
    import os

    from primus.backends.diffusion.diffusers.models.nucleus_image.model import TC_MARKER

    _load(primus_diffusion_moe=TC)
    model = _model()
    model.to_token_choice(top_k=2, shared_expert=shared)
    model.save_pretrained(tmp_path)
    got = _loaded(tmp_path)  # the marker is there: loads
    assert set(got.state_dict()) == set(model.state_dict())
    os.remove(tmp_path / TC_MARKER)
    _load()
    with pytest.raises(ValueError, match=r"does not match .*(e_score_correction_bias|shared_expert)"):
        _loaded(tmp_path)


def _edit_export(directory, drop=None, add=None):
    """Rewrite the single safetensors file of an export without the keys ``drop`` selects and with the tensors ``add``."""
    from safetensors.torch import load_file, save_file

    (path,) = list(directory.glob("*.safetensors"))
    tensors = {k: v for k, v in load_file(path).items() if drop is None or not drop(k)}
    tensors.update(add or {})
    save_file(tensors, path, metadata={"format": "pt"})


@pytest.mark.parametrize("shared", [True, False])
def test_a_token_choice_export_is_strict_for_every_key_the_marker_does_not_cover(
    fresh_options, tmp_path, shared
):
    """The marker excuses the router bias keys and, without a shared expert, the shared-expert keys. A stray key, a missing
    weight, or (with a shared expert) a missing shared-expert weight is still refused, naming the key."""
    _load(primus_diffusion_moe=TC)
    model = _model()
    model.to_token_choice(top_k=2, shared_expert=shared)
    model.save_pretrained(tmp_path)
    _edit_export(tmp_path, add={"transformer_blocks.0.stray.weight": torch.zeros(2)})
    with pytest.raises(
        ValueError, match=r"does not match .*the checkpoint has and the model lacks.*stray\.weight"
    ):
        _loaded(tmp_path)
    model.save_pretrained(tmp_path)
    to_q = next(k for k in model.state_dict() if k.endswith("attn.to_q.weight"))
    _edit_export(tmp_path, drop=lambda k: k == to_q)
    with pytest.raises(ValueError, match=rf"does not match .*the model has and the checkpoint lacks.*{to_q}"):
        _loaded(tmp_path)
    model.save_pretrained(tmp_path)
    shared_key = next((k for k in model.state_dict() if "img_mlp.shared_expert." in k), None)
    if shared:
        _edit_export(tmp_path, drop=lambda k: k == shared_key)
        with pytest.raises(ValueError, match=rf"the model has and the checkpoint lacks.*{shared_key}"):
            _loaded(tmp_path)
    else:
        assert shared_key is None  # the export has no shared expert: the model has none to lack


def test_write_export_writes_the_marker_next_to_the_single_file_export(fresh_options, tmp_path):
    from primus.backends.diffusion.diffusers.export import writer
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import TC_MARKER

    _load(primus_diffusion_moe=TC)
    model = _tc_model()
    engine = SimpleNamespace(
        get_per_tensor_param=lambda **kw: (iter(model.state_dict().items()), None), _base_model=lambda: model
    )
    writer.write_export(engine, str(tmp_path / "tc"))
    assert (tmp_path / "tc" / TC_MARKER).is_file()
    _load()
    ec = _model()
    engine = SimpleNamespace(
        get_per_tensor_param=lambda **kw: (iter(ec.state_dict().items()), None), _base_model=lambda: ec
    )
    writer.write_export(engine, str(tmp_path / "ec"))
    assert not (tmp_path / "ec" / TC_MARKER).exists()


def test_the_router_init_is_deterministic_per_global_layer_and_independent_of_the_expert_slice(fresh_options):
    from primus.backends.diffusion.diffusers.distributed.ep import expert_seed
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer as M,
    )

    _load(primus_diffusion_moe=TC)
    full = M.load({"arch": dict(ep_worker.ARCH), "seed": 5})
    sliced = M.load({"arch": dict(ep_worker.ARCH), "seed": 5}, ep_slice=(1, 2))
    for li, (a, b) in enumerate(zip(full.ep_plan(), sliced.ep_plan())):
        gen = torch.Generator().manual_seed(expert_seed(5, li, "router", 0))
        want = torch.empty(a.gate.weight.shape).normal_(0.0, 0.02, generator=gen)
        assert torch.equal(a.gate.weight, want) and torch.equal(b.gate.weight, want)
    other = M.load({"arch": dict(ep_worker.ARCH), "seed": 6})
    assert not torch.equal(other.ep_plan()[0].gate.weight, full.ep_plan()[0].gate.weight)
    _load()  # expert choice keeps the stock nn.Linear init
    stock = M.load({"arch": dict(ep_worker.ARCH), "seed": 5})
    assert not torch.equal(stock.ep_plan()[0].gate.weight, full.ep_plan()[0].gate.weight)
    full.to_token_choice()  # the swap moves the weight: the init survives it
    assert tc.token_choice_moes(full)[0].gate.weight.detach().std() == pytest.approx(0.02, rel=0.1)


def test_token_choice_with_lora_is_refused_by_name(fresh_options):
    _load(primus_diffusion_moe=TC)
    base = dict(ep=1, sharding="zero3", dp_replicate=1, cp=1, quantized=False)
    ep.validate_ep(lora=False, **base)
    for degree in (1, 2):
        with pytest.raises(ValueError, match=r"router: token_choice is refused with LoRA"):
            ep.validate_ep(**{**base, "ep": degree}, lora=True)
    _load()
    ep.validate_ep(lora=True, **base)  # expert choice at ep 1: unchanged


def test_token_choice_checkpointing_is_non_reentrant_so_the_recompute_counts_nothing_twice():
    """Reentrant checkpointing runs the first forward under no_grad, which the gate no longer counts: the AC wrappers must stay non-reentrant."""
    import inspect

    from primus.backends.diffusion.diffusers.distributed import fsdp

    assert "CheckpointImpl.NO_REENTRANT" in inspect.getsource(fsdp.apply_activation_checkpointing)
    assert "use_reentrant=False" in inspect.getsource(tc.routed_checkpoint)


def test_a_no_grad_forward_counts_nothing_and_a_grad_forward_counts_once():
    gate = tc.TokenChoiceGate(
        8, tc.TokenChoiceConfig(num_experts=4, top_k=2, bias_update_factor=0.1, aux_loss_coeff=0.1)
    )
    x = torch.randn(6, 8)
    with torch.no_grad():
        gate(x)
    assert gate._cumulative_load is None and gate.last_aux_loss is None
    gate(x)
    assert int(gate._cumulative_load.sum()) == 12 and gate.last_aux_loss is not None


def test_the_marker_comes_from_the_stored_settings_not_from_the_layers_a_stage_holds(fresh_options):
    """A pipeline stage trimmed to dense blocks still writes the marker of the whole model; layers that disagree are refused."""
    model = _model()
    model.to_token_choice(top_k=3, shared_expert=False)
    want = model.token_choice_marker()
    assert (want["top_k"], want["shared_expert"], want["score_func"], want["norm_topk_prob"]) == (
        3,
        False,
        "sigmoid",
        True,
    )
    assert want["route_scale"] == model.transformer_blocks[1].img_mlp.route_scale
    for i in range(1, ep_worker.LAYERS):  # trim: no MoE layer left on this rank
        model.transformer_blocks[i] = torch.nn.Identity()
    assert not tc.token_choice_moes(model) and model.token_choice_marker() == want
    other = _model()
    other.to_token_choice(top_k=3)
    other.transformer_blocks[2].img_mlp.gate.cfg = other.transformer_blocks[2].img_mlp.cfg = __import__(
        "dataclasses"
    ).replace(other.transformer_blocks[2].img_mlp.gate.cfg, top_k=4)
    with pytest.raises(ValueError, match="layers disagree on their settings"):
        other.token_choice_marker()
    assert _model().token_choice_marker() is None  # expert choice
    unstored = _model()
    unstored.to_token_choice()
    del unstored._token_choice_settings
    with pytest.raises(RuntimeError, match="without the settings"):
        unstored.token_choice_marker()


def test_load_refuses_a_marker_whose_router_settings_differ_from_the_swap(fresh_options, tmp_path):
    import json

    from primus.backends.diffusion.diffusers.models.nucleus_image.model import TC_MARKER

    _load(primus_diffusion_moe=TC)
    _tc_model().save_pretrained(tmp_path)
    _loaded(tmp_path)  # accepted as written
    data = json.load(open(tmp_path / TC_MARKER))
    for key, value in (("score_func", "softmax"), ("norm_topk_prob", False), ("route_scale", 1.0)):
        json.dump({**data, key: value}, open(tmp_path / TC_MARKER, "w"))
        with pytest.raises(ValueError, match=f"written with {key}"):
            _loaded(tmp_path)


def test_the_export_writes_the_marker_before_the_weights(fresh_options, tmp_path, monkeypatch):
    """Weights that landed always have their marker: a failing weight write leaves a marker only, a failing marker write leaves nothing."""
    import safetensors.torch as st

    from primus.backends.diffusion.diffusers.export import writer
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        TC_MARKER,
        PrimusNucleusMoEImageTransformer,
    )

    _load(primus_diffusion_moe=TC)
    model = _tc_model()
    engine = SimpleNamespace(
        get_per_tensor_param=lambda **kw: (iter(model.state_dict().items()), None), _base_model=lambda: model
    )
    order = []
    real_save, real_marker = st.save_file, PrimusNucleusMoEImageTransformer.write_token_choice_marker
    monkeypatch.setattr(st, "save_file", lambda *a, **k: (order.append("weights"), real_save(*a, **k))[1])
    monkeypatch.setattr(
        PrimusNucleusMoEImageTransformer,
        "write_token_choice_marker",
        lambda self, d: (order.append("marker"), real_marker(self, d))[1],
    )
    writer.write_export(engine, str(tmp_path / "ok"))
    assert order == ["marker", "weights"] and (tmp_path / "ok" / TC_MARKER).is_file()

    def broken(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(st, "save_file", broken)
    with pytest.raises(OSError, match="disk full"):
        writer.write_export(engine, str(tmp_path / "weights_fail"))
    assert sorted(p.name for p in (tmp_path / "weights_fail").iterdir()) == [TC_MARKER]  # no weights, no .tmp
    monkeypatch.setattr(st, "save_file", real_save)
    monkeypatch.setattr(
        PrimusNucleusMoEImageTransformer, "write_token_choice_marker", lambda self, d: broken()
    )
    with pytest.raises(OSError, match="disk full"):
        writer.write_export(engine, str(tmp_path / "marker_fail"))
    assert not list((tmp_path / "marker_fail").glob("*.safetensors"))


def test_the_router_bias_stays_fp32_in_a_bf16_export(fresh_options):
    from primus.backends.diffusion.diffusers.export import exporter

    _load(primus_diffusion_moe=TC)
    model = _tc_model()
    got = dict(exporter.export_tensors(model, dtype=torch.bfloat16))
    bias = [k for k in got if k.endswith("e_score_correction_bias")]
    assert len(bias) == ep_worker.LAYERS - 1 and all(got[k].dtype == torch.float32 for k in bias)
    assert got["transformer_blocks.1.img_mlp.experts.gate_up_proj"].dtype == torch.bfloat16
    assert exporter.keeps_fp32("a.gate.e_score_correction_bias") and not exporter.keeps_fp32("a.gate.weight")


def test_the_sync_free_refusal_follows_the_router_option_not_the_gates_a_stage_holds(fresh_options):
    """A pipeline stage with no MoE layer must refuse sync-free token choice like the others."""
    _load(primus_diffusion_moe=TC)
    dense = SimpleNamespace(
        engine=SimpleNamespace(module=torch.nn.Linear(2, 2)), grad_accum=1, sync_free=True
    )
    with pytest.raises(ValueError, match="refused with the sync-free loop"):
        tc.TokenChoiceCallback().on_train_begin(dense)
    dense.sync_free = False
    tc.TokenChoiceCallback().on_train_begin(dense)  # accepted
    _load()
    dense.sync_free = True
    tc.TokenChoiceCallback().on_train_begin(dense)  # expert choice: nothing to refuse


def test_save_pretrained_writes_the_marker_before_the_weights(fresh_options, tmp_path, monkeypatch):
    """``save_pretrained`` (the engine export path): a failing weight write leaves the marker, never weights without it."""
    from diffusers import NucleusMoEImageTransformer2DModel as Stock

    from primus.backends.diffusion.diffusers.models.nucleus_image.model import TC_MARKER

    _load(primus_diffusion_moe=TC)
    model = _tc_model()
    seen = []
    real = Stock.save_pretrained

    def spy(self, directory, *a, **k):
        seen.append((tmp_path / directory.name / TC_MARKER).is_file())
        return real(self, directory, *a, **k)

    monkeypatch.setattr(Stock, "save_pretrained", spy)
    model.save_pretrained(tmp_path / "ok")
    assert seen == [True]

    def broken(self, directory, *a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(Stock, "save_pretrained", broken)
    with pytest.raises(OSError, match="disk full"):
        model.save_pretrained(tmp_path / "fail")
    assert sorted(p.name for p in (tmp_path / "fail").iterdir()) == [TC_MARKER]


def test_an_expert_choice_export_removes_a_stale_token_choice_marker(fresh_options, tmp_path):
    from primus.backends.diffusion.diffusers.export import writer
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import TC_MARKER

    _load(primus_diffusion_moe=TC)
    _tc_model().save_pretrained(tmp_path / "a")
    assert (tmp_path / "a" / TC_MARKER).is_file()
    _load()
    ec = _model()
    ec.save_pretrained(tmp_path / "a")  # same directory, now expert choice
    assert not (tmp_path / "a" / TC_MARKER).exists()
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / TC_MARKER).write_text("{}")
    engine = SimpleNamespace(
        get_per_tensor_param=lambda **kw: (iter(ec.state_dict().items()), None), _base_model=lambda: ec
    )
    writer.write_export(engine, str(tmp_path / "b"))
    assert not (tmp_path / "b" / TC_MARKER).exists()
