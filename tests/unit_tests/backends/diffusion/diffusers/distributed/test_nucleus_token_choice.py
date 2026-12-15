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
