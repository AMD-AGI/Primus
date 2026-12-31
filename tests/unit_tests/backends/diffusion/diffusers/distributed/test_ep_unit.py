###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Expert parallelism (EP v1), single process: the mesh arithmetic, the refusals (EP-R), the policy pins, the trainer wiring,
the model class (random init, experts init, packing, adapter) and the build-time checks. The multi-process cases are
``test_ep_cpu.py``."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.distributed import ep  # noqa: E402
from primus.backends.diffusion.diffusers.distributed.mesh import (  # noqa: E402
    ParallelDims,
    resolve_dims,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ep_worker,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)


def _load(**sections):
    from primus.backends.diffusion.diffusers import components, options

    components.load_all()
    options.load(sections)
    options.validate()


def _model(seed=0):
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer,
    )

    return PrimusNucleusMoEImageTransformer.load({"arch": dict(ep_worker.ARCH), "seed": seed})


def _validate(**kw):
    base = dict(ep=2, sharding="zero3", dp_replicate=1, cp=1, lora=False, quantized=False)
    base.update(kw)
    ep.validate_ep(**base)


# ---------------------------------------------------------------- mesh arithmetic


def test_ep_must_divide_the_data_parallel_size():
    assert resolve_dims(4, ep=2).ep == 2 and resolve_dims(4).ep == 1
    with pytest.raises(ValueError, match="must divide the data-parallel size"):
        resolve_dims(6, ep=4)
    with pytest.raises(ValueError, match="ep must be >= 1"):
        ParallelDims(ep=0)


def test_ep_does_not_enter_the_world_size():
    dims = resolve_dims(8, ep=4)
    assert dims.world_size == 8 and dims.dp_size == 8


# ---------------------------------------------------------------- EP-R refusals


def test_ep_degree_parsing():
    assert (
        ep.ep_degree({}) == 1 and ep.ep_degree({"ep_size": None}) == 1 and ep.ep_degree({"ep_size": 4}) == 4
    )
    for bad in (0, -1, True, "2", 1.5):
        with pytest.raises(ValueError, match="ep_size"):
            ep.ep_degree({"ep_size": bad})


def test_ep_1_refuses_nothing(fresh_options):
    _load(primus_diffusion_lora={"rank": 4})
    _validate(ep=1, cp=2, lora=True, quantized=True, sharding="ddp")


@pytest.mark.parametrize(
    "kw,match",
    [
        (dict(cp=2), "context parallelism"),
        (dict(dp_replicate=2), "HSDP"),
        (dict(sharding="ddp"), "sharding: ddp"),
        (dict(sharding="zero1"), "sharding: zero1"),
        (dict(quantized=True), "low-precision"),
        (dict(lora=True), "LoRA"),
        (dict(objective="dpo"), "'dpo' objective"),
        (dict(objective="flux_mlperf"), "'flux_mlperf' objective"),
        (dict(objective="some_rl_objective"), "only flow_matching"),
        (dict(optimizer_impl="fused"), "optimizer.impl: fused"),
    ],
)
def test_ep_refusals(fresh_options, kw, match):
    _load(primus_diffusion_parallel={"sharding": "zero3"})
    with pytest.raises(ValueError, match=match):
        _validate(**kw)
    _validate()  # and the plain request is accepted


def test_ep_refuses_tensor_parallelism_naming_both_keys(fresh_options):
    _load()
    with pytest.raises(ValueError, match=r"parallelism\.ep_size: 2.*parallelism\.tp_size 2"):
        _validate(tp=2)
    _validate(tp=1)


def test_the_divisibility_check_uses_the_fold_size(fresh_options):
    """``world_size`` is the fold (world / (pp x tp)): ep 8 does not divide a fold of 4, ep 4 does."""
    _load()
    with pytest.raises(ValueError, match="must divide the folded rank count .* = 4"):
        _validate(ep=8, world_size=4)
    _validate(ep=4, world_size=4)


@pytest.mark.parametrize(
    "world,pp,tp,ep,match",
    [
        (8, 2, 1, 8, "folded rank count .* = 4"),  # fold 4: ep 8 does not divide it
        (8, 4, 1, 4, "folded rank count .* = 2"),
        (8, 2, 1, 4, None),  # fold 4: ep 4 divides it, pipeline parallelism is accepted with expert-choice
        (8, 1, 2, 4, "tensor parallelism"),  # fold 4
        (8, 1, 1, 8, None),  # fold 8: accepted
    ],
)
def test_the_trainer_passes_the_fold_not_the_world(fresh_options, monkeypatch, world, pp, tp, ep, match):
    """Under pp x tp the divisibility check runs on the fold ``world / (pp x tp)``, not on the whole world."""
    from types import SimpleNamespace

    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    _load()
    monkeypatch.setenv("WORLD_SIZE", str(world))
    trainer = DiffusersTrainer.__new__(DiffusersTrainer)
    args = SimpleNamespace(
        sections={"parallelism": {"ep_size": ep, "pp_size": pp, "tp_size": tp}, "optimizer": {}}
    )
    if match is None:
        trainer._validate_ep(args)
    else:
        with pytest.raises(ValueError, match=match):
            trainer._validate_ep(args)


def test_ep_accepts_the_plain_request(fresh_options):
    _load()
    _validate()


def test_ep_accepts_explicit_compile(fresh_options):
    """Compile with the MoE layers run eagerly (``test_moe_compile_unit.py``): the setup refusal is gone."""
    _load(primus_diffusion_compile={"enable": True})
    _validate()


def test_ep_refuses_validation_sampling(fresh_options):
    _load(primus_diffusion_validation={"every_n_steps": 10})
    with pytest.raises(ValueError, match="validation sampling"):
        _validate()


@pytest.mark.parametrize("key", ["keep_self_attention_outputs", "keep_ffn_up_outputs"])
def test_ep_refuses_selective_ac(fresh_options, key):
    _load(primus_diffusion_parallel={"activation_checkpointing": True, key: True})
    with pytest.raises(ValueError, match="selective-AC"):
        _validate()


@pytest.mark.parametrize("mode", ["blocks", True])
def test_the_fp32_router_refuses_bf16_gather_at_any_ep_size(fresh_options, mode):
    """the refusal is keyed on the router, not on ep_size (it holds at ep_size 1 too)."""
    _load(primus_diffusion_parallel={"bf16_all_gather": mode})
    with pytest.raises(ValueError, match="router weight would be gathered in bf16"):
        ep.validate_router(True)
    ep.validate_router(False)  # a model without an ep_plan: nothing to refuse
    _validate()  # validate_ep itself no longer carries it


def test_bf16_gather_is_fine_with_the_model_router(fresh_options):
    _load(
        primus_diffusion_parallel={"bf16_all_gather": "blocks"},
        primus_diffusion_moe={"router_dtype": "model"},
    )
    ep.validate_router(True)
    _validate()


def _nucleus_args(ep_size, **extra):
    from types import SimpleNamespace

    sections = {"parallelism": {"ep_size": ep_size}, "optimizer": {}}
    sections.update(extra)
    return SimpleNamespace(sections=sections, model={"name": "nucleus_moe"})


def test_the_trainer_refuses_expert_choice_with_cp_at_ep_size_1_for_a_model_with_moe_layers_only(
    fresh_options,
):
    from types import SimpleNamespace

    from primus.backends.diffusion.diffusers import models
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    models.load_all()
    _load(primus_diffusion_parallel={"sharding": "zero3"})  # the default router: expert_choice
    trainer = DiffusersTrainer.__new__(DiffusersTrainer)
    nucleus = _nucleus_args(1)
    nucleus.sections["parallelism"]["sp_size"] = 2
    with pytest.raises(ValueError, match="expert-choice routing picks the top tokens"):
        trainer._validate_ep(nucleus)
    wan = SimpleNamespace(
        sections={"parallelism": {"ep_size": 1, "sp_size": 2}, "optimizer": {}}, model={"name": "wan"}
    )
    trainer._validate_ep(wan)  # no MoE layers: the router option is not read
    nucleus.sections["parallelism"]["sp_size"] = 1
    trainer._validate_ep(nucleus)  # no CP: unchanged
    _load(
        primus_diffusion_parallel={"sharding": "zero3"},
        primus_diffusion_moe={"router": "token_choice", "expert_backend": "loop"},
    )
    nucleus.sections["parallelism"]["sp_size"] = 2
    trainer._validate_ep(nucleus)


def test_the_trainer_wires_the_router_refusal_at_ep_size_1(fresh_options):
    from primus.backends.diffusion.diffusers import models
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    models.load_all()
    _load(primus_diffusion_parallel={"bf16_all_gather": "blocks"})
    trainer = DiffusersTrainer.__new__(DiffusersTrainer)
    with pytest.raises(ValueError, match="router weight would be gathered in bf16"):
        trainer._validate_ep(_nucleus_args(1))
    _load(
        primus_diffusion_parallel={"bf16_all_gather": "blocks"},
        primus_diffusion_moe={"router_dtype": "model"},
    )
    trainer._validate_ep(_nucleus_args(1))


def test_the_trainer_refuses_an_ep_request_for_a_model_without_the_capability(fresh_options, monkeypatch):
    """E48: ``requests["ep"]`` reaches the registry check at setup (here Nucleus is made to declare no EP)."""

    from primus.backends.diffusion.diffusers import models, registry
    from primus.backends.diffusion.diffusers.args import DiffusersArgBuilder
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer as M,
    )
    from primus.backends.diffusion.diffusers.trainer import (
        CallableSource,
        DiffusersTrainer,
        register_data_source,
    )

    register_data_source("tiny_ep_unit", lambda model, config: CallableSource(lambda i: ep_worker._batch(i)))
    models.load_all()
    monkeypatch.setattr(M, "capabilities", registry.Capabilities())
    builder = DiffusersArgBuilder()
    builder.update(
        {
            "model": {
                "name": "nucleus_moe",
                "impl": "diffusers",
                "config": {"arch": dict(ep_worker.ARCH), "seed": 0},
            },
            "training": {
                "steps": 1,
                "gradient_accumulation_steps": 1,
                "output_dir": "x",
                "save_steps": 0,
                "seed": 1,
            },
            "data": {"source": "tiny_ep_unit"},
            "parallelism": {"ep_size": 2},
            "optimizer": {"lr": 1e-3},
            "primus_diffusion_objective": {"timestep_scheme": "uniform"},
            "primus_diffusion_export": {},
        }
    )
    trainer = DiffusersTrainer.__new__(DiffusersTrainer)
    trainer.backend_args, trainer.loop, trainer.engine = builder.finalize(), None, None
    trainer.module_world_size = 2
    with pytest.raises(registry.RegistryError, match="does not declare support for: ep"):
        trainer.setup()


def test_ep_refuses_an_explicit_fold(fresh_options):
    from primus.backends.diffusion.diffusers.perf import policy as pol

    sec, key = pol.K_FOLD.split(".")
    _load(**{sec: {key: True}})
    with pytest.raises(ValueError, match="folded clip"):
        _validate()


def test_ep_refuses_drop_last_false(fresh_options):
    _load(primus_diffusion_data={"drop_last": False})
    with pytest.raises(ValueError, match="drop_last"):
        _validate()


@pytest.mark.parametrize("opts", [{"expert_backend": "grouped_mm"}, {"router_dtype": "bf16"}])
def test_moe_options_are_validated(fresh_options, opts):
    _load(primus_diffusion_moe=opts)
    with pytest.raises(ValueError, match="primus_diffusion_moe"):
        _validate()


def test_check_single_shape():
    from types import SimpleNamespace

    ep.check_single_shape(SimpleNamespace(index=SimpleNamespace(table=[(8, 8), (8, 8)])))
    ep.check_single_shape(object())
    ep.check_single_shape(SimpleNamespace(plan=SimpleNamespace(shapes=[(8, 8)]), index=None))
    with pytest.raises(ValueError, match="one latent shape"):  # a source with a plan and no index table
        ep.check_single_shape(SimpleNamespace(plan=SimpleNamespace(shapes=[(8, 8), (8, 16)])))
    with pytest.raises(ValueError, match="one latent shape"):
        ep.check_single_shape(SimpleNamespace(index=SimpleNamespace(table=[(8, 8), (8, 16)])))


def test_the_trainer_wires_the_ep_refusals(fresh_options):
    from types import SimpleNamespace

    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    _load(primus_diffusion_lora={"rank": 4})
    trainer = DiffusersTrainer.__new__(DiffusersTrainer)
    args = SimpleNamespace(sections={"parallelism": {"ep_size": 2}, "optimizer": {}})
    with pytest.raises(ValueError, match="LoRA"):
        trainer._validate_ep(args)


def test_the_trainer_reads_the_configured_attention_backend_for_the_fp8_refusal(fresh_options, monkeypatch):
    """With the key unset the answer follows the shipped default only when Turbo can serve it: a fp8 default is
    refused with a usable Turbo and runs torch SDPA, which EP accepts, without one."""
    from types import SimpleNamespace

    from diffusers.models import attention_dispatch as ad

    from primus.backends.diffusion.diffusers.attention import diffusers_backend as db
    from primus.backends.diffusion.diffusers.attention import turbo
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    _load(primus_diffusion_attention={})
    monkeypatch.setenv("WORLD_SIZE", "2")
    trainer = DiffusersTrainer.__new__(DiffusersTrainer)
    args = SimpleNamespace(sections={"parallelism": {"ep_size": 2}, "optimizer": {}})
    # a flash or fp8 default also asks for diffusers' flash_attn flag, which is False on an image without flash_attn
    monkeypatch.setattr(ad, "_CAN_USE_FLASH_ATTN", True, raising=False)
    monkeypatch.setattr(turbo, "DEFAULT_BACKEND", "fp8")
    monkeypatch.setattr(db, "check_turbo_attention", lambda fp8=False: None)  # a usable Turbo
    with pytest.raises(ValueError, match="low-precision"):
        trainer._validate_ep(args)

    def refuse(fp8=False):
        raise ImportError("no Primus-Turbo here")

    monkeypatch.setattr(db, "check_turbo_attention", refuse)
    trainer._validate_ep(args)


def test_the_trainer_passes_the_optimizer_impl(fresh_options):
    from types import SimpleNamespace

    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    _load()
    trainer = DiffusersTrainer.__new__(DiffusersTrainer)
    args = SimpleNamespace(sections={"parallelism": {"ep_size": 2}, "optimizer": {"impl": "fused"}})
    with pytest.raises(ValueError, match="fused"):
        trainer._validate_ep(args)


def test_only_nucleus_declares_ep():
    from primus.backends.diffusion.diffusers import registry
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer,
    )

    registry.validate_requests(PrimusNucleusMoEImageTransformer, {"ep": 2})
    registry.validate_requests(tm.TinyWan, {"ep": 1})
    with pytest.raises(registry.RegistryError, match="ep"):
        registry.validate_requests(tm.TinyWan, {"ep": 2})
    with pytest.raises(registry.RegistryError, match="ep"):
        registry.validate_requests(tm.TinyQwenImage, {"ep": 2})


# ---------------------------------------------------------------- policy pins


def test_policy_pins_compile_fold_sync_free_and_bf16_gather_under_ep(fresh_options):
    from primus.backends.diffusion.diffusers.perf import policy as pol

    _load(primus_diffusion_perf={"policy": "performance"}, primus_diffusion_parallel={"sharding": "zero3"})
    res = pol.resolve(pol.Facts(fsdp=True, ep=2, moe_router=True), {})
    assert res.items[pol.K_COMPILE].value is False and "ep_size" in res.items[pol.K_COMPILE].note
    assert res.items[pol.K_FOLD].value is False and "ep_size" in res.items[pol.K_FOLD].note
    assert res.items[pol.K_SYNC].value is False and "ep_size" in res.items[pol.K_SYNC].note
    assert res.items[pol.K_BF16].value == "off" and "fp32" in res.items[pol.K_BF16].note
    flat = pol.resolve(pol.Facts(fsdp=True), {})
    assert flat.items[pol.K_BF16].value == "blocks"  # a model without an ep_plan is untouched


def test_policy_pins_bf16_gather_for_the_fp32_router_at_ep_size_1(fresh_options):
    """the pin is keyed on the router (a model with an ep_plan), not on ep_size."""
    from primus.backends.diffusion.diffusers.perf import policy as pol

    _load(primus_diffusion_perf={"policy": "performance"}, primus_diffusion_parallel={"sharding": "zero3"})
    res = pol.resolve(pol.Facts(fsdp=True, ep=1, moe_router=True), {})
    assert res.items[pol.K_BF16].value == "off" and res.items[pol.K_BF16].source == "pinned"
    # expert choice at ep_size 1 is a timed run of the MoE compile default: compile is on from the policy
    assert res.items[pol.K_COMPILE].value is True and res.items[pol.K_COMPILE].source == "policy"
    # the folded clip is on; the policy default keeps sync-free off while compile is on (an explicit true wins)
    assert res.items[pol.K_FOLD].value is True
    assert res.items[pol.K_SYNC].value is False and res.items[pol.K_SYNC].source == "pinned"
    assert "per-block compile is on" in res.items[pol.K_SYNC].note


def test_policy_keeps_bf16_gather_with_the_model_router(fresh_options):
    from primus.backends.diffusion.diffusers.perf import policy as pol

    _load(
        primus_diffusion_perf={"policy": "performance"},
        primus_diffusion_parallel={"sharding": "zero3"},
        primus_diffusion_moe={"router_dtype": "model"},
    )
    res = pol.resolve(pol.Facts(fsdp=True, ep=2, moe_router=True), {})
    assert res.items[pol.K_BF16].value == "blocks"


def test_policy_refuses_an_explicit_fold_under_ep(fresh_options):
    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.perf import policy as pol

    sec, key = pol.K_FOLD.split(".")
    options.load({sec: {key: True}})
    options.validate()
    with pytest.raises(ValueError, match="ep_size"):
        pol.resolve(pol.Facts(fsdp=True, ep=2), {})


def test_policy_refuses_an_explicit_sync_free_under_ep(fresh_options):
    from primus.backends.diffusion.diffusers.perf import policy as pol

    sec, key = pol.K_SYNC.split(".")
    _load(**{sec: {key: True}, "primus_diffusion_parallel": {"sharding": "zero3"}})
    with pytest.raises(ValueError, match="ep_size"):
        pol.resolve(pol.Facts(fsdp=True, ep=2), {})


# ---------------------------------------------------------------- hooks without a mesh, build-time checks


def test_the_hooks_do_not_apply_without_an_expert_mesh(fresh_options):
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh

    set_parallel_mesh(None)
    assert not ep.EpBuildHook().applies(None, None) and not ep.EpFsdpBuildHook().applies(None, None)


def test_a_model_without_ep_plan_is_refused():
    with pytest.raises(ValueError, match="no ep_plan"):
        ep.moe_layers(tm.tiny_wan(), 2)


def test_num_experts_must_divide_by_ep():
    with pytest.raises(ValueError, match="not divisible"):
        ep.moe_layers(_model(), 3)
    assert len(ep.moe_layers(_model(), 4)) == ep_worker.LAYERS - 1


def test_use_grouped_mm_is_refused_with_ep():
    model = _model()
    model.ep_plan()[0].experts.use_grouped_mm = True
    with pytest.raises(ValueError, match="use_grouped_mm"):
        ep.moe_layers(model, 2)


def test_expert_fsdp_without_applied_ep_is_an_error():
    from types import SimpleNamespace

    with pytest.raises(RuntimeError, match="found no expert-parallel experts"):
        ep.apply_expert_fsdp(
            _model(), SimpleNamespace(dims=SimpleNamespace(pp=1), ep_shard_mesh=None, dp_size=2)
        )


def test_the_build_hook_refuses_a_peft_wrapped_model(fresh_options):
    class Wrapped:
        def get_base_model(self):
            return self

    with pytest.raises(ValueError, match="PEFT"):
        ep.EpBuildHook().apply(Wrapped(), None)


@pytest.mark.parametrize(
    "sharding,applies", [("zero3", True), ("zero2", True), ("ddp", False), ("zero1", False)]
)
def test_the_expert_fsdp_hook_applies_only_with_fsdp_sharding(fresh_options, sharding, applies):
    from types import SimpleNamespace

    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh

    _load(primus_diffusion_parallel={"sharding": sharding})
    set_parallel_mesh(SimpleNamespace(ep_mesh=object()))
    try:
        assert ep.EpFsdpBuildHook().applies(None, None) is applies
        assert ep.EpBuildHook().applies(None, None) is True
    finally:
        set_parallel_mesh(None)


# ---------------------------------------------------------------- the fp32 router


def test_fp32_router_logits_are_float32_for_bf16_input():
    layer = torch.nn.Linear(8, 4, bias=False)
    stock = layer(torch.randn(2, 8).bfloat16().float()).dtype
    layer.__class__ = ep.Fp32Linear
    x = torch.randn(2, 8).bfloat16()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = layer(x)
    assert out.dtype == torch.float32 and stock == torch.float32
    ref = torch.nn.functional.linear(x.float(), layer.weight.float())
    assert torch.equal(out, ref)


def test_fp32_router_ignores_autocast_where_the_stock_linear_does_not():
    plain = torch.nn.Linear(8, 4, bias=False)
    x = torch.randn(2, 8)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert plain(x).dtype == torch.bfloat16
        plain.__class__ = ep.Fp32Linear
        assert plain(x).dtype == torch.float32


def test_the_router_hook_applies_to_every_ep_plan_model_at_ep_size_1(fresh_options):
    """no expert mesh, ``ep_size`` 1, and the router is still fp32 (and not for a model without a plan)."""
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh

    set_parallel_mesh(None)
    _load()
    hook = ep.Fp32RouterBuildHook()
    model = _model()
    assert hook.applies(model, None) and not hook.applies(tm.tiny_wan(), None)
    hook.apply(model, None)
    assert all(type(layer.gate) is ep.Fp32Linear for layer in model.ep_plan())
    assert all(
        type(layer.experts) is not ep.PrimusEpExperts for layer in model.ep_plan()
    )  # no EP at ep_size 1
    hook.apply(model, None)  # idempotent
    _load(primus_diffusion_moe={"router_dtype": "model"})
    assert not hook.applies(_model(), None)


def test_the_router_hook_is_registered_before_the_ep_hook():
    from primus.backends.diffusion.diffusers import components
    from primus.backends.diffusion.diffusers.protocols import extension_points

    components.load_all()  # the hooks register on load; do not rely on an earlier test having loaded them
    names = {h.name: h.order for h in extension_points.model_build_hooks}
    assert names["moe_router_fp32"] < names["expert_parallel"]


def test_a_biased_router_is_refused_not_silently_dropped():
    """``Fp32Linear`` ignores ``bias``."""
    model = _model()
    layer = model.ep_plan()[0]
    layer.gate = torch.nn.Linear(layer.gate.in_features, layer.gate.out_features, bias=True)
    with pytest.raises(ValueError, match="router has a bias"):
        ep.apply_fp32_router(model)


def test_bf16_autocast_routing_ep1_equals_ep2_with_the_router_in_every_arm():
    """under bf16 autocast the experts' input rows (the top-k routing) of an EP1 and an EP2 run are the same when both run
    the fp32 router, and the stock bf16 router routes differently (so this test sees the defect). EP2 is emulated on the
    CPU by the router hook alone (routing happens before the dispatch): the expert inputs are recorded by a pre-hook.
    """
    torch.manual_seed(3)
    batch = ep_worker._batch(0)

    def routing(swap):
        model = _model()
        if swap:
            ep.apply_fp32_router(model)
        rows = []
        for m in model.modules():
            if hasattr(m, "gate_up_proj"):
                m.register_forward_pre_hook(lambda mod, args: rows.append(args[0].detach().clone()))
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            model.predict(batch["latents"], torch.full((1,), 0.5), batch["conditioning"])
        return rows

    fp32_a, fp32_b, stock = routing(True), routing(True), routing(False)
    assert len(fp32_a) == len(fp32_b) == len(stock) == ep_worker.LAYERS - 1
    assert all(torch.equal(a, b) for a, b in zip(fp32_a, fp32_b))
    assert any(not torch.equal(a, c) for a, c in zip(fp32_a, stock))


def test_a_changed_local_batch_shape_after_the_first_call_raises_before_the_all_to_all():
    """the rows are remembered at the first call; a later change raises locally (no collective is reached)."""
    experts = _model().ep_plan()[0].experts
    experts.__class__ = ep.PrimusEpExperts
    experts._ep_size, experts._ep_group = 2, None
    experts._shape_agreed, experts._agreed_rows = True, experts.num_experts * 4
    with pytest.raises(ValueError, match="changed after the first call"):
        experts(torch.zeros(experts.num_experts * 5, 4), torch.zeros(experts.num_experts))


def _agreeing_experts(monkeypatch, other_rows):
    """An experts module whose group peer reports ``other_rows`` (the all-reduce is faked: no process group needed)."""
    import torch.distributed as dist

    def fake_all_reduce(bounds, op=None, group=None):
        bounds[0] = max(int(bounds[0]), other_rows)
        bounds[1] = max(int(bounds[1]), -other_rows)

    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)
    experts = _model().ep_plan()[0].experts
    experts.__class__ = ep.PrimusEpExperts
    experts._ep_size, experts._ep_group, experts._shape_agreed = 2, None, False
    return experts


def test_the_first_call_shape_agreement_raises_with_the_message_and_records_the_rows(monkeypatch):
    """E09 / E10: asserted on the message here, not only through a gloo abort."""
    experts = _agreeing_experts(monkeypatch, other_rows=64)
    with pytest.raises(
        ValueError, match="same local batch shape on every expert-parallel rank: row counts between 32 and 64"
    ):
        experts._agree_on_shape(32, torch.device("cpu"))
    assert not experts._shape_agreed
    experts = _agreeing_experts(monkeypatch, other_rows=32)
    experts._agree_on_shape(32, torch.device("cpu"))
    assert experts._shape_agreed and experts._agreed_rows == 32


# ---------------------------------------------------------------- the model class


def test_load_needs_a_seed_and_rejects_arch_with_a_checkpoint():
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer as M,
    )

    with pytest.raises(ValueError, match="seed is required"):
        M.load({"arch": dict(ep_worker.ARCH)})
    with pytest.raises(ValueError, match="remove them"):
        M.load({"load_from_pretrained_path": "/nonexistent", "arch": {}})


@pytest.mark.parametrize("sub", ["", "transformer"])
@pytest.mark.parametrize("layout", ["single", "sharded"])
def test_the_full_load_refuses_a_checkpoint_with_a_missing_or_an_extra_key(tmp_path, layout, sub):
    """No expert slice: the full ``from_pretrained`` build. A missing key left its parameter on the meta device and an
    extra key was dropped, both silently; now both are refused naming the key, and a clean checkpoint loads.
    """
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer as M,
    )
    from tests.unit_tests.backends.diffusion.diffusers.models import (
        checkpoint_edit as ckpt,
    )

    def load(path):
        return M.load({"load_from_pretrained_path": path, "subfolder": sub or None})

    ckpt.check_strict_load(load, _model(), tmp_path, layout, sub=sub)


def test_load_is_deterministic_and_the_experts_are_initialised():
    a, b, c = _model(0), _model(0), _model(1)
    for (n, p), (_, q) in zip(a.named_parameters(), b.named_parameters()):
        assert torch.equal(p, q), n
    layer = a.ep_plan()[0].experts
    assert torch.isfinite(layer.gate_up_proj).all() and abs(float(layer.gate_up_proj.std()) - 0.02) < 0.005
    assert not torch.equal(layer.gate_up_proj, c.ep_plan()[0].experts.gate_up_proj)


def test_load_casts_to_the_requested_dtype():
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer as M,
    )

    m = M.load({"arch": dict(ep_worker.ARCH), "seed": 0}, torch_dtype=torch.bfloat16)
    assert next(m.parameters()).dtype == torch.bfloat16


def test_pack_unpack_roundtrip_and_adapter():
    m = _model()
    x = torch.randn(2, 4, 1, 8, 8)
    packed = m.pack_latents(x)
    assert packed.shape == (2, 16, 16)
    cond = {"img_shapes": [(1, 4, 4)] * 2}
    assert torch.equal(m.unpack_latents(packed, cond), x)
    with pytest.raises(ValueError, match="even"):
        m.pack_latents(torch.randn(1, 4, 1, 7, 8))
    lat, c = m.conditioning_adapter().adapt(
        {"latents": x, "prompt_embeds": torch.randn(2, 6, 48), "prompt_embeds_mask": torch.ones(2, 6)}
    )
    assert (
        lat.shape == (2, 16, 16)
        and c["img_shapes"] == [(1, 4, 4)] * 2
        and c["encoder_hidden_states_mask"] is None
    )
    with pytest.raises(ValueError, match="normalisation"):
        m.conditioning_adapter(normalize_latents=True)


def test_predict_returns_the_packed_shape_and_fsdp_units_are_the_blocks():
    m = _model().eval()
    batch = ep_worker._batch(0, bsz=2)
    out = m.predict(batch["latents"], torch.rand(2), batch["conditioning"])
    assert out.shape == batch["latents"].shape
    assert m.fsdp_wrap_units() == list(m.transformer_blocks)
    assert m.capabilities.ep and m.capabilities.pp


def test_the_stock_experts_forward_is_untouched_at_ep_1():
    """without the hooks the class is the stock one (``SwiGLUExperts``), the router the stock Linear."""
    from diffusers.models.transformers.transformer_nucleusmoe_image import SwiGLUExperts

    layer = _model().ep_plan()[0]
    assert type(layer.experts) is SwiGLUExperts and type(layer.gate) is torch.nn.Linear


# ---------------------------------------------------------------- the EP configs


def test_ep_example_configs_load_and_pass_the_ep_refusals(fresh_options):
    import glob
    import os
    import re
    from types import SimpleNamespace

    import yaml

    from primus.backends.diffusion.diffusers import components, options
    from primus.backends.diffusion.diffusers.args import DiffusersArgBuilder
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 6))

    def res(o):
        if isinstance(o, str):
            return re.sub(r"\$\{[A-Z_0-9]+:([^}]*)\}", r"\1", o)
        if isinstance(o, dict):
            return {k: res(v) for k, v in o.items()}
        return o

    files = sorted(glob.glob(os.path.join(root, "examples/diffusion/configs/MI355X/nucleus_moe_*_dp8.yaml")))
    assert [int(re.search(r"ep(\d+)_dp8", f).group(1)) for f in files] == [1, 2, 4, 8]
    preset = yaml.safe_load(
        open(os.path.join(root, "primus/configs/models/diffusion/nucleus_moe_reduced_diffusers.yaml"))
    )["model"]
    for f in files:
        ov = res(yaml.safe_load(open(f))["modules"]["pre_trainer"]["overrides"])
        for k in ("steps", "gradient_accumulation_steps", "save_steps", "seed"):
            ov["training"][k] = int(ov["training"][k])
        builder = DiffusersArgBuilder()
        builder.update({**ov, "model": preset})
        args = builder.finalize()
        # finalize() has loaded the primus_diffusion_* sections into the options (they are not in args.sections):
        # do not reload from args.sections (that would empty them); declare the components and validate
        components.load_all()
        options.validate()
        assert options.get("primus_diffusion_moe.router_dtype") == "model"
        trainer = DiffusersTrainer.__new__(DiffusersTrainer)
        trainer._validate_ep(SimpleNamespace(sections=args.sections))
        assert args.sections["parallelism"]["ep_size"] in (1, 2, 4, 8)
        # the trainer's setup-time run-option checks too (this is where the synthetic shape is validated)
        DiffusersTrainer._validate_run_options(args)
        _synthetic_batch_matches_the_nucleus_model(args)


def _synthetic_batch_matches_the_nucleus_model(args):
    """The configured synthetic source builds a batch the Nucleus adapter packs into the model's input shape."""
    import inspect
    from types import SimpleNamespace

    from diffusers import NucleusMoEImageTransformer2DModel

    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.data.register import (
        build_synthetic_latents,
    )
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        NucleusConditioningAdapter,
    )
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer as M,
    )

    sig = inspect.signature(NucleusMoEImageTransformer2DModel.__init__).parameters
    text_dim = int(sig["joint_attention_dim"].default)
    in_channels = int(sig["in_channels"].default)
    model = SimpleNamespace(
        conditioning_adapter=lambda **kw: NucleusConditioningAdapter(
            pack_fn=lambda x: M.pack_latents(None, x), text_dim=text_dim
        )
    )
    source = build_synthetic_latents(model, {"dp_rank": 0, "dp_size": 8})
    syn = options.get("primus_diffusion_data.synthetic")
    batch = source.batch_at(0)
    tokens = (syn["latent_h"] // 2) * (syn["latent_w"] // 2)
    assert tuple(batch["latents"].shape) == (1, tokens, in_channels), batch["latents"].shape
    cond = batch["conditioning"]
    assert cond["encoder_hidden_states"].shape[-1] == text_dim
    assert list(cond["img_shapes"]) == [(1, syn["latent_h"] // 2, syn["latent_w"] // 2)]


# ---------------------------------------------------------------- the shape contract of the reduced preset


def _preset_arch():
    import os

    import yaml

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 6))
    path = os.path.join(root, "primus/configs/models/diffusion/nucleus_moe_reduced_diffusers.yaml")
    return yaml.safe_load(open(path))["model"]["config"]["arch"], root


def test_the_reduced_preset_predicts_as_wide_as_the_packed_latents_it_trains_on():
    """``mse_loss`` of a 256-wide prediction against a 64-wide target fails in step 1. The stock default
    ``out_channels = in_channels`` makes ``proj_out`` 4 x 64 wide; the preset must set ``out_channels`` so the prediction
    equals the packed latent width (checked on the meta device: no weights are built), and the example synthetic shape must pack
    to that width and fit the preset's experts."""
    import glob
    import math
    import os

    import yaml
    from diffusers import NucleusMoEImageTransformer2DModel

    arch, root = _preset_arch()
    with torch.device("meta"):
        model = NucleusMoEImageTransformer2DModel(**arch)
    assert model.proj_out.out_features == model.img_in.in_features, (
        model.proj_out.out_features,
        model.img_in.in_features,
    )
    files = sorted(glob.glob(os.path.join(root, "examples/diffusion/configs/MI355X/nucleus_moe_*.yaml")))
    # a lower bound, not an exact count (other changes add presets): the six reduced-arch presets (ep1/2/4/8 on 8 GPUs, the
    # pipeline x expert pair and its reference) are always there, and every file found is checked by the loop below
    assert len(files) >= 6, files
    models = {}  # model preset name -> the transformer on the meta device (each preset is built once)
    for f in files:
        ov = yaml.safe_load(open(f))["modules"]["pre_trainer"]
        preset = ov["model"]
        if preset not in models:
            mcfg = yaml.safe_load(open(os.path.join(root, "primus/configs/models/diffusion", preset)))[
                "model"
            ]["config"]["arch"]
            with torch.device("meta"):
                m = NucleusMoEImageTransformer2DModel(**mcfg)
            assert m.proj_out.out_features == m.img_in.in_features, preset
            models[preset] = m
        m = models[preset]
        ov = ov["overrides"]
        syn = ov["primus_diffusion_data"]["synthetic"]
        assert 4 * syn["latent_c"] == m.img_in.in_features, f  # the 2 x 2 packing of latent_c channels
        assert syn["text_dim"] == m.config.joint_attention_dim, f
        # an image latent [C, H, W] packs to (H/2) x (W/2) tokens; a video latent [C, F, H, W] to F x (H/2) x (W/2)
        tokens = syn.get("latent_t", 1) * (syn["latent_h"] // 2) * (syn["latent_w"] // 2)
        assert math.ceil(m.config.capacity_factors * tokens / m.config.num_experts) <= tokens
        assert m.config.num_experts % ov["parallelism"]["ep_size"] == 0, f


def test_load_refuses_an_arch_whose_prediction_is_wider_than_the_packed_latents():
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer as M,
    )

    arch = dict(ep_worker.ARCH)
    del arch["out_channels"]  # the stock default: out_channels = in_channels, a 4 x wider prediction
    with pytest.raises(ValueError, match="the flow-matching target would not match"):
        M.load({"arch": arch, "seed": 0})


# ---------------------------------------------------------------- local expert slice


def _expert_params(model):
    return {
        n: p
        for n, p in model.named_parameters()
        if n.endswith((".experts.gate_up_proj", ".experts.down_proj"))
    }


@pytest.mark.parametrize("size", [2, 4, 8])
def test_a_local_build_holds_the_expert_share_and_equals_the_sliced_full_init(size):
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer as M,
    )

    full = _model(3)
    full_experts = _expert_params(full)
    per = ep_worker.EXPERTS // size
    for rank in range(size):
        local = M.load({"arch": dict(ep_worker.ARCH), "seed": 3}, ep_slice=(rank, size))
        mine = _expert_params(local)
        assert mine.keys() == full_experts.keys() and mine
        assert sum(p.numel() for p in mine.values()) * size == sum(p.numel() for p in full_experts.values())
        for name, p in mine.items():
            assert p.shape[0] == per and not p.is_meta
            assert torch.equal(p, full_experts[name][rank * per : (rank + 1) * per]), (name, rank)
        full_dense = dict(full.named_parameters())
        for name, p in local.named_parameters():
            if name not in mine:
                assert torch.equal(p, full_dense[name]), name
        assert all(layer.experts.num_experts == ep_worker.EXPERTS for layer in local.ep_plan())


def test_expert_init_depends_on_the_global_expert_index_not_the_local_one():
    assert ep.expert_seed(0, 1, "down_proj", 5) == ep.expert_seed(0, 1, "down_proj", 5)
    seeds = {
        ep.expert_seed(0, layer, w, e)
        for layer in range(3)
        for w in ("gate_up_proj", "down_proj")
        for e in range(8)
    }
    assert len(seeds) == 3 * 2 * 8
    full = _model(0)
    rows = [layer.experts.gate_up_proj for layer in full.ep_plan()][0]
    assert not torch.equal(rows[0], rows[1])  # distinct experts draw distinct values


def test_ep_slice_of_one_is_the_full_model_and_a_bad_division_is_refused():
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer as M,
    )

    full, one = _model(2), M.load({"arch": dict(ep_worker.ARCH), "seed": 2}, ep_slice=(0, 1))
    for (n, p), (_, q) in zip(full.named_parameters(), one.named_parameters()):
        assert torch.equal(p, q), n
    with pytest.raises(ValueError, match="not divisible"):
        M.load({"arch": dict(ep_worker.ARCH), "seed": 2}, ep_slice=(0, 3))


def test_the_stock_experts_constructor_is_restored_after_a_local_build():
    from diffusers.models.transformers.transformer_nucleusmoe_image import SwiGLUExperts

    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        local_experts,
    )

    before = SwiGLUExperts.__init__
    with pytest.raises(RuntimeError):
        with local_experts(0, 2):
            raise RuntimeError("boom")
    assert SwiGLUExperts.__init__ is before


def test_apply_ep_refuses_a_local_slice_built_for_another_rank():
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer as M,
    )

    local = M.load({"arch": dict(ep_worker.ARCH), "seed": 0}, ep_slice=(1, 2))

    class Axis:
        device_type = "cpu"

        def size(self):
            return 2

        def get_local_rank(self):
            return 0

    with pytest.raises(ValueError, match="built for slice"):
        ep.apply_ep(local, {"ep": Axis()}, ep.EpConfig())
