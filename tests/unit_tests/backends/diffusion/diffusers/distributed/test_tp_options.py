###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""TP composition rules: every refusal, the plan checks, the perf-policy pin and the engine's mesh-aware norm
(CPU, no process group)."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from primus.backends.diffusion.diffusers import (  # noqa: E402
    components,
    options,
    registry,
)
from primus.backends.diffusion.diffusers.distributed import tp  # noqa: E402
from primus.backends.diffusion.diffusers.distributed.mesh import (  # noqa: E402
    ParallelDims,
)
from primus.backends.diffusion.diffusers.perf import policy as pp  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)


@pytest.fixture(autouse=True)
def _declared(fresh_options):
    components.load_all()
    yield


_DET_ATTENTION = {"backend": "flash", "deterministic": True}


def _load(**sections):
    """Load options; the attention section defaults to flash + deterministic (optional under TP) unless set."""
    sections.setdefault("primus_diffusion_attention", dict(_DET_ATTENTION))
    options.load(sections)
    options.validate()


def _ok(**kw):
    args = dict(tp=2, sharding="zero3", cp=1, lora=False, quantized=False)
    args.update(kw)
    tp.validate_tp(**args)


def test_tp_one_validates_everything_away():
    _load(primus_diffusion_compile={"enable": True})
    _ok(tp=1, sharding="ddp", cp=4, lora=True, quantized=True)


def test_a_plain_tp_run_is_accepted():
    _load()
    _ok()


@pytest.mark.parametrize("sharding", ["ddp", "zero1"])
def test_tp_refuses_ddp_and_zero1(sharding):
    _load()
    with pytest.raises(ValueError, match="DTensor"):
        _ok(sharding=sharding)


@pytest.mark.parametrize("cp", [2, 4])
def test_tp_accepts_context_parallelism(cp):
    """CP x TP is allowed (the CP groups come from the main mesh); the gloo equivalence is in test_cp_tp.py."""
    _load()
    _ok(cp=cp)


def test_tp_refuses_quantization():
    _load()
    with pytest.raises(ValueError, match="low-precision"):
        _ok(quantized=True)


def test_tp_refuses_lora():
    _load()
    with pytest.raises(ValueError, match="LoRA"):
        _ok(lora=True)


def test_tp_refuses_validation_sampling():
    _load()
    with pytest.raises(ValueError, match="validation sampling"):
        _ok(sampling=True)
    _ok(tp=1, sampling=True)  # without TP the sampler is not this check's business


def test_the_trainer_refuses_validation_sampling_under_tp_at_setup():
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    trainer = DiffusersTrainer.__new__(DiffusersTrainer)
    args = SimpleNamespace(sections={"parallelism": {"tp_size": 2}})
    _load()
    trainer._validate_tp(args)
    _load(primus_diffusion_validation={"every_n_steps": 5})
    with pytest.raises(ValueError, match="validation sampling"):
        trainer._validate_tp(args)


def test_the_validation_callback_refuses_a_tp_mesh_when_it_begins():
    from primus.backends.diffusion.diffusers.generate.validation import (
        ValidationSampler,
    )

    def trainer(tp):
        dims = SimpleNamespace(cp=1, tp=tp)
        return SimpleNamespace(
            engine=SimpleNamespace(
                _pmesh=lambda: SimpleNamespace(dims=dims), _base_model=lambda: SimpleNamespace()
            )
        )

    _load(primus_diffusion_validation={"every_n_steps": 5})
    with pytest.raises(ValueError, match="tensor parallelism"):
        ValidationSampler().on_train_begin(trainer(2))
    ValidationSampler().on_train_begin(trainer(1))


def test_the_trainer_reads_the_installed_attention_backend_for_the_fp8_refusal(monkeypatch):
    """With the key unset the answer follows the shipped default only when Turbo can serve it: a fp8 default is
    refused with a usable Turbo and runs torch SDPA, which TP accepts, without one."""
    from diffusers.models import attention_dispatch as ad

    from primus.backends.diffusion.diffusers.attention import diffusers_backend as db
    from primus.backends.diffusion.diffusers.attention import turbo
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    trainer = DiffusersTrainer.__new__(DiffusersTrainer)
    args = SimpleNamespace(sections={"parallelism": {"tp_size": 2}})
    _load(primus_diffusion_attention={})
    # a flash or fp8 default also asks for diffusers' flash_attn flag, which is False on an image without flash_attn
    monkeypatch.setattr(ad, "_CAN_USE_FLASH_ATTN", True, raising=False)
    monkeypatch.setattr(turbo, "DEFAULT_BACKEND", "fp8")
    monkeypatch.setattr(db, "check_turbo_attention", lambda fp8=False: None)  # a usable Turbo
    with pytest.raises(ValueError, match="low-precision"):
        trainer._validate_tp(args)

    def refuse(fp8=False):
        raise ImportError("no Primus-Turbo here")

    monkeypatch.setattr(db, "check_turbo_attention", refuse)
    trainer._validate_tp(args)


@pytest.mark.parametrize(
    "attention",
    [
        {},  # key unset: the shipped default
        {"backend": "sdpa"},
        {"backend": "sdpa", "deterministic": True},
        {"backend": "flash"},
        {"backend": "flash", "deterministic": False},
        {"backend": "flash", "deterministic": True},  # optional, documented key
    ],
)
def test_tp_accepts_any_attention_backend_and_deterministic_setting(attention):
    """TP computes each head once, so no deterministic backward is required ."""
    _load(primus_diffusion_attention=attention)
    _ok()


def test_tp_one_needs_no_attention_option():
    _load(primus_diffusion_attention={})
    _ok(tp=1)


def test_the_trainer_accepts_a_non_deterministic_attention_under_tp():
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    trainer = DiffusersTrainer.__new__(DiffusersTrainer)
    args = SimpleNamespace(sections={"parallelism": {"tp_size": 2}})
    for attention in ({}, {"backend": "flash", "deterministic": False}, dict(_DET_ATTENTION)):
        _load(primus_diffusion_attention=attention)
        trainer._validate_tp(args)


def test_tp_accepts_explicit_compile():
    """Compile composes with TP (CPU equivalence: ``test_tp_compile_cpu.py``)."""
    _load(primus_diffusion_compile={"enable": True})
    _ok()
    _ok(sharding="zero2")


@pytest.mark.parametrize("cp", [2, 4])
def test_tp_x_cp_x_compile_stays_refused_by_the_context_parallel_rule(cp):
    """TP does not lift CP's own refusal: compile with context parallelism is not validated."""
    _load(primus_diffusion_compile={"enable": True})
    with pytest.raises(ValueError, match="context parallelism"):
        _ok(cp=cp)
    _load()  # CP x TP without compile is still accepted
    _ok(cp=cp)


def test_the_trainer_refuses_tp_x_cp_x_compile_and_accepts_tp_x_compile():
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    trainer = DiffusersTrainer.__new__(DiffusersTrainer)
    _load(primus_diffusion_compile={"enable": True})
    trainer._validate_tp(SimpleNamespace(sections={"parallelism": {"tp_size": 2}}))
    with pytest.raises(ValueError, match="context parallelism"):
        trainer._validate_tp(SimpleNamespace(sections={"parallelism": {"tp_size": 2, "sp_size": 2}}))


def test_tp_with_compile_still_refuses_what_tp_refuses_alone():
    """Compile does not open the other TP refusals: quantization, LoRA, ddp / zero1, ``keep_ffn_up_outputs``."""
    _load(
        primus_diffusion_compile={"enable": True},
        primus_diffusion_parallel={"activation_checkpointing": True, "keep_ffn_up_outputs": True},
    )
    for kw, match in [
        (dict(quantized=True), "low-precision"),
        (dict(lora=True), "LoRA"),
        (dict(sharding="ddp"), "DTensor"),
        (dict(), "keep_ffn_up_outputs"),
    ]:
        with pytest.raises(ValueError, match=match):
            _ok(**kw)


def test_tp_refuses_keep_ffn_up_but_allows_keep_attention():
    _load(primus_diffusion_parallel={"activation_checkpointing": True, "keep_ffn_up_outputs": True})
    with pytest.raises(ValueError, match="keep_ffn_up_outputs") as refused:
        _ok()
    # the reason names the FFN up-projection keep under DTensor dispatch, not how the policy finds the GEMM, i.e.
    # whether the linears are routed through ``kept_linear``
    assert "FFN up-projection output" in str(refused.value) and "DTensor dispatch" in str(refused.value)
    assert "call depth" not in str(refused.value) and "kept_linear" not in str(refused.value)
    _load(primus_diffusion_parallel={"activation_checkpointing": True, "keep_self_attention_outputs": True})
    _ok()


def test_tp_size_below_one_is_refused():
    with pytest.raises(ValueError, match=">= 1"):
        tp.tp_degree({"tp_size": 0})
    assert tp.tp_degree({}) == 1 and tp.tp_degree({"tp_size": None}) == 1


@pytest.mark.parametrize("value", [2.5, 2.0, "2", True])
def test_tp_size_must_be_an_integer(value):
    with pytest.raises(ValueError, match="integer"):
        tp.tp_degree({"tp_size": value})
    assert tp.tp_degree({"tp_size": 4}) == 4


def test_the_trainer_wires_the_tp_refusals():
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    _load(primus_diffusion_lora={"rank": 4})
    trainer = DiffusersTrainer.__new__(DiffusersTrainer)
    with pytest.raises(ValueError, match="LoRA"):
        trainer._validate_tp(SimpleNamespace(sections={"parallelism": {"tp_size": 2}}))


def test_the_trainer_does_not_refuse_tp_with_context_parallelism():
    """The setup path (not only ``validate_tp``) lets ``sp_size > 1`` through with ``tp_size > 1``."""
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    _load(primus_diffusion_parallel={"sharding": "zero3"})
    trainer = DiffusersTrainer.__new__(DiffusersTrainer)
    trainer._validate_tp(
        SimpleNamespace(sections={"parallelism": {"tp_size": 2, "sp_size": 2}})
    )  # does not raise


def test_models_without_tp_are_refused_by_the_capability_check():
    from primus.backends.diffusion.diffusers.interface import (
        Capabilities,
        PrimusDiffusionModel,
    )

    class NoTp(PrimusDiffusionModel):
        capabilities = Capabilities()

    with pytest.raises(registry.RegistryError, match="tp"):
        registry.validate_requests(NoTp, {"tp": 2})
    registry.validate_requests(NoTp, {"tp": 1})


def test_flux_declares_tp():
    from primus.backends.diffusion.diffusers.models.flux.model import (
        PrimusFluxTransformer,
    )

    registry.validate_requests(PrimusFluxTransformer, {"tp": 2})


def test_wan_and_qwen_declare_tp():
    registry.validate_requests(tm.TinyWan, {"tp": 2})
    registry.validate_requests(tm.TinyQwenImage, {"tp": 2})


def test_the_qwen_plan_names_the_attention_and_both_ffns_of_every_block():
    model = tm.TinyQwenImage(**tm.QWEN_CONFIG)
    plan = model.tp_plan()
    expected = {
        f"transformer_blocks.{i}.{s}.{leaf}"
        for i in range(tm.QWEN_CONFIG["num_layers"])
        for s in ("img_mlp", "txt_mlp")
        for leaf in ("net.0.proj", "net.2")
    } | {
        f"transformer_blocks.{i}.attn.{leaf}"
        for i in range(tm.QWEN_CONFIG["num_layers"])
        for leaf in (
            "to_q",
            "to_k",
            "to_v",
            "add_q_proj",
            "add_k_proj",
            "add_v_proj",
            "to_out.0",
            "to_add_out",
        )
    }
    assert set(plan) == expected
    assert tp.check_plan(model, 2)
    with pytest.raises(ValueError, match="not divisible"):
        tp.check_plan(model, 5)


# ------------------------------------------------------------------ the plan is strict
def _wan():
    return tm.TinyWan(**dict(tm.WAN_CONFIG, num_attention_heads=4))  # 4 heads: legal for tp 2 and 4


def test_the_wan_plan_names_attention_and_the_ffn_of_every_block_only():
    model = _wan()
    names = set(model.tp_plan())
    expected = {
        f"blocks.{i}.ffn.net.{leaf}" for i in range(tm.WAN_CONFIG["num_layers"]) for leaf in ("0.proj", "2")
    } | {
        f"blocks.{i}.{a}.{leaf}"
        for i in range(tm.WAN_CONFIG["num_layers"])
        for a in ("attn1", "attn2")
        for leaf in ("to_q", "to_k", "to_v", "to_out.0")
    }
    assert names == expected  # no embedders or proj_out (they stay replicated)


def test_a_fitting_plan_passes():
    assert tp.check_plan(_wan(), 2)


def test_a_dimension_that_does_not_divide_raises():
    with pytest.raises(ValueError, match="not divisible by tp_size 5"):
        tp.check_plan(_wan(), 5)


@pytest.mark.parametrize(
    "entry,dim", [("blocks.0.ffn.net.0.proj", "out_features"), ("blocks.0.ffn.net.2", "in_features")]
)
def test_each_sharded_dimension_is_checked_on_its_own(entry, dim):
    """The colwise check reads ``out_features``, the rowwise check ``in_features``: each alone must raise (a plan
    holding only one style does not hide a missing check behind the other)."""
    model = _wan()
    plan = {entry: model.tp_plan()[entry]}
    model.tp_plan = lambda: plan
    with pytest.raises(ValueError, match=f"{entry}: {dim} 48 is not divisible by tp_size 5"):
        tp.check_plan(model, 5)
    assert tp.check_plan(model, 4)


def test_a_missing_module_raises_instead_of_logging():
    model = _wan()
    plan = dict(model.tp_plan())
    plan["blocks.9.ffn.net.2"] = plan["blocks.0.ffn.net.2"]
    model.tp_plan = lambda: plan
    with pytest.raises(ValueError, match="blocks.9.ffn.net.2: no such module"):
        tp.check_plan(model, 2)


def test_a_module_that_is_not_a_linear_raises():
    model = _wan()
    plan = {"blocks.0.ffn": model.tp_plan()["blocks.0.ffn.net.2"]}
    model.tp_plan = lambda: plan
    with pytest.raises(ValueError, match="not a plain nn.Linear"):
        tp.check_plan(model, 2)


def test_a_model_without_a_plan_raises():
    from primus.backends.diffusion.diffusers.interface import PrimusDiffusionModel

    class NoPlan(PrimusDiffusionModel, torch.nn.Module):  # a real model class that does not override tp_plan
        pass

    model = NoPlan()
    assert model.tp_plan() is None
    with pytest.raises(ValueError, match="NoPlan has no tp_plan"):
        tp.check_plan(model, 2)
    model.tp_plan = lambda: {}  # an empty plan is a different message
    with pytest.raises(ValueError, match="is empty"):
        tp.check_plan(model, 2)


def test_a_linear_subclass_is_refused_with_its_class_named():
    from primus.backends.diffusion.diffusers.quantization.turbo import Float8Linear

    model = _wan()
    ffn_down = model.blocks[0].ffn.net[2]
    swapped = Float8Linear(ffn_down.in_features, ffn_down.out_features, bias=ffn_down.bias is not None)
    model.blocks[0].ffn.net[2] = swapped  # what quantization does to a linear
    with pytest.raises(ValueError, match=r"blocks.0.ffn.net.2: is a Float8Linear, not a plain nn.Linear"):
        tp.check_plan(model, 2)
    model.blocks[0].ffn.net[2] = ffn_down
    assert tp.check_plan(model, 2)


def test_the_hook_applies_only_with_tp_and_a_mesh(monkeypatch):
    for dims, expect in [(ParallelDims(1, 2, 1, tp=2), True), (ParallelDims(1, 2, 1), False)]:
        monkeypatch.setattr(tp, "get_parallel_mesh", lambda d=dims: SimpleNamespace(dims=d, mesh="m"))
        assert tp.TpBuildHook().applies(None, None) is expect
    monkeypatch.setattr(tp, "get_parallel_mesh", lambda: None)
    assert tp.TpBuildHook().applies(None, None) is False
    assert tp.TpBuildHook.order == 270


# ------------------------------------------------------------------ perf policy
def test_policy_pins_compile_off_under_tp_with_a_reason():
    options.load({"primus_diffusion_perf": {"policy": "performance"}})
    options.validate()
    assert pp.COMPILE_TP_DEFAULT_ON is False  # flips after the real-size compile checks
    item = pp.resolve(pp.Facts(fsdp=True, tp=2), {}).items[pp.K_COMPILE]
    assert item.value is False and item.source == "pinned" and "COMPILE_TP_DEFAULT_ON" in item.note


def test_policy_compile_default_under_tp_follows_the_constant_and_an_explicit_value_wins(monkeypatch):
    monkeypatch.setattr(pp, "COMPILE_TP_DEFAULT_ON", True)
    options.load({"primus_diffusion_perf": {"policy": "performance"}})
    options.validate()
    item = pp.resolve(pp.Facts(fsdp=True, tp=2), {}).items[pp.K_COMPILE]
    assert item.value is True and item.source == "policy"
    assert (
        pp.resolve(pp.Facts(fsdp=True, tp=2, cp=2), {}).items[pp.K_COMPILE].source == "pinned"
    )  # CP still pins
    monkeypatch.setattr(pp, "COMPILE_TP_DEFAULT_ON", False)
    options.load(
        {"primus_diffusion_perf": {"policy": "performance"}, "primus_diffusion_compile": {"enable": True}}
    )
    options.validate()
    item = pp.resolve(pp.Facts(fsdp=True, tp=2), {}).items[pp.K_COMPILE]
    assert item.value is True and item.source == "explicit"


def test_the_performance_policy_with_tp2_passes_setup_validation():
    """The policy injects the compile default before ``_validate_tp``; the tp pin keeps the default off, so setup validation passes."""
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    _load(primus_diffusion_perf={"policy": "performance"}, primus_diffusion_parallel={"sharding": "zero3"})
    res = pp.resolve(pp.Facts(fsdp=True, tp=2), {})
    pp.apply(res)
    assert options.get("primus_diffusion_compile.enable") in (None, False)
    trainer = DiffusersTrainer.__new__(DiffusersTrainer)
    trainer._validate_tp(SimpleNamespace(sections={"parallelism": {"tp_size": 2}}))  # does not raise


# ------------------------------------------------------------------ providers / outputs are written by one rank
def test_one_rank_per_cp_x_tp_group_is_the_model_parallel_source():
    dims = ParallelDims(1, 2, 2, tp=2)
    srcs = [r for r in range(dims.world_size) if dims.is_mp_src(r)]
    assert srcs == [0, 4]  # one per data-parallel rank
    assert [dims.dp_rank(r) for r in srcs] == [0, 1]
    plain = ParallelDims(1, 2, 2)  # tp = 1: the former rule rank % cp == 0
    assert all(plain.is_mp_src(r) == (r % 2 == 0) for r in range(plain.world_size))


# ------------------------------------------------------------------ the engine norm
@pytest.mark.parametrize("max_norm", [0.5, 1e9])
def test_the_single_mesh_optimizer_step_is_the_stock_clip_bit_for_bit(max_norm):
    """One mesh group: ``optimizer_step`` takes the stock ``clip_grad_norm_`` path. Compared with the stock call run on
    a copy of the gradients (not with the engine's own helper)."""
    from primus.backends.diffusion.diffusers.engine import engine as eng

    torch.manual_seed(0)
    params = [torch.nn.Parameter(torch.randn(7, 5)) for _ in range(4)]
    for p in params:
        p.grad = torch.randn_like(p) * 3
    assert len(eng._mesh_groups(params)) == 1
    copies = [p.grad.detach().clone() for p in params]
    stock_params = [torch.nn.Parameter(p.detach().clone()) for p in params]
    for q, g in zip(stock_params, copies):
        q.grad = g
    stock_norm = torch.nn.utils.clip_grad_norm_(stock_params, max_norm)

    engine = eng.DiffusersEngine.__new__(eng.DiffusersEngine)
    engine.module = (
        torch.nn.Module()
    )  # optimizer_step reads the module (TP-replicated sync; the flat-bucket check)
    engine.optimizer = torch.optim.SGD(params, lr=0.0)
    engine.config = SimpleNamespace(max_grad_norm=max_norm, sync_free=False, skip_nonfinite_grad=True)
    engine.fold_grad_clip, engine.global_step, engine.skipped_steps, engine._skipped = False, 0, 0, False
    norm = engine.optimizer_step()
    assert norm == float(stock_norm)
    assert all(torch.equal(p.grad, q.grad) for p, q in zip(params, stock_params))
    assert float(eng.DiffusersEngine.grad_norm_sq_by_mesh(params)) == pytest.approx(
        float(sum(p.grad.pow(2).sum() for p in params)), rel=1e-6
    )


def test_the_mixed_mesh_norm_is_the_root_of_the_group_sums_of_squares():
    from primus.backends.diffusion.diffusers.engine import engine as eng

    a, b = torch.randn(6), torch.randn(4)
    got = eng._mixed_mesh_norm({"m1": [SimpleNamespace(grad=a)], "m2": [SimpleNamespace(grad=b)]})
    want = torch.sqrt(a.pow(2).sum() + b.pow(2).sum())
    assert torch.allclose(got, want, rtol=1e-6)


def test_grad_norm_sq_by_mesh_is_the_sum_over_groups_and_its_root_is_the_norm():
    from primus.backends.diffusion.diffusers.engine import engine as eng

    a, b = torch.nn.Parameter(torch.randn(6)), torch.nn.Parameter(torch.randn(4))
    a.grad, b.grad = torch.randn(6), torch.randn(4)
    want = a.grad.pow(2).sum() + b.grad.pow(2).sum()
    got = eng.DiffusersEngine.grad_norm_sq_by_mesh([a, b])
    assert got.dtype == torch.float32 and got.dim() == 0 and torch.allclose(got, want, rtol=1e-6)
    groups = {"m1": [a], "m2": [b]}
    assert torch.allclose(eng._mixed_mesh_norm(groups), want.sqrt(), rtol=1e-6)


def test_the_tp_replica_steps_option_is_parsed_strictly():
    from primus.backends.diffusion.diffusers.metrics import config as mc

    _load()
    assert mc.tp_replica_check_steps() == ()
    _load(primus_diffusion_metrics={"tp_replica_check_steps": [200, 1, 100]})
    assert mc.tp_replica_check_steps() == (1, 100, 200)
    _load(primus_diffusion_metrics={"tp_replica_check_steps": 5})
    assert mc.tp_replica_check_steps() == (5,)
    for bad in ([0], [1.5], "100", [True]):
        _load(primus_diffusion_metrics={"tp_replica_check_steps": bad})
        with pytest.raises(ValueError, match="tp_replica_check_steps"):
            mc.tp_replica_check_steps()


def test_the_grad_probe_tool_is_outside_the_product_package_and_parses_its_options_strictly():
    import importlib.util
    import os

    import primus.backends.diffusion.diffusers.metrics as metrics_pkg

    assert not hasattr(metrics_pkg, "grad_probe") and not os.path.exists(
        os.path.join(os.path.dirname(metrics_pkg.__file__), "grad_probe.py")
    )
    path = os.path.join(os.path.dirname(__file__), *[".."] * 6, "tools", "diffusion", "grad_probe.py")
    spec = importlib.util.spec_from_file_location("diffusion_grad_probe_tool_opts", os.path.normpath(path))
    gp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gp)  # declares its options
    _load()
    assert gp.grad_probe_config() is None
    _load(
        primus_diffusion_metrics={
            "grad_probe_params": ["a.weight"],
            "grad_probe_input_modules": "blocks.0.ffn",
        }
    )
    assert gp.grad_probe_config() == (("a.weight",), ("blocks.0.ffn",), 1)
    _load(primus_diffusion_metrics={"grad_probe_params": ["a"], "grad_probe_step": 2})
    assert gp.grad_probe_config() == (("a",), (), 2)
    for bad in (
        {"grad_probe_params": [1]},
        {"grad_probe_params": ["a"], "grad_probe_step": 0},
        {"grad_probe_input_modules": {"a": 1}},
    ):
        _load(primus_diffusion_metrics=bad)
        with pytest.raises(ValueError, match="grad_probe"):
            gp.grad_probe_config()


def test_the_replica_callback_does_nothing_without_a_tp_mesh(monkeypatch):
    from primus.backends.diffusion.diffusers.metrics.tp_replica import (
        TpReplicaCheckCallback,
    )

    monkeypatch.setattr(
        "primus.backends.diffusion.diffusers.distributed.state.get_parallel_mesh", lambda: None
    )
    metrics = {}
    TpReplicaCheckCallback(steps=(1,)).on_step_end(SimpleNamespace(engine=None), 1, metrics)
    assert metrics == {}
