###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The Primus lifecycle wrapper (setup/init/train) end to end on a saved tiny model."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("peft")

from primus.backends.diffusion.diffusers.args import DiffusersArgBuilder  # noqa: E402
from primus.backends.diffusion.diffusers.trainer import data_source  # noqa: E402
from primus.backends.diffusion.diffusers.trainer import (  # noqa: E402
    CallableSource,
    DiffusersTrainer,
    register_data_source,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)


def _args(tmp_path, model="tiny-wan", **extra):
    {"tiny-wan": tm.tiny_wan, "tiny-qwen-image": tm.tiny_qwen_image}[model]().save_pretrained(
        tmp_path / "model"
    )
    params = {
        "model": {
            "name": model,
            "impl": "diffusers",
            "config": {"load_from_pretrained_path": str(tmp_path / "model")},
        },
        "training": {"steps": 3, "output_dir": str(tmp_path / "out"), "save_steps": 3},
        "data": {"source": "tiny"},
        "optimizer": {"lr": 1e-3},
        "primus_diffusion_objective": {"timestep_scheme": "uniform"},
    }
    params.update(extra)
    b = DiffusersArgBuilder()
    b.update(params)
    return b.finalize()


@pytest.fixture
def tiny_source(registered_tiny_models):
    def factory(model, config):
        base = (
            model.get_base_model() if hasattr(model, "get_base_model") else model
        )  # LoRA wraps it in a PeftModel
        make_batch = tm.qwen_batch if isinstance(base, tm.TinyQwenImage) else tm.wan_batch

        def make(i):
            x0, _, cond = make_batch(seed=i % 2)
            return {"latents": x0, "conditioning": cond}

        return CallableSource(make)

    from primus.backends.diffusion.diffusers import components

    components.load_all()  # the real sources register once; the snapshot below must include them
    saved = dict(data_source._SOURCES)
    register_data_source("tiny", factory)
    yield
    data_source._SOURCES.clear()
    data_source._SOURCES.update(saved)


def _trainer(args):
    t = DiffusersTrainer.__new__(DiffusersTrainer)  # skip the Primus runtime constructor
    t.backend_args, t.loop, t.engine = args, None, None
    return t


def test_lifecycle_trains_and_checkpoints(tmp_path, fresh_options, tiny_source):
    t = _trainer(_args(tmp_path))
    t.setup()
    t.init()
    t.train()
    assert t.loop.step == 3 and len(t.loop.history) == 3
    assert (tmp_path / "out" / "step_3" / "COMPLETE").exists()


@pytest.mark.parametrize("lora", [False, True], ids=["full", "lora"])
@pytest.mark.parametrize("model", ["tiny-wan", "tiny-qwen-image"])
def test_trainer_reports_flops_and_mfu_for_the_real_model_classes(
    tmp_path, fresh_options, tiny_source, model, lora
):
    """Two trainer steps on CPU with MFU enabled (a made-up peak, as CPU has none): the real
    PrimusWanTransformer / PrimusQwenImageTransformer flops_per_sample feeds non-zero metrics, and the reported
    TFLOPs are the model's per-sample FLOPs x batch size / step time (not merely non-zero)."""
    extra = {"primus_diffusion_lora": {"rank": 2}} if lora else {}
    args = _args(
        tmp_path,
        model=model,
        training={"steps": 2, "output_dir": str(tmp_path / "out"), "save_steps": 0},
        primus_diffusion_metrics={"throughput": True, "peak_tflops": 1.0},
        **extra,
    )
    t = _trainer(args)
    t.setup()
    t.init()
    t.train()
    assert len(t.loop.history) == 2
    make_batch = tm.qwen_batch if model == "tiny-qwen-image" else tm.wan_batch
    latents, _, cond = make_batch()
    base = t.engine._base_model()
    expected = base.flops_per_sample(latents, cond) * latents.shape[0]  # per step: one micro-batch
    assert expected > 0
    for metrics in t.loop.history:
        assert metrics["samples_per_s"] > 0 and metrics["tflops_per_gpu"] > 0 and metrics["mfu"] > 0
        assert metrics["mfu"] == pytest.approx(metrics["tflops_per_gpu"] / 1.0)
        assert metrics["tflops_per_gpu"] * metrics["step_time_s"] * 1e12 == pytest.approx(expected, rel=1e-6)
    if lora:  # the hook saw the LoRA-wrapped model: frozen base layers are cheaper than full training
        full = tm.tiny_wan() if model == "tiny-wan" else tm.tiny_qwen_image()
        assert expected < full.flops_per_sample(latents, cond) * latents.shape[0]


def test_misspelled_option_fails_in_setup(tmp_path, fresh_options, tiny_source):
    t = _trainer(_args(tmp_path, primus_diffusion_objective={"timestep_schmee": "uniform"}))
    with pytest.raises(ValueError, match="timestep_schmee"):
        t.setup()


def test_unsupported_capability_fails_in_setup(tmp_path, fresh_options, tiny_source):
    from primus.backends.diffusion.diffusers import registry

    class NoCp(tm.TinyWan):
        capabilities = registry.Capabilities(lora=True)

    registry.register_model(tm.WanTransformer3DModel, name="nocp")(NoCp)
    args = _args(tmp_path, parallelism={"sp_size": 2})
    args.model["name"] = "nocp"
    t = _trainer(args)
    with pytest.raises(registry.RegistryError, match="cp"):
        t.setup()


def test_indivisible_layout_fails_in_setup(tmp_path, fresh_options, tiny_source):
    args = _args(tmp_path, parallelism={"sp_size": 3})
    t = _trainer(args)
    t.module_world_size = 8
    with pytest.raises(ValueError, match="not divisible"):
        t.setup()


def test_unknown_data_source(tmp_path, fresh_options, tiny_source):
    args = _args(tmp_path)
    args.sections["data"]["source"] = "nope"
    t = _trainer(args)
    t.setup()
    with pytest.raises(ValueError, match="unknown data source"):
        t.init()


@pytest.mark.parametrize("on_error", [False, True])
def test_cleanup_clears_the_parallel_mesh_so_a_second_trainer_does_not_inherit_it(
    tmp_path, fresh_options, tiny_source, on_error
):
    from primus.backends.diffusion.diffusers.distributed.state import get_parallel_mesh

    first = _trainer(_args(tmp_path))
    first.setup()
    assert get_parallel_mesh() is first.pmesh  # set by setup: hooks read it while the model is built
    first.cleanup(on_error=on_error)
    assert get_parallel_mesh() is None
    second = _trainer(_args(tmp_path))  # a new trainer in this process starts without a mesh
    assert get_parallel_mesh() is None and not hasattr(second, "pmesh")


def test_setup_fails_fast_when_the_distributed_package_is_unavailable(
    tmp_path, fresh_options, tiny_source, monkeypatch
):
    import sys

    monkeypatch.setitem(sys.modules, "primus.backends.diffusion.diffusers.distributed.register", None)
    trainer = _trainer(_args(tmp_path))
    with pytest.raises(ImportError, match="distributed"):
        trainer.setup()


def test_assert_sharded_is_a_no_op_for_one_rank_and_refuses_an_unwrapped_multi_rank_model():
    from types import SimpleNamespace

    from primus.backends.diffusion.diffusers.trainer.trainer import assert_sharded

    engine = SimpleNamespace(_is_fsdp=lambda: False)
    assert_sharded(engine, None)
    assert_sharded(engine, SimpleNamespace(mesh=None))
    dims = SimpleNamespace(world_size=2, dp_replicate=1, dp_shard=2, cp=1)
    pmesh = SimpleNamespace(mesh=object(), dims=dims)
    with pytest.raises(RuntimeError, match="FSDPModule"):
        assert_sharded(engine, pmesh)
    assert_sharded(SimpleNamespace(_is_fsdp=lambda: True), pmesh)


def test_setup_refuses_a_model_whose_package_failed_to_import(
    tmp_path, fresh_options, tiny_source, monkeypatch
):
    from primus.backends.diffusion.diffusers import models

    monkeypatch.setattr(models, "load_all", lambda strict=False: [])
    monkeypatch.setitem(models.FAILED, "wan", "No module named 'x'")
    monkeypatch.setattr(tm.TinyWan, "__module__", f"{models.__name__}.wan.model")
    with pytest.raises(ImportError, match="failed to import"):
        _trainer(_args(tmp_path)).setup()


# ------------------------------------------------------------------ objective from YAML, dead sections
@pytest.fixture
def tiny_pairs_source(tiny_source):
    """``tiny_pairs``: a preference-pair source (chosen = seed i % 2, rejected = the other one)."""

    def factory(model, config):
        def make(i):
            x_w, _, cond = tm.wan_batch(seed=i % 2)
            x_l, _, _ = tm.wan_batch(seed=(i + 1) % 2)
            return {"latents": x_w, "rejected_latents": x_l, "conditioning": cond}

        return CallableSource(make)

    register_data_source("tiny_pairs", factory, provides_pairs=True)
    yield
    data_source._PAIR_SOURCES.discard("tiny_pairs")


def _dpo_args(tmp_path, **extra):
    params = {
        "stage": "posttrain",
        "training": {"steps": 2, "output_dir": str(tmp_path / "out"), "save_steps": 0},
        "data": {"source": "tiny_pairs"},
        "primus_diffusion_objective": {"name": "dpo", "timestep_scheme": "uniform"},
        "primus_diffusion_lora": {"rank": 2},
        "primus_diffusion_dpo": {"beta": 500.0},
    }
    params.update(extra)
    return _args(tmp_path, **params)


def test_dpo_trains_two_steps_from_a_yaml_shaped_config_with_the_adapter_off_reference(
    tmp_path, fresh_options, tiny_pairs_source
):
    from primus.backends.diffusion.diffusers.objectives.dpo import DPOObjective

    t = _trainer(_dpo_args(tmp_path))
    t.setup()
    t.init()
    assert isinstance(t.loop.objective, DPOObjective) and t.loop.objective.beta == 500.0
    assert t.loop.objective.reference_context is not None  # adapter off, no second model
    t.train()
    assert len(t.loop.history) == 2
    for m in t.loop.history:  # the DPO metrics reached the log, so the DPO loss really ran
        assert {"implicit_acc", "reward_margin", "model_diff", "ref_diff"} <= set(m)
        assert m["loss"] > 0 and m["grad_norm"] > 0
    # at step 0 the LoRA B matrices are zero: policy == reference, loss = log 2
    import math

    assert t.loop.history[0]["loss"] == pytest.approx(math.log(2), rel=1e-4)


def test_default_objective_is_flow_matching(tmp_path, fresh_options, tiny_source):
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )

    t = _trainer(_args(tmp_path, stage="sft"))
    t.setup()
    t.init()
    assert isinstance(t.loop.objective, FlowMatchingObjective)


@pytest.mark.parametrize(
    "extra, match",
    [
        (
            {"stage": "posttrain", "primus_diffusion_objective": {"timestep_scheme": "uniform"}},
            "posttrain needs an explicit primus_diffusion_objective.name",
        ),
        ({"primus_diffusion_objective": {"name": "dpo"}, "stage": "sft"}, "needs stage: posttrain"),
        ({"primus_diffusion_objective": {"name": "dpo"}}, "needs stage: posttrain"),
        ({"primus_diffusion_objective": {"name": "dpoo"}}, "is unknown; choose from"),
        (
            {"primus_diffusion_dpo": {"beta": 1.0}},
            "primus_diffusion_dpo is set but the objective is 'flow_matching'",
        ),
    ],
)
def test_objective_selection_errors(tmp_path, fresh_options, tiny_source, extra, match):
    t = _trainer(_args(tmp_path, **extra))
    with pytest.raises(ValueError, match=match):
        t.setup()


def _wan16(tmp_path):
    """The saved tiny Wan with the 16 input channels of Wan 2.1 (the native profiles check this)."""
    cfg = {**tm.WAN_CONFIG, "in_channels": 16, "out_channels": 16}
    tm.TinyWan(**cfg).save_pretrained(tmp_path / "model")


@pytest.fixture
def tiny16_source(registered_tiny_models):
    from primus.backends.diffusion.diffusers import components

    components.load_all()
    saved = dict(data_source._SOURCES)

    def factory(model, config):
        def make(i):
            _, _, cond = tm.wan_batch(seed=i % 2)
            g = torch.Generator().manual_seed(i % 2)
            return {"latents": torch.randn(2, 16, 2, 4, 4, generator=g), "conditioning": cond}

        return CallableSource(make)

    register_data_source("tiny", factory)
    yield
    data_source._SOURCES.clear()
    data_source._SOURCES.update(saved)


@pytest.mark.parametrize(
    "extra, match",
    [
        (
            {"primus_diffusion_objective": {"profile": "wan_reference", "weighting": "none"}},
            "fixes weighting",
        ),
        (
            {"primus_diffusion_objective": {"profile": "wan_reference", "timestep_scheme": "uniform"}},
            "fixes timestep_scheme",
        ),
        ({"primus_diffusion_objective": {"profile": "native_t2v"}}, "did you mean 'wan_reference'"),
        ({"primus_diffusion_objective": {"profile": "hf_default"}}, "did you mean 'generic'"),
        ({"primus_diffusion_objective": {"profile": "native_amdb"}}, "native_amdb was removed"),
        ({"primus_diffusion_objective": {"profile": "nope"}}, "is unknown; choose from"),
        ({"primus_diffusion_objective": {"weighting": "bsmntw"}}, "use profile: wan_reference"),
        (
            {"primus_diffusion_objective": {"profile": "wan_reference", "name": "dpo"}},
            "applies to flow matching only",
        ),
        # an old name next to dpo gets the rename hint, not the dpo message
        (
            {"primus_diffusion_objective": {"profile": "hf_default", "name": "dpo"}},
            "did you mean 'generic'",
        ),
    ],
)
def test_objective_profile_errors(tmp_path, fresh_options, tiny_source, extra, match):
    t = _trainer(_args(tmp_path, **extra))
    with pytest.raises(ValueError, match=match):
        t.setup()


def test_blank_options_count_as_unset(tmp_path, fresh_options, tiny_source):
    t = _trainer(
        _args(
            tmp_path,
            primus_diffusion_objective={"profile": "wan_reference", "timestep_scheme": " ", "weighting": ""},
        )
    )
    t.setup()
    assert t.profile.name == "wan_reference"
    t = _trainer(
        _args(tmp_path, primus_diffusion_objective={"timestep_scheme": " uniform ", "weighting": " none "})
    )
    t.setup()  # whitespace is stripped as before profiles existed
    assert t.profile.sampler.scheme == "uniform"


def test_native_profile_needs_a_wan_model(tmp_path, fresh_options, tiny_source):
    t = _trainer(
        _args(tmp_path, model="tiny-qwen-image", primus_diffusion_objective={"profile": "wan_reference"})
    )
    with pytest.raises(ValueError, match="needs a Wan 2.1 T2V model"):
        t.setup()


def test_native_profile_refuses_a_non_wan21_t2v_config(tmp_path, fresh_options, tiny_source):
    t = _trainer(_args(tmp_path, primus_diffusion_objective={"profile": "wan_reference"}))  # 4 input channels
    t.setup()
    with pytest.raises(ValueError, match="validated for Wan 2.1 T2V only"):
        t.init()


@pytest.mark.parametrize(
    "profile, scale, weighting, per_batch",
    [("wan_reference", 1000.0, "bsmntw", True)],
)
def test_native_profile_trains_and_sets_the_model_timestep_scale(
    tmp_path, fresh_options, tiny16_source, profile, scale, weighting, per_batch
):
    t = _trainer(_args(tmp_path, primus_diffusion_objective={"profile": profile}))
    _wan16(tmp_path)
    t.setup()
    t.init()
    obj = t.loop.objective
    assert obj.weighting == weighting and obj.noise_dtype == "float32"
    assert t.engine.module.timestep_scale == scale and t.engine.module.objective_profile == profile
    if per_batch is not None:
        assert obj.sampler.per_batch is per_batch
    t.train()
    assert all(torch.isfinite(torch.tensor(h["loss"])) for h in t.loop.history)


def test_default_profile_leaves_the_model_timestep_scale(tmp_path, fresh_options, tiny_source):
    t = _trainer(_args(tmp_path))
    t.setup()
    t.init()
    assert t.profile.name == "generic" and t.engine.module.timestep_scale == 1000.0
    assert t.loop.objective.noise_dtype == "latent"


def test_timestep_scale_survives_save_and_reload_and_a_mismatch_fails(tmp_path, fresh_options, tiny16_source):
    import json

    t = _trainer(_args(tmp_path, primus_diffusion_objective={"profile": "wan_reference"}))
    _wan16(tmp_path)
    t.setup()
    t.init()
    out = tmp_path / "saved"
    t.engine.save_pretrained(str(out))
    assert json.loads((out / "primus_wan.json").read_text()) == {
        "timestep_scale": 1000.0,
        "objective_profile": "wan_reference",
    }
    reloaded = tm.TinyWan.load({"load_from_pretrained_path": str(out)}, torch_dtype=torch.float32)
    assert reloaded.timestep_scale == 1000.0 and reloaded.objective_profile == "wan_reference"
    # a checkpoint trained with another timestep scale (sidecar edited here)
    (out / "primus_wan.json").write_text(json.dumps({"timestep_scale": 1.0, "objective_profile": "other"}))
    # a stock checkpoint (no sidecar) keeps the default
    assert tm.TinyWan.load({"load_from_pretrained_path": str(tmp_path / "model")}).timestep_scale == 1000.0
    # resuming it under another profile fails instead of training on the wrong timestep range
    t2 = _trainer(_args(tmp_path / "again", primus_diffusion_objective={"profile": "wan_reference"}))
    t2.backend_args.model["config"]["load_from_pretrained_path"] = str(out)
    t2.setup()
    with pytest.raises(ValueError, match="checkpoint was saved with timestep_scale 1.0"):
        t2.init()


def test_sidecar_profile_change_warns_and_a_removed_profile_is_named(
    tmp_path, fresh_options, tiny_source, capsys
):
    import json

    t = _trainer(_args(tmp_path, primus_diffusion_objective={"profile": "wan_reference"}))
    _wan16(tmp_path)
    t.setup()
    t.init()
    out = tmp_path / "saved"
    t.engine.save_pretrained(str(out))
    sidecar = out / "primus_wan.json"

    def resume(name, profile):
        sidecar.write_text(json.dumps({"timestep_scale": 1000.0, "objective_profile": name}))
        r = _trainer(_args(tmp_path / f"r_{name}", primus_diffusion_objective={"profile": profile}))
        r.backend_args.model["config"]["load_from_pretrained_path"] = str(out)
        r.setup()
        capsys.readouterr()
        r.init()
        return [
            ln for ln in capsys.readouterr().out.splitlines() if "the objective changes on this resume" in ln
        ]

    # a different profile in the sidecar is a warning, not a refusal; an old name maps to its new one
    assert len(resume("generic", "wan_reference")) == 1
    assert len(resume("hf_default", "wan_reference")) == 1
    assert resume("native_t2v", "wan_reference") == []
    assert resume("wan_reference", "wan_reference") == []
    # the removed profile: scale 1.0 is refused and the message does not ask for a profile that does not exist
    sidecar.write_text(json.dumps({"timestep_scale": 1.0, "objective_profile": "native_amdb"}))
    r = _trainer(_args(tmp_path / "r_amdb", primus_diffusion_objective={"profile": "wan_reference"}))
    r.backend_args.model["config"]["load_from_pretrained_path"] = str(out)
    r.setup()
    with pytest.raises(ValueError, match="native_amdb was removed") as e:
        r.init()
    assert "set primus_diffusion_objective.profile" not in str(e.value)


def test_dpo_fails_fast_when_the_data_source_has_no_pairs(tmp_path, fresh_options, tiny_pairs_source):
    t = _trainer(_dpo_args(tmp_path, data={"source": "tiny"}))
    with pytest.raises(ValueError, match="needs preference pairs but data.source 'tiny'.*preference_pairs"):
        t.setup()


def test_dpo_needs_lora_and_the_lora_off_reference(tmp_path, fresh_options, tiny_pairs_source):
    with pytest.raises(ValueError, match="needs LoRA"):
        _trainer(_dpo_args(tmp_path, primus_diffusion_lora={})).setup()
    with pytest.raises(ValueError, match="only primus_diffusion_dpo.reference: lora_off"):
        _trainer(_dpo_args(tmp_path, primus_diffusion_dpo={"reference": "frozen"})).setup()


def test_sampler_section_warns_once_that_nothing_in_the_trainer_reads_it(
    tmp_path, fresh_options, tiny_source, caplog
):
    import logging

    t = _trainer(_args(tmp_path, primus_diffusion_sampler={"kind": "ode"}))
    with caplog.at_level(logging.WARNING):
        t.setup()
    assert sum("primus_diffusion_sampler has no consumer" in r.message for r in caplog.records) == 1


def test_export_section_is_honoured_at_the_end_of_training(tmp_path, fresh_options, tiny_source):
    safetensors = pytest.importorskip("safetensors.torch")
    args = _args(
        tmp_path,
        primus_diffusion_export={"dtype": "bfloat16"},
        training={"steps": 2, "output_dir": str(tmp_path / "out"), "save_steps": 0},
    )
    t = _trainer(args)
    t.setup()
    t.init()
    t.train()
    state = safetensors.load_file(str(tmp_path / "out" / "export" / "diffusion_pytorch_model.safetensors"))
    assert state and all(v.dtype == torch.bfloat16 for v in state.values() if v.is_floating_point())
    assert (tmp_path / "out" / "final").is_dir()  # the diffusers-loadable save is still written


def test_export_section_lora_only_writes_the_adapter(tmp_path, fresh_options, tiny_source):
    safetensors = pytest.importorskip("safetensors.torch")
    args = _args(
        tmp_path,
        primus_diffusion_export={"lora_only": True},
        primus_diffusion_lora={"rank": 2},
        training={"steps": 1, "output_dir": str(tmp_path / "out"), "save_steps": 0},
    )
    t = _trainer(args)
    t.setup()
    t.init()
    t.train()
    state = safetensors.load_file(str(tmp_path / "out" / "export" / "pytorch_lora_weights.safetensors"))
    assert state and all("lora_" in k for k in state)


def test_no_export_directory_without_the_section(tmp_path, fresh_options, tiny_source):
    t = _trainer(_args(tmp_path))
    t.setup()
    t.init()
    t.train()
    assert not (tmp_path / "out" / "export").exists()


def test_export_section_needs_an_output_dir(tmp_path, fresh_options, tiny_source):
    t = _trainer(_args(tmp_path, training={"steps": 1}, primus_diffusion_export={"dtype": "bfloat16"}))
    with pytest.raises(ValueError, match="needs training.output_dir"):
        t.setup()


def test_ring_degree_reaches_the_layout_and_must_divide_sp_size(tmp_path, fresh_options, tiny_source):
    from primus.backends.diffusion.diffusers.distributed.mesh import resolve_dims

    assert resolve_dims(4, cp=4, cp_ring=2).cp_ring == 2
    with pytest.raises(ValueError, match="ring_degree .*must divide parallelism.sp_size"):
        resolve_dims(4, cp=4, cp_ring=3)


# ------------------------------------------------------------------ review fixes
def test_unknown_public_key_fails_in_setup(tmp_path, fresh_options, tiny_source):
    t = _trainer(_args(tmp_path, training={"steps": 1, "max_steps": 3}))
    with pytest.raises(ValueError, match="training.max_steps: unknown"):
        t.setup()


def test_component_declared_data_key_reaches_setup_through_convert_config(
    tmp_path, fresh_options, tiny_source
):
    from primus.backends.diffusion.diffusers import args as hf_args
    from primus.backends.diffusion.diffusion_adapter import DiffusionAdapter

    base = _args(tmp_path)
    params = {
        "model": {"name": "tiny-wan", "impl": "diffusers", "config": base.model["config"]},
        "training": {"steps": 1},
        "data": {"source": "tiny", "tiny_extra": 1},
    }
    t = _trainer(DiffusionAdapter().convert_config(params))
    with pytest.raises(ValueError, match="data.tiny_extra: unknown"):
        t.setup()
    hf_args.declare_public_keys("data", "tiny_extra")  # what a data source module does at import
    try:
        _trainer(DiffusionAdapter().convert_config(params)).setup()
    finally:
        hf_args.PUBLIC_KEYS["data"].discard("tiny_extra")


def test_export_options_are_validated_at_setup(tmp_path, fresh_options, tiny_source):
    out = {"training": {"steps": 1, "output_dir": str(tmp_path / "out")}}
    with pytest.raises(ValueError, match="dtype must be one of"):
        _trainer(_args(tmp_path, primus_diffusion_export={"dtype": "int3"}, **out)).setup()
    with pytest.raises(ValueError, match="lora_only: true needs a LoRA run"):
        _trainer(_args(tmp_path, primus_diffusion_export={"lora_only": True}, **out)).setup()
    with pytest.raises(ValueError, match="untrained base weights"):
        _trainer(
            _args(
                tmp_path,
                primus_diffusion_export={"lora_only": False},
                primus_diffusion_lora={"rank": 2},
                **out,
            )
        ).setup()


def test_empty_export_section_exports_with_the_defaults(tmp_path, fresh_options, tiny_source):
    safetensors = pytest.importorskip("safetensors.torch")
    t = _trainer(
        _args(
            tmp_path,
            primus_diffusion_export={},
            training={"steps": 1, "output_dir": str(tmp_path / "out"), "save_steps": 0},
        )
    )
    t.setup()
    t.init()
    t.train()
    state = safetensors.load_file(str(tmp_path / "out" / "export" / "diffusion_pytorch_model.safetensors"))
    assert state and all(v.dtype == torch.float32 for v in state.values() if v.is_floating_point())


def test_export_write_is_atomic_and_a_failure_leaves_no_final_file(tmp_path, monkeypatch):
    import safetensors.torch as st

    from primus.backends.diffusion.diffusers.export import writer

    class Engine:
        def _base_model(self):
            return object()

        def get_per_tensor_param(self, **kw):
            return iter([("w", torch.ones(3))]), None

    def broken(state, path):
        open(path, "wb").write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(st, "save_file", broken)
    with pytest.raises(OSError, match="disk full"):
        writer.write_export(Engine(), str(tmp_path / "export"))
    assert list((tmp_path / "export").iterdir()) == []  # neither the final name nor the temp file
    monkeypatch.undo()
    path = writer.write_export(Engine(), str(tmp_path / "export"))
    assert path.endswith(writer.FULL_FILE) and st.load_file(path)["w"].tolist() == [1.0, 1.0, 1.0]
    assert [p.name for p in (tmp_path / "export").iterdir()] == [writer.FULL_FILE]


def test_dpo_rejects_weighting(tmp_path, fresh_options, tiny_pairs_source):
    args = _dpo_args(tmp_path, primus_diffusion_objective={"name": "dpo", "weighting": "shift_linear"})
    with pytest.raises(ValueError, match="weighting applies to flow matching only"):
        _trainer(args).setup()


def test_ring_degree_checks_and_rejected_path_without_pairs(tmp_path, fresh_options, tiny_source):
    with pytest.raises(ValueError, match="ring_degree must be >= 1"):
        _trainer(_args(tmp_path, parallelism={"ring_degree": 0})).setup()
    with pytest.raises(ValueError, match="ring_degree must be >= 1.*None"):  # a blank YAML value
        _trainer(_args(tmp_path, parallelism={"ring_degree": None})).setup()
    with pytest.raises(ValueError, match="ring_degree > 1 is not supported with .*fp8"):
        _trainer(
            _args(
                tmp_path,
                parallelism={"sp_size": 2, "ring_degree": 2},
                primus_diffusion_attention={"backend": "fp8"},
            )
        ).setup()
    with pytest.raises(ValueError, match="rejected_path is only read by a preference-pair"):
        _trainer(_args(tmp_path, data={"source": "tiny", "rejected_path": "/x"})).setup()


def test_ring_degree_needs_flash_attention_not_sdpa(tmp_path, fresh_options, tiny_source, monkeypatch):
    """diffusers' native SDPA backend raises on the ``return_lse`` call every ring step makes, so ``ring_degree > 1``
    with ``sdpa`` is refused at setup, before the weights load, whether the key says ``sdpa`` or the default fell back
    to it because Primus-Turbo cannot be used. Ulysses only (``ring_degree: 1``) and an explicit ``flash`` pass.
    """
    from primus.backends.diffusion.diffusers.attention import diffusers_backend as db
    from primus.backends.diffusion.diffusers.attention import turbo

    ring = {"sp_size": 2, "ring_degree": 2}
    with pytest.raises(ValueError, match="ring_degree > 1 needs .*backend: flash.*is sdpa.*return_lse"):
        _trainer(_args(tmp_path, parallelism=ring, primus_diffusion_attention={"backend": "sdpa"})).setup()
    # the key unset on a machine where Primus-Turbo cannot be used: the default falls back to sdpa
    turbo.reset_installed()

    def refuse(fp8=False):
        raise ImportError("no Primus-Turbo")

    monkeypatch.setattr(db, "check_turbo_attention", refuse)
    with pytest.raises(
        ValueError, match="ring_degree > 1 needs .*backend: flash.*Primus-Turbo cannot be used"
    ):
        DiffusersTrainer._validate_run_options(_args(tmp_path, parallelism=ring))
    # Ulysses only: sdpa is fine, and an explicit flash is not refused by this check
    DiffusersTrainer._validate_run_options(_args(tmp_path, parallelism={"sp_size": 2, "ring_degree": 1}))
    DiffusersTrainer._validate_run_options(
        _args(tmp_path, parallelism=ring, primus_diffusion_attention={"backend": "flash"})
    )


def test_sampler_warning_only_on_rank_zero(tmp_path, fresh_options, tiny_source, caplog, monkeypatch):
    import logging

    monkeypatch.setenv("RANK", "1")
    with caplog.at_level(logging.WARNING):
        _trainer(_args(tmp_path, primus_diffusion_sampler={"kind": "ode"})).setup()
    assert not [r for r in caplog.records if "no consumer" in r.message]


def _write_pairs(tmp_path, n=8):
    from tests.unit_tests.backends.diffusion.diffusers.data.helpers import write_dataset

    shapes = [(64, 64, 5)] * n  # latents [1,4,2,8,8], text [1,6,24]
    kw = dict(text_dim=tm.WAN_CONFIG["text_dim"], latent_ch=4)
    return write_dataset(tmp_path / "chosen", shapes, **kw), write_dataset(
        tmp_path / "rejected", shapes, **kw
    )


def _real_pairs_args(tmp_path, steps, **extra):
    chosen, rejected = _write_pairs(tmp_path)
    return _dpo_args(
        tmp_path,
        data={"source": "preference_pairs", "path": chosen, "rejected_path": rejected},
        training={"steps": steps, "output_dir": str(tmp_path / "out"), "save_steps": 2},
        primus_diffusion_data={"prefetch": 0, "shuffle": False},
        **extra,
    )


def test_dpo_trains_from_the_real_preference_pair_source(tmp_path, fresh_options, tiny_source):
    from primus.backends.diffusion.diffusers.data.pairs import PreferencePairSource

    t = _trainer(_real_pairs_args(tmp_path, 2))
    t.setup()
    t.init()
    assert isinstance(t.loop.data, PreferencePairSource)
    t.train()
    assert len(t.loop.history) == 2 and "reward_margin" in t.loop.history[0]
    assert "rejected_latents" in t.loop.last_batch


def test_dpo_trainer_resume_continues_the_uninterrupted_trajectory(tmp_path, fresh_options, tiny_source):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    full = _trainer(_real_pairs_args(tmp_path / "a", 4))
    full.setup(), full.init(), full.train()
    first = _trainer(_real_pairs_args(tmp_path / "b", 2))
    first.setup(), first.init(), first.train()  # saves step_2
    fresh_options.reset_for_tests()
    second = _trainer(_real_pairs_args(tmp_path / "b", 4))
    second.setup(), second.init(), second.train()
    assert second.loop.step == 4
    assert [m["loss"] for m in second.loop.history] == pytest.approx(
        [m["loss"] for m in full.loop.history[2:]], rel=1e-5
    )


def test_setup_refuses_compile_with_context_parallelism(tmp_path, fresh_options, tiny_source):
    args = _args(
        tmp_path,
        parallelism={"sp_size": 2},
        primus_diffusion_compile={"enable": True},
    )
    with pytest.raises(ValueError, match="context parallelism"):
        _trainer(args).setup()


def test_setup_validates_mlperf_options_early(tmp_path, fresh_options, tiny_source):
    """A bad MLPerf section fails at setup (the callback's ``on_setup``), before any model is built."""
    from primus.backends.diffusion.diffusers.mlperf.config import SECTION

    # clear_caches / config_filename are required in MLPerf mode
    args = _args(tmp_path, **{SECTION: {"enable": True}})
    with pytest.raises(ValueError, match="clear_caches is required"):
        _trainer(args).setup()


def test_setup_refuses_mlperf_without_the_flux_mlperf_objective(tmp_path, fresh_options, tiny_source):
    from primus.backends.diffusion.diffusers.mlperf.config import SECTION

    args = _args(tmp_path, **{SECTION: {"enable": True, "clear_caches": False, "config_filename": "c.sh"}})
    with pytest.raises(ValueError, match="needs primus_diffusion_objective.name: flux_mlperf"):
        _trainer(args).setup()


# ------------------------------------------------------------------------------------------ checkpoint.final_save
def test_final_save_false_writes_no_final_checkpoint_weights_or_export(tmp_path, fresh_options, tiny_source):
    """With save_steps 0 and final_save false nothing is written: no step_* directory and no final/."""
    args = _args(
        tmp_path,
        training={"steps": 2, "output_dir": str(tmp_path / "out"), "save_steps": 0},
        checkpoint={"final_save": False, "resume": False},
    )
    t = _trainer(args)
    t.setup()
    t.init()
    t.train()
    assert t.loop.step == 2 and t.loop.final_save is False
    out = tmp_path / "out"
    written = (
        [p.name for p in out.iterdir()] if out.exists() else []
    )  # no checkpoint is written (the directory itself exists: run_summary.json lives there)
    assert not [n for n in written if n.startswith("step_") or n in ("final", "export")]


def test_final_save_false_keeps_periodic_checkpoints(tmp_path, fresh_options, tiny_source):
    args = _args(
        tmp_path,
        training={"steps": 3, "output_dir": str(tmp_path / "out"), "save_steps": 2},
        checkpoint={"final_save": False},
    )
    t = _trainer(args)
    t.setup()
    t.init()
    t.train()
    out = tmp_path / "out"
    assert (out / "step_2" / "COMPLETE").exists()
    assert not (out / "step_3").exists() and not (out / "final").exists()  # step 3 is not a save step


def test_final_save_default_is_unchanged(tmp_path, fresh_options, tiny_source):
    args = _args(tmp_path, training={"steps": 2, "output_dir": str(tmp_path / "out"), "save_steps": 0})
    t = _trainer(args)
    t.setup()
    t.init()
    assert t.loop.final_save is True
    t.train()
    assert (tmp_path / "out" / "step_2" / "COMPLETE").exists() and (tmp_path / "out" / "final").is_dir()


def test_final_save_validation(tmp_path, fresh_options, tiny_source):
    with pytest.raises(ValueError, match="final_save must be true or false"):
        _trainer(_args(tmp_path, checkpoint={"final_save": "no"})).setup()
    with pytest.raises(ValueError, match="final_save: false skips .* primus_diffusion_export"):
        _trainer(_args(tmp_path, checkpoint={"final_save": False}, primus_diffusion_export={})).setup()
    with pytest.raises(ValueError, match="checkpoint.final_sav"):  # a typo is still refused
        _trainer(_args(tmp_path, checkpoint={"final_sav": False})).setup()


# ------------------------------------------------------------------------------------------ run_summary.json
def test_one_gpu_tiny_run_writes_a_run_summary_with_step_times_and_data_wait(
    tmp_path, fresh_options, tiny_source
):
    """The 1-GPU-tiny path on CPU: real trainer, real metrics callbacks, host-event timing."""
    import json

    args = _args(
        tmp_path,
        training={"steps": 3, "output_dir": str(tmp_path / "out"), "save_steps": 0},
        checkpoint={"final_save": False},
        primus_diffusion_metrics={"memory": True, "memory_interval": 2},
    )
    t = _trainer(args)
    t.setup()
    t.init()
    t.train()
    data = json.loads((tmp_path / "out" / "run_summary.json").read_text())
    assert data["schema_version"] == 1 and data["steps_completed"] == 3 and data["final_save"] is False
    assert [s["step"] for s in data["steps"]] == [1, 2, 3]
    assert all(
        s["step_time_ms"] > 0 and s["data_wait_ms"] >= 0 and s["loss"] == s["loss"] for s in data["steps"]
    )
    assert data["world_size"] == 1 and len(data["config_hash"]) == 64
    assert data["run_config"]["training"]["steps"] == 3
    assert data["options"]["primus_diffusion_metrics"]["memory"] is True
    assert data["tokens_per_sample"] and data["samples_per_step"] >= 1
    assert data["flops_per_sample"] and data["flops_per_sample"] > 0  # the tiny Wan has the hook
    assert data["step_time_ms"]["count"] == 2
    # the history carries the new per-step metrics too
    assert all("step_time_ms" in m and "data_wait_ms" in m for m in t.loop.history)


def test_attention_call_counts_are_a_step_metric_that_is_off_by_default(tmp_path, fresh_options, tiny_source):
    """The registered metrics callback in a real tiny run: with ``attention_calls`` the step metrics carry the five count keys
    (the tiny model runs the sdpa backend, so every count is 0); without it none of them appears and counting stays off.
    """
    from primus.backends.diffusion.diffusers.attention import diffusers_backend as db

    keys = {
        "attn_calls_usp_fwd_min",
        "attn_calls_usp_fwd_max",
        "attn_calls_usp_bwd_min",
        "attn_calls_usp_bwd_max",
        "attn_calls_fallback_max",
    }

    def run(name, **extra):
        out = {"steps": 3, "output_dir": str(tmp_path / name), "save_steps": 0}
        t = _trainer(_args(tmp_path, training=out, checkpoint={"final_save": False}, **extra))
        t.setup()
        t.init()
        t.train()
        return t.loop.history

    history = run("off")
    assert history and not any(keys & set(m) for m in history) and db._counting is False
    fresh_options.reset_for_tests()
    history = run("on", primus_diffusion_metrics={"attention_calls": True})
    assert len(history) == 3 and all(keys <= set(m) and all(m[k] == 0.0 for k in keys) for m in history)
    assert db._counting is False  # train end turned it off again


def test_the_loop_measures_the_time_blocked_in_the_data_iterator(tmp_path, fresh_options, tiny_source):
    import time

    from tests.unit_tests.backends.diffusion.diffusers.resilience.helpers import (
        build_loop,
        make_batch,
    )

    def slow(i):
        time.sleep(0.03)
        return make_batch(i)

    loop = build_loop(2, make=slow)
    loop.run(resume=False)
    assert loop.last_data_wait_s >= 0.025


def _real_runtime_args(tmp_path, **extra):
    """The args as ``train_runtime._initialize_trainer`` hands them to the trainer: the adapter's ``convert_config``
    on the module params, then the runtime's own ``merge_namespace(backend_args, module_config.params)``."""
    from primus.backends.diffusion.diffusion_adapter import DiffusionAdapter
    from primus.core.utils.yaml_utils import dict_to_nested_namespace, merge_namespace

    tm.tiny_wan().save_pretrained(tmp_path / "model")
    params = {
        "model": {
            "name": "tiny-wan",
            "impl": "diffusers",
            "config": {"load_from_pretrained_path": str(tmp_path / "model")},
        },
        "training": {"steps": 3, "output_dir": str(tmp_path / "out"), "save_steps": 3},
        "data": {"source": "tiny"},
        "optimizer": {"lr": 1e-3},
        "parallelism": {"sp_size": 1},
        "primus_diffusion_objective": {"timestep_scheme": "uniform"},
        **extra,
    }
    module_params = dict_to_nested_namespace(params)  # module_config.params is a nested SimpleNamespace
    backend_args = DiffusionAdapter().convert_config(module_params)
    merge_namespace(backend_args, module_params, allow_override=False, excepts=[])
    return backend_args


def test_merge_namespace_really_turns_the_args_mappings_into_namespaces(tmp_path, fresh_options):
    """Guards the premise of the regression below: the core runtime hands the trainer namespaces, not dicts."""
    from types import SimpleNamespace

    args = _real_runtime_args(tmp_path)
    assert isinstance(args.sections, SimpleNamespace) and isinstance(args.model, SimpleNamespace)


def test_trainer_built_through_the_runtime_merge_validates_and_trains(
    tmp_path, fresh_options, tiny_source, monkeypatch
):
    """``train_runtime`` merges the module params into the converted args (every nested mapping becomes a
    SimpleNamespace) and then constructs the trainer; setup indexes ``args.sections["data"]``. The other tests
    skip the constructor and pass dicts, which hid this."""
    from primus.core.trainer.base_trainer import BaseTrainer

    def base_init(
        self, backend_args=None, *a, **kw
    ):  # the runtime half of the constructor needs a PrimusConfig
        self.backend_args = backend_args

    monkeypatch.setattr(BaseTrainer, "__init__", base_init)
    args = _real_runtime_args(tmp_path)
    shell = args
    t = DiffusersTrainer(backend_args=args)
    assert t.backend_args is shell  # the runtime and the patch phases hold the same object
    for name in ("sections", "model", "primus_diffusion", "primus"):
        assert isinstance(getattr(t.backend_args, name), dict), name
    t.setup()  # validate_public_keys, the perf policy, run option checks
    t.init()
    t.train()
    t.cleanup()
    assert (tmp_path / "out").exists()


def test_load_gets_the_run_device_only_when_the_class_takes_one(tmp_path, fresh_options, tiny_source):
    """The trainer hands its device to ``load`` of a class that declares ``device`` (Flux) and leaves the other
    classes' ``load`` signatures alone (the tiny Wan has no ``device`` parameter)."""
    from primus.backends.diffusion.diffusers import registry
    from primus.backends.diffusion.diffusers.trainer.trainer import _load_kwargs

    seen = []

    class RecordsDevice(tm.TinyWan):
        @classmethod
        def load(cls, config, torch_dtype=None, device=None):
            seen.append(device)
            return super().load(config, torch_dtype=torch_dtype)

    assert _load_kwargs(RecordsDevice, "cpu") == {"device": "cpu"} and _load_kwargs(tm.TinyWan, "cpu") == {}
    registry.register_model(tm.WanTransformer3DModel, name="records-device")(RecordsDevice)
    args = _args(tmp_path)
    args.model["name"] = "records-device"
    t = _trainer(args)
    t.setup()
    t.init()
    # the device the trainer chose in setup(): the CPU in a container without a GPU, the current GPU where one is visible
    assert seen == ["cpu" if t.device_type == "cpu" else f"cuda:{torch.cuda.current_device()}"]


def test_a_gloo_run_on_a_gpu_node_builds_the_flux_init_on_the_cpu(tmp_path, monkeypatch):
    """A gloo group means CPU compute even when a GPU is visible: the random init of Flux follows it instead of
    drawing on cuda:0 (the old default for a caller that passed no device)."""
    import torch.distributed as dist

    from primus.backends.diffusion.diffusers.models.flux.model import (
        PrimusFluxTransformer,
    )
    from primus.backends.diffusion.diffusers.trainer.trainer import _load_kwargs

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'rendezvous'}", rank=0, world_size=1)
    try:
        device = DiffusersTrainer._select_device_type()
        assert device == "cpu"
        model = PrimusFluxTransformer.load(
            {"arch": tm.FLUX_CONFIG, "seed": 0},
            torch_dtype=torch.float32,
            **_load_kwargs(PrimusFluxTransformer, device),
        )
    finally:
        dist.destroy_process_group()
    assert {p.device.type for p in model.parameters()} == {"cpu"}


def test_the_fp8_readers_follow_the_installed_backend_with_the_key_unset(
    tmp_path, fresh_options, tiny_source, monkeypatch, flash_attn_present
):
    """Key unset: the ring-attention refusal and the perf policy's ``quantized`` fact read the accessor, so a shipped
    default of fp8 counts when Primus-Turbo can serve it and not when it cannot (the run then uses SDPA)."""
    from primus.backends.diffusion.diffusers.attention import diffusers_backend as db
    from primus.backends.diffusion.diffusers.attention import turbo
    from primus.backends.diffusion.diffusers.perf import policy as perf_policy

    def refuse(fp8=False):
        raise ImportError("no Primus-Turbo")

    turbo.reset_installed()
    monkeypatch.setattr(turbo, "DEFAULT_BACKEND", "fp8")
    facts = []
    real_resolve = perf_policy.resolve
    monkeypatch.setattr(
        perf_policy, "resolve", lambda f, sections=None: facts.append(f) or real_resolve(f, sections)
    )
    args = _args(tmp_path)
    monkeypatch.setattr(db, "check_turbo_attention", refuse)
    _trainer(args)._resolve_perf_policy(args)
    assert facts[-1].quantized is False
    monkeypatch.setattr(db, "check_turbo_attention", lambda fp8=False: None)  # a fake Turbo imports
    _trainer(args)._resolve_perf_policy(args)
    assert facts[-1].quantized is True
    ring = _args(tmp_path, parallelism={"sp_size": 2, "ring_degree": 2})
    monkeypatch.setattr(db, "check_turbo_attention", refuse)
    with pytest.raises(ValueError, match="ring_degree > 1 needs .*backend: flash"):  # the run would use SDPA
        DiffusersTrainer._validate_run_options(ring)
    monkeypatch.setattr(db, "check_turbo_attention", lambda fp8=False: None)
    with pytest.raises(ValueError, match="ring_degree > 1 is not supported with .*fp8"):
        DiffusersTrainer._validate_run_options(ring)
