###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_precision.autocast_dtype``: bf16 (default) | fp32 (autocast off), read by the trainer."""

import math

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("peft")

from primus.backends.diffusion.diffusers import components  # noqa: E402
from primus.backends.diffusion.diffusers.perf import policy as perf_policy  # noqa: E402
from primus.backends.diffusion.diffusers.quantization.precision import (  # noqa: E402
    BF16_AUTOCAST_ONLY,
    Precision,
)
from tests.unit_tests.backends.diffusion.diffusers.trainer.test_trainer import (  # noqa: E402,F401
    _args,
    _trainer,
    tiny_source,
)

SECTION = "primus_diffusion_precision"
#: fp32 refuses a non-sdpa attention backend, and the unset default is read from the attention module (flash in a
#: tree that sets one): the tests that are not about the attention backend name sdpa, whatever the default is
SDPA = {"primus_diffusion_attention": {"backend": "sdpa"}}


def _train(tmp_path, sections=None, **precision):
    tmp_path.mkdir(parents=True, exist_ok=True)
    extra = {SECTION: precision} if precision else {}
    t = _trainer(_args(tmp_path, **extra, **(sections or {})))
    t.setup()
    t.init()
    return t


# ------------------------------------------------------------------ the default path is today's behaviour
def test_default_is_bf16_autocast_unchanged(tmp_path, fresh_options, tiny_source):
    assert _train(tmp_path).engine.config.autocast_dtype is torch.bfloat16


def test_explicit_bf16_trains_bitwise_the_same_as_the_unset_key(tmp_path, fresh_options, tiny_source):
    default = _train(tmp_path / "default")
    default.train()
    explicit = _train(tmp_path / "explicit", autocast_dtype="bf16")
    assert explicit.engine.config.autocast_dtype is torch.bfloat16
    explicit.train()
    losses = [float(r["loss"]).hex() for r in default.loop.history]
    assert losses and losses == [float(r["loss"]).hex() for r in explicit.loop.history]


def test_unset_key_is_not_injected_and_the_default_record_is_bf16(fresh_options):
    fresh_options.load({})
    assert Precision.from_options().autocast_dtype == "bf16"
    assert fresh_options.get(f"{SECTION}.autocast_dtype") is None
    Precision.from_options().validate_autocast_compat()  # bf16 refuses nothing, whatever else is loaded
    assert Precision.from_options().torch_autocast_dtype() is torch.bfloat16


# ------------------------------------------------------------------ the key
def test_fp32_disables_autocast_and_the_engine_context_is_a_no_op(tmp_path, fresh_options, tiny_source):
    t = _train(tmp_path, SDPA, autocast_dtype="fp32")
    assert t.engine.config.autocast_dtype is None
    with t.engine._autocast():
        assert not torch.is_autocast_enabled("cpu")
    t.train()  # trains end to end in fp32
    assert all(math.isfinite(float(r["loss"])) for r in t.loop.history)


@pytest.mark.parametrize("value", ["FP32", " fp32 "])
def test_the_value_is_matched_case_insensitively(fresh_options, value):
    fresh_options.load({SECTION: {"autocast_dtype": value}})
    assert Precision.from_options().autocast_dtype == "fp32"


@pytest.mark.parametrize("bad", ["fp16", "bfloat16", "fp64"])
def test_invalid_value_is_refused_with_the_key_named(fresh_options, bad):
    fresh_options.load({SECTION: {"autocast_dtype": bad}})
    with pytest.raises(
        ValueError, match=r"primus_diffusion_precision\.autocast_dtype=.*invalid; expected one of bf16, fp32"
    ):
        Precision.from_options()


@pytest.mark.parametrize("linear", ["fp8", "mxfp8", "mxfp4"])
def test_fp32_with_a_low_precision_linear_is_refused(fresh_options, linear):
    fresh_options.load({SECTION: {"autocast_dtype": "fp32", "linear": linear}})
    with pytest.raises(ValueError, match=f"autocast_dtype=fp32 with linear={linear}"):
        Precision.from_options()


def test_the_key_is_declared_so_a_typo_still_fails(fresh_options):
    fresh_options.load({SECTION: {"autocast_dtype": "fp32"}})
    fresh_options.validate()
    fresh_options.load({SECTION: {"autocast_dtyp": "fp32"}})
    with pytest.raises(Exception, match="autocast_dtyp"):
        fresh_options.validate()


# ------------------------------------------------------------------ fp32 and what needs bf16 autocast
@pytest.mark.parametrize(
    "other, match",
    [
        ({"primus_diffusion_attention": {"backend": "fp8"}}, "attention.backend=fp8"),
        ({"primus_diffusion_attention": {"backend": "flash"}}, "attention.backend=flash"),
        ({"primus_diffusion_parallel": {"bf16_all_gather": "blocks"}}, "bf16_all_gather='blocks'"),
        ({"primus_diffusion_parallel": {"bf16_all_gather": True}}, "bf16_all_gather=True"),
    ],
)
def test_fp32_with_bf16_only_paths_is_refused_at_setup(fresh_options, other, match):
    fresh_options.load({SECTION: {"autocast_dtype": "fp32"}, **SDPA, **other})
    with pytest.raises(ValueError, match=match):
        Precision.from_options().validate_autocast_compat()


@pytest.mark.parametrize("path, needs, why", BF16_AUTOCAST_ONLY, ids=[row[0] for row in BF16_AUTOCAST_ONLY])
def test_fp32_refuses_every_listed_option_that_needs_bf16_autocast(fresh_options, path, needs, why):
    section, _, key = path.partition(".")
    fresh_options.load(
        {SECTION: {"autocast_dtype": "fp32"}, **SDPA, section: {key: True if needs is True else needs}}
    )
    with pytest.raises(ValueError, match=f"autocast_dtype=fp32 with {path}.*{why[:20]}"):
        Precision.from_options().validate_autocast_compat()
    fresh_options.load(
        {SECTION: {"autocast_dtype": "bf16"}, section: {key: True if needs is True else needs}}
    )
    Precision.from_options().validate_autocast_compat()  # bf16 autocast is what they need


def test_the_fused_flux_ops_are_in_the_table():
    # the fused Flux Turbo ops raise at the first step without bf16 autocast: the refusal that names autocast_dtype
    # is one table row per op key
    listed = {row[0] for row in BF16_AUTOCAST_ONLY}
    assert {
        "primus_diffusion_flux.fused_gelu",
        "primus_diffusion_flux.fused_adaln",
        "primus_diffusion_flux.fused_adaln_dual",
    } <= listed
    assert "primus_diffusion_flux.fused_qkv" not in listed  # plain linears: any dtype


def test_the_flux_mlperf_objective_is_in_the_table_and_refused_at_setup(fresh_options):
    # the objective builds every model input in bf16, so with autocast off the first step would fail on the dtypes
    assert ("primus_diffusion_objective.name", "flux_mlperf") in {row[:2] for row in BF16_AUTOCAST_ONLY}
    fresh_options.load(
        {SECTION: {"autocast_dtype": "fp32"}, **SDPA, "primus_diffusion_objective": {"name": "flux_mlperf"}}
    )
    with pytest.raises(
        ValueError, match=r"autocast_dtype=fp32 with primus_diffusion_objective\.name=flux_mlperf"
    ):
        Precision.from_options().validate_autocast_compat()
    fresh_options.load(
        {SECTION: {"autocast_dtype": "fp32"}, **SDPA, "primus_diffusion_objective": {"name": "dpo"}}
    )
    Precision.from_options().validate_autocast_compat()  # another objective is not refused


def test_bf16_parameter_storage_is_in_the_table_and_refused_with_fp32_autocast(fresh_options):
    # ``param_dtype: bfloat16`` stores the parameters in bf16 and runs no autocast: ``autocast_dtype: fp32`` would be
    # ignored silently, so the pair is refused. The key belongs to another component; where it is not declared the row is inert.
    assert ("primus_diffusion_parallel.param_dtype", "bfloat16") in {row[:2] for row in BF16_AUTOCAST_ONLY}
    parallel = "primus_diffusion_parallel"
    fresh_options.load({SECTION: {"autocast_dtype": "fp32"}, **SDPA, parallel: {"param_dtype": "bfloat16"}})
    with pytest.raises(
        ValueError,
        match=r"autocast_dtype=fp32 with primus_diffusion_parallel\.param_dtype=bfloat16.*param_dtype: float32",
    ):
        Precision.from_options().validate_autocast_compat()
    # fp32 compute over fp32 storage, and bf16 storage with bf16 autocast (no autocast runs), are not refused
    for autocast, storage in (("fp32", "float32"), ("bf16", "bfloat16")):
        fresh_options.load(
            {SECTION: {"autocast_dtype": autocast}, **SDPA, parallel: {"param_dtype": storage}}
        )
        Precision.from_options().validate_autocast_compat()


def test_zero1_flat_is_in_the_table_and_refused_with_fp32_autocast(fresh_options):
    # ``sharding: zero1_flat`` trains bf16 views of its flat buckets and runs no autocast (the trainer passes none for
    # ``fp32``, and the engine then casts the inputs to the dtype of most parameters): ``autocast_dtype: fp32`` would compute
    # in bf16 without a word. The key and its value belong to another component; where they are not declared the row is inert.
    assert ("primus_diffusion_parallel.sharding", "zero1_flat") in {row[:2] for row in BF16_AUTOCAST_ONLY}
    parallel = "primus_diffusion_parallel"
    fresh_options.load({SECTION: {"autocast_dtype": "fp32"}, **SDPA, parallel: {"sharding": "zero1_flat"}})
    with pytest.raises(
        ValueError,
        match=r"autocast_dtype=fp32 with primus_diffusion_parallel\.sharding=zero1_flat.*another sharding, such as zero1",
    ):
        Precision.from_options().validate_autocast_compat()
    # fp32 compute over the sharding that keeps fp32 weights, and zero1_flat with bf16 autocast, are not refused
    for autocast, sharding in (("fp32", "zero1"), ("fp32", "ddp"), ("bf16", "zero1_flat")):
        fresh_options.load({SECTION: {"autocast_dtype": autocast}, **SDPA, parallel: {"sharding": sharding}})
        Precision.from_options().validate_autocast_compat()


def test_a_listed_option_that_is_off_does_not_refuse(fresh_options):
    fresh_options.load(
        {
            SECTION: {"autocast_dtype": "fp32"},
            **SDPA,
            "primus_diffusion_flux": {"fused_gelu": False},
            "primus_diffusion_moe": {"expert_backend": "loop"},
            "primus_diffusion_wan": {"ffn_down_fused": "false"},
        }
    )
    Precision.from_options().validate_autocast_compat()


def test_fp32_compat_accepts_sdpa_and_explicit_off_and_bf16_ignores_the_rest(fresh_options):
    fresh_options.load(
        {
            SECTION: {"autocast_dtype": "fp32"},
            "primus_diffusion_attention": {"backend": "sdpa"},
            "primus_diffusion_parallel": {"bf16_all_gather": False},
        }
    )
    Precision.from_options().validate_autocast_compat()
    fresh_options.load(
        {SECTION: {"autocast_dtype": "bf16"}, "primus_diffusion_attention": {"backend": "fp8"}}
    )
    Precision.from_options().validate_autocast_compat()


def test_the_attention_default_is_read_from_the_installed_backend(fresh_options, monkeypatch):
    # key unset: the shipped default counts when Primus-Turbo can serve it, and an sdpa run refuses nothing
    from diffusers.models import attention_dispatch as ad

    from primus.backends.diffusion.diffusers.attention import diffusers_backend as db
    from primus.backends.diffusion.diffusers.attention import turbo as attention_turbo

    def refuse(fp8=False):
        raise ImportError("no Primus-Turbo")

    # a flash default asks for diffusers' flash_attn flag, which is False on an image without flash_attn
    monkeypatch.setattr(ad, "_CAN_USE_FLASH_ATTN", True, raising=False)
    attention_turbo.reset_installed()
    fresh_options.load({SECTION: {"autocast_dtype": "fp32"}})
    monkeypatch.setattr(attention_turbo, "DEFAULT_BACKEND", "sdpa")
    Precision.from_options().validate_autocast_compat()  # an sdpa default refuses nothing
    monkeypatch.setattr(attention_turbo, "DEFAULT_BACKEND", "flash")
    monkeypatch.setattr(db, "check_turbo_attention", refuse)
    Precision.from_options().validate_autocast_compat()  # a flash default that Turbo cannot serve runs SDPA
    monkeypatch.setattr(db, "check_turbo_attention", lambda fp8=False: None)  # a fake Turbo imports
    with pytest.raises(ValueError, match="attention.backend=flash"):
        Precision.from_options().validate_autocast_compat()  # a flash default refuses an unset backend
    fresh_options.load(
        {SECTION: {"autocast_dtype": "fp32"}, "primus_diffusion_attention": {"backend": "sdpa"}}
    )
    Precision.from_options().validate_autocast_compat()  # an explicit sdpa is fine


@pytest.fixture
def servable_flash(monkeypatch):
    """A flash default that a fake Primus-Turbo can serve: what a GPU run with Turbo installed sees."""
    from diffusers.models import attention_dispatch as ad

    from primus.backends.diffusion.diffusers.attention import diffusers_backend as db
    from primus.backends.diffusion.diffusers.attention import turbo as attention_turbo

    monkeypatch.setattr(ad, "_CAN_USE_FLASH_ATTN", True, raising=False)
    attention_turbo.reset_installed()
    monkeypatch.setattr(attention_turbo, "DEFAULT_BACKEND", "flash")
    monkeypatch.setattr(db, "check_turbo_attention", lambda fp8=False: None)


def test_fp32_is_not_refused_for_a_backend_a_model_without_attention_dispatch_never_runs(
    fresh_options, servable_flash
):
    # Mochi sets attention_dispatch = False: with the key unset it runs SDPA whatever the default is
    from primus.backends.diffusion.diffusers.models.mochi.model import (
        PrimusMochiTransformer,
    )

    class Dispatching:  # the diffusers attention dispatch is used (the interface default)
        attention_dispatch = True

    fresh_options.load({SECTION: {"autocast_dtype": "fp32"}})
    Precision.from_options().validate_autocast_compat(PrimusMochiTransformer)  # the class
    Precision.from_options().validate_autocast_compat(PrimusMochiTransformer.__new__(PrimusMochiTransformer))
    with pytest.raises(ValueError, match="attention.backend=flash"):
        Precision.from_options().validate_autocast_compat(Dispatching)  # a dispatching model still runs flash
    with pytest.raises(ValueError, match="attention.backend=flash"):
        Precision.from_options().validate_autocast_compat()  # no model: the default of a dispatching one
    for backend in ("fp8", "flash"):  # an explicit backend stands, for any model
        fresh_options.load(
            {SECTION: {"autocast_dtype": "fp32"}, "primus_diffusion_attention": {"backend": backend}}
        )
        with pytest.raises(ValueError, match=f"attention.backend={backend}"):
            Precision.from_options().validate_autocast_compat(Dispatching)
    fresh_options.load({SECTION: {"autocast_dtype": "fp32"}, **SDPA})
    Precision.from_options().validate_autocast_compat(Dispatching)  # an explicit sdpa is fine for every model


def test_setup_asks_for_the_attention_backend_of_the_registered_model(
    tmp_path, fresh_options, tiny_source, servable_flash, monkeypatch
):
    from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm

    # a model that does not dispatch (Mochi's flag) under fp32, key unset: setup passes; one that does is refused
    monkeypatch.setattr(tm.TinyWan, "attention_dispatch", False, raising=False)
    trainer = _trainer(_args(tmp_path / "a", **{SECTION: {"autocast_dtype": "fp32"}}))
    trainer.setup()
    assert trainer.registration.primus_cls is tm.TinyWan
    monkeypatch.setattr(tm.TinyWan, "attention_dispatch", True, raising=False)
    with pytest.raises(
        ValueError, match=r"autocast_dtype=fp32 with primus_diffusion_attention\.backend=flash"
    ):
        _trainer(_args(tmp_path / "b", **{SECTION: {"autocast_dtype": "fp32"}})).setup()


def test_setup_refuses_fp32_with_a_custom_attention_backend_before_the_model_loads(
    tmp_path, fresh_options, tiny_source
):
    args = _args(
        tmp_path,
        **{SECTION: {"autocast_dtype": "fp32"}, "primus_diffusion_attention": {"backend": "fp8"}},
    )
    with pytest.raises(ValueError, match=r"autocast_dtype=fp32 with primus_diffusion_attention\.backend=fp8"):
        _trainer(args).setup()


def test_setup_refuses_fp32_autocast_with_bf16_parameter_storage_before_the_model_loads(
    tmp_path, fresh_options, tiny_source
):
    args = _args(
        tmp_path,
        **{
            SECTION: {"autocast_dtype": "fp32"},
            **SDPA,
            "primus_diffusion_parallel": {"param_dtype": "bfloat16"},
        },
    )
    with pytest.raises(
        ValueError, match=r"autocast_dtype=fp32 with primus_diffusion_parallel\.param_dtype=bfloat16"
    ):
        _trainer(args).setup()


# ------------------------------------------------------------------ the perf policy and fp32
@pytest.fixture
def declared(fresh_options):
    components.load_all()
    return fresh_options


def _gather(declared, public=None, **sections):
    declared.load(sections)
    declared.validate()
    return perf_policy.resolve(perf_policy.Facts(fsdp=True), public or {}).items[perf_policy.K_BF16]


def test_performance_policy_pins_the_bf16_gather_off_under_fp32(declared):
    item = _gather(
        declared, primus_diffusion_perf={"policy": "performance"}, **{SECTION: {"autocast_dtype": "fp32"}}
    )
    assert (item.value, item.source) == ("off", "pinned")
    assert "autocast_dtype is fp32" in item.note


def test_performance_policy_default_gather_is_unchanged_without_the_key(declared):
    for sections in ({}, {SECTION: {"autocast_dtype": "bf16"}}):
        item = _gather(declared, primus_diffusion_perf={"policy": "performance"}, **sections)
        assert (item.value, item.source) == ("blocks", "policy")


def test_an_explicit_gather_survives_the_policy_and_fp32_then_refuses_it(declared):
    sections = {
        SECTION: {"autocast_dtype": "fp32"},
        **SDPA,
        "primus_diffusion_perf": {"policy": "performance"},
        "primus_diffusion_parallel": {"bf16_all_gather": "blocks"},
    }
    item = _gather(declared, **sections)
    assert (item.value, item.source) == ("blocks", "explicit")
    with pytest.raises(ValueError, match="bf16_all_gather='blocks'"):
        Precision.from_options().validate_autocast_compat()


def test_a_pinned_gather_passes_the_fp32_check_after_the_policy_is_applied(declared):
    declared.load(
        {SECTION: {"autocast_dtype": "fp32"}, **SDPA, "primus_diffusion_perf": {"policy": "performance"}}
    )
    declared.validate()
    perf_policy.apply(perf_policy.resolve(perf_policy.Facts(fsdp=True), {}))
    # a pinned knob injects nothing: the FSDP hook reads the unset option as off
    assert declared.get(perf_policy.K_BF16) is None
    Precision.from_options().validate_autocast_compat()


# ------------------------------------------------------------------ checkpoint record, step log, MLPerf
def test_checkpoint_precision_state_records_autocast_dtype_and_a_change_warns(fresh_options, caplog):
    from primus.backends.diffusion.diffusers.quantization.register import (
        PrecisionStateProvider,
    )

    fresh_options.load({SECTION: {"autocast_dtype": "fp32"}})
    saved = PrecisionStateProvider().state_dict()
    assert saved["autocast_dtype"] == "fp32"
    fresh_options.load({SECTION: {"autocast_dtype": "bf16"}})
    with caplog.at_level("WARNING"):
        PrecisionStateProvider().load_state_dict(saved)
    assert "autocast_dtype" in caplog.text


def test_a_checkpoint_saved_before_the_key_existed_resumes_silently(fresh_options, caplog):
    from primus.backends.diffusion.diffusers.quantization.register import (
        PrecisionStateProvider,
    )

    fresh_options.load({})
    saved = PrecisionStateProvider().state_dict()
    del saved["autocast_dtype"]  # the record of a run saved by an older build
    with caplog.at_level("WARNING"):
        PrecisionStateProvider().load_state_dict(saved)
    assert caplog.text == ""


def test_a_checkpoint_saved_before_the_key_existed_warns_when_resumed_under_fp32(fresh_options, caplog):
    from primus.backends.diffusion.diffusers.quantization.register import (
        PrecisionStateProvider,
    )

    fresh_options.load({})
    saved = PrecisionStateProvider().state_dict()
    del saved["autocast_dtype"]  # an older build could only run bf16 autocast, so a missing key means bf16
    fresh_options.load({SECTION: {"autocast_dtype": "fp32"}})
    with caplog.at_level("WARNING"):
        PrecisionStateProvider().load_state_dict(saved)
    assert "'autocast_dtype': ('bf16', 'fp32')" in caplog.text
    assert "linear" not in caplog.text.split("(saved, now):", 1)[1]  # only the key that changed is reported


def test_step_log_carries_full_precision_loss_and_grad_norm_but_five_digits_elsewhere():
    from primus.backends.diffusion.diffusers.trainer.trainer import _fmt_metric

    x = 0.123456789012
    assert float(_fmt_metric("loss", x)) == pytest.approx(x, abs=1e-9)
    assert float(_fmt_metric("grad_norm", x)) == pytest.approx(x, abs=1e-9)
    assert _fmt_metric("lr", x) == "0.12346"
    assert _fmt_metric("loss", 1.0) == "1" and _fmt_metric("loss", float("nan")) == "nan"
    assert _fmt_metric("loss", float("inf")) == "inf" and _fmt_metric("loss", 1.5e-7) == "1.5e-07"


def test_mlperf_mode_knows_the_key_and_the_setup_refuses_fp32_with_the_mlperf_objective(fresh_options):
    from primus.backends.diffusion.diffusers.mlperf import logging as ml

    for value in ("bf16", "fp32"):
        ml.check_understood(
            {SECTION: {"autocast_dtype": value}}
        )  # a known key: the disclosure is derived as before
    # fp32 itself is refused where it would break the run: the MLPerf objective needs bf16 autocast (setup), and the
    # callback's run check refuses a non-bf16 engine (mlperf/test_run.py)
    fresh_options.load(
        {SECTION: {"autocast_dtype": "fp32"}, **SDPA, "primus_diffusion_objective": {"name": "flux_mlperf"}}
    )
    with pytest.raises(
        ValueError, match="autocast_dtype=fp32 with primus_diffusion_objective.name=flux_mlperf"
    ):
        Precision.from_options().validate_autocast_compat()
