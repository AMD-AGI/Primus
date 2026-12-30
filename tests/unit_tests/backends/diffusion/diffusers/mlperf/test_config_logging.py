###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""MLPerf options, derived disclosure keys, forced sample counts and registration (CPU)."""

import subprocess
import sys

import pytest

pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers import (  # noqa: E402
    components,
    models,
    options,
)
from primus.backends.diffusion.diffusers.mlperf import config as mc  # noqa: E402
from primus.backends.diffusion.diffusers.mlperf import logging as ml  # noqa: E402
from primus.backends.diffusion.diffusers.models.flux import data as fd  # noqa: E402

OK = {"enable": True, "clear_caches": False, "config_filename": "config_x.sh"}


def load(**mlperf):
    options.load({mc.SECTION: mlperf})


def test_defaults_and_values(fresh_options):
    load(**OK, target_eval_loss=0.5, eval_interval_samples=1024, eval_batch_size=16, warmup_train_steps=2,
         warmup_val_steps=2, submission_org="AMD", submission_division="open")  # fmt: skip
    options.validate()
    c = mc.MlperfConfig.from_options()
    assert (c.enable, c.target_eval_loss, c.eval_interval_samples, c.eval_total_samples, c.train_samples) == (
        True, 0.5, 1024, 29_696, 1_099_776,
    )  # fmt: skip
    assert (c.eval_batch_size, c.warmup_train_steps, c.warmup_val_steps, c.submission_org) == (
        16,
        2,
        2,
        "AMD",
    )
    assert (c.clear_caches, c.config_filename, c.submission_division, c.submission_status) == (
        False, "config_x.sh", "open", "onprem",
    )  # fmt: skip


def test_disabled_is_inert_and_refuses_stray_keys(fresh_options):
    options.reset_for_tests()
    assert mc.MlperfConfig.from_options().enable is False
    load(enable=False)
    assert mc.MlperfConfig.from_options().enable is False
    load(enable=False, target_eval_loss=0.1, eval_batch_size=4)
    with pytest.raises(ValueError, match=r"eval_batch_size, target_eval_loss.*enable is not true"):
        mc.MlperfConfig.from_options()


@pytest.mark.parametrize(
    "bad, match",
    [
        ({"target_eval_loss": 0}, "target_eval_loss must be > 0"),
        ({"eval_interval_samples": 0}, "eval_interval_samples must be >= 1"),
        ({"eval_total_samples": 0}, "eval_total_samples must be >= 1"),
        ({"warmup_val_steps": -1}, "warmup_val_steps must be >= 0"),
        ({"eval_batch_size": 0}, "eval_batch_size must be >= 1"),
        ({"warmup_latent_size": 3}, "warmup_latent_size an even number"),
        ({"warmup_text_len": 0}, "warmup_text_len must be >= 1"),
        ({"submission_division": "x"}, "submission_division must be one of"),
        ({"submission_status": "x"}, "submission_status must be one of"),
        ({"clear_caches": None}, "clear_caches is required"),
        ({"config_filename": " "}, "config_filename is required"),
        ({"eval_interval_samples": "many"}, "must be an integer"),
    ],
)
def test_bad_values_fail_with_the_key_name(fresh_options, bad, match):
    load(**{**OK, **bad})
    with pytest.raises(ValueError, match=match):
        mc.MlperfConfig.from_options()


def test_log_exists_defaults_to_refuse_and_takes_append(fresh_options):
    load(**OK)
    assert mc.MlperfConfig.from_options().log_exists == "refuse"
    load(**OK, log_exists="refuse")
    assert mc.MlperfConfig.from_options().log_exists == "refuse"
    load(**OK, log_exists="append")
    options.validate()  # a declared key
    assert mc.MlperfConfig.from_options().log_exists == "append"


@pytest.mark.parametrize("bad", ["overwrite", "Append", "true"])
def test_an_unknown_log_exists_value_is_refused(fresh_options, bad):
    load(**OK, log_exists=bad)
    with pytest.raises(ValueError, match=r"log_exists must be one of \('refuse', 'append'\), got"):
        mc.MlperfConfig.from_options()


def test_log_exists_is_refused_when_mlperf_mode_is_off(fresh_options):
    load(enable=False, log_exists="append")
    with pytest.raises(ValueError, match=r"log_exists.*enable is not true"):
        mc.MlperfConfig.from_options()


def test_a_misspelled_key_is_rejected_by_validate(fresh_options):
    load(**OK, target_eval_los=0.5)
    with pytest.raises(ValueError, match="primus_diffusion_mlperf.target_eval_los"):
        options.validate()


def test_eval_batch_size_is_declared_for_the_data_package(fresh_options):
    load(eval_batch_size=8, enable=True, clear_caches=True, config_filename="c")
    options.validate()  # the key the flux eval source reads is declared here
    assert "eval_batch_size" in options.snapshot_declarations()[mc.SECTION]


def test_objective_options_the_mlperf_objective_ignores_are_refused(fresh_options):
    options.load({mc.SECTION: OK, "primus_diffusion_objective": {"name": "flux_mlperf", "shift": 3.0}})
    with pytest.raises(ValueError, match=r"primus_diffusion_objective\.shift"):
        mc.MlperfConfig.from_options().check_objective_options()
    options.load({mc.SECTION: OK, "primus_diffusion_objective": {"name": "flux_mlperf"}})
    mc.MlperfConfig.from_options().check_objective_options()


# ------------------------------------------------------------------------------------------ disclosure
@pytest.mark.parametrize(
    "linear, attn, bf16_ag, dtype, want",
    [
        ("bf16", "sdpa", False, "float32", ("bfloat16", "bfloat16", "fp32")),
        ("bf16", "flash", True, "float32", ("bfloat16", "bfloat16", "bfloat16")),
        (
            "bf16",
            "flash",
            False,
            "bfloat16",
            ("bfloat16", "bfloat16", "bfloat16"),
        ),  # a bf16 module gathers bf16
        ("bf16", "flash", True, "bfloat16", ("bfloat16", "bfloat16", "bfloat16")),
        ("fp8", "flash", True, "float32", ("fp8", "bfloat16", "bfloat16")),
        ("mxfp8", "fp8", True, "float32", ("fp8", "fp8", "bfloat16")),
        ("mxfp4", "flash", True, "float32", ("mxfp4", "bfloat16", "bfloat16")),
        ("mxfp4", "flash", False, "float32", ("mxfp4", "bfloat16", "fp32")),
        ("mxfp6", "flash", True, "float32", ("mxfp6", "bfloat16", "bfloat16")),
    ],
)
def test_lowest_precisions_are_derived_from_the_run_options(linear, attn, bf16_ag, dtype, want):
    got = ml.derived_precisions(linear, attn, bf16_ag, dtype)
    assert (got["linear"], got["attn"], got["comm"]) == want
    assert set(got.values()) <= ml.ALLOWED_NUMERICAL_PRECISIONS
    with pytest.raises(ValueError, match="unknown"):
        ml.derived_precisions("int3", "flash", True)


def test_an_mxfp4_backward_makes_mxfp4_the_lowest_linear_precision():
    got = ml.derived_precisions("mxfp6", "flash", True, "float32", "mxfp4")
    assert got["linear"] == "mxfp4" and set(got.values()) <= ml.ALLOWED_NUMERICAL_PRECISIONS
    assert {"mxfp6_backward", "mxfp6_backend", "mxfp6_fprop_weight"} <= ml.UNDERSTOOD_KEYS[
        "primus_diffusion_precision"
    ]


@pytest.mark.parametrize(
    "backward, prequant, bf16_ag, reduce_dtype, want",
    [
        ("mxfp4", True, True, "float32", "mxfp4"),  # the MXFP4 gradient packs are on the wire
        (
            "mxfp4",
            False,
            True,
            "float32",
            "bfloat16",
        ),  # the bf16 gather is the lowest without the pre-quantized one
        ("mxfp4", False, False, "float32", "fp32"),
        ("mxfp4", False, False, "bfloat16", "bfloat16"),  # a bf16 reduce-scatter is the lowest
    ],
)
def test_the_comm_precision_counts_the_reduce_dtype_and_the_prequantized_gather(
    backward, prequant, bf16_ag, reduce_dtype, want
):
    got = ml.derived_precisions(
        "mxfp6",
        "flash",
        bf16_ag,
        "float32",
        backward,
        mxfp6_prequant_gather=prequant,
        reduce_dtype=reduce_dtype,
    )
    assert got["comm"] == want and set(got.values()) <= ml.ALLOWED_NUMERICAL_PRECISIONS


def test_the_prequantized_gather_needs_an_mxfp6_linear_and_the_reduce_dtype_must_be_known():
    with pytest.raises(ValueError, match="needs primus_diffusion_precision.linear: mxfp6"):
        ml.derived_precisions("bf16", "flash", True, "float32", mxfp6_prequant_gather=True)
    with pytest.raises(ValueError, match="reduce dtype 'float16' has no known disclosure value"):
        ml.derived_precisions("bf16", "flash", True, "float32", reduce_dtype="float16")


def test_the_keys_of_the_fsdp_recipes_are_accounted_for():
    ml.check_understood(
        {
            "primus_diffusion_parallel": {"sharding": "zero3", "reduce_dtype": "float32"},
            "primus_diffusion_precision": {"linear": "mxfp6", "mxfp6_prequant_gather": True},
        }
    )


def test_the_keys_of_the_zero1_flat_recipe_are_accounted_for():
    ml.check_understood(
        {
            "primus_diffusion_parallel": {
                "sharding": "zero1_flat",
                "reduce_dtype": "bfloat16",
                "param_dtype": "float32",
                "flat_fused_wgrad": True,
                "flat_optimizer": "fused",
                "flat_small_grad_bytes": 1048576,
            },
            "primus_diffusion_precision": {"linear": "mxfp6", "mxfp6_prequant_gather": True},
        }
    )


def test_the_a6w4_prequantized_gather_puts_mxfp4_on_the_wire_by_itself():
    """The A6W4 gather carries the MXFP4 weight packs and the MXFP4 gradient packs: the comm precision is mxfp4 with the gather
    on, whatever the gather and reduce dtypes, and the one-pass copy-out key is one the derivation accounts for.
    """
    for bf16_ag, reduce_dtype in ((True, "float32"), (False, "float32"), (False, "bfloat16")):
        got = ml.derived_precisions(
            "mxfp6",
            "flash",
            bf16_ag,
            "float32",
            "mxfp4",
            "mxfp4",
            mxfp6_prequant_gather=True,
            reduce_dtype=reduce_dtype,
        )
        assert got["comm"] == "mxfp4" and got["linear"] == "mxfp4"
    # without the gather the dtypes decide, as for A6W6
    assert ml.derived_precisions("mxfp6", "flash", True, "float32", "mxfp4", "mxfp4")["comm"] == "bfloat16"
    ml.check_understood(
        {
            "primus_diffusion_precision": {
                "linear": "mxfp6",
                "mxfp6_fprop_weight": "mxfp4",
                "mxfp6_prequant_gather": True,
                "mxfp6_prequant_gather_one_pass_copy_out": False,
            }
        }
    )


def test_the_fp8_forward_switch_keys_are_accounted_for_and_change_no_disclosed_value():
    """From ``fprop_switch_step`` the forward is the tensorwise FP8 one and the gather carries FP8 rows next to the same MXFP4 gradient
    planes: the keys are ones the derivation accounts for, and the derivation has nothing to read from them (a higher forward
    precision, an unchanged MXFP4 backward)."""
    ml.check_understood(
        {
            "primus_diffusion_precision": {
                "linear": "mxfp6",
                "mxfp6_fprop_weight": "mxfp4",
                "mxfp6_prequant_gather": True,
                "fprop_switch_step": 100,
                "fprop_after_switch": "fp8",
                "fprop_switch_scaling": "delayed",
            }
        }
    )
    got = ml.derived_precisions(
        "mxfp6",
        "flash",
        True,
        "float32",
        "mxfp4",
        "mxfp4",
        mxfp6_prequant_gather=True,
        reduce_dtype="bfloat16",
    )
    assert got == {"linear": "mxfp4", "attn": "bfloat16", "comm": "mxfp4"}


def test_each_mxfp4_option_alone_makes_mxfp4_the_lowest_linear_precision():
    """The forward weight format and the backward format each decide it: the disclosure does not lean on one option
    requiring the other."""
    for backward, fprop_weight, want in (
        ("mxfp6", "mxfp6", "mxfp6"),
        ("mxfp4", "mxfp6", "mxfp4"),
        ("mxfp6", "mxfp4", "mxfp4"),
        ("mxfp4", "mxfp4", "mxfp4"),
    ):
        got = ml.derived_precisions("mxfp6", "flash", True, "float32", backward, fprop_weight)
        assert got["linear"] == want, (backward, fprop_weight)
    # only an mxfp6 linear has these options
    assert ml.derived_precisions("bf16", "flash", True, "float32", "mxfp4", "mxfp4")["linear"] == "bfloat16"


def test_an_unknown_parameter_dtype_is_refused_not_guessed():
    with pytest.raises(ValueError, match="no known disclosure value"):
        ml.derived_precisions("bf16", "flash", False, "float16")


@pytest.mark.parametrize(
    "section, key",
    [
        ("primus_diffusion_parallel", "param_all_gather"),
        ("primus_diffusion_precision", "fprop"),
        ("primus_diffusion_attention", "kernel"),
    ],
)
def test_an_option_the_derivation_does_not_know_is_refused(section, key):
    with pytest.raises(
        ValueError, match=f"{section}.{key}: the MLPerf precision disclosure does not account"
    ):
        ml.check_understood({section: {key: "x"}})
    ml.check_understood(
        {"primus_diffusion_parallel": {"bf16_all_gather": True}, "primus_diffusion_data": {"x": 1}}
    )


def test_the_ddp_bucket_cap_is_understood():
    ml.check_understood({"primus_diffusion_parallel": {"ddp_bucket_cap_mb": 50}})  # precision-neutral


def test_disclosure_keys_and_order_match_the_native_launcher_helper():
    d = ml.disclosure(
        precisions={"linear": "mxfp4", "attn": "bfloat16", "comm": "bfloat16"},
        tensor_parallelism=1, pipeline_parallelism=1, context_parallelism=2, expert_parallelism=1,
        micro_batch_size=32, config_filename="c.sh",
    )  # fmt: skip
    assert list(d) == [
        "lowest_numerical_precision_in_linear", "lowest_numerical_precision_in_attn",
        "lowest_numerical_precision_in_comm", "tensor_parallelism", "pipeline_parallelism",
        "context_parallelism", "expert_parallelism", "micro_batch_size", "config_filename",
    ]  # fmt: skip
    assert (
        d["context_parallelism"] == 2
        and d["micro_batch_size"] == 32
        and d["lowest_numerical_precision_in_linear"] == "mxfp4"
    )
    native = pytest.importorskip("primus.backends.diffusion.patches.flux_mlperf_v61_logging")
    ref = native.mlperf_v61_disclosure(
        tensor_parallelism=1, pipeline_parallelism=1, context_parallelism=2, expert_parallelism=1,
        micro_batch_size=32,
        environ={
            "MLLOG_LOWEST_NUMERICAL_PRECISION_IN_LINEAR": "mxfp4",
            "MLLOG_LOWEST_NUMERICAL_PRECISION_IN_ATTN": "bfloat16",
            "MLLOG_LOWEST_NUMERICAL_PRECISION_IN_COMM": "bfloat16",
            "MLLOG_CONFIG_FILENAME": "c.sh",
        },
    )  # fmt: skip
    assert d == ref and list(d) == list(ref)
    assert ml.ALLOWED_NUMERICAL_PRECISIONS == native.ALLOWED_NUMERICAL_PRECISIONS


def test_the_event_keys_are_the_real_mllog_constants():
    mllog = pytest.importorskip("mlperf_logging.mllog")
    c = mllog.constants
    for name, key in (
        ("INIT_START", "init_start"), ("INIT_STOP", "init_stop"), ("RUN_START", "run_start"),
        ("RUN_STOP", "run_stop"), ("BLOCK_START", "block_start"), ("BLOCK_STOP", "block_stop"),
        ("EVAL_START", "eval_start"), ("EVAL_ACCURACY", "eval_accuracy"), ("EVAL_STOP", "eval_stop"),
        ("SAMPLES_COUNT", "samples_count"), ("SUCCESS", "success"), ("ABORTED", "aborted"),
        ("CACHE_CLEAR", "cache_clear"), ("GLOBAL_BATCH_SIZE", "global_batch_size"),
        ("OPT_LR_WARMUP_STEPS", "opt_learning_rate_warmup_steps"), ("OPT_BASE_LR", "opt_base_learning_rate"),
    ):  # fmt: skip
        assert getattr(c, name) == key


# ------------------------------------------------------------------------------------------ data counts forced
def test_mlperf_mode_forces_the_sample_counts_and_contiguous_sharding(fresh_options):
    options.load({"primus_diffusion_data": {"sharding": "contiguous"}})
    assert fd.FluxDataConfig.from_options().mlperf_counts is False  # off: nothing forced
    options.load({mc.SECTION: OK, "primus_diffusion_data": {"sharding": "contiguous"}})
    cfg = fd.FluxDataConfig.from_options()
    assert cfg.mlperf_counts is True and cfg.train_samples is None and cfg.eval_samples is None
    options.load({mc.SECTION: OK, "primus_diffusion_data": {"sharding": "contiguous", "mlperf_counts": True}})
    assert fd.FluxDataConfig.from_options().mlperf_counts is True
    options.load(
        {mc.SECTION: OK, "primus_diffusion_data": {"sharding": "contiguous", "mlperf_counts": False}}
    )
    with pytest.raises(ValueError, match="mlperf_counts: false contradicts"):
        fd.FluxDataConfig.from_options()
    options.load({mc.SECTION: OK})  # default sharding
    with pytest.raises(ValueError, match="needs primus_diffusion_data.sharding: contiguous"):
        fd.FluxDataConfig.from_options()
    options.load(
        {
            mc.SECTION: {**OK, "train_samples": 64, "eval_total_samples": 32},
            "primus_diffusion_data": {"sharding": "contiguous"},
        }
    )
    cfg = fd.FluxDataConfig.from_options()
    assert (cfg.train_samples, cfg.eval_samples) == (64, 32)


# ------------------------------------------------------------------------------------------ registration
def test_callback_guard_and_objective_are_registered_by_component_and_model_discovery():
    models.load_all()
    components.load_all()  # the mlperf package registers the callback and guard; models/flux the objective
    from primus.backends.diffusion.diffusers.mlperf.callback import (
        MLPerfCallback,
        MLPerfStopGuard,
    )
    from primus.backends.diffusion.diffusers.objectives.factory import objective_names
    from primus.backends.diffusion.diffusers.protocols import extension_points as ep

    assert [type(c).__name__ for c in ep.step_callbacks].count("MLPerfCallback") == 1
    assert [type(g).__name__ for g in ep.step_guards].count("MLPerfStopGuard") == 1
    cb = next(c for c in ep.step_callbacks if isinstance(c, MLPerfCallback))
    assert cb.priority == 60 and all(getattr(c, "priority", 100) >= 50 for c in ep.step_callbacks)
    assert isinstance(next(g for g in ep.step_guards if isinstance(g, MLPerfStopGuard))._cb, MLPerfCallback)
    assert "flux_mlperf" in objective_names()
    models.load_all()  # idempotent
    components.load_all()
    assert [type(c).__name__ for c in ep.step_callbacks].count("MLPerfCallback") == 1


def test_trainer_objective_resolution_for_flux_mlperf(fresh_options):
    from primus.backends.diffusion.diffusers.trainer.trainer import (
        resolve_objective_name,
    )

    models.load_all()
    components.load_all()
    options.load({"primus_diffusion_objective": {"name": "flux_mlperf"}})
    # the objective declares the stages it runs in: pretrain (the real label) and posttrain
    assert resolve_objective_name("pretrain", "flux_precomputed") == "flux_mlperf"
    assert resolve_objective_name("posttrain", "flux_precomputed") == "flux_mlperf"
    with pytest.raises(ValueError, match="needs stage: pretrain or posttrain"):
        resolve_objective_name("sft", "flux_precomputed")


def test_mlperf_logging_is_imported_lazily():
    code = (
        "import sys\n"
        "import primus.backends.diffusion.diffusers.mlperf.register\n"
        "import primus.backends.diffusion.diffusers.mlperf.callback, primus.backends.diffusion.diffusers.mlperf.evaluation\n"
        "import primus.backends.diffusion.diffusers.mlperf.logging as m\n"
        "assert not any(k.startswith('mlperf_logging') for k in sys.modules), 'imported eagerly'\n"
        "print('lazy-ok')\n"
    )
    # same sys.path as this process (the runner sets PYTHONPATH), fresh interpreter state
    out = subprocess.run(
        [sys.executable, "-c", "import sys; sys.path[:] = " + repr(sys.path) + "\n" + code],
        capture_output=True, text=True,
    )  # fmt: skip
    assert "lazy-ok" in out.stdout, out.stderr[-2000:]


def test_mlperf_is_a_core_component_with_its_registrations_required():
    assert "mlperf" in components.CORE_PACKAGES
    assert {w for w, _, _ in components.REQUIRES["mlperf"]} == {"step callback", "step guard"}
    models.load_all()
    assert "mlperf" in components.load_all()


def test_models_flux_alone_does_not_register_the_callback():
    code = (
        "from primus.backends.diffusion.diffusers import models\n"
        "from primus.backends.diffusion.diffusers.protocols import extension_points as ep\n"
        "import primus.backends.diffusion.diffusers.models.flux\n"
        "assert not any(type(c).__name__ == 'MLPerfCallback' for c in ep.step_callbacks)\n"
        "print('ok')\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", "import sys; sys.path[:] = " + repr(sys.path) + "\n" + code],
        capture_output=True, text=True,
    )  # fmt: skip
    assert "ok" in out.stdout, out.stderr[-2000:]


def test_the_disclosure_reports_the_mesh_tp_and_cp_degrees_not_a_constant():
    from types import SimpleNamespace

    from primus.backends.diffusion.diffusers.distributed.mesh import resolve_dims
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.mlperf.callback import parallelism_degrees

    try:
        set_parallel_mesh(None)
        assert parallelism_degrees() == (1, 1)
        set_parallel_mesh(SimpleNamespace(dims=resolve_dims(8, tp=2, cp=2)))
        assert parallelism_degrees() == (2, 2)
        set_parallel_mesh(SimpleNamespace(dims=resolve_dims(8, tp=4)))
        assert parallelism_degrees() == (4, 1)
    finally:
        set_parallel_mesh(None)
