###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
What a Flux MLPerf log claims about the submission and how the run was set up.

A run of a benchmark with a compliance ruleset (``flux1``) states who submitted it, at what precision
it ran and how it was started, and the checker judges those statements. They come from config keys
with no defaults, and the run refuses to start on every rank while one is missing. Other benchmark
names keep the identity they have always logged and emit none of the new disclosure keys.

The logger runs against a recording stand-in for ``mlperf_logging.mllog``;
``test_mlperf_log_is_checker_valid.py`` hands a log written through the real one to the real checker.
"""

import os
from types import SimpleNamespace

import pytest

from primus.backends.megatron.patches import mlperf_logging_patches as patches
from tests.unit_tests.backends.megatron.mlperf_recording import install_recording_mllog
from tests.unit_tests.backends.megatron.test_mlperf_patches import (
    _install_fake_megatron,
    _make_ctx,
)

CLAIMS = dict(
    mlperf_submission_org="AMD",
    mlperf_submission_division="closed",
    mlperf_submission_platform="MI355X",
    mlperf_submission_status="onprem",
    mlperf_cache_cleared=True,
    mlperf_config_filename="config_8x8x32.sh",
    mlperf_lowest_numerical_precision_in_linear="mxfp6",
    mlperf_lowest_numerical_precision_in_attn="bfloat16",
    mlperf_lowest_numerical_precision_in_comm="bfloat16",
    mlperf_output_file=os.devnull,
)


@pytest.fixture(autouse=True)
def _no_launcher_variables(monkeypatch):
    """The code falls back to these variables; a shell that exports them must not change a test."""
    for name in (
        "MLLOG_OUTPUT_FILE",
        "MLLOG_SUBMISSION_ORG",
        "MLLOG_SUBMISSION_DIVISION",
        "MLLOG_SUBMISSION_PLATFORM",
        "RANK",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def mllog(monkeypatch):
    recorder = install_recording_mllog(monkeypatch)
    monkeypatch.setattr(patches, "log_rank_0", lambda *a, **k: None)
    return recorder


def _args(**overrides):
    values = dict(
        mlperf_benchmark="flux1",
        global_batch_size=512,
        micro_batch_size=32,
        data_parallel_size=8,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        expert_model_parallel_size=1,
        eval_interval=512,
        lr_warmup_iters=1600,
        clip_grad=1.0,
        **CLAIMS,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _logger(args, benchmark="flux1"):
    claims = patches.resolve_submission_claims(args, benchmark)
    return patches.FluxMLPerfLogger(
        global_batch_size=args.global_batch_size,
        micro_batch_size=args.micro_batch_size,
        benchmark=benchmark,
        claims=claims,
    )


# ---------------------------------------------------------------------------
# resolve_submission_claims
# ---------------------------------------------------------------------------

REQUIRED_KEYS = [
    "mlperf_submission_org",
    "mlperf_submission_division",
    "mlperf_submission_platform",
    "mlperf_cache_cleared",
    "mlperf_config_filename",
    "mlperf_lowest_numerical_precision_in_linear",
    "mlperf_lowest_numerical_precision_in_attn",
    "mlperf_lowest_numerical_precision_in_comm",
    "mlperf_output_file",
]


class TestResolveSubmissionClaims:
    def test_a_complete_flux_config_resolves(self):
        claims = patches.resolve_submission_claims(_args(), "flux1")

        assert (claims.org, claims.division, claims.platform, claims.status) == (
            "AMD",
            "closed",
            "MI355X",
            "onprem",
        )
        assert claims.cache_cleared is True and claims.config_filename == "config_8x8x32.sh"
        assert claims.precisions == {
            "lowest_numerical_precision_in_linear": "mxfp6",
            "lowest_numerical_precision_in_attn": "bfloat16",
            "lowest_numerical_precision_in_comm": "bfloat16",
        }

    @pytest.mark.parametrize("key", REQUIRED_KEYS)
    @pytest.mark.parametrize("unset", [None, "", "   "])
    def test_every_claim_is_required(self, key, unset):
        with pytest.raises(RuntimeError, match=key):
            patches.resolve_submission_claims(_args(**{key: unset}), "flux1")

    def test_a_key_the_namespace_lacks_counts_as_missing(self):
        args = _args()
        del args.mlperf_submission_org

        with pytest.raises(RuntimeError, match="mlperf_submission_org"):
            patches.resolve_submission_claims(args, "flux1")

    def test_one_refusal_names_everything_missing(self):
        args = SimpleNamespace(mlperf_benchmark="flux1")

        with pytest.raises(RuntimeError) as refusal:
            patches.resolve_submission_claims(args, "flux1")

        for key in REQUIRED_KEYS:
            assert key in str(refusal.value)

    def test_no_claim_has_a_default_even_the_old_identity(self):
        """The values the logger used to fall back to are not accepted when absent."""
        args = _args(mlperf_submission_org=None, mlperf_submission_division=None)

        with pytest.raises(RuntimeError, match="mlperf_submission_org, .*mlperf_submission_division"):
            patches.resolve_submission_claims(args, "flux1")

    @pytest.mark.parametrize(
        "key, value",
        [
            ("mlperf_submission_division", "network"),
            ("mlperf_submission_status", "lab"),
            ("mlperf_cache_cleared", "maybe"),
            ("mlperf_lowest_numerical_precision_in_linear", "MXFP6"),
            ("mlperf_lowest_numerical_precision_in_attn", "bf16"),
            ("mlperf_lowest_numerical_precision_in_comm", "fp6"),
        ],
    )
    def test_a_value_the_checker_would_reject_is_refused_at_startup(self, key, value):
        with pytest.raises(RuntimeError, match=f"invalid: .*{key}={value!r}"):
            patches.resolve_submission_claims(_args(**{key: value}), "flux1")

    def test_the_open_division_is_refused_and_says_why(self):
        """The open Flux ruleset needs a record the logger does not write, so the log could not pass."""
        with pytest.raises(
            RuntimeError,
            match=r"invalid: .*mlperf_submission_division='open' \(closed only: .*averaged_validation_loss",
        ):
            patches.resolve_submission_claims(_args(mlperf_submission_division="open"), "flux1")

    @pytest.mark.parametrize(
        "value, expected", [(True, True), (False, False), ("true", True), ("False", False)]
    )
    def test_cache_cleared_is_a_boolean(self, value, expected):
        assert (
            patches.resolve_submission_claims(_args(mlperf_cache_cleared=value), "flux1").cache_cleared
            is expected
        )

    def test_the_status_defaults_to_onprem_and_can_say_cloud(self):
        assert (
            patches.resolve_submission_claims(_args(mlperf_submission_status=None), "flux1").status
            == "onprem"
        )
        assert (
            patches.resolve_submission_claims(_args(mlperf_submission_status="cloud"), "flux1").status
            == "cloud"
        )

    def test_the_output_file_falls_back_to_the_variable_the_launchers_export(self, monkeypatch):
        monkeypatch.setenv("MLLOG_OUTPUT_FILE", "/results/mlperf_logging.out")

        claims = patches.resolve_submission_claims(_args(mlperf_output_file=None), "flux1")

        assert claims.output_file == "/results/mlperf_logging.out"

    def test_the_key_wins_over_the_variable(self, monkeypatch):
        monkeypatch.setenv("MLLOG_OUTPUT_FILE", "/results/from_env.out")

        claims = patches.resolve_submission_claims(_args(mlperf_output_file="/results/from_key.out"), "flux1")

        assert claims.output_file == "/results/from_key.out"

    @pytest.mark.parametrize(
        "key, unset", [("eval_interval", None), ("eval_interval", 0), ("clip_grad", None)]
    )
    def test_a_training_key_the_log_reads_is_required(self, key, unset):
        with pytest.raises(RuntimeError, match=f"missing: .*{key}"):
            patches.resolve_submission_claims(_args(**{key: unset}), "flux1")

    @pytest.mark.parametrize(
        "over",
        [dict(lr_warmup_fraction=0.3), dict(lr_warmup_samples=819200)],
        ids=["fraction", "samples"],
    )
    def test_a_warmup_the_log_cannot_state_in_steps_is_refused(self, over):
        with pytest.raises(RuntimeError, match=r"invalid: lr_warmup_fraction / lr_warmup_samples"):
            patches.resolve_submission_claims(_args(**over), "flux1")

    @pytest.mark.parametrize("over", [dict(), dict(lr_warmup_fraction=0.0, lr_warmup_samples=0)])
    def test_a_warmup_in_steps_or_none_is_accepted(self, over):
        patches.resolve_submission_claims(_args(lr_warmup_iters=1600, **over), "flux1")

    @pytest.mark.parametrize("benchmark", ["muse_spark_open", "image_qa"])
    def test_a_benchmark_without_a_ruleset_is_left_alone(self, benchmark):
        assert patches.resolve_submission_claims(SimpleNamespace(), benchmark) is None


# ---------------------------------------------------------------------------
# What the logger emits
# ---------------------------------------------------------------------------


class TestFluxLogDisclosures:
    def test_the_claims_are_logged_as_stated(self, mllog):
        logger = _logger(_args())

        logger.log_init(seed=7)
        logger.log_hyperparams(_args())

        assert mllog.values("cache_clear") == [True]
        assert mllog.values("submission_org") == ["AMD"]
        assert mllog.values("submission_division") == ["closed"]
        assert mllog.values("submission_platform") == ["MI355X"]
        assert mllog.values("submission_status") == ["onprem"]
        assert mllog.values("lowest_numerical_precision_in_linear") == ["mxfp6"]
        assert mllog.values("lowest_numerical_precision_in_attn") == ["bfloat16"]
        assert mllog.values("lowest_numerical_precision_in_comm") == ["bfloat16"]
        assert mllog.values("config_filename") == ["config_8x8x32.sh"]
        assert mllog.values("seed") == [7]

    def test_the_run_shape_is_disclosed(self, mllog):
        args = _args(
            tensor_model_parallel_size=2,
            pipeline_model_parallel_size=3,
            context_parallel_size=4,
            expert_model_parallel_size=5,
        )
        logger = _logger(args)

        logger.log_hyperparams(args)

        assert mllog.values("tensor_parallelism") == [2]
        assert mllog.values("pipeline_parallelism") == [3]
        assert mllog.values("context_parallelism") == [4]
        assert mllog.values("expert_parallelism") == [5]
        assert mllog.values("micro_batch_size") == [32]
        # samples between evaluations, the warmup and the clip norm the closed ruleset reads
        assert mllog.values("evaluation_frequency") == [512 * 512]
        assert mllog.values("opt_learning_rate_warmup_steps") == [1600]
        assert mllog.values("opt_gradient_clip_norm") == [1.0]

    def test_the_training_keys_are_disclosed_as_the_config_states_them(self, mllog):
        args = _args(global_batch_size=1024, eval_interval=256, lr_warmup_iters=40, clip_grad=0.5)

        _logger(args).log_hyperparams(args)

        assert mllog.values("evaluation_frequency") == [256 * 1024]
        assert mllog.values("opt_learning_rate_warmup_steps") == [40]
        assert mllog.values("opt_gradient_clip_norm") == [0.5]

    def test_cache_clear_precedes_init_start(self, mllog):
        _logger(_args()).log_init(seed=1)

        assert mllog.keys().index("cache_clear") < mllog.keys().index("init_start")

    def test_a_cache_that_was_not_cleared_is_logged_as_such(self, mllog):
        args = _args(mlperf_cache_cleared=False)

        _logger(args).log_init(seed=1)

        assert mllog.values("cache_clear") == [False]

    def test_gradient_accumulation_is_per_rank(self, mllog):
        args = _args(global_batch_size=512, micro_batch_size=32, data_parallel_size=8)
        _logger(args).log_hyperparams(args)

        assert mllog.values("gradient_accumulation_steps") == [2]

    def test_the_result_file_is_configured_with_a_stable_call_origin(self, mllog):
        _logger(_args())

        assert mllog.config_calls == [
            {"filename": CLAIMS["mlperf_output_file"], "default_stack_offset": patches._MLLOG_STACK_OFFSET}
        ]

    def test_only_rank_zero_logs_and_writes_the_file(self, mllog, monkeypatch):
        monkeypatch.setenv("RANK", "3")
        logger = _logger(_args())

        logger.log_init(seed=1)
        logger.log_hyperparams(_args())
        logger.log_init_stop_run_start()

        assert mllog.records == [] and mllog.config_calls == []

    @pytest.mark.parametrize("benchmark", ["muse_spark_open", "image_qa"])
    def test_other_benchmarks_log_the_identity_they_always_did(self, mllog, monkeypatch, benchmark):
        monkeypatch.setenv("MLLOG_SUBMISSION_PLATFORM", "MI455X")
        args = SimpleNamespace(
            global_batch_size=512, micro_batch_size=32, data_parallel_size=8, mlperf_benchmark=benchmark
        )
        logger = _logger(args, benchmark=benchmark)

        logger.log_init(seed=1)
        logger.log_hyperparams(args)

        assert mllog.values("submission_benchmark") == [benchmark]
        assert mllog.values("submission_org") == ["AMD"]
        assert mllog.values("submission_division") == ["closed"]
        assert mllog.values("submission_platform") == ["MI455X"]
        assert mllog.values("submission_status") == ["onprem"]
        for key in (
            "cache_clear",
            "lowest_numerical_precision_in_linear",
            "tensor_parallelism",
            "micro_batch_size",
            "config_filename",
            "evaluation_frequency",
            "opt_gradient_clip_norm",
        ):
            assert key not in mllog.keys()


class TestRefusalAtStartup:
    """The patch refuses before it logs anything, on every rank."""

    def _install(self, monkeypatch, args_overrides):
        mt, _ = _install_fake_megatron(monkeypatch)
        ctx = _make_ctx(mlperf_mode=True, **args_overrides)
        return mt, ctx

    @pytest.mark.parametrize("rank", ["0", "5"])
    def test_a_missing_claim_stops_the_run_on_every_rank(self, mllog, monkeypatch, rank):
        monkeypatch.setenv("RANK", rank)
        mt, ctx = self._install(monkeypatch, {"mlperf_submission_org": None})
        original_training_log = mt.training_log

        with pytest.raises(RuntimeError, match="mlperf_submission_org"):
            patches.patch_mlperf_logging(ctx)

        assert mllog.records == []
        assert mt.training_log is original_training_log
        assert not getattr(mt, "_primus_mlperf_logging_installed", False)

    def test_a_run_that_states_its_claims_installs(self, mllog, monkeypatch):
        mt, ctx = self._install(monkeypatch, {})

        patches.patch_mlperf_logging(ctx)

        assert mt._primus_mlperf_logging_installed is True
        assert mllog.values("submission_org") == ["AMD"]

    def test_a_run_without_mlperf_mode_is_not_touched(self, mllog, monkeypatch):
        """The patch's condition keeps every other run out of the refusal."""
        assert patches._mlperf_logging_enabled(_make_ctx(mlperf_mode=False)) is False
        assert patches._mlperf_logging_enabled(_make_ctx(mlperf_mode=True)) is True
