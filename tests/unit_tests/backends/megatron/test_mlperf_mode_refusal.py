###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
A ``mlperf_mode`` run that cannot write its MLPerf log is stopped, not just logged.

The runtime applies the ``before_train`` patches with ``run_patches`` and no ``stop_on_error``: a patch
that raises is logged as one error and the run goes on. The logging patch refuses a Flux run whose claims
are missing by raising, so on its own that refusal left a run training its whole budget with no MLPerf
log. The refusal that stops a run lives in the argument validation, which Megatron runs after those
patches are installed. These tests go the way a launch does: ``run_patches`` for the phase, then the
wrapped ``validate_args``.
"""

import sys
import types
from types import SimpleNamespace

import pytest

from primus.backends.megatron.patches import mlperf_logging_patches as patches
from primus.backends.megatron.patches.args import rocm_arg_validation
from primus.core.patches.patch_runner import run_patches
from tests.unit_tests.backends.megatron.mlperf_recording import install_recording_mllog
from tests.unit_tests.backends.megatron.test_mlperf_patches import (
    _FLUX_CLAIMS,
    _install_fake_megatron,
)
from tests.unit_tests.backends.megatron.test_validate_args_patches import _make_args

LOGGING_PATCH = "megatron.training.mlperf_logging"
VALIDATE_ARGS_PATCH = "megatron.validate_args"
CLAIM_KEYS = [
    "mlperf_submission_org",
    "mlperf_submission_division",
    "mlperf_submission_platform",
    "mlperf_submission_status",
    "mlperf_cache_cleared",
    "mlperf_config_filename",
    "mlperf_lowest_numerical_precision_in_linear",
    "mlperf_lowest_numerical_precision_in_attn",
    "mlperf_lowest_numerical_precision_in_comm",
]


@pytest.fixture
def mllog(monkeypatch):
    recorder = install_recording_mllog(monkeypatch)
    monkeypatch.setattr(patches, "log_rank_0", lambda *a, **k: None)
    return recorder


def _install_megatron(monkeypatch):
    """The fake Megatron of the logging tests, plus the argument modules ``validate_args`` wraps."""
    training_mod, _ = _install_fake_megatron(monkeypatch)
    arguments_mod = types.ModuleType("megatron.training.arguments")
    initialize_mod = types.ModuleType("megatron.training.initialize")
    arguments_mod.validate_args = initialize_mod.validate_args = lambda args, defaults=None: args
    training_pkg = sys.modules["megatron.training"]
    training_pkg.arguments, training_pkg.initialize = arguments_mod, initialize_mod
    monkeypatch.setitem(sys.modules, "megatron.training.arguments", arguments_mod)
    monkeypatch.setitem(sys.modules, "megatron.training.initialize", initialize_mod)
    monkeypatch.setattr(
        "primus.backends.megatron.patches.args.validate_args_patches.log_rank_0", lambda *a, **k: None
    )
    return training_mod, arguments_mod


def _flux_args(**overrides):
    values = dict(
        mlperf_mode=True,
        global_batch_size=512,
        micro_batch_size=64,
        data_parallel_size=8,
        seed=42,
        log_interval=10,
        **_FLUX_CLAIMS,
    )
    values.update(overrides)
    return _make_args(**values)


def _start_up(monkeypatch, args):
    """The runtime's before_train phase, then the Megatron call that reaches ``validate_args_on_rocm``."""
    training_mod, arguments_mod = _install_megatron(monkeypatch)
    applied = run_patches(
        backend="megatron",
        phase="before_train",
        extra={"module_config": SimpleNamespace(params=args)},
        enabled_ids=[LOGGING_PATCH, VALIDATE_ARGS_PATCH],
    )
    return training_mod, arguments_mod, applied


class TestARunThatCannotLogIsStopped:
    def test_the_runner_swallows_the_claims_refusal_and_the_validation_stops_the_run(
        self, mllog, monkeypatch
    ):
        args = _flux_args(**{key: None for key in CLAIM_KEYS})
        training_mod, arguments_mod, applied = _start_up(monkeypatch, args)

        # what the runner does with the logging patch's refusal: one error, and the run goes on
        assert applied == 1  # the validate_args wrapper only
        assert mllog.records == []
        assert not getattr(training_mod, "_primus_mlperf_logging_installed", False)

        # Megatron's validate_args, which the wrapper extends, is what stops it
        with pytest.raises(RuntimeError) as refusal:
            arguments_mod.validate_args(args)

        for key in CLAIM_KEYS:
            assert key in str(refusal.value)

    @pytest.mark.parametrize("key", CLAIM_KEYS)
    def test_one_missing_claim_stops_the_run(self, mllog, monkeypatch, key):
        args = _flux_args(**{key: None})
        _, arguments_mod, _ = _start_up(monkeypatch, args)

        with pytest.raises(RuntimeError, match=key):
            arguments_mod.validate_args(args)

    def test_a_run_that_states_its_claims_starts(self, mllog, monkeypatch):
        args = _flux_args()
        training_mod, arguments_mod, applied = _start_up(monkeypatch, args)

        assert applied == 2
        assert training_mod._primus_mlperf_logging_installed is True
        assert arguments_mod.validate_args(args) is args

    def test_a_logging_patch_that_failed_to_install_stops_the_run(self, mllog, monkeypatch):
        """Claims present, but the patch body failed on this Megatron: the run would log nothing."""
        args = _flux_args()
        training_mod, arguments_mod = _install_megatron(monkeypatch)
        del training_mod.evaluate_and_print_results  # the patch wraps it, so it raises

        run_patches(
            backend="megatron",
            phase="before_train",
            extra={"module_config": SimpleNamespace(params=args)},
            enabled_ids=[LOGGING_PATCH, VALIDATE_ARGS_PATCH],
        )

        assert not getattr(training_mod, "_primus_mlperf_logging_installed", False)
        with pytest.raises(RuntimeError, match="did not install"):
            arguments_mod.validate_args(args)

    def test_the_image_qa_benchmark_is_stopped_too_when_its_logging_did_not_install(self, mllog, monkeypatch):
        """No claims to resolve for it, but ``mlperf_mode`` still promises a log."""
        args = _flux_args(mlperf_benchmark="muse_spark_open", **{key: None for key in CLAIM_KEYS})
        training_mod, arguments_mod = _install_megatron(monkeypatch)
        del training_mod.evaluate_and_print_results

        run_patches(
            backend="megatron",
            phase="before_train",
            extra={"module_config": SimpleNamespace(params=args)},
            enabled_ids=[LOGGING_PATCH, VALIDATE_ARGS_PATCH],
        )

        with pytest.raises(RuntimeError, match="did not install"):
            arguments_mod.validate_args(args)

    def test_the_image_qa_benchmark_starts_without_claims(self, mllog, monkeypatch):
        args = _flux_args(mlperf_benchmark="muse_spark_open", **{key: None for key in CLAIM_KEYS})
        training_mod, arguments_mod, _ = _start_up(monkeypatch, args)

        assert training_mod._primus_mlperf_logging_installed is True
        assert arguments_mod.validate_args(args) is args

    def test_a_run_without_mlperf_mode_is_not_checked(self, mllog, monkeypatch):
        args = _flux_args(mlperf_mode=False, **{key: None for key in CLAIM_KEYS})
        _, arguments_mod, _ = _start_up(monkeypatch, args)

        assert arguments_mod.validate_args(args) is args


class TestValidateMlperfMode:
    def test_it_is_part_of_the_argument_validation(self, mllog, monkeypatch):
        """Removing the call from ``validate_args_on_rocm`` has to fail a test."""
        calls = []
        monkeypatch.setattr(rocm_arg_validation, "validate_mlperf_mode", lambda args: calls.append(args))
        args = _flux_args()

        rocm_arg_validation.validate_args_on_rocm(args)

        assert calls == [args]

    def test_without_mlperf_mode_it_does_not_look_at_anything(self):
        rocm_arg_validation.validate_mlperf_mode(SimpleNamespace(mlperf_mode=False))
        rocm_arg_validation.validate_mlperf_mode(SimpleNamespace())

    def test_the_claims_are_named_before_the_install_marker(self, mllog, monkeypatch):
        """Missing claims are the cause when the patch did not install, so they are what is reported."""
        _install_megatron(monkeypatch)

        with pytest.raises(RuntimeError, match="missing: .*mlperf_submission_org"):
            rocm_arg_validation.validate_mlperf_mode(_flux_args(mlperf_submission_org=None))
