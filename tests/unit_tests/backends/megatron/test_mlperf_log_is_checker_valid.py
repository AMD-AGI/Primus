###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Drive a full run's worth of MLPerf records and hand the file to the checker.

Every other test in this area asserts against a mock and therefore only says that the code emitted what
the test expected. This one uses the real ``mlperf_logging`` package end to end: real ``mllog`` writes
the file, and ``mlperf_logging.compliance_checker`` reads it back under the ruleset a v6.1 submission is
judged with. It fails when the emitted log stops being a valid one, including for reasons nobody wrote
an assertion for.

Skipped when ``mlperf_logging`` is not installed or does not ship the v6.1 Flux ruleset; the training
image ships both, and so does the package the repository requirements pin.
"""

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

mlperf_logging = pytest.importorskip("mlperf_logging")

RULESET = "6.1.0"
GLOBAL_BATCH_SIZE = 512
MICRO_BATCH_SIZE = 64
EVAL_INTERVAL = (
    512  # iterations; closed_flux1.yaml wants an evaluation every ceil(262144 / gbs) * gbs samples
)
TARGET_VAL_LOSS = 0.586


def _has_ruleset() -> bool:
    root = Path(mlperf_logging.__file__).parent
    return (root / "compliance_checker" / f"training_{RULESET}" / "closed_flux1.yaml").exists()


pytestmark = pytest.mark.skipif(
    not _has_ruleset(),
    reason=f"installed mlperf_logging has no training_{RULESET} flux1 ruleset",
)


def _install_fake_megatron(monkeypatch):
    megatron_mod = types.ModuleType("megatron")
    training_pkg = types.ModuleType("megatron.training")
    training_mod = types.ModuleType("megatron.training.training")
    global_vars_mod = types.ModuleType("megatron.training.global_vars")

    training_mod.train_step = lambda *a, **k: ({}, 0, False, False, 0, 0.0, 0, None)
    training_mod.training_log = lambda *a, **k: None
    training_mod.print_rank_last = lambda msg: None
    training_mod.get_tensorboard_writer = lambda: None
    training_mod.get_wandb_writer = lambda: None

    training_pkg.training = training_mod
    megatron_mod.training = training_pkg

    megatron_args = SimpleNamespace(
        iteration=0,
        curr_iteration=0,
        consumed_train_samples=0,
        skipped_train_samples=0,
        train_iters=16000,
        eval_interval=EVAL_INTERVAL,
        do_valid=True,
        global_batch_size=GLOBAL_BATCH_SIZE,
        micro_batch_size=MICRO_BATCH_SIZE,
    )
    global_vars_mod.get_args = lambda: megatron_args
    training_pkg.get_args = global_vars_mod.get_args

    monkeypatch.setitem(sys.modules, "megatron", megatron_mod)
    monkeypatch.setitem(sys.modules, "megatron.training", training_pkg)
    monkeypatch.setitem(sys.modules, "megatron.training.training", training_mod)
    monkeypatch.setitem(sys.modules, "megatron.training.global_vars", global_vars_mod)

    return training_mod, megatron_args


def _make_ctx(output_file, **overrides):
    """A context carrying the values closed_flux1.yaml pins, and the claims a submission states."""
    params = dict(
        mlperf_mode=True,
        warmup_train_steps=0,
        target_val_loss=TARGET_VAL_LOSS,
        global_batch_size=GLOBAL_BATCH_SIZE,
        micro_batch_size=MICRO_BATCH_SIZE,
        data_parallel_size=8,
        seed=42,
        log_interval=10,
        lr=2e-4,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_eps=1e-8,
        weight_decay=0.1,
        clip_grad=1.0,
        lr_warmup_iters=1600,
        eval_interval=EVAL_INTERVAL,
        eval_samples=29696,
        train_samples=1099776,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        expert_model_parallel_size=1,
        transformer_impl="local",
        fp8="hybrid",  # the switch the fp8 claim below is checked against
        wall_clock_step_timer=False,
        mlperf_submission_org="AMD",
        mlperf_submission_division="closed",
        mlperf_submission_platform="MI355X",
        mlperf_submission_status="onprem",
        mlperf_cache_cleared=True,
        mlperf_config_filename="flux_12b_ddp_energon_schnell_resample_local_spec_fp8_mlperf.yaml",
        mlperf_lowest_numerical_precision_in_linear="fp8",
        mlperf_lowest_numerical_precision_in_attn="bfloat16",
        mlperf_lowest_numerical_precision_in_comm="bfloat16",
        mlperf_output_file=str(output_file),
    )
    params.update(overrides)
    return SimpleNamespace(
        extra={"module_config": SimpleNamespace(params=SimpleNamespace(**params))},
        backend="megatron",
        phase="before_train",
    )


@pytest.fixture
def log_path(monkeypatch, tmp_path):
    from primus.backends.megatron.patches import mlperf_logging_patches

    monkeypatch.setenv("RANK", "0")
    monkeypatch.delenv("MLLOG_OUTPUT_FILE", raising=False)
    monkeypatch.setattr(mlperf_logging_patches, "log_rank_0", lambda *a, **k: None)
    yield tmp_path / "result_0.txt"
    _detach_mllog_handlers()


def _detach_mllog_handlers():
    """mllog's logger is a process-wide singleton; leave it as it was found."""
    from mlperf_logging import mllog

    logger = mllog.get_mllogger().logger
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()


def _evaluate_at(mt, iteration, loss):
    mt.evaluate = lambda *a, **k: ({"loss": loss},)
    mt.evaluate_and_print_results(
        f"iteration {iteration}", lambda: None, None, [MagicMock()], iteration, None, MagicMock()
    )


def _drive_a_run(mt, log_path, eval_losses, **overrides):
    """Walk the run through the same call sequence Megatron would."""
    from primus.backends.megatron.patches.mlperf_logging_patches import (
        patch_mlperf_logging,
    )

    patch_mlperf_logging(_make_ctx(log_path, **overrides))

    # The first training_log call starts the run.
    iteration = 0
    for loss in eval_losses:
        for _ in range(EVAL_INTERVAL // 10):
            iteration += 10
            mt.training_log({"loss": 1.2}, {}, 2e-4, iteration, 1.0, False, False, 0.0, None, 0, None)
        _evaluate_at(mt, iteration, loss)
    return iteration


def _records(path, key):
    """Every record logged under ``key``, in emission order."""
    return [
        json.loads(line[line.index("{") :])
        for line in path.read_text().splitlines()
        if f'"key": "{key}"' in line
    ]


def _values(path, key):
    """Every value logged under ``key``, in emission order."""
    return [record["value"] for record in _records(path, key)]


def _check(path):
    from mlperf_logging.compliance_checker import mlp_compliance

    checker = mlp_compliance.make_checker(usage="training", ruleset=RULESET, quiet=True, werror=False)
    valid, _system_id, _benchmark, _result = mlp_compliance.main(
        str(path), f"training_{RULESET}/common.yaml", checker
    )
    return valid


def _failures(caplog):
    """The end-of-run checks' verdicts."""
    return [record.message for record in caplog.records if "Failed checks" in record.message]


def _warnings(caplog):
    """Everything the checker complained about: a failed line check or a missing required record."""
    return [record.message for record in caplog.records if record.levelname == "WARNING"]


def _install_run(monkeypatch):
    mt, megatron_args = _install_fake_megatron(monkeypatch)
    # Real Megatron calls evaluate() from inside evaluate_and_print_results; the capture wrapper in the
    # patch depends on that.
    mt.evaluate_and_print_results = lambda *a, **k: mt.evaluate(*a, **k)
    return mt, megatron_args


def test_a_converged_run_passes_the_compliance_checker(monkeypatch, log_path):
    mt, _ = _install_run(monkeypatch)

    _drive_a_run(mt, log_path, eval_losses=[0.9, 0.7, 0.5])

    assert log_path.exists(), "rank zero did not write the result file"
    assert _check(log_path), log_path.read_text()


def test_the_claims_in_the_file_are_the_ones_the_config_stated(monkeypatch, log_path):
    mt, _ = _install_run(monkeypatch)

    _drive_a_run(
        mt,
        log_path,
        eval_losses=[0.5],
        mlperf_lowest_numerical_precision_in_linear="mxfp6",
        mlperf_cache_cleared=False,
        mlperf_config_filename="config_8x8x64.sh",
    )

    assert _values(log_path, "lowest_numerical_precision_in_linear") == ["mxfp6"]
    assert _values(log_path, "cache_clear") == [False]
    assert _values(log_path, "config_filename") == ["config_8x8x64.sh"]
    assert _values(log_path, "evaluation_frequency") == [EVAL_INTERVAL * GLOBAL_BATCH_SIZE]
    assert _values(log_path, "submission_org") == ["AMD"]


def test_every_record_names_the_logger_line_that_wrote_it(monkeypatch, log_path):
    """mllog adds the file and line of the call it is given: the logger method's own, not its helper's."""
    from primus.backends.megatron.patches import mlperf_logging_patches

    mt, _ = _install_run(monkeypatch)
    _drive_a_run(mt, log_path, eval_losses=[0.9, 0.5])

    logger_file = Path(mlperf_logging_patches.__file__).resolve()
    source = logger_file.read_text().splitlines()
    records = [json.loads(line[line.index("{") :]) for line in log_path.read_text().splitlines()]
    assert len(records) > 30
    for record in records:
        metadata = record["metadata"]
        assert Path(metadata["file"]).resolve() == logger_file, record
        # the logger method's own call (self._event / _start / _end), not the helper's line it goes through
        assert (
            source[metadata["lineno"] - 1].strip().startswith(("self._event(", "self._start(", "self._end("))
        ), record


def test_a_post_convergence_evaluation_cannot_pollute_the_log(monkeypatch, log_path):
    """The reported symptom, end to end, against the real checker.

    pretrain validates once more after the training loop exits. That evaluation draws fresh VAE and
    flow-matching noise, so it reports a different loss and can land above the target the run just met,
    leaving the log ending on a result that contradicts the one that stopped the run.

    Two things prevent it. do_valid is cleared on convergence, so pretrain skips the evaluation entirely;
    and the wrapper records nothing once run_stop has fired, for any caller that evaluates regardless.
    This asserts the first and then exercises the second, since the first alone would leave nothing to
    test.
    """
    mt, megatron_args = _install_run(monkeypatch)

    _drive_a_run(mt, log_path, eval_losses=[0.9, 0.7, 0.5])

    assert megatron_args.do_valid is False, "pretrain would still run its post-training eval"

    # Evaluate anyway, at the loss the re-evaluation was observed to produce.
    _evaluate_at(mt, 1536, 0.91)

    assert _check(log_path), log_path.read_text()
    assert _values(log_path, "eval_accuracy") == [0.9, 0.7, 0.5]
    assert _values(log_path, "run_stop") == ["success"]


def test_an_exhausted_run_fails_only_on_quality(monkeypatch, caplog, log_path):
    """A run that misses the target is rejected, and that is the right answer.

    ``closed_flux1.yaml`` requires at least one ``eval_accuracy`` at or below the target, so no amount of
    well-formed logging makes a non-converged run pass. What the terminal ``run_stop`` buys is that the
    rejection is about the model and nothing else: the log is otherwise complete, so a run that missed the
    target can still be read and counted, instead of being an unparseable file.
    """
    mt, megatron_args = _install_run(monkeypatch)

    _drive_a_run(mt, log_path, eval_losses=[0.9, 0.8, 0.7])
    # Megatron's state when the loop of 16000 steps has ended: every step's samples are consumed, and
    # curr_iteration is the index of the last step to have started
    megatron_args.curr_iteration = 15999
    megatron_args.consumed_train_samples = 16000 * GLOBAL_BATCH_SIZE

    from primus.backends.megatron.patches.mlperf_logging_patches import (
        patch_mlperf_terminal_run_stop,
    )

    patch_mlperf_terminal_run_stop(_make_ctx(log_path))

    assert _values(log_path, "run_stop") == ["aborted"]
    # the run_stop names the last step that ran, not the index of the one that was about to run
    assert _records(log_path, "run_stop")[0]["metadata"]["samples_count"] == 16000 * GLOBAL_BATCH_SIZE

    with caplog.at_level("WARNING"):
        assert not _check(log_path)

    failures = _failures(caplog)
    assert failures, "expected the checker to report why it rejected the log"
    assert all("eval_accuracy" in message for message in failures), failures


def test_a_run_without_a_terminal_record_is_rejected(monkeypatch, caplog, log_path):
    """Guards the guard: the checker really does fail a log with no run_stop."""
    mt, _ = _install_run(monkeypatch)

    # Converges, so quality is not what is missing here.
    _drive_a_run(mt, log_path, eval_losses=[0.9, 0.5])
    assert _values(log_path, "run_stop") == ["success"]

    without_run_stop = log_path.with_name("no_run_stop.txt")
    without_run_stop.write_text(
        "".join(line for line in log_path.read_text().splitlines(keepends=True) if "run_stop" not in line)
    )

    with caplog.at_level("WARNING"):
        assert not _check(without_run_stop)

    assert any("run_stop" in record.message for record in caplog.records)


@pytest.mark.parametrize(
    "key",
    [
        "cache_clear",
        "lowest_numerical_precision_in_linear",
        "lowest_numerical_precision_in_attn",
        "lowest_numerical_precision_in_comm",
        "config_filename",
        "evaluation_frequency",
        "opt_learning_rate_warmup_steps",
        "opt_gradient_clip_norm",
        "micro_batch_size",
        "tensor_parallelism",
        "pipeline_parallelism",
        "context_parallelism",
        "expert_parallelism",
    ],
)
def test_dropping_a_disclosure_makes_the_checker_reject_the_log(monkeypatch, caplog, log_path, key):
    """Each disclosure is something the ruleset reads, so a log without it must not pass."""
    mt, _ = _install_run(monkeypatch)
    _drive_a_run(mt, log_path, eval_losses=[0.9, 0.5])
    assert _check(log_path)

    stripped = log_path.with_name("stripped.txt")
    stripped.write_text(
        "".join(
            line for line in log_path.read_text().splitlines(keepends=True) if f'"key": "{key}"' not in line
        )
    )

    with caplog.at_level("WARNING"):
        assert not _check(stripped)

    assert any(f"'{key}'" in message for message in _warnings(caplog)), _warnings(caplog)


def test_the_open_division_is_refused_for_the_record_the_checker_demands(monkeypatch, caplog, log_path):
    """Why only the closed division is accepted: the open ruleset requires a record nothing writes.

    A closed log turned into an open one by hand is rejected for ``averaged_validation_loss``, and the run
    that would write an open log is refused at startup, naming that record.
    """
    mt, _ = _install_run(monkeypatch)
    _drive_a_run(mt, log_path, eval_losses=[0.9, 0.5])
    assert _check(log_path)

    open_division = log_path.with_name("open_division.txt")
    open_division.write_text(
        "".join(
            (
                line.replace('"value": "closed"', '"value": "open"')
                if '"key": "submission_division"' in line
                else line
            )
            for line in log_path.read_text().splitlines(keepends=True)
        )
    )
    assert _values(open_division, "submission_division") == ["open"]

    with caplog.at_level("WARNING"):
        assert not _check(open_division)

    assert any("averaged_validation_loss" in message for message in _warnings(caplog)), _warnings(caplog)

    refused_log = log_path.with_name("refused.txt")
    mt, _ = _install_run(monkeypatch)
    with pytest.raises(RuntimeError, match="mlperf_submission_division='open'.*averaged_validation_loss"):
        _drive_a_run(mt, refused_log, eval_losses=[0.5], mlperf_submission_division="open")
    assert not refused_log.exists()


def test_a_log_whose_blocks_carry_the_old_epoch_key_is_rejected(monkeypatch, caplog, log_path):
    """A block_start needs samples_count or epoch_count: first_epoch_num, which the logger wrote, fails."""
    mt, _ = _install_run(monkeypatch)
    _drive_a_run(mt, log_path, eval_losses=[0.9, 0.5])
    assert _check(log_path)

    old_style = log_path.with_name("old_style.txt")
    old_style.write_text(
        "".join(
            (
                line.replace('"samples_count"', '"first_epoch_num"')
                if '"key": "block_start"' in line or '"key": "block_stop"' in line
                else line
            )
            for line in log_path.read_text().splitlines(keepends=True)
        )
    )

    with caplog.at_level("WARNING"):
        assert not _check(old_style)

    assert any("samples_count" in message for message in _warnings(caplog)), _warnings(caplog)
