###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
The records the v6.1 ruleset reads, and what keeps them valid.

The logger runs against a recording stand-in for ``mlperf_logging.mllog``; the checker-valid test hands
a log written through the real one to the real checker. Here: block and evaluation records carry
samples_count, run_stop is emitted once, a block closed for an evaluation reopens when training
carries on, and a run that exhausts its step budget ends with run_stop.
"""

from unittest.mock import MagicMock

import pytest

from primus.backends.megatron.patches import mlperf_logging_patches as patches
from tests.unit_tests.backends.megatron.mlperf_recording import install_recording_mllog
from tests.unit_tests.backends.megatron.test_mlperf_patches import (
    _install_fake_megatron,
    _make_ctx,
)


@pytest.fixture
def mllog(monkeypatch):
    recorder = install_recording_mllog(monkeypatch)
    monkeypatch.setattr(patches, "log_rank_0", lambda *a, **k: None)
    return recorder


def _logger():
    return patches.FluxMLPerfLogger(global_batch_size=512, micro_batch_size=32)


def _run_logger(monkeypatch, loss=None, **overrides):
    """A Flux run through the patch; returns (megatron training module, megatron args).

    ``loss`` is what every evaluation reports; without it the evaluation reports nothing readable.
    """
    mt, megatron_args = _install_fake_megatron(monkeypatch)
    if loss is not None:
        mt.evaluate = lambda *a, **k: ({"loss": loss},)
        mt.evaluate_and_print_results = lambda *a, **k: mt.evaluate(*a, **k)
    megatron_args.train_iters = 5000
    patches.patch_mlperf_logging(_make_ctx(mlperf_mode=True, **overrides))
    return mt, megatron_args


def _evaluate_at(mt, iteration):
    mt.evaluate_and_print_results(
        f"iteration {iteration}", lambda: None, None, [MagicMock()], iteration, None, MagicMock()
    )


def _training_log(mt, iteration, loss=0.5):
    mt.training_log({"loss": loss}, {}, 1e-4, iteration, 1.0, False, False, 0.0, None, 0, None)


def _start_the_run(mt):
    """The first training_log call starts the run when nothing earlier did."""
    _training_log(mt, 1)


class TestSamplesCountMetadata:
    def test_blocks_and_evaluations_are_keyed_on_samples_count(self, mllog, monkeypatch):
        mt, _ = _run_logger(monkeypatch, loss=0.9)
        _start_the_run(mt)

        _evaluate_at(mt, 512)

        for key in ("block_start", "block_stop", "eval_start", "eval_stop"):
            assert all("samples_count" in metadata for metadata in mllog.metadata(key)), key
        assert [m["samples_count"] for m in mllog.metadata("block_start")] == [0, 512 * 512]
        assert [m["samples_count"] for m in mllog.metadata("block_stop")] == [512 * 512]
        assert [m["samples_count"] for m in mllog.metadata("eval_start")] == [512 * 512]
        assert [m["samples_count"] for m in mllog.metadata("eval_stop")] == [512 * 512]
        # what the logger used to write: a block_start with it and no samples_count fails the v6.1 checker
        assert not any("first_epoch_num" in (record[3] or {}) for record in mllog.records)


class TestRunStopIsOnceOnly:
    def test_a_second_run_stop_is_not_emitted(self, mllog):
        logger = _logger()

        logger.log_run_stop(success=True, global_step=100)
        logger.log_run_stop(success=False, global_step=200)

        assert mllog.values("run_stop") == ["success"]
        assert logger.converged is True

    def test_an_aborted_run_cannot_later_report_success(self, mllog):
        logger = _logger()

        logger.log_run_stop(success=False, global_step=100)
        logger.log_run_stop(success=True, global_step=200)

        assert mllog.values("run_stop") == ["aborted"]
        assert logger.converged is False and logger.run_stopped is True


class TestBlockAcrossEvaluations:
    def test_the_block_reopens_after_an_evaluation_that_ends_nothing(self, mllog, monkeypatch):
        mt, _ = _run_logger(monkeypatch, loss=0.9)
        _start_the_run(mt)

        _evaluate_at(mt, 512)

        keys = mllog.keys()
        assert keys[-1] == "block_start" and keys.count("block_start") == 2
        assert mllog.metadata("block_start")[-1] == {"samples_count": 512 * 512}

    def test_the_block_reopens_after_an_accuracy_evaluation_that_ends_nothing(self, mllog, monkeypatch):
        mt, megatron_args = _run_logger(monkeypatch, loss=0.9, mlperf_target_accuracy=0.9)
        megatron_args._eval_accuracy = 0.5  # below the target: the run carries on
        _start_the_run(mt)

        _evaluate_at(mt, 512)

        keys = mllog.keys()
        assert keys[-1] == "block_start" and keys.count("block_start") == 2
        assert mllog.metadata("block_start")[-1] == {"samples_count": 512 * 512}

    def test_the_block_reopens_when_the_loss_could_not_be_read(self, mllog, monkeypatch):
        """Training carries on, so it must not run outside any block."""
        mt, _ = _run_logger(monkeypatch)  # the evaluation reports nothing to extract a loss from
        _start_the_run(mt)

        _evaluate_at(mt, 512)

        assert "eval_accuracy" not in mllog.keys()
        assert mllog.keys()[-1] == "block_start" and mllog.keys().count("block_start") == 2

    def test_a_converging_evaluation_leaves_the_block_closed(self, mllog, monkeypatch):
        mt, _ = _run_logger(monkeypatch, loss=0.5)
        _start_the_run(mt)

        _evaluate_at(mt, 512)

        assert mllog.values("run_stop") == ["success"]
        assert mllog.keys().count("block_start") == 1


class TestTheLastStepEndsTheRun:
    """pretrain evaluates once more after the loop, so the last step is an evaluation step."""

    def test_an_evaluation_at_the_last_step_ends_the_run_without_a_new_block(self, mllog, monkeypatch):
        mt, _ = _run_logger(monkeypatch, loss=0.9)
        _start_the_run(mt)

        _evaluate_at(mt, 5000)

        assert mllog.values("eval_accuracy") == [0.9]
        assert mllog.keys()[-1] == "run_stop" and mllog.values("run_stop") == ["aborted"]
        assert mllog.keys().count("block_start") == 1

    def test_the_last_step_is_evaluated_once(self, mllog, monkeypatch):
        mt, _ = _run_logger(monkeypatch, loss=0.9)
        _start_the_run(mt)

        _evaluate_at(mt, 5000)  # in the loop: train_iters is a multiple of eval_interval
        _evaluate_at(mt, 5000)  # pretrain's evaluation after the loop

        assert mllog.values("eval_accuracy") == [0.9]
        assert mllog.values("run_stop") == ["aborted"]

    def test_an_unreadable_loss_at_the_last_step_ends_the_run(self, mllog, monkeypatch):
        mt, _ = _run_logger(monkeypatch)  # the evaluation reports nothing to extract a loss from
        _start_the_run(mt)

        _evaluate_at(mt, 5000)

        assert mllog.keys()[-1] == "run_stop" and mllog.values("run_stop") == ["aborted"]
        assert mllog.keys().count("block_start") == 1


class TestTerminalRunStop:
    def test_a_run_that_never_converged_ends_with_run_stop_aborted(self, mllog, monkeypatch):
        mt, megatron_args = _run_logger(monkeypatch, loss=0.9)
        _start_the_run(mt)
        # Megatron's state when the loop of 5000 steps has ended: every step's samples are consumed,
        # and curr_iteration is the index of the last step to have started
        megatron_args.curr_iteration = 4999
        megatron_args.consumed_train_samples = 5000 * 512

        patches.patch_mlperf_terminal_run_stop(_make_ctx(mlperf_mode=True))

        assert mllog.values("run_stop") == ["aborted"]
        assert mllog.metadata("run_stop")[0]["step"] == 5000
        assert mllog.metadata("run_stop")[0]["samples_count"] == 5000 * 512

    def test_the_step_is_not_read_from_the_index_of_the_step_about_to_run(self, mllog, monkeypatch):
        mt, megatron_args = _run_logger(monkeypatch)
        _start_the_run(mt)
        megatron_args.curr_iteration = 2  # the index of the last step to start; three have run
        megatron_args.consumed_train_samples = 3 * 512

        patches.patch_mlperf_terminal_run_stop(_make_ctx(mlperf_mode=True))

        assert mllog.metadata("run_stop")[0]["step"] == 3

    def test_the_loggers_own_count_stands_in_when_the_consumed_samples_cannot_be_read(
        self, mllog, monkeypatch
    ):
        mt, megatron_args = _run_logger(monkeypatch)
        _training_log(mt, 3)
        del megatron_args.consumed_train_samples

        patches.patch_mlperf_terminal_run_stop(_make_ctx(mlperf_mode=True))

        assert mllog.metadata("run_stop")[0]["step"] == 3

    def test_a_converged_run_gets_no_second_run_stop(self, mllog, monkeypatch):
        mt, _ = _run_logger(monkeypatch, loss=0.5)
        _start_the_run(mt)
        _evaluate_at(mt, 512)

        patches.patch_mlperf_terminal_run_stop(_make_ctx(mlperf_mode=True))

        assert mllog.values("run_stop") == ["success"]

    def test_a_run_that_already_aborted_is_not_closed_twice(self, mllog, monkeypatch):
        mt, _ = _run_logger(monkeypatch)
        mt._primus_mlperf_logger.log_run_stop(success=False, global_step=5000)

        patches.patch_mlperf_terminal_run_stop(_make_ctx(mlperf_mode=True))

        assert mllog.values("run_stop") == ["aborted"]

    def test_nothing_happens_when_the_logging_patch_never_ran(self, mllog, monkeypatch):
        _install_fake_megatron(monkeypatch)

        patches.patch_mlperf_terminal_run_stop(_make_ctx(mlperf_mode=True))

        assert mllog.records == []

    def test_the_patch_runs_after_training_and_only_with_mlperf_mode(self):
        from primus.core.patches.patch_registry import PatchRegistry

        entry = PatchRegistry.get("megatron.training.mlperf_run_stop")

        assert entry is not None and entry.backend == "megatron" and entry.phase == "after_train"
        assert entry.condition(_make_ctx(mlperf_mode=True)) is True
        assert not entry.condition(_make_ctx(mlperf_mode=False))


class TestLossIsReadWhereItIsLogged:
    """The training_log wrapper stalled the host on a device sync every step on every rank."""

    class _Loss:
        def __init__(self, value):
            self.value = value
            self.reads = 0

        def item(self):
            self.reads += 1
            return self.value

    def test_rank_zero_reads_it_only_on_the_logged_steps(self, mllog, monkeypatch):
        mt, _ = _run_logger(monkeypatch, log_interval=10)
        loss = self._Loss(0.25)

        for iteration in range(1, 21):
            _training_log(mt, iteration, loss)

        assert loss.reads == 2  # steps 10 and 20
        assert [m["step"] for m in mllog.metadata("tracked_stats")] == [10, 20]
        assert mllog.values("tracked_stats") == [{"train_loss": 0.25}] * 2

    def test_another_rank_never_reads_it(self, mllog, monkeypatch):
        monkeypatch.setenv("RANK", "2")
        mt, _ = _run_logger(monkeypatch, log_interval=10)
        loss = self._Loss(0.25)

        for iteration in range(1, 21):
            _training_log(mt, iteration, loss)

        assert loss.reads == 0 and mllog.records == []

    @pytest.mark.parametrize("rank, prints", [("7", True), ("3", False)])
    def test_with_pipeline_parallelism_the_last_rank_prints_the_progress_line(
        self, mllog, monkeypatch, capsys, rank, prints
    ):
        monkeypatch.setenv("RANK", rank)
        monkeypatch.setattr("torch.distributed.get_world_size", lambda *a, **k: 8)
        mt, _ = _run_logger(monkeypatch, log_interval=10, pipeline_model_parallel_size=2)
        loss = self._Loss(0.25)

        for iteration in range(1, 21):
            _training_log(mt, iteration, loss)

        assert loss.reads == (2 if prints else 0) and mllog.records == []
        assert ("step 10 | loss: 0.2500" in capsys.readouterr().out) is prints

    def test_the_throughput_clock_still_counts_every_rank_s_samples(self, mllog, monkeypatch):
        monkeypatch.setenv("RANK", "2")
        mt, _ = _run_logger(monkeypatch, log_interval=10)

        _training_log(mt, 7, self._Loss(0.1))

        assert mt._primus_mlperf_logger.timer.consumed_samples == 7 * 512
