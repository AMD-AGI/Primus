###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Unit tests for MLPerf logging and warmup patches.

Covers the production patch behavior (CPU-only): logging-patch monkey-patching
and idempotency, the INIT_STOP/RUN_START emission on the first post-warmup
training_log call, convergence detection, and the FP8/optimizer warmup helper
functions (_reset_fp8_te_spec, seed FP8 amax, optimizer neuter/restore/reset).
"""

import os
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _install_fake_megatron(monkeypatch):
    """Install a fake megatron.training.training module into sys.modules."""
    import sys

    megatron_mod = types.ModuleType("megatron")
    training_pkg = types.ModuleType("megatron.training")
    training_mod = types.ModuleType("megatron.training.training")
    global_vars_mod = types.ModuleType("megatron.training.global_vars")

    def fake_train_step(fwd, data_iter, model, optimizer, sched, config, fwdbwd, iteration=None):
        return {}, 0, False, False, 0, 0.0, 0, None

    def fake_training_log(*args, **kwargs):
        return None

    def fake_eval(*args, **kwargs):
        return None

    def fake_evaluate(*args, **kwargs):
        return ({},)

    def fake_print_rank_last(msg):
        pass

    def fake_get_tb_writer():
        return None

    def fake_get_wandb_writer():
        return None

    training_mod.train_step = fake_train_step
    training_mod.training_log = fake_training_log
    training_mod.evaluate_and_print_results = fake_eval
    training_mod.evaluate = fake_evaluate
    training_mod.print_rank_last = fake_print_rank_last
    training_mod.get_tensorboard_writer = fake_get_tb_writer
    training_mod.get_wandb_writer = fake_get_wandb_writer

    training_pkg.training = training_mod
    megatron_mod.training = training_pkg

    # Store megatron args for get_args
    _megatron_args = SimpleNamespace(
        iteration=0,
        curr_iteration=0,
        consumed_train_samples=0,
        skipped_train_samples=0,
        train_iters=100,
        eval_interval=10,
        do_valid=True,
        global_batch_size=512,
        micro_batch_size=64,
    )
    global_vars_mod.get_args = lambda: _megatron_args

    training_pkg.get_args = global_vars_mod.get_args

    monkeypatch.setitem(sys.modules, "megatron", megatron_mod)
    monkeypatch.setitem(sys.modules, "megatron.training", training_pkg)
    monkeypatch.setitem(sys.modules, "megatron.training.training", training_mod)
    monkeypatch.setitem(sys.modules, "megatron.training.global_vars", global_vars_mod)

    return training_mod, _megatron_args


# What a Flux MLPerf run has to state (resolve_submission_claims refuses to start without them).
_FLUX_CLAIMS = dict(
    eval_interval=512,
    clip_grad=1.0,
    lr_warmup_iters=0,
    mlperf_submission_org="AMD",
    mlperf_submission_division="closed",
    mlperf_submission_platform="MI355X",
    mlperf_submission_status="onprem",
    mlperf_cache_cleared=True,
    mlperf_config_filename="config_test.sh",
    mlperf_lowest_numerical_precision_in_linear="fp8",
    mlperf_lowest_numerical_precision_in_attn="bfloat16",
    mlperf_lowest_numerical_precision_in_comm="bfloat16",
    mlperf_output_file=os.devnull,
    fp8="hybrid",  # the switch the fp8 claim above is checked against
)


def _make_ctx(
    mlperf_mode=False,
    warmup_train_steps=0,
    target_val_loss=0.586,
    **kwargs,
):
    """Build a minimal PatchContext-like object."""
    claims = _FLUX_CLAIMS if mlperf_mode else {}
    kwargs = {**claims, **kwargs}
    params = SimpleNamespace(
        mlperf_mode=mlperf_mode,
        warmup_train_steps=warmup_train_steps,
        target_val_loss=target_val_loss,
        global_batch_size=kwargs.get("global_batch_size", 512),
        micro_batch_size=kwargs.get("micro_batch_size", 64),
        seed=kwargs.get("seed", 42),
        log_interval=kwargs.get("log_interval", 10),
        lr=kwargs.get("lr", 2e-4),
        adam_beta1=kwargs.get("adam_beta1", 0.9),
        adam_beta2=kwargs.get("adam_beta2", 0.95),
        adam_eps=kwargs.get("adam_eps", 1e-8),
        weight_decay=kwargs.get("weight_decay", 0.1),
        image_size=kwargs.get("image_size", 256),
        vae_latent_mode=kwargs.get("vae_latent_mode", "resample"),
        transformer_impl=kwargs.get("transformer_impl", "local"),
        use_fsdp2_fp8_all_gather=kwargs.get("use_fsdp2_fp8_all_gather", False),
        wall_clock_step_timer=False,
        **{
            k: v
            for k, v in kwargs.items()
            if k
            not in (
                "global_batch_size",
                "micro_batch_size",
                "seed",
                "log_interval",
                "lr",
                "adam_beta1",
                "adam_beta2",
                "adam_eps",
                "weight_decay",
                "image_size",
                "vae_latent_mode",
                "transformer_impl",
                "use_fsdp2_fp8_all_gather",
            )
        },
    )
    module_config = SimpleNamespace(params=params)
    return SimpleNamespace(
        extra={"module_config": module_config},
        backend="megatron",
        phase="before_train",
    )


# ============================================================================
# Level 1: Patch registration and conditions
# ============================================================================


class TestLoggingPatchMonkeyPatching:
    """Verify that the logging patch replaces the expected functions."""

    def test_installs_wrappers(self, monkeypatch):
        mt, _ = _install_fake_megatron(monkeypatch)

        monkeypatch.setattr(
            "primus.backends.megatron.patches.mlperf_logging_patches.log_rank_0",
            lambda *a, **k: None,
        )

        mock_mllog = MagicMock()
        mock_mllog.get_mllogger.return_value = MagicMock()
        mock_mllog.constants = SimpleNamespace(
            INIT_START="init_start",
            INIT_STOP="init_stop",
            RUN_START="run_start",
            RUN_STOP="run_stop",
            SUBMISSION_BENCHMARK="submission_benchmark",
            SUBMISSION_ORG="submission_org",
            SUBMISSION_DIVISION="submission_division",
            SUBMISSION_PLATFORM="submission_platform",
            SUBMISSION_STATUS="submission_status",
            SEED="seed",
            GLOBAL_BATCH_SIZE="global_batch_size",
            TRAIN_SAMPLES="train_samples",
            EVAL_SAMPLES="eval_samples",
            GRADIENT_ACCUMULATION_STEPS="gradient_accumulation_steps",
            OPT_NAME="opt_name",
            OPT_BASE_LR="opt_base_lr",
            EVAL_ACCURACY="eval_accuracy",
            EVAL_START="eval_start",
            EVAL_STOP="eval_stop",
            EPOCH_START="epoch_start",
            BLOCK_START="block_start",
            BLOCK_STOP="block_stop",
        )
        mock_mlperf_pkg = MagicMock()
        mock_mlperf_pkg.mllog = mock_mllog
        monkeypatch.setitem(__import__("sys").modules, "mlperf_logging", mock_mlperf_pkg)
        monkeypatch.setitem(__import__("sys").modules, "mlperf_logging.mllog", mock_mllog)

        from primus.backends.megatron.patches.mlperf_logging_patches import (
            patch_mlperf_logging,
        )

        original_tl = mt.training_log
        original_eval = mt.evaluate_and_print_results
        original_prl = mt.print_rank_last

        ctx = _make_ctx(mlperf_mode=True)
        patch_mlperf_logging(ctx)

        assert mt.training_log is not original_tl
        assert mt.evaluate_and_print_results is not original_eval
        assert mt.print_rank_last is not original_prl
        assert getattr(mt, "_primus_mlperf_logging_installed", False) is True

    def test_idempotent(self, monkeypatch):
        mt, _ = _install_fake_megatron(monkeypatch)

        monkeypatch.setattr(
            "primus.backends.megatron.patches.mlperf_logging_patches.log_rank_0",
            lambda *a, **k: None,
        )

        mock_mllog = MagicMock()
        mock_mllog.get_mllogger.return_value = MagicMock()
        mock_mllog.constants = SimpleNamespace(
            INIT_START="init_start",
            INIT_STOP="init_stop",
            RUN_START="run_start",
            RUN_STOP="run_stop",
            SUBMISSION_BENCHMARK="submission_benchmark",
            SUBMISSION_ORG="submission_org",
            SUBMISSION_DIVISION="submission_division",
            SUBMISSION_PLATFORM="submission_platform",
            SUBMISSION_STATUS="submission_status",
            SEED="seed",
            GLOBAL_BATCH_SIZE="global_batch_size",
            TRAIN_SAMPLES="train_samples",
            EVAL_SAMPLES="eval_samples",
            GRADIENT_ACCUMULATION_STEPS="gradient_accumulation_steps",
            OPT_NAME="opt_name",
            OPT_BASE_LR="opt_base_lr",
            EVAL_ACCURACY="eval_accuracy",
            EVAL_START="eval_start",
            EVAL_STOP="eval_stop",
            EPOCH_START="epoch_start",
            BLOCK_START="block_start",
            BLOCK_STOP="block_stop",
        )
        mock_mlperf_pkg = MagicMock()
        mock_mlperf_pkg.mllog = mock_mllog
        monkeypatch.setitem(__import__("sys").modules, "mlperf_logging", mock_mlperf_pkg)
        monkeypatch.setitem(__import__("sys").modules, "mlperf_logging.mllog", mock_mllog)

        from primus.backends.megatron.patches.mlperf_logging_patches import (
            patch_mlperf_logging,
        )

        ctx = _make_ctx(mlperf_mode=True)
        mt._primus_mlperf_logging_installed = False

        patch_mlperf_logging(ctx)
        first_tl = mt.training_log
        first_eval = mt.evaluate_and_print_results

        patch_mlperf_logging(ctx)
        assert mt.training_log is first_tl
        assert mt.evaluate_and_print_results is first_eval


class TestTrainingLogFirstCall:
    """Verify INIT_STOP + RUN_START fire on first post-warmup training_log."""

    @pytest.mark.parametrize("call_time_hook", [False, True])
    def test_first_call_emits_init_stop_run_start(self, monkeypatch, call_time_hook):
        """With call_time_hook, the hook registered for light_log_sync_events (which writes training_log a step
        late) opens the timed region at the call itself; the deferred training_log must not emit it again."""
        from primus.backends.megatron.patches.training_log import training_log_args

        monkeypatch.setattr(training_log_args, "CALL_TIME_HOOKS", [])
        mt, args = _install_fake_megatron(monkeypatch)

        monkeypatch.setattr(
            "primus.backends.megatron.patches.mlperf_logging_patches.log_rank_0",
            lambda *a, **k: None,
        )

        emitted_events = []

        mock_mllogger = MagicMock()
        mock_constants = SimpleNamespace(
            INIT_START="init_start",
            INIT_STOP="init_stop",
            RUN_START="run_start",
            RUN_STOP="run_stop",
            SUBMISSION_BENCHMARK="submission_benchmark",
            SUBMISSION_ORG="submission_org",
            SUBMISSION_DIVISION="submission_division",
            SUBMISSION_PLATFORM="submission_platform",
            SUBMISSION_STATUS="submission_status",
            SEED="seed",
            GLOBAL_BATCH_SIZE="global_batch_size",
            TRAIN_SAMPLES="train_samples",
            EVAL_SAMPLES="eval_samples",
            GRADIENT_ACCUMULATION_STEPS="gradient_accumulation_steps",
            OPT_NAME="opt_name",
            OPT_BASE_LR="opt_base_lr",
            EVAL_ACCURACY="eval_accuracy",
            EVAL_START="eval_start",
            EVAL_STOP="eval_stop",
            EPOCH_START="epoch_start",
            BLOCK_START="block_start",
            BLOCK_STOP="block_stop",
        )

        def track_start(key, value=None, metadata=None):
            emitted_events.append(("start", key))

        def track_end(key, value=None, metadata=None):
            emitted_events.append(("end", key))

        def track_event(key, value=None, metadata=None):
            emitted_events.append(("event", key))

        mock_mllogger.start = track_start
        mock_mllogger.end = track_end
        mock_mllogger.event = track_event

        mock_mllog_module = MagicMock()
        mock_mllog_module.get_mllogger.return_value = mock_mllogger
        mock_mllog_module.constants = mock_constants

        # Wire the top-level mlperf_logging mock so that
        # `from mlperf_logging import mllog` resolves correctly
        mock_mlperf_pkg = MagicMock()
        mock_mlperf_pkg.mllog = mock_mllog_module

        import sys as _sys

        monkeypatch.setitem(_sys.modules, "mlperf_logging", mock_mlperf_pkg)
        monkeypatch.setitem(_sys.modules, "mlperf_logging.mllog", mock_mllog_module)
        monkeypatch.setenv("RANK", "0")

        from primus.backends.megatron.patches.mlperf_logging_patches import (
            patch_mlperf_logging,
        )

        ctx = _make_ctx(mlperf_mode=True, log_interval=1)
        patch_mlperf_logging(ctx)

        emitted_events.clear()

        if call_time_hook:
            assert len(training_log_args.CALL_TIME_HOOKS) == 1
            training_log_args.CALL_TIME_HOOKS[0]()
            assert [e[1] for e in emitted_events][:2] == ["init_stop", "run_start"]
            training_log_args.CALL_TIME_HOOKS[0]()  # idempotent
            mt.training_log({"loss": 0.5}, {}, 1e-4, 1, 1.0, False, False, 0.0, None, 0, None)
            assert [e[1] for e in emitted_events].count("run_start") == 1
            return

        # First call should emit INIT_STOP + RUN_START
        mt.training_log({"loss": 0.5}, {}, 1e-4, 1, 1.0, False, False, 0.0, None, 0, None)

        event_keys = [e[1] for e in emitted_events]
        assert "init_stop" in event_keys, f"INIT_STOP not emitted. Events: {emitted_events}"
        assert "run_start" in event_keys, f"RUN_START not emitted. Events: {emitted_events}"

        init_stop_idx = event_keys.index("init_stop")
        run_start_idx = event_keys.index("run_start")
        assert init_stop_idx < run_start_idx

        # Second call should NOT emit INIT_STOP/RUN_START again
        emitted_events.clear()
        mt.training_log({"loss": 0.4}, {}, 1e-4, 2, 1.0, False, False, 0.0, None, 0, None)

        event_keys_2 = [e[1] for e in emitted_events]
        assert "init_stop" not in event_keys_2
        assert "run_start" not in event_keys_2


# ============================================================================
# Level 3: Component tests
# ============================================================================


class TestConvergenceDetection:
    """Verify convergence detection in evaluate_and_print_results wrapper."""

    def test_convergence_sets_train_iters(self, monkeypatch):
        mt, megatron_args = _install_fake_megatron(monkeypatch)

        monkeypatch.setattr(
            "primus.backends.megatron.patches.mlperf_logging_patches.log_rank_0",
            lambda *a, **k: None,
        )

        # Mock mlperf_logging — wire .mllog attribute on the top-level package
        mock_mllogger = MagicMock()
        mock_constants = SimpleNamespace(
            INIT_START="init_start",
            INIT_STOP="init_stop",
            RUN_START="run_start",
            RUN_STOP="run_stop",
            SUBMISSION_BENCHMARK="submission_benchmark",
            SUBMISSION_ORG="submission_org",
            SUBMISSION_DIVISION="submission_division",
            SUBMISSION_PLATFORM="submission_platform",
            SUBMISSION_STATUS="submission_status",
            SEED="seed",
            GLOBAL_BATCH_SIZE="global_batch_size",
            TRAIN_SAMPLES="train_samples",
            EVAL_SAMPLES="eval_samples",
            GRADIENT_ACCUMULATION_STEPS="gradient_accumulation_steps",
            OPT_NAME="opt_name",
            OPT_BASE_LR="opt_base_lr",
            EVAL_ACCURACY="eval_accuracy",
            EVAL_START="eval_start",
            EVAL_STOP="eval_stop",
            EPOCH_START="epoch_start",
            BLOCK_START="block_start",
            BLOCK_STOP="block_stop",
        )
        mock_mllogger.start = MagicMock()
        mock_mllogger.end = MagicMock()
        mock_mllogger.event = MagicMock()

        mock_mllog_module = MagicMock()
        mock_mllog_module.get_mllogger.return_value = mock_mllogger
        mock_mllog_module.constants = mock_constants

        mock_mlperf_pkg = MagicMock()
        mock_mlperf_pkg.mllog = mock_mllog_module

        import sys as _sys

        monkeypatch.setitem(_sys.modules, "mlperf_logging", mock_mlperf_pkg)
        monkeypatch.setitem(_sys.modules, "mlperf_logging.mllog", mock_mllog_module)
        monkeypatch.setenv("RANK", "0")

        # Set evaluate to return a loss below target BEFORE patching.
        # Also make evaluate_and_print_results call evaluate() internally,
        # mirroring real Megatron behavior so _captured_loss gets populated.
        mt.evaluate = lambda *a, **k: ({"loss": 0.500},)

        def fake_eval_and_print(*a, **k):
            mt.evaluate(*a, **k)

        mt.evaluate_and_print_results = fake_eval_and_print

        from primus.backends.megatron.patches.mlperf_logging_patches import (
            patch_mlperf_logging,
        )

        target_val_loss = 0.586
        megatron_args.train_iters = 5000

        ctx = _make_ctx(mlperf_mode=True, target_val_loss=target_val_loss)
        patch_mlperf_logging(ctx)

        # Call eval at iteration 512
        mt.evaluate_and_print_results(
            "iteration 512",
            lambda: None,
            None,
            [MagicMock()],
            512,
            None,
            MagicMock(),
        )

        assert megatron_args.train_iters == 512


class TestAccuracyTarget:
    """mlperf_target_accuracy: eval_accuracy is the evaluation patch's args._eval_accuracy and the
    run converges when it reaches the target; mlperf_benchmark names the benchmark."""

    def test_accuracy_target_and_benchmark(self, monkeypatch):
        import sys as _sys

        mt, megatron_args = _install_fake_megatron(monkeypatch)
        monkeypatch.setattr(
            "primus.backends.megatron.patches.mlperf_logging_patches.log_rank_0", lambda *a, **k: None
        )
        mllogger = MagicMock()
        mllog = MagicMock()
        mllog.get_mllogger.return_value = mllogger
        mllog.constants = SimpleNamespace(
            **{
                k: k.lower()
                for k in (
                    "INIT_START INIT_STOP RUN_START RUN_STOP SUBMISSION_BENCHMARK SUBMISSION_ORG "
                    "SUBMISSION_DIVISION SUBMISSION_PLATFORM SUBMISSION_STATUS SEED GLOBAL_BATCH_SIZE "
                    "TRAIN_SAMPLES EVAL_SAMPLES GRADIENT_ACCUMULATION_STEPS OPT_NAME OPT_BASE_LR "
                    "EVAL_ACCURACY EVAL_START EVAL_STOP EPOCH_START BLOCK_START BLOCK_STOP"
                ).split()
            }
        )
        pkg = MagicMock()
        pkg.mllog = mllog
        monkeypatch.setitem(_sys.modules, "mlperf_logging", pkg)
        monkeypatch.setitem(_sys.modules, "mlperf_logging.mllog", mllog)
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("MLLOG_OUTPUT_FILE", "")
        accuracies = iter([0.3, 0.55])

        def inner_eval(*a, **k):  # the image-QA eval patch, inside the logger's wrapper
            megatron_args._eval_accuracy = next(accuracies)

        mt.evaluate_and_print_results = inner_eval
        from primus.backends.megatron.patches.mlperf_logging_patches import (
            patch_mlperf_logging,
        )

        megatron_args.train_iters = 5000
        patch_mlperf_logging(
            _make_ctx(
                mlperf_mode=True,
                mlperf_target_accuracy=0.5,
                mlperf_benchmark="muse_spark_open",
                mlperf_train_samples=34602,
                mlperf_eval_samples=5000,
                data_parallel_size=4,
            )
        )
        events = lambda key: [
            c.kwargs.get("value") for c in mllogger.event.call_args_list if c.kwargs.get("key") == key
        ]
        assert events("submission_benchmark") == ["muse_spark_open"] and events("target_accuracy") == [0.5]
        assert events("train_samples") == [34602] and events("eval_samples") == [5000]
        assert events("gradient_accumulation_steps") == [2]  # 512 / (64 x 4 data-parallel ranks)
        mt.evaluate_and_print_results("p", None, None, [MagicMock()], 100, None, MagicMock())
        assert megatron_args.train_iters == 5000 and events("eval_accuracy") == [0.3]
        mt.evaluate_and_print_results("p", None, None, [MagicMock()], 200, None, MagicMock())
        assert megatron_args.train_iters == 200 and events("eval_accuracy") == [0.3, 0.55]
        assert [
            c.kwargs.get("value") for c in mllogger.end.call_args_list if c.kwargs.get("key") == "run_stop"
        ] == ["success"]
        # nothing after run_stop (Megatron's evaluation after the loop)
        mt.evaluate_and_print_results("p", None, None, [MagicMock()], 200, None, MagicMock())
        assert events("eval_accuracy") == [0.3, 0.55]

    def test_the_last_step_without_the_target_aborts_once(self, monkeypatch):
        import sys as _sys

        mt, megatron_args = _install_fake_megatron(monkeypatch)
        monkeypatch.setattr(
            "primus.backends.megatron.patches.mlperf_logging_patches.log_rank_0", lambda *a, **k: None
        )
        mllogger, mllog, pkg = MagicMock(), MagicMock(), MagicMock()
        mllog.get_mllogger.return_value = mllogger
        mllog.constants = MagicMock()
        mllog.constants.EVAL_ACCURACY, mllog.constants.RUN_STOP = "eval_accuracy", "run_stop"
        pkg.mllog = mllog
        monkeypatch.setitem(_sys.modules, "mlperf_logging", pkg)
        monkeypatch.setitem(_sys.modules, "mlperf_logging.mllog", mllog)
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("MLLOG_OUTPUT_FILE", "")

        def inner_eval(*a, **k):
            megatron_args._eval_accuracy = 0.1

        mt.evaluate_and_print_results = inner_eval
        from primus.backends.megatron.patches.mlperf_logging_patches import (
            patch_mlperf_logging,
        )

        megatron_args.train_iters = 300
        # the image-QA benchmark: Megatron's evaluation after the loop is skipped (Flux evaluates it)
        patch_mlperf_logging(
            _make_ctx(mlperf_mode=True, mlperf_target_accuracy=0.9, mlperf_benchmark="muse_spark_open")
        )
        # pipeline parallel: rank 0 sees no loss; the throughput still counts the consumed samples
        mt.training_log({}, {}, 1e-5, 100)
        for _ in range(2):  # the last eval step, then Megatron's evaluation after the loop
            mt.evaluate_and_print_results("p", None, None, [MagicMock()], 300, None, MagicMock())
        acc = [c for c in mllogger.event.call_args_list if c.kwargs.get("key") == "eval_accuracy"]
        stops = [
            c.kwargs.get("value") for c in mllogger.end.call_args_list if c.kwargs.get("key") == "run_stop"
        ]
        assert len(acc) == 1 and stops == ["aborted"] and megatron_args.train_iters == 300
        thr = [
            c.kwargs.get("value")
            for c in mllogger.event.call_args_list
            if c.kwargs.get("key") == "throughput"
        ]
        assert thr and thr[0] > 0


def _mlperf_with_fake_logger(monkeypatch):
    """The fake Megatron and a MagicMock mllogger (as test_the_last_step_without_the_target_aborts_once)."""
    import sys as _sys

    mt, megatron_args = _install_fake_megatron(monkeypatch)
    monkeypatch.setattr(
        "primus.backends.megatron.patches.mlperf_logging_patches.log_rank_0", lambda *a, **k: None
    )
    mllogger, mllog, pkg = MagicMock(), MagicMock(), MagicMock()
    mllog.get_mllogger.return_value = mllogger
    mllog.constants = MagicMock()
    mllog.constants.EVAL_ACCURACY, mllog.constants.RUN_STOP = "eval_accuracy", "run_stop"
    pkg.mllog = mllog
    monkeypatch.setitem(_sys.modules, "mlperf_logging", pkg)
    monkeypatch.setitem(_sys.modules, "mlperf_logging.mllog", mllog)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("MLLOG_OUTPUT_FILE", "")
    return mt, megatron_args, mllogger


def _run_stops(mllogger):
    return [c.kwargs.get("value") for c in mllogger.end.call_args_list if c.kwargs.get("key") == "run_stop"]


def test_the_image_qa_loss_metric_aborts_at_the_last_step(monkeypatch):
    # QUALITY_METRIC=val_loss: a run that reaches train_iters above the target ends with run_stop aborted
    mt, megatron_args, mllogger = _mlperf_with_fake_logger(monkeypatch)

    def inner_eval(*a, **k):
        megatron_args._eval_val_loss = 0.5

    mt.evaluate_and_print_results = inner_eval
    from primus.backends.megatron.patches.mlperf_logging_patches import (
        patch_mlperf_logging,
    )

    megatron_args.train_iters = 300
    patch_mlperf_logging(
        _make_ctx(
            mlperf_mode=True,
            target_val_loss=0.21,
            mlperf_target_accuracy=None,
            mlperf_benchmark="muse_spark_open",
        )
    )
    mt.evaluate_and_print_results("p", None, None, [MagicMock()], 270, None, MagicMock())
    assert _run_stops(mllogger) == []  # not the last step: the run goes on
    for _ in range(2):  # the last eval step, then Megatron's evaluation after the loop
        mt.evaluate_and_print_results("p", None, None, [MagicMock()], 300, None, MagicMock())
    assert _run_stops(mllogger) == ["aborted"]


@pytest.mark.parametrize("benchmark, calls", [("flux1", 2), ("muse_spark_open", 1)])
def test_repeated_evaluations_are_skipped_except_for_flux(monkeypatch, benchmark, calls):
    # Megatron's evaluation after the loop at the same step: skipped for the image-QA benchmark,
    # evaluated as before for Flux
    mt, megatron_args, mllogger = _mlperf_with_fake_logger(monkeypatch)
    seen = []
    mt.evaluate_and_print_results = lambda *a, **k: seen.append(a[4])
    from primus.backends.megatron.patches.mlperf_logging_patches import (
        patch_mlperf_logging,
    )

    megatron_args.train_iters = 1000
    patch_mlperf_logging(_make_ctx(mlperf_mode=True, mlperf_benchmark=benchmark))
    for _ in range(2):
        mt.evaluate_and_print_results("p", None, None, [MagicMock()], 100, None, MagicMock())
    assert seen == [100] * calls


def _flux_run_with_eval_loss(monkeypatch, loss, train_iters=5000):
    """A Flux MLPerf run whose every evaluation reports ``loss``; returns (megatron, args, mllogger)."""
    from primus.backends.megatron.patches.mlperf_logging_patches import (
        patch_mlperf_logging,
    )

    mt, megatron_args, mllogger = _mlperf_with_fake_logger(monkeypatch)
    mt.evaluate = lambda *a, **k: ({"loss": loss},)
    mt.evaluate_and_print_results = lambda *a, **k: mt.evaluate(*a, **k)
    megatron_args.train_iters = train_iters
    patch_mlperf_logging(_make_ctx(mlperf_mode=True, target_val_loss=0.586))
    return mt, megatron_args, mllogger


def _evaluate_at(mt, iteration):
    mt.evaluate_and_print_results(
        f"iteration {iteration}", lambda: None, None, [MagicMock()], iteration, None, MagicMock()
    )


def _records(mllogger):
    """Every MLLOG record emitted so far, as (call kind, key)."""
    return [
        (kind, call.kwargs.get("key"))
        for kind, mock in (("start", mllogger.start), ("end", mllogger.end), ("event", mllogger.event))
        for call in mock.call_args_list
    ]


def _count_evaluations(mt):
    """Replace the fake ``evaluate`` with one that records each call; returns the record list.

    It returns what Megatron's ``evaluate`` and the other fakes here return: a tuple whose first
    item is the loss dict.
    """
    calls = []
    mt.evaluate = lambda *a, **k: (calls.append(1), ({"loss": 0.500},))[1]
    return calls


class _DoValidCannotBeCleared(SimpleNamespace):
    """Megatron args whose ``do_valid`` stays set: the early stop's clearing of it raises.

    ``clear_attempts`` records the value of each attempt to set it.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.clear_attempts = []

    @property
    def do_valid(self):
        return True

    @do_valid.setter
    def do_valid(self, value):
        self.clear_attempts.append(value)
        raise RuntimeError("do_valid is read-only")


class TestEvaluationAfterRunStop:
    """The submission log ends at run_stop, and a converged run does not evaluate again.

    Breaking out of the loop on convergence returns into pretrain(), which
    validates once more whenever do_valid is set. That evaluation's records, and
    a second run_stop if it also meets the target, would follow the run_stop that
    ended the run.

    Flux does not skip a repeated iteration, so every call after run_stop reaches
    the run_stop guard whatever its iteration; test_a_skipped_evaluation_is_logged
    pins that the guard is what returns.
    """

    def test_convergence_clears_do_valid(self, monkeypatch):
        mt, megatron_args, _ = _flux_run_with_eval_loss(monkeypatch, 0.500)
        assert megatron_args.do_valid is True

        _evaluate_at(mt, 512)

        assert megatron_args.do_valid is False

    def test_a_missed_target_leaves_do_valid_alone(self, monkeypatch):
        """A run still in progress must keep evaluating."""
        mt, megatron_args, _ = _flux_run_with_eval_loss(monkeypatch, 0.900)

        _evaluate_at(mt, 512)

        assert megatron_args.do_valid is True
        assert megatron_args.train_iters == 5000

    def test_an_evaluation_after_run_stop_emits_no_records(self, monkeypatch):
        mt, _, mllogger = _flux_run_with_eval_loss(monkeypatch, 0.500)
        _evaluate_at(mt, 512)
        assert _run_stops(mllogger) == ["success"]
        emitted = _records(mllogger)

        _evaluate_at(mt, 1024)

        assert _records(mllogger) == emitted

    def test_a_skipped_evaluation_is_logged(self, monkeypatch):
        import primus.backends.megatron.patches.mlperf_logging_patches as patches_module

        mt, _, _ = _flux_run_with_eval_loss(monkeypatch, 0.500)
        _evaluate_at(mt, 512)
        messages = []
        monkeypatch.setattr(patches_module, "log_rank_0", lambda message, *a, **k: messages.append(message))

        _evaluate_at(mt, 1024)

        assert messages == ["[MLPerf] run_stop already logged; skipping the evaluation at step 1024"]

    def test_a_second_run_stop_is_never_emitted(self, monkeypatch):
        """run_stop is EXACTLY_ONE, and the repeat evaluation also converges."""
        mt, _, mllogger = _flux_run_with_eval_loss(monkeypatch, 0.500)

        _evaluate_at(mt, 512)
        _evaluate_at(mt, 1024)

        assert _run_stops(mllogger) == ["success"]

    def test_no_evaluation_runs_after_run_stop(self, monkeypatch):
        """The guard returns before the evaluation, as the repeat-skip branch does."""
        mt, _, _ = _flux_run_with_eval_loss(monkeypatch, 0.500)
        _evaluate_at(mt, 512)

        calls = _count_evaluations(mt)
        result = mt.evaluate_and_print_results(
            "p", lambda: None, None, [MagicMock()], 1024, None, MagicMock()
        )

        assert calls == [] and result is None

    @pytest.mark.parametrize("post_stop_iteration", [512, 1024])
    def test_no_evaluation_runs_when_clearing_do_valid_failed(self, monkeypatch, post_stop_iteration):
        """Clearing do_valid only logs a warning when it fails; the guard still holds.

        512 is the call Megatron makes after the loop, at the iteration that stopped the run.
        """
        import sys

        import primus.backends.megatron.patches.mlperf_logging_patches as patches_module

        mt, megatron_args, mllogger = _flux_run_with_eval_loss(monkeypatch, 0.500)
        stuck = _DoValidCannotBeCleared(**{k: v for k, v in vars(megatron_args).items() if k != "do_valid"})
        monkeypatch.setattr(sys.modules["megatron.training"], "get_args", lambda: stuck)
        logged = []
        monkeypatch.setattr(patches_module.logger, "warning", lambda message, *a, **k: logged.append(message))

        _evaluate_at(mt, 512)
        assert _run_stops(mllogger) == ["success"] and stuck.do_valid is True
        assert stuck.clear_attempts == [False]
        assert logged == ["Could not set args.train_iters/do_valid for early stop"]
        emitted = _records(mllogger)
        calls = _count_evaluations(mt)
        _evaluate_at(mt, post_stop_iteration)

        assert calls == [] and _records(mllogger) == emitted
        assert stuck.clear_attempts == [False]  # still the one attempt: the guard does not retry

    def test_an_aborted_run_also_closes_the_log(self, monkeypatch):
        """``converged`` would miss this; the guard keys on run_stop having fired."""
        mt, megatron_args, mllogger = _flux_run_with_eval_loss(monkeypatch, 0.900, train_iters=300)
        megatron_args._eval_val_loss = 0.900  # the image-QA loss metric's last step ends the run
        _evaluate_at(mt, 300)
        assert _run_stops(mllogger) == ["aborted"]
        emitted = _records(mllogger)
        calls = _count_evaluations(mt)

        _evaluate_at(mt, 600)

        assert _records(mllogger) == emitted and calls == []


# ============================================================================
# Level 4: Helper function unit tests (CPU-only, no GPU required)
# ============================================================================


class TestResetFp8TeSpec:
    """Verify _reset_fp8_te_spec clears fp8_initialized and meta tensors."""

    def test_resets_fp8_initialized_flag(self):
        import torch

        from primus.backends.megatron.patches.mlperf_warmup_patches import (
            _reset_fp8_te_spec,
        )

        class FakeTeModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fp8_initialized = True
                self.fp8_meta = {
                    "scaling_fwd": SimpleNamespace(
                        amax_history=torch.ones(16),
                        scale=torch.full((4,), 3.14),
                        scale_inv=torch.full((4,), 0.318),
                    ),
                    "scaling_bwd": SimpleNamespace(
                        amax_history=torch.ones(16),
                        scale=torch.full((4,), 2.71),
                        scale_inv=torch.full((4,), 0.369),
                    ),
                }

        model = torch.nn.Sequential(FakeTeModule(), FakeTeModule())
        count = _reset_fp8_te_spec([model])

        assert count == 2
        for module in model.modules():
            if hasattr(module, "fp8_initialized"):
                assert module.fp8_initialized is False
                for key in ("scaling_fwd", "scaling_bwd"):
                    tm = module.fp8_meta[key]
                    assert (tm.amax_history == 0.0).all()
                    assert (tm.scale == 1.0).all()
                    assert (tm.scale_inv == 1.0).all()

    def test_skips_reset_fp8_meta_tensors_shortcut(self):
        """
        TE 2.8.0.dev0's `reset_fp8_meta_tensors` unconditionally derefs `.scale`
        on the recipe state, which crashes on `Float8CurrentScalingRecipeState`
        (current/tensorwise scaling has no persistent state). The reset must
        therefore go through the recipe-agnostic manual path even when a TE
        module advertises the helper.
        """
        from types import SimpleNamespace

        import torch

        from primus.backends.megatron.patches.mlperf_warmup_patches import (
            _reset_fp8_te_spec,
        )

        reset_called = [False]

        class FakeTeCurrentScalingModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fp8_initialized = True
                # Mimic Float8CurrentScalingRecipeState: no .scale, no .amax_history.
                self.fp8_meta = {
                    "scaling_fwd": SimpleNamespace(),
                    "scaling_bwd": SimpleNamespace(),
                }

            def reset_fp8_meta_tensors(self):
                reset_called[0] = True

        model = torch.nn.Sequential(FakeTeCurrentScalingModule())
        count = _reset_fp8_te_spec([model])

        assert not reset_called[
            0
        ], "reset_fp8_meta_tensors must NOT be called (would crash on current scaling)"
        assert count == 1
        assert model[0].fp8_initialized is False

    def test_falls_through_for_delayed_scaling_buffers(self):
        """
        Companion to ``test_skips_reset_fp8_meta_tensors_shortcut``: confirms
        the manual fallback still resets delayed-scaling buffers (.scale,
        .amax_history, .scale_inv) when they exist on the recipe state.
        """
        from types import SimpleNamespace

        import torch

        from primus.backends.megatron.patches.mlperf_warmup_patches import (
            _reset_fp8_te_spec,
        )

        reset_called = [False]

        class FakeTeDelayedScalingModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fp8_initialized = True
                self.fp8_meta = {
                    "scaling_fwd": SimpleNamespace(
                        amax_history=torch.full((16,), 7.0),
                        scale=torch.full((4,), 2.71),
                        scale_inv=torch.full((4,), 0.369),
                    ),
                    "scaling_bwd": SimpleNamespace(
                        amax_history=torch.full((16,), 7.0),
                        scale=torch.full((4,), 2.71),
                        scale_inv=torch.full((4,), 0.369),
                    ),
                }

            def reset_fp8_meta_tensors(self):
                reset_called[0] = True

        model = torch.nn.Sequential(FakeTeDelayedScalingModule())
        count = _reset_fp8_te_spec([model])

        assert not reset_called[0]
        assert count == 1
        for key in ("scaling_fwd", "scaling_bwd"):
            tm = model[0].fp8_meta[key]
            assert (tm.amax_history == 0.0).all()
            assert (tm.scale == 1.0).all()
            assert (tm.scale_inv == 1.0).all()


class TestSeedFp8Amax:
    """Verify _seed_fp8_amax fills amax_history with the requested seed value."""

    def _make_te_model(self):
        import torch

        class FakeTeModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fp8_meta = {
                    "scaling_fwd": SimpleNamespace(
                        amax_history=torch.zeros(16),
                    ),
                    "scaling_bwd": SimpleNamespace(
                        amax_history=torch.zeros(16),
                    ),
                }

        return torch.nn.Sequential(FakeTeModule(), FakeTeModule())

    def test_seeds_default_value(self):
        from primus.backends.megatron.patches.mlperf_warmup_patches import (
            _seed_fp8_amax,
        )

        model = self._make_te_model()
        count = _seed_fp8_amax([model])

        assert count == 4
        for module in model.modules():
            if hasattr(module, "fp8_meta"):
                for key in ("scaling_fwd", "scaling_bwd"):
                    assert (module.fp8_meta[key].amax_history == 1.0).all()

    def test_seeds_custom_value(self):
        from primus.backends.megatron.patches.mlperf_warmup_patches import (
            _seed_fp8_amax,
        )

        model = self._make_te_model()
        count = _seed_fp8_amax([model], seed_value=42.0)

        assert count == 4
        for module in model.modules():
            if hasattr(module, "fp8_meta"):
                for key in ("scaling_fwd", "scaling_bwd"):
                    assert (module.fp8_meta[key].amax_history == 42.0).all()


class TestNeuterRestoreOptimizer:
    """Verify _neuter_optimizer / _restore_optimizer roundtrip."""

    def test_roundtrip_preserves_hyperparams(self):
        import torch

        from primus.backends.megatron.patches.mlperf_warmup_patches import (
            _neuter_optimizer,
            _restore_optimizer,
        )

        model = torch.nn.Linear(4, 4)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1)

        orig_betas = list(opt.param_groups[0]["betas"])
        orig_wd = opt.param_groups[0]["weight_decay"]

        wrapper = SimpleNamespace(optimizer=opt)
        saved = _neuter_optimizer(wrapper)

        assert opt.param_groups[0]["betas"] == [1.0, 1.0]
        assert opt.param_groups[0]["weight_decay"] == 0.0

        _restore_optimizer(wrapper, saved)

        assert list(opt.param_groups[0]["betas"]) == orig_betas
        assert opt.param_groups[0]["weight_decay"] == orig_wd

    def test_roundtrip_all_keys(self):
        """All 4 production keys roundtrip: betas, weight_decay, bias_correction, pre_mult_wd."""
        import torch

        from primus.backends.megatron.patches.mlperf_warmup_patches import (
            _neuter_optimizer,
            _restore_optimizer,
        )

        model = torch.nn.Linear(4, 4)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        opt.param_groups[0]["betas"] = [0.9, 0.999]
        opt.param_groups[0]["weight_decay"] = 0.01
        opt.param_groups[0]["bias_correction"] = True
        opt.param_groups[0]["pre_mult_wd"] = 0.05

        wrapper = SimpleNamespace(optimizer=opt)
        saved = _neuter_optimizer(wrapper)

        assert opt.param_groups[0]["betas"] == [1.0, 1.0]
        assert opt.param_groups[0]["weight_decay"] == 0.0
        assert opt.param_groups[0]["bias_correction"] is False
        assert opt.param_groups[0]["pre_mult_wd"] == 0.0

        _restore_optimizer(wrapper, saved)

        assert opt.param_groups[0]["betas"] == [0.9, 0.999]
        assert opt.param_groups[0]["weight_decay"] == 0.01
        assert opt.param_groups[0]["bias_correction"] is True
        assert opt.param_groups[0]["pre_mult_wd"] == 0.05

    def test_multi_param_group_roundtrip(self):
        """Neuter/restore with 2 param groups preserves per-group values."""
        import torch

        from primus.backends.megatron.patches.mlperf_warmup_patches import (
            _neuter_optimizer,
            _restore_optimizer,
        )

        model = torch.nn.Linear(4, 4)
        w_params = [model.weight]
        b_params = [model.bias]
        opt = torch.optim.Adam(
            [
                {"params": w_params, "weight_decay": 0.1},
                {"params": b_params, "weight_decay": 0.0},
            ],
            lr=1e-3,
            betas=(0.9, 0.999),
        )

        wrapper = SimpleNamespace(optimizer=opt)
        saved = _neuter_optimizer(wrapper)

        for g in opt.param_groups:
            assert g["betas"] == [1.0, 1.0]
            assert g["weight_decay"] == 0.0

        _restore_optimizer(wrapper, saved)

        assert opt.param_groups[0]["weight_decay"] == 0.1
        assert opt.param_groups[1]["weight_decay"] == 0.0
        for g in opt.param_groups:
            assert list(g["betas"]) == [0.9, 0.999]


class TestResetOptimizerState:
    """Verify _reset_optimizer_state clears step counters."""

    def test_resets_param_group_step(self):
        import torch

        from primus.backends.megatron.patches.mlperf_warmup_patches import (
            _reset_optimizer_state,
        )

        model = torch.nn.Linear(4, 4)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss = model(torch.randn(2, 4)).sum()
        loss.backward()
        opt.step()

        opt.param_groups[0]["step"] = 42
        wrapper = SimpleNamespace(optimizer=opt)

        _reset_optimizer_state(wrapper)

        assert opt.param_groups[0]["step"] == 0

    def test_resets_per_param_state_step_tensor(self):
        import torch

        from primus.backends.megatron.patches.mlperf_warmup_patches import (
            _reset_optimizer_state,
        )

        model = torch.nn.Linear(4, 4)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss = model(torch.randn(2, 4)).sum()
        loss.backward()
        opt.step()

        for state in opt.state.values():
            assert state["step"].item() > 0

        wrapper = SimpleNamespace(optimizer=opt)
        _reset_optimizer_state(wrapper)

        for state in opt.state.values():
            assert state["step"].item() == 0

    def test_handles_chained_optimizer(self):
        import torch

        from primus.backends.megatron.patches.mlperf_warmup_patches import (
            _reset_optimizer_state,
        )

        m1 = torch.nn.Linear(4, 4)
        m2 = torch.nn.Linear(4, 4)
        opt1 = torch.optim.SGD(m1.parameters(), lr=0.01)
        opt2 = torch.optim.SGD(m2.parameters(), lr=0.01)

        opt1.param_groups[0]["step"] = 10
        opt2.param_groups[0]["step"] = 20

        w1 = SimpleNamespace(optimizer=opt1)
        w2 = SimpleNamespace(optimizer=opt2)
        chained = SimpleNamespace(chained_optimizers=[w1, w2])

        _reset_optimizer_state(chained)

        assert opt1.param_groups[0]["step"] == 0
        assert opt2.param_groups[0]["step"] == 0
