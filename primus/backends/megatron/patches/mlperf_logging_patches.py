###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
MLPerf Logging Patches (written for Flux; also the Muse Spark Open image-QA SFT).

Installs MLPerf-compliant logging into Megatron's training loop by wrapping:
  - training_log: emit INIT_STOP, RUN_START, tracked_stats, train_loss
  - evaluate_and_print_results: emit EVAL events, convergence check
  - print_rank_last / get_tensorboard_writer / get_wandb_writer: suppress

Uses mlperf_logging.mllog library for structured event output.

The benchmark name is ``mlperf_benchmark`` (default ``flux1``). The quality target is
``target_val_loss`` (an eval loss, lower is better) unless ``mlperf_target_accuracy`` is set:
then ``eval_accuracy`` is ``args._eval_accuracy``, which an evaluation patch sets (the image-QA
generation eval, ``image_qa_eval_patches.py``), and the run converges when it reaches the target
(higher is better).
"""

import logging
import os
import sys
import time

from primus.backends.megatron.patches.training_log import training_log_args
from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0

logger = logging.getLogger(__name__)


def _mlperf_logging_enabled(ctx: PatchContext) -> bool:
    args = get_args(ctx)
    return args is not None and getattr(args, "mlperf_mode", False)


class ThroughputTimer:
    """Wall-clock throughput tracker with eval pause/resume."""

    def __init__(self, gbs: int):
        self.gbs = gbs
        self.training_start_time: float | None = None
        self.eval_cumulative_secs: float = 0.0
        self._eval_enter_time: float | None = None
        self.consumed_samples: int = 0

    def mark_training_start(self):
        if self.training_start_time is None:
            self.training_start_time = time.time()

    def update_samples(self, iteration: int):
        self.consumed_samples = iteration * self.gbs

    def pause_for_eval(self):
        self._eval_enter_time = time.time()

    def resume_after_eval(self):
        if self._eval_enter_time is not None:
            self.eval_cumulative_secs += time.time() - self._eval_enter_time
            self._eval_enter_time = None

    def compute_throughput(self):
        if self.training_start_time is None:
            return 0.0
        wall = time.time() - self.training_start_time
        training_secs = wall - self.eval_cumulative_secs
        if training_secs <= 0:
            return 0.0
        return self.consumed_samples / training_secs

    def compute_combined_throughput(self):
        if self.training_start_time is None:
            return 0.0
        wall = time.time() - self.training_start_time
        if wall <= 0:
            return 0.0
        return self.consumed_samples / wall


def _data_parallel_size(args) -> int:
    """Data-parallel ranks: ``args.data_parallel_size`` when Megatron set it, else the world size
    over TP x PP x CP (the module config, before Megatron's arguments exist)."""
    dp = getattr(args, "data_parallel_size", None)
    if dp:
        return int(dp)
    world = int(os.environ.get("WORLD_SIZE", "1") or 1)
    model = 1
    for key in ("tensor_model_parallel_size", "pipeline_model_parallel_size", "context_parallel_size"):
        model *= int(getattr(args, key, 1) or 1)
    return max(world // model, 1)


class FluxMLPerfLogger:
    """MLPerf logger using mlperf_logging.mllog directly."""

    def __init__(
        self,
        global_batch_size: int,
        micro_batch_size: int,
        target_val_loss: float = 0.586,
        log_every_n_steps: int = 10,
        benchmark: str = "flux1",
        target_accuracy=None,
    ):
        from mlperf_logging import mllog

        output_file = os.environ.get("MLLOG_OUTPUT_FILE")
        if output_file and int(os.environ.get("RANK", "0")) == 0:
            # the MLPerf log file the recipes collect (stdout keeps the :::MLLOG lines too)
            os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
            mllog.config(filename=output_file)
        self._mllogger = mllog.get_mllogger()
        self._constants = mllog.constants
        self.gbs = global_batch_size
        self.mbs = micro_batch_size
        self.target_val_loss = target_val_loss
        self.benchmark = benchmark
        self.target_accuracy = target_accuracy
        self.log_every_n_steps = log_every_n_steps
        self.timer = ThroughputTimer(global_batch_size)
        self._converged = False
        self._run_stopped = False

        self.profiler = os.getenv("PROFILER", "")
        self.profiler_warmup_steps = int(os.getenv("PROF_WARMUP_STEPS", "0"))
        self.profiler_active_steps = int(os.getenv("PROF_ACTIVE_STEPS", "0"))
        self.rpd = None
        self.rpd_running = False

        if self.profiler == "rpd":
            try:
                from rpdTracerControl import rpdTracerControl

                rpdTracerControl.setFilename("trace.rpd", append=True)
                self.rpd = rpdTracerControl()
                logger.info("RPD profiler initialized")
            except ImportError:
                logger.warning("rpdTracerControl not available")

    def _event(self, key, value=None, metadata=None):
        self._mllogger.event(key=key, value=value, metadata=metadata)

    def _start(self, key, value=None, metadata=None):
        self._mllogger.start(key=key, value=value, metadata=metadata)

    def _end(self, key, value=None, metadata=None):
        self._mllogger.end(key=key, value=value, metadata=metadata)

    def log_init(self, seed: int):
        if int(os.environ.get("RANK", "0")) == 0:
            self._start(key=self._constants.INIT_START)
            self._event(key=self._constants.SUBMISSION_BENCHMARK, value=self.benchmark)
            self._event(
                key=self._constants.SUBMISSION_ORG,
                value=os.environ.get("MLLOG_SUBMISSION_ORG", "AMD"),
            )
            self._event(
                key=self._constants.SUBMISSION_DIVISION,
                value=os.environ.get("MLLOG_SUBMISSION_DIVISION", "closed"),
            )
            self._event(
                key=self._constants.SUBMISSION_PLATFORM,
                value=os.environ.get("MLLOG_SUBMISSION_PLATFORM", "MI355X"),
            )
            self._event(key=self._constants.SUBMISSION_STATUS, value="onprem")
            self._event(
                key="target_accuracy",
                value=self.target_val_loss if self.target_accuracy is None else self.target_accuracy,
            )
            self._event(key=self._constants.SEED, value=seed)

    def log_hyperparams(self, args):
        if int(os.environ.get("RANK", "0")) != 0:
            return
        self._event(key=self._constants.GLOBAL_BATCH_SIZE, value=self.gbs)
        # the training set's and the evaluation's sample counts (mlperf_train_samples /
        # mlperf_eval_samples; an iteration-based run has no train_samples)
        train_samples = getattr(args, "mlperf_train_samples", None) or getattr(args, "train_samples", None)
        self._event(
            key=self._constants.TRAIN_SAMPLES,
            value=int(train_samples) if train_samples else 1099776,
        )
        eval_samples = getattr(args, "mlperf_eval_samples", None) or getattr(args, "eval_samples", None)
        self._event(
            key=self._constants.EVAL_SAMPLES,
            value=int(eval_samples) if eval_samples else 29696,
        )
        gas = max(self.gbs // (self.mbs * _data_parallel_size(args)), 1)
        self._event(key=self._constants.GRADIENT_ACCUMULATION_STEPS, value=gas)
        self._event(key=self._constants.OPT_NAME, value="adamw")
        self._event(
            key=self._constants.OPT_BASE_LR,
            value=getattr(args, "lr", 2e-4),
        )
        self._event(
            key="opt_adamw_beta_1",
            value=getattr(args, "adam_beta1", 0.9),
        )
        self._event(
            key="opt_adamw_beta_2",
            value=getattr(args, "adam_beta2", 0.95),
        )
        self._event(
            key="opt_adamw_epsilon",
            value=getattr(args, "adam_eps", 1e-8),
        )
        self._event(
            key="opt_adamw_weight_decay",
            value=getattr(args, "weight_decay", 0.1),
        )

    def log_init_stop_run_start(self):
        # the throughput clock starts with the run, on every rank (with pipeline parallelism rank 0,
        # which logs, never sees a loss: on_train_batch_end alone would never start it)
        self.timer.mark_training_start()
        if int(os.environ.get("RANK", "0")) == 0:
            self._end(key=self._constants.INIT_STOP)
            self._start(key=self._constants.RUN_START)
            self._start(key=self._constants.EPOCH_START, metadata={"epoch_num": 0})
            self.log_block_start(0)

    def log_block_start(self, global_step: int):
        # v6.1 keys block and evaluation records on samples_count; Flux is sample-based and has one epoch
        if int(os.environ.get("RANK", "0")) == 0:
            self._start(
                key=self._constants.BLOCK_START,
                metadata={"samples_count": global_step * self.gbs},
            )

    def on_train_batch_end(self, global_step: int, loss: float, lr: float):
        self.timer.mark_training_start()
        self.timer.update_samples(global_step)

        self._handle_profiler(global_step)

        if int(os.environ.get("RANK", "0")) != 0:
            return
        if global_step % self.log_every_n_steps == 0:
            self._event(
                key="tracked_stats",
                value={"train_loss": loss},
                metadata={
                    "samples_count": global_step * self.gbs,
                    "lr": lr,
                    "step": global_step,
                },
            )

    def on_validation_start(self, global_step: int):
        self.timer.update_samples(global_step)
        self.timer.pause_for_eval()

        if int(os.environ.get("RANK", "0")) == 0:
            if global_step > 0:
                throughput = self.timer.compute_throughput()
                self._event(
                    key="throughput",
                    value=throughput,
                    metadata={
                        "samples_count": global_step * self.gbs,
                        "step": global_step,
                    },
                )
            self._end(
                key=self._constants.BLOCK_STOP,
                metadata={"samples_count": global_step * self.gbs},
            )
            self._start(
                key=self._constants.EVAL_START,
                metadata={"samples_count": global_step * self.gbs},
            )

    def on_validation_end(self, global_step: int, val_loss: float):
        self.timer.resume_after_eval()

        if int(os.environ.get("RANK", "0")) == 0:
            self._event(
                key=self._constants.EVAL_ACCURACY,
                value=val_loss,
                metadata={
                    "samples_count": global_step * self.gbs,
                    "step": global_step,
                },
            )
            self._end(key=self._constants.EVAL_STOP, metadata={"epoch_num": 0})
            combined_throughput = self.timer.compute_combined_throughput()
            self._event(
                key="combined_throughput",
                value=combined_throughput,
                metadata={
                    "samples_count": global_step * self.gbs,
                    "step": global_step,
                },
            )

    def _handle_profiler(self, global_step: int):
        if self.profiler != "rpd":
            return
        if self.rpd and not self.rpd_running and global_step >= self.profiler_warmup_steps:
            logger.info("Starting RPD profiler")
            self.rpd.start()
            self.rpd.rangePush("python", "Training", "")
            self.rpd_running = True
        if self.rpd_running and global_step > self.profiler_warmup_steps + self.profiler_active_steps:
            logger.info("Stopping RPD profiler")
            self.rpd.rangePop()
            self.rpd.stop()
            self.rpd = None
            self.rpd_running = False

    @property
    def converged(self):
        return self._converged

    @property
    def run_stopped(self):
        """Whether run_stop has been emitted, however the run ended.

        Distinct from ``converged``, which is only the success path. Anything
        guarding against records past the end of the run wants this one.
        """
        return self._run_stopped

    def log_run_stop(self, success: bool, global_step: int):
        # run_stop is EXACTLY_ONE: a converged run that also reaches the end-of-training path must not
        # emit a second, contradictory record
        if self._run_stopped:
            return
        self._run_stopped = True
        if success:
            self._converged = True
        if int(os.environ.get("RANK", "0")) == 0:
            status = "success" if success else "aborted"
            self._end(
                key=self._constants.RUN_STOP,
                value=status,
                metadata={
                    "samples_count": global_step * self.gbs,
                    "step": global_step,
                    "status": status,
                },
            )

    def teardown(self):
        if self.rpd_running and self.rpd:
            self.rpd.rangePop()
            self.rpd.stop()
            self.rpd = None
            self.rpd_running = False


def _extract_val_loss(loss_dict):
    """Extract scalar validation loss from captured total_loss_dict."""
    if not loss_dict or not isinstance(loss_dict, dict):
        return None
    for key in ("loss", "lm loss"):
        if key in loss_dict:
            val = loss_dict[key]
            return val.item() if hasattr(val, "item") else float(val)
    if loss_dict:
        val = next(iter(loss_dict.values()))
        return val.item() if hasattr(val, "item") else float(val)
    return None


@register_patch(
    "megatron.training.mlperf_logging",
    backend="megatron",
    phase="before_train",
    description="Install MLPerf logging wrappers for Flux training",
    condition=_mlperf_logging_enabled,
    priority=15,
)
def patch_mlperf_logging(ctx: PatchContext):
    """Install MLPerf logging: suppress Megatron output, wrap training_log and eval."""
    import megatron.training.training as megatron_training

    if getattr(megatron_training, "_primus_mlperf_logging_installed", False):
        return

    args = get_args(ctx)
    seed = getattr(args, "seed", 42)
    gbs = getattr(args, "global_batch_size", 512)
    mbs = getattr(args, "micro_batch_size", 64)
    target_val_loss = getattr(args, "target_val_loss", 0.586)
    log_interval = getattr(args, "log_interval", 10)
    target_accuracy = getattr(args, "mlperf_target_accuracy", None)
    target_accuracy = None if target_accuracy is None else float(target_accuracy)

    mlperf_logger = FluxMLPerfLogger(
        global_batch_size=gbs,
        micro_batch_size=mbs,
        target_val_loss=target_val_loss,
        log_every_n_steps=log_interval,
        benchmark=str(getattr(args, "mlperf_benchmark", None) or "flux1"),
        target_accuracy=target_accuracy,
    )

    mlperf_logger.log_init(seed=seed)
    mlperf_logger.log_hyperparams(args)

    # Reachable from the after_train phase, which closes out a run that ends without converging.
    megatron_training._primus_mlperf_logger = mlperf_logger

    # --- Suppress Megatron's built-in logging ---
    megatron_training.print_rank_last = lambda *a, **k: None

    for writer_fn in ("get_tensorboard_writer", "get_wandb_writer"):
        if hasattr(megatron_training, writer_fn):
            setattr(megatron_training, writer_fn, lambda: None)

    # --- Wrap training_log ---
    _orig_training_log = megatron_training.training_log
    _first_training_log_call = [True]

    def _start_run():
        if _first_training_log_call[0]:
            _first_training_log_call[0] = False
            mlperf_logger.log_init_stop_run_start()

    # Runs at the first training_log call even when light_log_sync_events writes the call a step later.
    training_log_args.CALL_TIME_HOOKS.append(_start_run)

    def _mlperf_training_log(*args_tl, **kwargs_tl):
        _start_run()

        result = _orig_training_log(*args_tl, **kwargs_tl)

        try:
            loss_dict = args_tl[0] if len(args_tl) > 0 else kwargs_tl.get("loss_dict", {})
            learning_rate = args_tl[2] if len(args_tl) > 2 else kwargs_tl.get("learning_rate", 0.0)
            # Upstream Megatron: training_log(loss_dict, total_loss_dict, learning_rate, iteration, ...)
            iteration = args_tl[3] if len(args_tl) > 3 else kwargs_tl.get("iteration", 0)
            mlperf_logger.timer.update_samples(iteration)  # every rank, with or without a loss here

            if loss_dict:
                loss_val = next(iter(loss_dict.values()))
                if hasattr(loss_val, "item"):
                    loss_val = loss_val.item()
                mlperf_logger.on_train_batch_end(iteration, loss_val, learning_rate)

                if iteration % log_interval == 0:
                    lr_str = f"{learning_rate:.2e}" if learning_rate else "N/A"
                    sys.stdout.write(
                        f"step {iteration} | loss: {loss_val:.4f} | lr: {lr_str}"
                        f" | samples: {iteration * gbs}\n"
                    )
                    sys.stdout.flush()
        except Exception as e:
            logger.debug("MLPerf training_log hook: %s", e)

        return result

    _mlperf_training_log._primus_mlperf_logging_wrapper = True
    megatron_training.training_log = _mlperf_training_log

    # --- Wrap evaluate_and_print_results ---
    _orig_eval = megatron_training.evaluate_and_print_results
    _evaluated = set()
    # Megatron evaluates again after the loop when the last step was an eval step. Other
    # benchmarks skip those calls: one eval_accuracy per step, nothing after run_stop. Flux
    # keeps its behaviour (every call evaluates); its early stop clears do_valid, so it does not
    # evaluate after run_stop.
    _skip_repeats = mlperf_logger.benchmark != "flux1"

    def _mlperf_evaluate_and_print_results(*eval_args, **eval_kwargs):
        # evaluate_and_print_results(prefix, fwd, data, model, iteration[4], ...)
        iteration = eval_kwargs.get("iteration", eval_args[4] if len(eval_args) > 4 else 0)
        if _skip_repeats:
            if iteration in _evaluated or mlperf_logger.converged:
                return None
            _evaluated.add(iteration)

        # The run is over and run_stop is EXACTLY_ONE, so an evaluation reaching
        # here is outside the measured region and contributes nothing to the
        # submission. Clearing do_valid on convergence means nothing should get
        # this far; this makes "the log ends at run_stop" hold structurally
        # rather than by call ordering, for whatever call site comes next. The
        # evaluation itself still runs: only the records are withheld.
        if mlperf_logger.run_stopped:
            return _orig_eval(*eval_args, **eval_kwargs)

        mlperf_logger.on_validation_start(iteration)

        # Temporarily wrap whatever `evaluate` is at call time (e.g.
        # primus_evaluate installed by the evaluate patch) so we can
        # capture the total_loss_dict it returns.  This avoids relying
        # on a persistent hook that later patches can overwrite.
        _loss_capture = {}
        _current_eval = megatron_training.evaluate

        def _capture_wrapper(*a, **kw):
            res = _current_eval(*a, **kw)
            td = res[0] if isinstance(res, tuple) else res
            if isinstance(td, dict):
                _loss_capture.update(td)
            return res

        megatron_training.evaluate = _capture_wrapper
        try:
            import gc

            result = _orig_eval(*eval_args, **eval_kwargs)
            gc.collect()
        finally:
            megatron_training.evaluate = _current_eval

        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass

        if target_accuracy is not None:
            # an accuracy target: the evaluation patch inside this wrapper set it, the same on
            # every rank (it reduces over the data-parallel group itself)
            from megatron.training import get_args as megatron_get_args

            accuracy = getattr(megatron_get_args(), "_eval_accuracy", None)
            if accuracy is None:
                raise RuntimeError(
                    "mlperf_target_accuracy is set but no evaluation patch set args._eval_accuracy "
                    "(image_qa: set sft_eval_generation: true)"
                )
            mlperf_logger.on_validation_end(iteration, float(accuracy))
            log_rank_0(
                f"[MLPerf] eval_accuracy at step {iteration}: {accuracy:.6f} (target: {target_accuracy:.6f})"
            )
            if accuracy >= target_accuracy:
                log_rank_0(
                    f"[MLPerf] Convergence reached! accuracy={accuracy:.6f} >= target={target_accuracy:.6f}"
                )
                mlperf_logger.log_run_stop(success=True, global_step=iteration)
                megatron_get_args().train_iters = iteration
            elif iteration >= int(megatron_get_args().train_iters):
                # the last step without the target: the run ends here
                log_rank_0(f"[MLPerf] train_iters reached without the target (accuracy={accuracy:.6f})")
                mlperf_logger.log_run_stop(success=False, global_step=iteration)
            else:
                mlperf_logger.log_block_start(iteration)
            return result

        # the image-QA eval's teacher-forced loss over its fixed rows when it ran (already the
        # same on every rank); else Megatron's validation loss
        from megatron.training import get_args as _margs

        tf_loss = getattr(_margs(), "_eval_val_loss", None)
        val_loss = tf_loss if tf_loss is not None else _extract_val_loss(_loss_capture)
        if val_loss is not None:
            # Megatron's `evaluate()` (training.py:3178-3180) divides the
            # per-rank accumulated loss locally and does NOT all-reduce
            # across the data-parallel group — the result is intended for
            # `print_rank_last` / TensorBoard which only read on a single
            # rank.  We must reduce here so every rank evaluates the same
            # global validation loss against `target_val_loss`; otherwise
            # ranks can disagree on the early-stop branch and the
            # divergent `args.train_iters` mutation below desyncs
            # collective ordering at the next training step, producing a
            # NCCL watchdog deadlock (observed on FLUX 12B MLPerf at
            # step 2560 when val_loss landed near target).
            import torch
            import torch.distributed as dist

            if dist.is_initialized() and tf_loss is None:
                try:
                    from megatron.core import parallel_state as mpu

                    dp_group = mpu.get_data_parallel_group()
                except Exception:
                    dp_group = None
                _vl = torch.tensor(val_loss, dtype=torch.float64, device="cuda")
                dist.all_reduce(_vl, op=dist.ReduceOp.AVG, group=dp_group)
                val_loss = _vl.item()

            mlperf_logger.on_validation_end(iteration, val_loss)
            log_rank_0(
                f"[MLPerf] Validation loss at step {iteration}: {val_loss:.6f} "
                f"(target: {target_val_loss:.6f})"
            )

            if val_loss <= target_val_loss:
                log_rank_0(
                    f"[MLPerf] Convergence reached! val_loss={val_loss:.6f} "
                    f"<= target={target_val_loss:.6f}"
                )
                mlperf_logger.log_run_stop(success=True, global_step=iteration)
                try:
                    from megatron.training import get_args as megatron_get_args

                    megatron_args = megatron_get_args()
                    megatron_args.train_iters = iteration
                    # Breaking the loop returns into pretrain(), which runs one
                    # more validation whenever do_valid is set. That evaluation
                    # is past run_stop: its records, and a second run_stop if it
                    # also meets the target, would follow the run_stop that ended
                    # the run, and run_stop is EXACTLY_ONE.
                    megatron_args.do_valid = False
                except Exception:
                    logger.warning("Could not set args.train_iters/do_valid for early stop")
            elif tf_loss is not None and iteration >= int(_margs().train_iters):
                # the image-QA loss metric's last step without the target: the run ends here, as in
                # the accuracy branch (Megatron's own validation loss, Flux's, keeps its behaviour)
                log_rank_0(f"[MLPerf] train_iters reached without the target (val_loss={val_loss:.6f})")
                mlperf_logger.log_run_stop(success=False, global_step=iteration)
            else:
                mlperf_logger.log_block_start(iteration)
        else:
            logger.warning("Could not extract validation loss from evaluate result")
            # Training carries on, so the block on_validation_start closed has to be reopened on this
            # path too, or the steps that follow run outside any block.
            mlperf_logger.log_block_start(iteration)

        return result

    _mlperf_evaluate_and_print_results._primus_mlperf_eval_wrapper = True
    megatron_training.evaluate_and_print_results = _mlperf_evaluate_and_print_results

    megatron_training._primus_mlperf_logging_installed = True

    log_rank_0(
        f"[Patch:mlperf_logging] Installed MLPerf logging (gbs={gbs}, "
        f"target_val_loss={target_val_loss}, target_accuracy={target_accuracy}, log_interval={log_interval})"
    )


@register_patch(
    "megatron.training.mlperf_run_stop",
    backend="megatron",
    phase="after_train",
    description="Close out a run that ended without reaching the quality target",
    condition=_mlperf_logging_enabled,
    priority=15,
)
def patch_mlperf_terminal_run_stop(ctx: PatchContext):
    """Emit run_stop for a run that exhausted its step budget.

    Only convergence (and, for the accuracy and image-QA loss targets, the last evaluation) emitted
    run_stop, so a Flux run that never hit the target produced a log with run_start and no run_stop.
    The ruleset requires exactly one, and a run that missed the target is still evidence: it belongs
    in the comparison as a run that did not make it, not as an unparseable file. ``log_run_stop`` is
    once-only, so a run that already stopped falls through here. A run that raised never reaches this
    phase and so logs no run_stop.
    """
    import megatron.training.training as megatron_training

    mlperf_logger = getattr(megatron_training, "_primus_mlperf_logger", None)
    if mlperf_logger is None or mlperf_logger.run_stopped:
        return

    # The steps that ran: Megatron adds a step's samples as it completes, so the consumed samples over
    # the global batch size is the last step. args.curr_iteration is not: it is the 0-based index of
    # the step that was about to run, one short when the loop ends.
    consumed_samples = mlperf_logger.timer.consumed_samples
    try:
        from megatron.training import get_args as megatron_get_args

        consumed_samples = int(megatron_get_args().consumed_train_samples)
    except Exception:
        logger.warning(
            "Could not read consumed_train_samples for the terminal run_stop; using the logger's own count"
        )
    iteration = consumed_samples // mlperf_logger.gbs

    mlperf_logger.log_run_stop(success=False, global_step=iteration)
    log_rank_0(f"[Patch:mlperf_run_stop] Run ended without converging at iteration {iteration}")
